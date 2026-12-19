"""Streaming hybrid video analysis using single HolisticTracker, temporal motion, and 4-state confidence."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from config.settings import HAND_MODEL_PATH
from dataset.media import VIDEO_EXTENSIONS, MediaError, frame_stream
from hand_features import FeatureExtractor
from hand_tracking.body import POSE_MODEL
from hand_tracking.detector import HandTrackingError
from hand_tracking.face import FACE_MODEL
from hand_tracking.holistic import HolisticTracker
from recognition.confidence_state import (
    DEFAULT_DYNAMIC_JZ_PROFILE,
    DEFAULT_NUMBER_PROFILE,
    DEFAULT_STATIC_ALPHABET_PROFILE,
    DEFAULT_WORD_PROFILE,
    ConfidenceDecision,
    RecognitionState,
    TemporalConfidenceAccumulator,
    classify_confidence_state,
    distance_to_confidence,
)
from recognition.dynamic_jz import DEFAULT_MODEL as DYNAMIC_MODEL_PATH, DynamicModel, MotionSegmenter, default_dynamic_model_path
from recognition.hybrid_features import TemporalHybridTracker, extract_hybrid_observation
from recognition.image_analysis import NUMBERS_MODEL_PATH, default_alphabet_image_model
from recognition.live_confidence import word_confidence_decision
from recognition.live_models import (
    ALPHABET_MIN_MODEL_SCORE,
    ALPHABET_SCORE_FLOORS,
    LETTERS_ONLY_SCORE_FLOORS,
    OVERLAPPING_LETTERS,
    load_alphabet_model,
)
from recognition.pose_rejection import MIN_VOTE_MARGIN, rejection_reason, vote_margin
from recognition.sign_events import (
    DYNAMIC_LETTERS,
    LIVE_EVIDENCE_HAND_COUNTS,
    LiveSignStabilizer,
    StabilizationOptions,
    StaticEventLifecycleState,
    StaticSignEventStateMachine,
    StaticStateMachineOptions,
    hand_pose_signature,
)
from recognition.static_features import TWO_HAND_COLUMNS
from recognition.video_analysis import (
    AnalysisCancelled,
    AnalysisError,
    AnalysisProgress,
    FramePrediction,
    MODEL_PATH as LEGACY_STATIC_MODEL_PATH,
    load_static_sign_model,
)
from recognition.word_body_features import extract_body_aware_features
from recognition.word_body_model import BodyAwareWordModel, default_body_word_model
from recognition.word_recognition import (
    BODY_AWARE_WORD_PROFILE, WordModel, WordSegmenter, trim_active_word_bounds,
)


class VideoAnalysisRoute(StrEnum):
    ALPHABET = "alphabet"
    NUMBERS = "numbers"
    WORD = "word"


@dataclass(frozen=True, slots=True)
class HybridVideoEvent:
    """Timestamped prediction interval with explicit 4-state confidence & modalities."""

    label: str | None
    candidate: str | None
    state: RecognitionState
    confidence: float | None
    start_ms: int
    end_ms: int
    duration_ms: int
    modalities_used: tuple[str, ...]
    reason: str
    source_kind: str  # "static", "dynamic_jz", "word"


@dataclass(frozen=True, slots=True)
class HybridVideoAnalysis:
    """Memory-efficient streaming result for uploaded video files."""

    video_path: str
    route: str
    complete: bool
    duration_ms: int | None
    decoded_frames: int
    processed_frames: int
    frames_with_hands: int
    frames_with_body: int
    frames_with_face: int
    events: tuple[HybridVideoEvent, ...]
    confirmed_sequence: tuple[str, ...]
    errors: tuple[AnalysisError, ...]
    avg_frame_ms: float

    @property
    def tentative_events(self) -> tuple[HybridVideoEvent, ...]:
        return tuple(ev for ev in self.events if ev.state is RecognitionState.TENTATIVE)


def _load_video_route_models(route: VideoAnalysisRoute):
    if route is VideoAnalysisRoute.ALPHABET:
        alpha = load_alphabet_model(default_alphabet_image_model())
        dyn_path = default_dynamic_model_path()
        dyn = DynamicModel.load(dyn_path) if (dyn_path / "model.json").is_file() else None
        return {"alphabet": alpha, "dynamic": dyn}
    if route is VideoAnalysisRoute.NUMBERS:
        if (NUMBERS_MODEL_PATH / "model.json").is_file():
            from recognition.classifier import StaticClassifier

            return {"numbers": StaticClassifier.load(NUMBERS_MODEL_PATH)}
        return {"numbers": load_static_sign_model(LEGACY_STATIC_MODEL_PATH)}
    model_dir = default_body_word_model()
    return {"word": WordModel.load(model_dir)}


def analyze_hybrid_video(
    path: Path | str,
    *,
    route: VideoAnalysisRoute | str = VideoAnalysisRoute.ALPHABET,
    stabilization: StabilizationOptions = StabilizationOptions(),
    on_progress=None,
    cancelled=None,
    hand_model: Path = HAND_MODEL_PATH,
    face_model: Path = FACE_MODEL,
    pose_model: Path = POSE_MODEL,
    tracker: HolisticTracker | None = None,
) -> HybridVideoAnalysis:
    """Stream video frames through one HolisticTracker with 4-state confidence & motion/word support."""
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {source}.")
    if source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension: {source.suffix or '(none)'}.")
    resolved_route = VideoAnalysisRoute(route)

    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise AnalysisCancelled()

    errors: list[AnalysisError] = []
    events: list[HybridVideoEvent] = []
    confirmed_seq: list[str] = []
    decoded_frames = processed_frames = 0
    frames_with_hands = frames_with_body = frames_with_face = 0
    total_frames = None
    last_ts = -1
    last_end_ms = None
    t_proc_sum = 0.0
    last_pub = float("-inf")

    def publish() -> None:
        if on_progress is not None:
            known = total_frames if total_frames is not None and decoded_frames <= total_frames else None
            on_progress(AnalysisProgress(decoded_frames, processed_frames, known))

    def set_total(count: int | None) -> None:
        nonlocal total_frames
        total_frames = count
        publish()

    check_cancelled()
    try:
        models = _load_video_route_models(resolved_route)
    except (OSError, ValueError) as err:
        return HybridVideoAnalysis(
            video_path=str(source), route=resolved_route.value, complete=False, duration_ms=None,
            decoded_frames=0, processed_frames=0, frames_with_hands=0, frames_with_body=0,
            frames_with_face=0, events=(), confirmed_sequence=(),
            errors=(AnalysisError("model_load_error", str(err), fatal=True),), avg_frame_ms=0.0,
        )

    owns_tracker = tracker is None
    active_tracker = tracker or HolisticTracker(
        hand_model=hand_model,
        face_model=face_model,
        pose_model=pose_model,
        verify_hashes=False,
    )
    extractor = FeatureExtractor()
    temp_tracker = TemporalHybridTracker()
    static_sm = StaticSignEventStateMachine(
        StaticStateMachineOptions(complete_on_lower=True),
        hand_counts={str(d): (1,) for d in range(10)} if resolved_route is VideoAnalysisRoute.NUMBERS else LIVE_EVIDENCE_HAND_COUNTS,
    ) if resolved_route in (VideoAnalysisRoute.ALPHABET, VideoAnalysisRoute.NUMBERS) else None
    motion_seg = MotionSegmenter(rest_ms=220) if resolved_route is VideoAnalysisRoute.ALPHABET and models.get("dynamic") else None
    word_seg = (
        WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=False, complete_on_all_lowered=True)
        if resolved_route is VideoAnalysisRoute.WORD
        else None
    )
    holistic_window: list[tuple[int, tuple, object, object, bool]] = []
    last_aspect = 0.75

    tentative_cur: dict | None = None

    def flush_tentative() -> None:
        nonlocal tentative_cur
        if tentative_cur is not None:
            s_ms, e_ms = tentative_cur["start_ms"], tentative_cur["end_ms"]
            if e_ms > s_ms and tentative_cur["count"] >= 2:
                avg_c = tentative_cur["conf_sum"] / tentative_cur["count"]
                events.append(HybridVideoEvent(
                    label=None,
                    candidate=tentative_cur["candidate"],
                    state=RecognitionState.TENTATIVE,
                    confidence=round(avg_c, 4),
                    start_ms=s_ms,
                    end_ms=e_ms,
                    duration_ms=e_ms - s_ms,
                    modalities_used=tentative_cur["modalities"],
                    reason=tentative_cur["reason"],
                    source_kind=tentative_cur["kind"],
                ))
            tentative_cur = None

    def _emit_word_clip(clip) -> None:
        word_model = models["word"]
        used_start, used_end = clip.start_ms, clip.end_ms
        if isinstance(word_model, BodyAwareWordModel):
            bfeat = extract_body_aware_features(
                holistic_window, aspect=last_aspect, start_ms=used_start, end_ms=used_end,
            )
            wdec = word_model.predict_features(bfeat)
            act_s, act_e = trim_active_word_bounds(
                holistic_window, last_aspect, clip.start_ms, clip.end_ms, min_duration_ms=word_model.min_duration_ms,
            )
            if (act_s, act_e) != (used_start, used_end):
                tfeat = extract_body_aware_features(holistic_window, aspect=last_aspect, start_ms=act_s, end_ms=act_e)
                tdec = word_model.predict_features(tfeat)
                if (wdec.label is None and tdec.label is not None) or (
                    tdec.label is not None and (tdec.confidence or 0.0) > (wdec.confidence or 0.0) + 0.04
                ) or (wdec.label is None and tdec.label is None and (tdec.confidence or 0.0) > (wdec.confidence or 0.0) and tdec.reason != "word_incomplete"):
                    bfeat, wdec = tfeat, tdec
                    used_start, used_end = act_s, act_e
            cdec = word_confidence_decision(wdec, word_model)
            mods = tuple(wdec.modalities_used) or ("hands",)
        else:
            wdec = word_model.predict(clip)
            conf, _ = distance_to_confidence(wdec.distance, word_model.distance_limit, wdec.runner_up_distance)
            probs = {wdec.candidate: conf} if wdec.candidate else None
            cdec = classify_confidence_state(probs, profile=DEFAULT_WORD_PROFILE, hard_rejection=None if wdec.reason == "recognized" else wdec.reason)
            mods = ("hands",)
        if cdec.state is RecognitionState.CONFIRMED and cdec.label is not None:
            if word_seg is not None and word_seg.boundary == "held_after_motion":
                word_seg.confirm_end_hold()
            confirmed_seq.append(cdec.label)
            events.append(HybridVideoEvent(
                label=cdec.label, candidate=cdec.label, state=RecognitionState.CONFIRMED,
                confidence=cdec.confidence, start_ms=used_start, end_ms=used_end,
                duration_ms=used_end - used_start, modalities_used=mods,
                reason="confirmed", source_kind="word",
            ))
        elif cdec.state is RecognitionState.TENTATIVE and cdec.candidate is not None:
            events.append(HybridVideoEvent(
                label=None, candidate=cdec.candidate, state=RecognitionState.TENTATIVE,
                confidence=cdec.confidence, start_ms=used_start, end_ms=used_end,
                duration_ms=used_end - used_start, modalities_used=mods,
                reason=cdec.reason, source_kind="word",
            ))

    try:
        stream = frame_stream(source, on_frame_count=set_total) if on_progress is not None else frame_stream(source)
        with closing(stream) as frames:
            for frame in frames:
                check_cancelled()
                decoded_frames += 1
                ts = max(frame.timestamp_ms, last_ts + 1)
                last_ts = ts
                last_end_ms = frame.end_timestamp_ms or ts
                if frame.bgr is None:
                    continue
                processed_frames += 1
                t0 = perf_counter()
                h, w = frame.bgr.shape[:2]
                aspect = h / w
                last_aspect = aspect
                obs = active_tracker.observe(frame.bgr, ts)
                frames_with_hands += bool(obs.hands)
                frames_with_body += obs.upper_body is not None
                frames_with_face += obs.face is not None

                ff = extractor.extract(obs.hands, frame_width=w, frame_height=h, timestamp_ms=ts)
                tgroup = temp_tracker.update(ts, obs.hands, body=obs.upper_body, face=obs.face, aspect=aspect)
                hybrid = extract_hybrid_observation(
                    ff, obs.hands, face=obs.face, upper_body=obs.upper_body, aspect=aspect, temporal=tgroup,
                )

                if resolved_route is VideoAnalysisRoute.WORD:
                    holistic_window.append((ts, obs.hands, obs.face, obs.upper_body, True))
                    if len(holistic_window) > 360:
                        holistic_window.pop(0)
                    clip = word_seg.update(ts, obs.hands, aspect=aspect, valid=True, upper_body=obs.upper_body)
                    if clip is not None:
                        _emit_word_clip(clip)
                        if word_seg is not None and not word_seg._armed:
                            word_seg.rearm_continuous(require_lift=(word_seg.boundary == "lowered_to_rest"))
                else:
                    # Static Alphabet / Numbers + Dynamic J/Z when in Alphabet route (completion-based)
                    dyn_active = bool(motion_seg is not None and motion_seg.in_progress)
                    if motion_seg is not None:
                        motion = motion_seg.update(ts, obs.hands, aspect=aspect)
                        if motion is not None:
                            dyn = models["dynamic"]
                            mdec = dyn.predict(motion)
                            dconf, dmar = distance_to_confidence(mdec.distance, dyn.max_distance, mdec.runner_up_distance)
                            probs = {mdec.candidate: dconf} if mdec.candidate else None
                            if probs and mdec.runner_up:
                                probs[mdec.runner_up] = max(0.0, dconf - dmar)
                            cdec = classify_confidence_state(
                                probs, profile=DEFAULT_DYNAMIC_JZ_PROFILE,
                                hard_rejection=None if mdec.reason == "recognized" else mdec.reason,
                            )
                            if cdec.state is RecognitionState.CONFIRMED and cdec.label is not None:
                                flush_tentative()
                                if static_sm is not None:
                                    static_sm.force_rearm(ts)
                                confirmed_seq.append(cdec.label)
                                events.append(HybridVideoEvent(
                                    label=cdec.label, candidate=cdec.label, state=RecognitionState.CONFIRMED,
                                    confidence=cdec.confidence, start_ms=motion.start_ms, end_ms=motion.end_ms,
                                    duration_ms=motion.end_ms - motion.start_ms, modalities_used=hybrid.modalities_used,
                                    reason="confirmed", source_kind="dynamic_jz",
                                ))
                            elif cdec.state is RecognitionState.TENTATIVE and cdec.candidate is not None:
                                events.append(HybridVideoEvent(
                                    label=None, candidate=cdec.candidate, state=RecognitionState.TENTATIVE,
                                    confidence=cdec.confidence, start_ms=motion.start_ms, end_ms=motion.end_ms,
                                    duration_ms=motion.end_ms - motion.start_ms, modalities_used=hybrid.modalities_used,
                                    reason=cdec.reason, source_kind="dynamic_jz",
                                ))

                    usable_hands = tuple(h for h in obs.hands if h.observation.is_complete())
                    if hybrid.hands is not None:
                        clf = models["alphabet"] if resolved_route is VideoAnalysisRoute.ALPHABET else models["numbers"]
                        vote = clf.predict(TWO_HAND_COLUMNS, hybrid.hands.static_vector)
                        if resolved_route is VideoAnalysisRoute.ALPHABET:
                            rej = ("requires_motion" if vote.label in DYNAMIC_LETTERS
                                   else rejection_reason(ff, vote)[0] if vote.label in OVERLAPPING_LETTERS
                                   else ("ambiguous_model_vote" if vote_margin(vote) < MIN_VOTE_MARGIN else None))
                            raw_floor = LETTERS_ONLY_SCORE_FLOORS.get(
                                vote.label, ALPHABET_SCORE_FLOORS.get(vote.label, ALPHABET_MIN_MODEL_SCORE),
                            )
                            floor = min(raw_floor, DEFAULT_STATIC_ALPHABET_PROFILE.confirm_confidence)
                            raw_dec = classify_confidence_state(
                                vote.probabilities, profile=DEFAULT_STATIC_ALPHABET_PROFILE,
                                confirm_override=floor, hard_rejection=rej,
                            )
                        else:
                            rej, _ = rejection_reason(ff, vote)
                            raw_dec = classify_confidence_state(
                                vote.probabilities, profile=DEFAULT_NUMBER_PROFILE, hard_rejection=rej,
                            )
                    else:
                        raw_dec = classify_confidence_state(None, profile=DEFAULT_STATIC_ALPHABET_PROFILE, hard_rejection="no_hands")

                    assert static_sm is not None
                    cdec_sm, accepted_ev, sm_state, _ = static_sm.update(
                        ts,
                        raw_dec,
                        detected_hands=len(usable_hands),
                        pose_signature=hand_pose_signature(usable_hands, aspect) if usable_hands else None,
                        suppress_confirm=dyn_active,
                        hands=usable_hands,
                        upper_body=obs.upper_body,
                        aspect=aspect,
                    )
                    if accepted_ev is not None:
                        flush_tentative()
                        confirmed_seq.append(accepted_ev.label)
                        events.append(HybridVideoEvent(
                            label=accepted_ev.label, candidate=accepted_ev.label, state=RecognitionState.CONFIRMED,
                            confidence=accepted_ev.average_model_score, start_ms=accepted_ev.start_ms,
                            end_ms=accepted_ev.end_ms, duration_ms=accepted_ev.duration_ms,
                            modalities_used=hybrid.modalities_used, reason=cdec_sm.reason, source_kind="static",
                        ))
                    elif sm_state in (StaticEventLifecycleState.CANDIDATE, StaticEventLifecycleState.SIGNING, StaticEventLifecycleState.FINALIZING) and cdec_sm.candidate:
                        if tentative_cur is not None and tentative_cur["candidate"] == cdec_sm.candidate and ts - tentative_cur["end_ms"] <= 260:
                            tentative_cur["end_ms"] = frame.end_timestamp_ms or ts
                            tentative_cur["count"] += 1
                            tentative_cur["conf_sum"] += cdec_sm.confidence or 0.0
                        else:
                            flush_tentative()
                            tentative_cur = {
                                "candidate": cdec_sm.candidate,
                                "start_ms": ts,
                                "end_ms": frame.end_timestamp_ms or ts,
                                "count": 1,
                                "conf_sum": cdec_sm.confidence or 0.0,
                                "modalities": hybrid.modalities_used,
                                "reason": cdec_sm.reason,
                                "kind": "static",
                            }
                    elif not usable_hands and sm_state is StaticEventLifecycleState.WAITING:
                        flush_tentative()

                t_proc_sum += (perf_counter() - t0) * 1000.0
                if on_progress is not None and perf_counter() - last_pub >= 0.1:
                    publish()
                    last_pub = perf_counter()

        # Finalize clean settled segment if video reached EOF without trailing lowered frames.
        if static_sm is not None and last_ts >= 0:
            eof_dec, eof_ev = static_sm.finalize_eof(last_end_ms or last_ts)
            if eof_ev is not None:
                flush_tentative()
                confirmed_seq.append(eof_ev.label)
                events.append(HybridVideoEvent(
                    label=eof_ev.label, candidate=eof_ev.label, state=RecognitionState.CONFIRMED,
                    confidence=eof_ev.average_model_score, start_ms=eof_ev.start_ms,
                    end_ms=eof_ev.end_ms, duration_ms=eof_ev.duration_ms,
                    modalities_used=("hands",), reason=eof_dec.reason, source_kind="static",
                ))
        if word_seg is not None and len(word_seg._rows) >= 6:
            rows = word_seg._rows
            if rows[-1][0] - rows[0][0] >= 360:
                eof_clip = word_seg._finish(last_aspect, boundary="eof_completed", rearm=False)
                if eof_clip is not None:
                    _emit_word_clip(eof_clip)

        flush_tentative()
        if not decoded_frames:
            raise MediaError("corrupt_video", "Video has no decodable frames.")
    except (MediaError, HandTrackingError) as err:
        code = err.reason if isinstance(err, MediaError) else "detector_error"
        errors.append(AnalysisError(code, str(err), fatal=True))
    finally:
        if owns_tracker:
            active_tracker.close()

    publish()
    complete = not any(err.fatal for err in errors)
    return HybridVideoAnalysis(
        video_path=str(source),
        route=resolved_route.value,
        complete=complete,
        duration_ms=last_end_ms if complete else None,
        decoded_frames=decoded_frames,
        processed_frames=processed_frames,
        frames_with_hands=frames_with_hands,
        frames_with_body=frames_with_body,
        frames_with_face=frames_with_face,
        events=tuple(events),
        confirmed_sequence=tuple(confirmed_seq),
        errors=tuple(errors),
        avg_frame_ms=round(t_proc_sum / max(1, processed_frames), 2),
    )

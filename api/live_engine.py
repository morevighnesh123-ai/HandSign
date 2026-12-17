"""Stateful frame-by-frame live recognition session reusing HandSign pipelines."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic_ns, perf_counter
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from config.settings import (
    HAND_MODEL_PATH,
    MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE,
    MIN_HAND_TRACKING_CONFIDENCE,
)
from dataset.manifest import file_digest
from dataset.media import OfflineFrame
from hand_features import FeatureExtractor
from hand_tracking.body import POSE_MODEL, POSE_SHA256, UpperBodyLandmarks, UpperBodyTracker
from hand_tracking.detector import HandDetector, HandTrackingError
from hand_tracking.face import FACE_MODEL, FACE_MODEL_SHA256, FaceLandmarks, FaceTracker
from hand_tracking.holistic import AnchorStabilizer
from hand_tracking.landmarks import TrackedHand
from recognition.confidence_state import (
    ConfidenceDecision,
    RecognitionState,
    TemporalConfidenceAccumulator,
)
from recognition.dynamic_jz import DEFAULT_MODEL as DEFAULT_DYNAMIC_MODEL, DynamicModel, LETTERS as MOTION_LETTERS, default_dynamic_model_path
from recognition.hybrid_features import TemporalHybridTracker
from recognition.live_confidence import (
    dynamic_motion_confidence,
    load_numbers_v1_model,
    static_pose_confidence,
)
from recognition.live_models import (
    LiveVocabulary,
    classify_live_pose,
    load_alphabet_model,
    vocabulary_hand_counts,
)
from recognition.live_recognition import _LiveMotion, _LiveWords, default_alphabet_model
from recognition.prediction import LiveFrameTrace, PoseDecision
from recognition.sign_events import (
    DEFAULT_STABILIZATION,
    LiveSignStabilizer,
    StabilizationOptions,
    StaticEventLifecycleState,
    StaticSignEventStateMachine,
    StaticStateMachineOptions,
    hand_pose_signature,
)
from recognition.video_analysis import MODEL_PATH as LEGACY_MODEL_PATH, load_static_sign_model, observe_classified_frame
from recognition.word_body_model import BodyAwareWordModel, default_body_word_model
from recognition.word_recognition import DEFAULT_WORD_MODEL, WordModel
from video_processing.frames import is_valid_frame
from video_processing.processor import FrameRate


def normalize_mode(raw: str | None) -> str:
    value = (raw or "alphabet").strip().lower()
    if value in ("gesture", "gestures", "word", "words"):
        return "word"
    if value in ("number", "numbers", "digits"):
        return "numbers"
    return "alphabet"


@dataclass(slots=True)
class LoadedModelsCache:
    """Thread-safe immutable trained model cache shared across live sessions."""

    _lock: Lock = field(default_factory=Lock)
    _loaded: bool = False
    legacy_static: Any = None
    alphabet: Any = None
    numbers_v1: Any = None
    dynamic_model: DynamicModel | None = None
    word_model: BodyAwareWordModel | WordModel | None = None
    warnings: list[str] = field(default_factory=list)

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            warnings: list[str] = []
            try:
                self.legacy_static = load_static_sign_model(LEGACY_MODEL_PATH)
            except (OSError, ValueError) as exc:
                warnings.append(f"Legacy 8-class static model unavailable: {exc}")

            alpha_path = default_alphabet_model()
            try:
                self.alphabet = load_alphabet_model(alpha_path)
            except (OSError, ValueError) as exc:
                warnings.append(f"Alphabet model unavailable at {alpha_path}: {exc}")

            try:
                self.numbers_v1 = load_numbers_v1_model()
            except (OSError, ValueError) as exc:
                warnings.append(f"Numbers v1 model unavailable: {exc}")

            dyn_path = default_dynamic_model_path()
            if (dyn_path / "model.json").is_file():
                try:
                    self.dynamic_model = DynamicModel.load(dyn_path)
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                    warnings.append(f"Dynamic J/Z model unavailable: {exc}")

            word_path = default_body_word_model()
            try:
                self.word_model = WordModel.load(word_path)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                try:
                    self.word_model = WordModel.load(DEFAULT_WORD_MODEL)
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                    warnings.append(f"Word model unavailable: {exc}")

            self.warnings = warnings
            self._loaded = True


def _serialize_landmarks(
    hands: tuple[TrackedHand, ...],
    face: FaceLandmarks | None,
    upper_body: UpperBodyLandmarks | None,
) -> dict[str, Any]:
    hand_payload = []
    for tracked in hands:
        obs = tracked.observation
        hand_payload.append(
            {
                "track_id": int(tracked.track_id),
                "handedness": obs.handedness,
                "confidence": round(float(obs.handedness_confidence or 0.0), 3),
                "points": [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in obs.landmarks],
            }
        )

    face_payload = None
    if face is not None:
        a = face.anchors
        face_payload = {
            "nose": [round(float(a.nose[0]), 4), round(float(a.nose[1]), 4)],
            "mouth": [round(float(a.mouth[0]), 4), round(float(a.mouth[1]), 4)],
            "chin": [round(float(a.chin[0]), 4), round(float(a.chin[1]), 4)],
            "eye_a": [round(float(a.eye_a[0]), 4), round(float(a.eye_a[1]), 4)],
            "eye_b": [round(float(a.eye_b[0]), 4), round(float(a.eye_b[1]), 4)],
            "mouth_left": [round(float(face.mouth_left[0]), 4), round(float(face.mouth_left[1]), 4)],
            "mouth_right": [round(float(face.mouth_right[0]), 4), round(float(face.mouth_right[1]), 4)],
            "forehead": [round(float(face.forehead[0]), 4), round(float(face.forehead[1]), 4)],
            "contour": [[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in face.contour],
        }

    body_payload = None
    if upper_body is not None:
        def _pt(xy: tuple[float, float] | None) -> list[float] | None:
            if xy is None:
                return None
            return [round(float(xy[0]), 4), round(float(xy[1]), 4)]

        body_payload = {
            "left_shoulder": _pt(upper_body.left_shoulder),
            "right_shoulder": _pt(upper_body.right_shoulder),
            "shoulder_midpoint": _pt(upper_body.shoulder_midpoint),
            "left_elbow": _pt(upper_body.left_elbow),
            "right_elbow": _pt(upper_body.right_elbow),
            "left_wrist": _pt(upper_body.left_wrist),
            "right_wrist": _pt(upper_body.right_wrist),
            "chest": _pt(upper_body.chest),
            "chest_source": upper_body.chest_source,
            "elbows_available": bool(upper_body.elbows_available),
        }

    return {"hands": hand_payload, "face": face_payload, "upper_body": body_payload}


class LiveRecognitionSession:
    """Single-client stateful live landmark & prediction processor."""

    def __init__(
        self,
        models: LoadedModelsCache,
        *,
        mode: str = "alphabet",
        show_landmarks: bool = True,
        enable_hybrid_tracking: bool = False,
        stabilization: StabilizationOptions = DEFAULT_STABILIZATION,
    ) -> None:
        models.ensure_loaded()
        self._models = models
        self._mode = normalize_mode(mode)
        self._show_landmarks = bool(show_landmarks)
        self._enable_hybrid_tracking = bool(enable_hybrid_tracking)
        self._stabilization = stabilization

        self._stack = ExitStack()
        self._closed = False
        self._detector: HandDetector | None = None
        self._face_tracker: FaceTracker | None = None
        self._body_tracker: UpperBodyTracker | None = None
        self._anchor_stabilizer = AnchorStabilizer()
        self._extractor = FeatureExtractor()
        self._fps = FrameRate()
        self._aux_pool: ThreadPoolExecutor | None = None
        self._recent_ms: deque[float] = deque(maxlen=24)

        self._origin_ms = monotonic_ns() // 1_000_000
        self._last_ts_ms = -1
        self._frame_index = 0
        self._last_emitted_sig: tuple[str, int] | None = None

        # Mode-specific stateful engines (reused/reset on mode switches).
        self._stabilizer: LiveSignStabilizer | None = None
        self._static_sm: StaticSignEventStateMachine | None = None
        self._conf_acc = TemporalConfidenceAccumulator()
        self._hybrid_temp = TemporalHybridTracker()
        self._dynamic: _LiveMotion | None = None
        self._words: _LiveWords | None = None
        self._counts: dict[str, int] = {}
        self._last_pose: PoseDecision | None = None

    def open(self) -> "LiveRecognitionSession":
        self._detector = self._stack.enter_context(
            HandDetector(
                HAND_MODEL_PATH,
                min_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
                min_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
                min_tracking_confidence=MIN_HAND_TRACKING_CONFIDENCE,
                smooth_landmarks=True,
            )
        )
        if FACE_MODEL.is_file() and file_digest(FACE_MODEL) == FACE_MODEL_SHA256:
            try:
                self._face_tracker = self._stack.enter_context(FaceTracker(FACE_MODEL, full_frame_fallback=True))
            except (ImportError, OSError, ValueError, RuntimeError, AttributeError):
                self._face_tracker = None
        if POSE_MODEL.is_file() and file_digest(POSE_MODEL) == POSE_SHA256:
            try:
                self._body_tracker = self._stack.enter_context(UpperBodyTracker(POSE_MODEL))
            except (ImportError, OSError, ValueError, RuntimeError, AttributeError):
                self._body_tracker = None

        if self._face_tracker is not None or self._body_tracker is not None:
            self._aux_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="handsign-aux")

        self._configure_mode(self._mode)
        return self

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            pool, self._aux_pool = self._aux_pool, None
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=False)
            self._stack.close()

    def __enter__(self) -> "LiveRecognitionSession":
        return self.open()

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _configure_mode(self, mode: str) -> None:
        self._mode = normalize_mode(mode)
        self._conf_acc = TemporalConfidenceAccumulator()
        self._hybrid_temp = TemporalHybridTracker()
        self._last_pose = None
        self._last_emitted_sig = None

        if self._mode == "word":
            self._words = _LiveWords(self._models.word_model, diagnostics=True, end_hold=False, continuous=True)
            self._dynamic = None
            self._stabilizer = None
            self._static_sm = None
            self._counts = {}
            return

        self._words = None
        vocab = LiveVocabulary.NUMBERS if self._mode == "numbers" else LiveVocabulary.LETTERS
        self._counts = vocabulary_hand_counts(
            vocab,
            alphabet_ready=self._models.alphabet is not None,
            numbers_0_9_ready=self._models.numbers_v1 is not None,
        )
        self._stabilizer = LiveSignStabilizer(self._stabilization, hand_counts=self._counts)
        self._static_sm = StaticSignEventStateMachine(
            StaticStateMachineOptions(
                confirm_min_frames=max(3, int(self._stabilization.min_support_frames)),
                confirm_min_ms=int(self._stabilization.min_support_ms),
            ),
            hand_counts=self._counts,
        )
        if self._mode == "alphabet" and self._models.dynamic_model is not None:
            self._dynamic = _LiveMotion(self._models.dynamic_model, diagnostics=False)
        else:
            self._dynamic = None

    def set_config(
        self,
        *,
        mode: str | None = None,
        show_landmarks: bool | None = None,
        enable_hybrid_tracking: bool | None = None,
    ) -> None:
        if show_landmarks is not None:
            self._show_landmarks = bool(show_landmarks)
        if enable_hybrid_tracking is not None:
            self._enable_hybrid_tracking = bool(enable_hybrid_tracking)
        if mode is not None:
            next_mode = normalize_mode(mode)
            if next_mode != self._mode:
                self._configure_mode(next_mode)

    def reset_buffers(self) -> None:
        self._configure_mode(self._mode)
        self._anchor_stabilizer.reset()
        if self._detector is not None:
            self._detector.reset_tracking()

    def process_bgr_frame(self, frame: NDArray[np.uint8], *, decode_ms: float = 0.0) -> dict[str, Any]:
        """Run one synchronized recognition tick on a BGR frame and return serializable telemetry."""
        if self._detector is None or self._closed:
            raise RuntimeError("LiveRecognitionSession must be opened before processing frames.")

        started = perf_counter()
        timestamp_ms = max(self._last_ts_ms + 1, monotonic_ns() // 1_000_000 - self._origin_ms)
        self._last_ts_ms = timestamp_ms
        valid = is_valid_frame(frame)
        aspect = (frame.shape[0] / frame.shape[1]) if valid else 0.75

        if self._mode == "word":
            payload = self._process_word_frame(frame, timestamp_ms, aspect, valid, started, decode_ms=decode_ms)
        else:
            payload = self._process_alphabet_or_numbers_frame(frame, timestamp_ms, aspect, valid, started, decode_ms=decode_ms)

        self._frame_index += 1
        return payload

    def _run_face(self, frame: NDArray[np.uint8], timestamp_ms: int, valid: bool) -> tuple[FaceLandmarks | None, str, float]:
        t0 = perf_counter()
        if not valid or self._face_tracker is None:
            return None, ("invalid_frame" if not valid else "unavailable"), 0.0
        raw = self._face_tracker.observe_landmarks(frame, timestamp_ms)
        return raw, self._face_tracker.status, (perf_counter() - t0) * 1000.0

    def _run_body(self, frame: NDArray[np.uint8], timestamp_ms: int, valid: bool) -> tuple[UpperBodyLandmarks | None, str, float]:
        t0 = perf_counter()
        if not valid or self._body_tracker is None:
            return None, ("invalid_frame" if not valid else "unavailable"), 0.0
        raw = self._body_tracker.observe(frame, timestamp_ms)
        return raw, self._body_tracker.status, (perf_counter() - t0) * 1000.0

    def _observe_synchronized(
        self,
        frame: NDArray[np.uint8],
        timestamp_ms: int,
        valid: bool,
        *,
        with_aux: bool,
        with_pose_only: bool = False,
    ) -> tuple[
        tuple[TrackedHand, ...],
        float,
        FaceLandmarks | None,
        str,
        bool,
        UpperBodyLandmarks | None,
        str,
        bool,
        float,
        float,
        float,
    ]:
        t_mp = perf_counter()
        fut_face = None
        fut_body = None
        need_face = with_aux
        need_pose = with_aux or with_pose_only
        if valid:
            if need_face and self._face_tracker is not None:
                face_due = (
                    getattr(self._face_tracker, "_static_images", False)
                    or frame.shape != getattr(self._face_tracker, "_shape", None)
                    or not (0 <= timestamp_ms - getattr(self._face_tracker, "_sample_ms", -1000) < getattr(self._face_tracker, "_interval_ms", 100))
                )
                if face_due and self._aux_pool is not None:
                    fut_face = self._aux_pool.submit(self._run_face, frame, timestamp_ms, True)
            if need_pose and self._body_tracker is not None:
                pose_due = (
                    getattr(self._body_tracker, "_static_images", False)
                    or frame.shape != getattr(self._body_tracker, "_shape", None)
                    or not (0 <= timestamp_ms - getattr(self._body_tracker, "_sample_ms", -1000) < getattr(self._body_tracker, "_interval_ms", 120))
                )
                if pose_due and self._aux_pool is not None:
                    fut_body = self._aux_pool.submit(self._run_body, frame, timestamp_ms, True)

        t_hand = perf_counter()
        hands = self._detector.detect(frame, timestamp_ms=timestamp_ms) if valid else ()
        hand_ms = (perf_counter() - t_hand) * 1000.0

        raw_face: FaceLandmarks | None = None
        raw_f_status = "invalid_frame" if not valid else ("off" if not need_face else "unavailable")
        face_ms = 0.0
        raw_body: UpperBodyLandmarks | None = None
        raw_p_status = "invalid_frame" if not valid else ("off" if not need_pose else "unavailable")
        pose_ms = 0.0

        if valid:
            if fut_face is not None:
                raw_face, raw_f_status, face_ms = fut_face.result()
            elif need_face and self._face_tracker is not None:
                raw_face, raw_f_status, face_ms = self._run_face(frame, timestamp_ms, True)
            if fut_body is not None:
                raw_body, raw_p_status, pose_ms = fut_body.result()
            elif need_pose and self._body_tracker is not None:
                raw_body, raw_p_status, pose_ms = self._run_body(frame, timestamp_ms, True)

        shape = frame.shape if valid else None
        if need_face:
            face_landmarks, f_status, f_held = self._anchor_stabilizer.stabilize_face(
                raw_face, raw_f_status, timestamp_ms, shape, valid=valid
            )
        else:
            face_landmarks, f_status, f_held = None, "off", False
        if need_pose:
            upper_body, p_status, p_held = self._anchor_stabilizer.stabilize_body(
                raw_body, raw_p_status, timestamp_ms, shape, valid=valid
            )
        else:
            upper_body, p_status, p_held = None, "off", False

        mediapipe_ms = (perf_counter() - t_mp) * 1000.0
        return hands, hand_ms, face_landmarks, f_status, f_held, upper_body, p_status, p_held, face_ms, pose_ms, mediapipe_ms

    def _record_avg_ms(self, total_ms: float) -> float:
        self._recent_ms.append(total_ms)
        return round(sum(self._recent_ms) / len(self._recent_ms), 2)

    def _process_word_frame(
        self,
        frame: NDArray[np.uint8],
        timestamp_ms: int,
        aspect: float,
        valid: bool,
        started: float,
        *,
        decode_ms: float = 0.0,
    ) -> dict[str, Any]:
        assert self._words is not None
        (
            hands,
            hand_ms,
            face_landmarks,
            f_status,
            f_held,
            upper_body,
            p_status,
            p_held,
            face_ms,
            pose_ms,
            mediapipe_ms,
        ) = self._observe_synchronized(frame, timestamp_ms, valid, with_aux=self._words.is_body_aware)

        t_inf = perf_counter()
        face_anchors = face_landmarks.anchors if face_landmarks is not None else None
        current, accepted, status, motion_distance = self._words.update(
            timestamp_ms,
            hands,
            aspect,
            valid=valid,
            face=face_anchors,
            face_landmarks=face_landmarks,
            upper_body=upper_body,
        )
        inference_ms = (perf_counter() - t_inf) * 1000.0

        conf_dec = self._words.last_confidence_decision
        accepted_event = None
        if accepted is not None:
            sig = (accepted.label, int(accepted.start_ms))
            if sig != self._last_emitted_sig:
                self._last_emitted_sig = sig
                accepted_event = {
                    "label": accepted.label,
                    "category": "Gestures",
                    "start_ms": int(accepted.start_ms),
                    "end_ms": int(accepted.end_ms),
                    "score": round(
                        float(accepted.average_model_score)
                        if accepted.average_model_score is not None
                        else (conf_dec.confidence if conf_dec and conf_dec.confidence is not None else 0.0),
                        4,
                    ),
                }

        finished = perf_counter()
        total_ms = round((finished - started) * 1000.0 + decode_ms, 2)
        avg_ms = self._record_avg_ms(total_ms)
        fps = round(self._fps.update(finished), 1) if valid else 0.0
        modalities = [
            name
            for name, ok in (
                ("hands", bool(hands)),
                ("face", face_landmarks is not None),
                ("body", upper_body is not None),
            )
            if ok
        ]
        state_val = self._derive_state_value(conf_dec, len(hands), current.label if current else None)
        return {
            "timestamp_ms": timestamp_ms,
            "mode": "word",
            "fps": fps,
            "processing_ms": total_ms,
            "avg_processing_ms": avg_ms,
            "resolution": [int(frame.shape[1]), int(frame.shape[0])] if valid else None,
            "stage_ms": {
                "decode_ms": round(decode_ms, 2),
                "hand_ms": round(hand_ms, 2),
                "face_ms": round(face_ms, 2),
                "pose_ms": round(pose_ms, 2),
                "mediapipe_ms": round(mediapipe_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "total_ms": total_ms,
            },
            "detected_hands": len(hands),
            "recognition_state": state_val,
            "label": current.label if (current is not None and state_val == "CONFIRMED") else None,
            "candidate": (conf_dec.candidate if conf_dec else None) or (current.label if current else None),
            "confidence": round(float(conf_dec.confidence), 4) if (conf_dec and conf_dec.confidence is not None) else None,
            "runner_up": conf_dec.runner_up if conf_dec else None,
            "margin": round(float(conf_dec.margin), 4) if conf_dec else 0.0,
            "reason": (conf_dec.reason if conf_dec else None) or status,
            "promotion_progress": round(float(conf_dec.promotion_progress), 3) if conf_dec else 0.0,
            "accepted_event": accepted_event,
            "motion_note": None,
            "motion_distance": round(float(motion_distance), 4) if motion_distance is not None else None,
            "lifecycle_state": self._words.lifecycle_state,
            "hybrid_modalities": modalities,
            "temporal_status": self._words.temporal_snapshot(),
            "word_diagnostics": {
                "body_aware_active": bool(self._words.is_body_aware and self._face_tracker and self._body_tracker),
                "face_status": f_status,
                "face_held": f_held,
                "pose_status": p_status,
                "pose_held": p_held,
                "segment_state": self._words._segmenter.status,
                "features_status": self._words.last_features_status,
                "predicted_word": self._words.last_predicted_word,
                "rejection_reason": self._words.last_rejection_reason,
            },
            "landmarks": _serialize_landmarks(hands, face_landmarks, upper_body) if self._show_landmarks else None,
        }

    def _process_alphabet_or_numbers_frame(
        self,
        frame: NDArray[np.uint8],
        timestamp_ms: int,
        aspect: float,
        valid: bool,
        started: float,
        *,
        decode_ms: float = 0.0,
    ) -> dict[str, Any]:
        vocab = LiveVocabulary.NUMBERS if self._mode == "numbers" else LiveVocabulary.LETTERS
        (
            hands,
            hand_ms,
            face_landmarks,
            _f_status,
            _f_held,
            upper_body,
            _p_status,
            _p_held,
            face_ms,
            pose_ms,
            mediapipe_ms,
        ) = self._observe_synchronized(
            frame,
            timestamp_ms,
            valid,
            with_aux=self._enable_hybrid_tracking,
            with_pose_only=not self._enable_hybrid_tracking,
        )

        self._last_pose = None
        t_inf = perf_counter()

        def _classify(frame_feat):
            dec = classify_live_pose(
                frame_feat,
                legacy=self._models.legacy_static,
                alphabet=self._models.alphabet if self._mode == "alphabet" else None,
                vocabulary=vocab,
                minimum_score=self._stabilization.min_model_score,
                numbers_v1=self._models.numbers_v1 if self._mode == "numbers" else None,
            )
            self._last_pose = dec
            return dec

        class _PreTrackedDetector:
            @staticmethod
            def detect(_frame: Any, *, timestamp_ms: int | None = None) -> tuple[TrackedHand, ...]:
                return usable_hands

        usable_hands = tuple(h for h in hands if h.observation.is_complete())
        prediction, _, error = observe_classified_frame(
            OfflineFrame(frame, self._frame_index, timestamp_ms, None, None, "monotonic"),
            _PreTrackedDetector(),  # type: ignore[arg-type]
            self._extractor,
            _classify,
        )
        if error is not None and error.fatal:
            raise HandTrackingError(error.message)

        if hands and not usable_hands:
            raw_conf_dec = ConfidenceDecision(
                state=RecognitionState.UNCERTAIN,
                label=None,
                candidate=None,
                confidence=None,
                raw_score=None,
                runner_up=None,
                runner_up_confidence=None,
                margin=0.0,
                reason="incomplete_landmarks",
            )
        else:
            raw_conf_dec = static_pose_confidence(self._last_pose, vocabulary=vocab, status=prediction.status)

        assert self._static_sm is not None
        dyn_in_progress = bool(self._dynamic is not None and self._dynamic.segmenter.in_progress)
        pose_sig = hand_pose_signature(usable_hands, aspect)
        conf_dec, accepted, sm_state, current = self._static_sm.update(
            timestamp_ms,
            raw_conf_dec,
            detected_hands=len(usable_hands),
            pose_signature=pose_sig,
            suppress_confirm=dyn_in_progress,
            hands=usable_hands,
            upper_body=upper_body,
            aspect=aspect,
        )
        lifecycle_val = str(sm_state.value)

        motion_distance = None
        if self._dynamic is not None:
            current, emitted = self._dynamic.update(timestamp_ms, hands, aspect, current, accepted)
            if any(ev.label in MOTION_LETTERS for ev in emitted):
                self._static_sm.force_rearm(timestamp_ms)
            accepted = emitted[-1] if emitted else None
            if current is not None and current.label in MOTION_LETTERS:
                motion_distance = self._dynamic.distance
            if dyn_in_progress and accepted is None:
                dyn_preview = self._dynamic.preview_candidate()
                lifecycle_val = (
                    StaticEventLifecycleState.CANDIDATE.value
                    if (dyn_preview or (self._dynamic.last_decision and self._dynamic.last_decision.candidate))
                    else StaticEventLifecycleState.SIGNING.value
                )
                conf_dec = ConfidenceDecision(
                    state=RecognitionState.TENTATIVE,
                    label=None,
                    candidate=dyn_preview or (self._dynamic.last_decision.candidate if self._dynamic.last_decision else None) or "J/Z",
                    confidence=conf_dec.confidence if conf_dec else None,
                    raw_score=None,
                    runner_up=None,
                    runner_up_confidence=None,
                    margin=0.0,
                    reason="dynamic_signing_in_progress",
                    promotion_progress=0.55 if dyn_preview else 0.40,
                )
            elif self._dynamic.is_feedback_active(timestamp_ms) and self._dynamic.last_decision is not None:
                dyn_dec = self._dynamic.last_decision
                if dyn_dec.label is not None or current is None:
                    conf_dec = dynamic_motion_confidence(dyn_dec, self._dynamic.model)
                    motion_distance = dyn_dec.distance
                    if dyn_dec.label is not None:
                        lifecycle_val = StaticEventLifecycleState.CONFIRMED.value

        if valid and self._enable_hybrid_tracking:
            self._hybrid_temp.update(timestamp_ms, hands, body=upper_body, face=face_landmarks, aspect=aspect)
        inference_ms = (perf_counter() - t_inf) * 1000.0

        accepted_event = None
        if accepted is not None:
            sig = (accepted.label, int(accepted.start_ms))
            if sig != self._last_emitted_sig:
                self._last_emitted_sig = sig
                accepted_event = {
                    "label": accepted.label,
                    "category": "Numbers" if self._mode == "numbers" else "Alphabet",
                    "start_ms": int(accepted.start_ms),
                    "end_ms": int(accepted.end_ms),
                    "score": round(
                        float(accepted.average_model_score)
                        if accepted.average_model_score is not None
                        else (conf_dec.confidence if conf_dec and conf_dec.confidence is not None else 0.0),
                        4,
                    ),
                }
            if conf_dec is None or conf_dec.state is not RecognitionState.CONFIRMED:
                lifecycle_val = StaticEventLifecycleState.CONFIRMED.value
                conf_dec = ConfidenceDecision(
                    state=RecognitionState.CONFIRMED,
                    label=accepted.label,
                    candidate=accepted.label,
                    confidence=accepted.average_model_score if accepted.average_model_score is not None else (conf_dec.confidence if conf_dec else None),
                    raw_score=conf_dec.raw_score if conf_dec else None,
                    runner_up=conf_dec.runner_up if conf_dec else None,
                    runner_up_confidence=conf_dec.runner_up_confidence if conf_dec else None,
                    margin=conf_dec.margin if conf_dec else 0.0,
                    reason="confirmed",
                    promotion_progress=1.0,
                )

        finished = perf_counter()
        total_ms = round((finished - started) * 1000.0 + decode_ms, 2)
        avg_ms = self._record_avg_ms(total_ms)
        fps = round(self._fps.update(finished), 1) if valid else 0.0
        modalities = [
            name
            for name, ok in (
                ("hands", bool(hands)),
                ("body", upper_body is not None),
                ("face", face_landmarks is not None),
            )
            if ok
        ]
        state_val = self._derive_state_value(conf_dec, len(hands), current.label if current else None)
        return {
            "timestamp_ms": timestamp_ms,
            "mode": self._mode,
            "fps": fps,
            "processing_ms": total_ms,
            "avg_processing_ms": avg_ms,
            "resolution": [int(frame.shape[1]), int(frame.shape[0])] if valid else None,
            "stage_ms": {
                "decode_ms": round(decode_ms, 2),
                "hand_ms": round(hand_ms, 2),
                "face_ms": round(face_ms, 2),
                "pose_ms": round(pose_ms, 2),
                "mediapipe_ms": round(mediapipe_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "total_ms": total_ms,
            },
            "detected_hands": len(hands),
            "recognition_state": state_val,
            "label": (conf_dec.label if conf_dec and conf_dec.state is RecognitionState.CONFIRMED else None)
            or (current.label if state_val == "CONFIRMED" and current is not None else None),
            "candidate": conf_dec.candidate if conf_dec else None,
            "confidence": round(float(conf_dec.confidence), 4) if (conf_dec and conf_dec.confidence is not None) else None,
            "runner_up": conf_dec.runner_up if conf_dec else None,
            "margin": round(float(conf_dec.margin), 4) if conf_dec else 0.0,
            "reason": conf_dec.reason if conf_dec else prediction.status,
            "promotion_progress": round(float(conf_dec.promotion_progress), 3) if conf_dec else 0.0,
            "accepted_event": accepted_event,
            "motion_note": self._dynamic.note if self._dynamic is not None else None,
            "motion_distance": round(float(motion_distance), 4) if motion_distance is not None else None,
            "lifecycle_state": lifecycle_val,
            "hybrid_modalities": modalities,
            "temporal_status": self._dynamic.temporal_snapshot() if self._dynamic is not None else None,
            "word_diagnostics": None,
            "landmarks": _serialize_landmarks(hands, face_landmarks, upper_body) if self._show_landmarks else None,
        }

    @staticmethod
    def _derive_state_value(
        conf_dec: ConfidenceDecision | None,
        detected_hands: int,
        current_label: str | None,
    ) -> str:
        if detected_hands <= 0 and current_label is None and (conf_dec is None or conf_dec.state is not RecognitionState.CONFIRMED):
            if conf_dec is not None and conf_dec.reason == "rearming_released":
                return "UNKNOWN"
            return "NO_HAND"
        if conf_dec is not None:
            return str(conf_dec.state.value)
        return "CONFIRMED" if current_label is not None else "UNCERTAIN"


def decode_jpeg_or_image_bytes(raw_bytes: bytes) -> NDArray[np.uint8] | None:
    """Decode JPEG/PNG image bytes into a BGR ndarray safely."""
    if not raw_bytes:
        return None
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return decoded

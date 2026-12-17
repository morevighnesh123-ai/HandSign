"""Recognize complete, isolated ISL word takes from hand trajectories."""

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import inf, isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from config.paths import model_path
from hand_features.geometry import FINGERTIP_IDS
from hand_tracking.landmarks import TrackedHand
from recognition.word_phases import describe_phases, phase_distance
from recognition.word_temporal import (
    MAX_TRACK_GAP_MS, MIN_PALM_SCALE, PALM_POINTS, BodyEndPoseHold, EndPoseHold, RecordingFrame, RestBoundary,
    associate_hands, pose_and_path_distance,
)

if TYPE_CHECKING:
    from dataset.dynamic_webcam import Frame


WORDS = (
    "HELLO", "THANK YOU", "PLEASE", "SORRY", "YES", "NO", "HELP", "WATER", "FOOD", "GOODBYE",
    "GOOD MORNING", "WELCOME",
)
WORD_CONTROLS = ("OTHER", "INCOMPLETE")
WORD_PROMPTS = (*WORDS, *WORD_CONTROLS)
DEFAULT_WORD_MODEL = model_path("trained", "word_signs_v1")
LEGACY_WORD_PROFILE = "legacy"
TEMPORAL_WORD_PROFILE = "temporal"
PHASE_WORD_PROFILE = "phases"
BODY_AWARE_WORD_PROFILE = "body_aware"
WORD_PROFILES = (LEGACY_WORD_PROFILE, TEMPORAL_WORD_PROFILE, PHASE_WORD_PROFILE, BODY_AWARE_WORD_PROFILE)
RELEASE_MS = 400
_MAX_GAP_MS = 180
_MIN_SIGN_MS = 360
_MAX_SIGN_MS = 6_000
_STEPS = 24
_POINTS = (*PALM_POINTS, *FINGERTIP_IDS)
_CHANNELS = 1 + len(_POINTS) * 2
MAX_WORD_DISTANCE = 1.6
_MARGIN = 0.10

@dataclass(frozen=True, slots=True)
class WordClip:
    start_ms: int
    end_ms: int
    frames: int
    hands: int
    features: NDArray[np.float64]
    face: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class WordEncoding:
    clip: WordClip | None
    reason: str


def _encode(rows: list[RecordingFrame], aspect: float) -> WordEncoding:
    if len(rows) < 6 or rows[-1][0] - rows[0][0] < _MIN_SIGN_MS:
        return WordEncoding(None, "short_observation")
    start, end = rows[0][0], rows[-1][0]

    observations: dict[int, list[tuple[int, NDArray[np.float64], float]]] = defaultdict(list)
    for timestamp, hands in rows:
        for hand in hands:
            points = hand.observation.landmarks
            xy = np.asarray([(points[index].x, aspect * points[index].y) for index in _POINTS])
            # Palm length and width provide a scale independent of finger extension.
            palm_scale = float((np.linalg.norm(xy[2] - xy[0]) + np.linalg.norm(xy[4] - xy[1])) / 2)
            if palm_scale >= MIN_PALM_SCALE:
                observations[hand.track_id].append((timestamp, xy, palm_scale))

    tracks = [track for track in observations.values() if len(track) >= 5 and len(track) >= 0.25 * len(rows)]
    if len(tracks) > 2:
        return WordEncoding(None, "fragmented_tracks")
    if not tracks or max(map(len, tracks)) < 0.65 * len(rows):
        return WordEncoding(None, "unstable_track")
    center = np.median([xy[0] for track in tracks for _, xy, _ in track], axis=0)
    scale = np.median([size for track in tracks for _, _, size in track])
    grid = np.linspace(start, end, _STEPS)
    data = np.zeros((2, _STEPS, _CHANNELS))
    for index, track in enumerate(tracks):
        times, points, _ = zip(*track, strict=True)
        times = np.asarray(times)
        right = np.searchsorted(times, grid).clip(0, len(times) - 1)
        left = (right - 1).clip(0)
        visible = (grid >= times[0]) & (grid <= times[-1])
        visible &= (grid == times[right]) | (times[right] - times[left] <= _MAX_GAP_MS)
        if visible.sum() < 4:
            return WordEncoding(None, "insufficient_track_overlap")
        features = ((np.asarray(points) - center) / scale).reshape(len(track), -1)
        data[index, visible, 0] = 1
        data[index, visible, 1:] = np.stack([np.interp(grid[visible], times, col) for col in features.T], axis=1)
    return WordEncoding(WordClip(start, end, len(rows), len(tracks), data), "usable")


def _encode_temporal(rows: list[RecordingFrame], aspect: float, frame_count: int) -> WordEncoding:
    if len(rows) < 0.65 * frame_count:
        return WordEncoding(None, "low_hand_coverage")
    return _encode(associate_hands(rows, aspect), aspect)


class WordSegmenter:
    """Close signs on observed release or return to rest.

    A held_after_motion window is provisional until the caller confirms its word.
    """

    def __init__(self, *, profile: str = LEGACY_WORD_PROFILE, end_hold: bool = False) -> None:
        if profile not in WORD_PROFILES:
            raise ValueError("Unknown word recognition profile.")
        self._temporal = profile != LEGACY_WORD_PROFILE
        self._phases = profile in (PHASE_WORD_PROFILE, BODY_AWARE_WORD_PROFILE)
        self._body_aware = profile == BODY_AWARE_WORD_PROFILE
        if self._body_aware:
            self._end_hold = BodyEndPoseHold()
        elif end_hold and self._phases:
            self._end_hold = EndPoseHold()
        else:
            self._end_hold = None
        self.boundary: str | None = None
        self.encoding_reason: str | None = None
        self.reset_reason: str | None = None
        self.status = "word_clear_view"
        self._last_time = -1
        self._last_valid = -1
        self._aspect: float | None = None
        self._armed = self._temporal
        self._awaiting_release = False
        self._blank_since = -1
        self._blank_frames = 0
        self._rows: list[RecordingFrame] = []
        self._rest = (
            RestBoundary(track_height=self._phases, require_settled=self._body_aware, body_aware=self._body_aware)
            if self._temporal
            else None
        )
        self._missing_frames = self._pending_frames = 0
        self._torso_min_y: float | None = None
        self._torso_lower_since_ms: int | None = None

    def _reset(self) -> None:
        self._armed = False
        self._awaiting_release = False
        self._rows.clear()
        self._blank_since = -1
        self._blank_frames = 0
        self._missing_frames = self._pending_frames = 0
        self._torso_min_y = None
        self._torso_lower_since_ms = None
        self._rest = (
            RestBoundary(track_height=self._phases, require_settled=self._body_aware, body_aware=self._body_aware)
            if self._temporal
            else None
        )
        if self._end_hold is not None:
            self._end_hold = BodyEndPoseHold() if self._body_aware else EndPoseHold()

    def _encoding(self, aspect: float) -> WordEncoding:
        result = (_encode_temporal(self._rows, aspect, len(self._rows) + self._missing_frames)
                  if self._temporal else _encode(self._rows, aspect))
        self.encoding_reason = result.reason
        return result

    def confirm_end_hold(self) -> None:
        """Latch an accepted hold until a real release. A rejected hold can still finish normally."""
        if self.boundary != "held_after_motion":
            raise ValueError("There is no end hold to confirm on this frame.")
        self._reset()
        self._awaiting_release = True
        self.status = "word_wait_release"

    def rearm_continuous(self, *, keep_recent_ms: int = 0, now_ms: int | None = None) -> None:
        """Reset lockout state in continuous live sessions without requiring hands to leave camera view."""
        kept: list[RecordingFrame] = []
        if keep_recent_ms > 0 and now_ms is not None and self._rows:
            cutoff = now_ms - keep_recent_ms
            kept = [row for row in self._rows if row[0] >= cutoff]
        self._reset()
        self._armed = self._temporal
        self._awaiting_release = False
        if kept:
            self._rows.extend(kept)
        self.status = "word_collecting" if kept else "word_ready"

    def _finish(self, aspect: float, *, boundary: str, rearm: bool) -> WordClip | None:
        if not self._rows:
            self._armed = rearm
            self._awaiting_release = not rearm
            self.status = "word_ready" if rearm else "word_wait_release"
            return None
        result = self._encoding(aspect)
        blank = self._blank_since, self._blank_frames
        self._reset()
        self._armed = rearm
        self._awaiting_release = not rearm
        if rearm or boundary == "lowered_then_clear":
            self._blank_since, self._blank_frames = blank
        self.boundary = boundary
        self.status = ("word_incomplete" if result.clip is None else
                       "word_ready" if rearm else "word_wait_release")
        return result.clip

    def update(self, time_ms: int, hands: tuple[TrackedHand, ...], *, aspect: float,
               valid: bool = True, upper_body: object | None = None) -> WordClip | None:
        if time_ms <= self._last_time or not isfinite(aspect) or aspect <= 0:
            raise ValueError("Word recognition requires increasing timestamps and a positive frame aspect.")
        self.boundary = None
        self.encoding_reason = self.reset_reason = None
        self._last_time = time_ms
        if (self._aspect is not None and aspect != self._aspect
                or self._last_valid >= 0 and time_ms - self._last_valid > _MAX_GAP_MS):
            self.reset_reason = "frame_size_changed" if aspect != self._aspect else "camera_gap"
            self._reset()
        self._aspect = aspect
        if self._end_hold is not None and (not valid or not hands):
            self._end_hold.pause()
        if not valid:
            self.status = "invalid_frame"
            self._blank_since = -1
            self._blank_frames = 0
            self._torso_lower_since_ms = None
            if self._rest is not None:
                self._rest.pause()
                self._pending_frames += bool(self._rows)
            return None
        self._last_valid = time_ms

        if not hands:
            self._torso_lower_since_ms = None
            if self._rest is not None:
                self._rest.pause()
                self._pending_frames += bool(self._rows)
            if self._blank_since < 0:
                self._blank_since = time_ms
            self._blank_frames += 1
            min_blank_frames = 2 if self._body_aware else 3
            min_blank_ms = 140 if self._body_aware else 300
            if (self._rows and self._rest is not None and self._rest.height is not None
                    and self._rest.height.lowered and self._blank_frames >= min_blank_frames
                    and min_blank_ms <= time_ms - self._blank_since < RELEASE_MS):
                return self._finish(aspect, boundary="lowered_then_clear", rearm=False)
            # A full uninterrupted release still rearms after an earlier event.
            if self._blank_frames < 3 or time_ms - self._blank_since < RELEASE_MS:
                if self._rows:
                    self.status = "word_releasing"
                else:
                    self.status = "word_wait_release" if self._awaiting_release else "word_clear_view"
                return None
            return self._finish(aspect, boundary="hands_released", rearm=True)

        self._blank_since = -1
        self._blank_frames = 0
        if not self._armed:
            self.status = "word_wait_release" if self._awaiting_release else "word_clear_view"
            return None
        max_gap = MAX_TRACK_GAP_MS if self._temporal else _MAX_GAP_MS
        if self._rows and (time_ms - self._rows[-1][0] > max_gap or time_ms - self._rows[0][0] > _MAX_SIGN_MS):
            self.reset_reason = "tracking_gap" if time_ms - self._rows[-1][0] > max_gap else "long_window"
            self._reset()
            self.status = "word_incomplete"
            return None
        self._rows.append((time_ms, hands))
        self._missing_frames += self._pending_frames
        self._pending_frames = 0
        self.status = "word_collecting_end_hold" if self._end_hold is not None else "word_collecting"

        # Upper-body shoulder/torso lowering completion signal (primary completion cue when pose is available).
        ref = getattr(upper_body, "reference", None)
        if self._body_aware and ref is not None and len(self._rows) >= 6:
            highest_ty: float | None = None
            for hand in hands:
                pts = hand.observation.landmarks
                cx = sum(pts[idx].x for idx in (0, 5, 9, 13, 17)) / 5.0
                sy = aspect * sum(pts[idx].y for idx in (0, 5, 9, 13, 17)) / 5.0
                try:
                    _, ty = ref.project((cx, sy))
                    if isfinite(ty) and (highest_ty is None or ty < highest_ty):
                        highest_ty = float(ty)
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
            if highest_ty is not None:
                self._torso_min_y = highest_ty if self._torso_min_y is None else min(self._torso_min_y, highest_ty)
                peaked = self._torso_min_y <= 0.78
                lowered_now = peaked and ((highest_ty >= 0.86 and highest_ty - self._torso_min_y >= 0.28) or highest_ty >= 1.05)
                if lowered_now:
                    if self._torso_lower_since_ms is None:
                        self._torso_lower_since_ms = time_ms
                    elif time_ms - self._torso_lower_since_ms >= 120:
                        return self._finish(aspect, boundary="lowered_to_rest", rearm=False)
                else:
                    self._torso_lower_since_ms = None

        if self._rest is not None and self._rest.update(time_ms, hands, aspect):
            return self._finish(aspect, boundary=self._rest.boundary, rearm=False)
        if self._end_hold is not None and self._end_hold.update(time_ms, hands, aspect):
            self.boundary = "held_after_motion"
            return self._encoding(aspect).clip
        return None


def word_clips(frames: Iterable["Frame"], *, aspect: float, profile: str = LEGACY_WORD_PROFILE) -> tuple[WordClip, ...]:
    segmenter = WordSegmenter(profile=profile)
    return tuple(clip for frame in frames
                 if (clip := segmenter.update(frame.timestamp_ms, frame.hands, aspect=aspect, valid=frame.valid)) is not None)


def assess_word_window(frames: Iterable["Frame"], *, aspect: float, profile: str = LEGACY_WORD_PROFILE) -> WordEncoding:
    """Describe technical eligibility of an isolated publisher or reviewer window."""
    if profile not in WORD_PROFILES:
        raise ValueError("Unknown word recognition profile.")
    window = tuple(frames)
    rows = [(frame.timestamp_ms, frame.hands) for frame in window if frame.valid and frame.hands]
    if not rows:
        return WordEncoding(None, "no_hand_tracks")
    if len(rows) < 0.65 * len(window):
        return WordEncoding(None, "low_hand_coverage")
    if rows[-1][0] - rows[0][0] > _MAX_SIGN_MS:
        return WordEncoding(None, "long_window")
    max_gap = _MAX_GAP_MS if profile == LEGACY_WORD_PROFILE else MAX_TRACK_GAP_MS
    if any(right[0] - left[0] > max_gap for left, right in zip(rows, rows[1:])):
        return WordEncoding(None, "tracking_gap")
    if profile != LEGACY_WORD_PROFILE:
        return _encode_temporal(rows, aspect, len(window))
    return _encode(rows, aspect)


def encode_word_window(frames: Iterable["Frame"], *, aspect: float, profile: str = LEGACY_WORD_PROFILE) -> WordClip | None:
    return assess_word_window(frames, aspect=aspect, profile=profile).clip


@dataclass(frozen=True, slots=True)
class WordTemplate:
    label: str
    hands: int
    features: NDArray[np.float64]
    duration_ms: int | None = None


@dataclass(frozen=True, slots=True)
class WordDecision:
    label: str | None
    candidate: str | None
    distance: float | None
    runner_up: str | None
    runner_up_distance: float | None
    reason: str
    evidence: str = "hands"


def rank_word(distances: dict[str, float], limits: dict[str, float], default_limit: float,
              disabled: Iterable[str] = (), *, evidence: str = "hands") -> WordDecision:
    nearest_control = min(distances.get(label, inf) for label in WORD_CONTROLS)
    ranked = sorted((label for label in distances if label not in WORD_CONTROLS),
                    key=lambda label: (distances[label], label))
    if not ranked:
        return WordDecision(None, None, None, None, None, "incompatible_hand_tracks", evidence)
    best = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None
    score, other = distances[best], distances.get(runner)
    if best in disabled or score > limits.get(best, default_limit):
        reason = "word_unknown"
    elif other is not None and other - score <= _MARGIN * other:
        reason = "word_ambiguous"
    elif score >= (1 - _MARGIN) * nearest_control:
        reason = "word_control_match"
    else:
        reason = "recognized"
    return WordDecision(best if reason == "recognized" else None, best, score, runner, other, reason, evidence)


def _distance(left: NDArray[np.float64], right: NDArray[np.float64]) -> float:
    seen_left, seen_right = left[..., 0] == 1, right[..., 0] == 1
    shared = seen_left & seen_right
    if shared.sum() < 8:
        return inf
    error = (left[..., 1:] - right[..., 1:]) ** 2
    # Endpoints help distinguish a cut-off sequence from a complete gesture.
    edges = shared.copy()
    edges[:, 4:-4] = False
    endpoints = np.sqrt(error[edges].mean()) if edges.any() else 0.0
    return float(np.sqrt(error[shared].mean()) + 0.25 * endpoints + 0.5 * np.mean(seen_left != seen_right))


class WordModel:
    def __init__(self, templates: tuple[WordTemplate, ...], distance_limit: float, *,
                 label_limits: dict[str, float] | None = None, profile: str = LEGACY_WORD_PROFILE,
                 disabled_labels: Iterable[str] = (), controls: tuple[WordTemplate, ...] = ()) -> None:
        labels = {template.label for template in templates}
        if len(labels) < 2 or not labels <= set(WORDS) or not 0 <= distance_limit <= MAX_WORD_DISTANCE:
            raise ValueError("A word model needs at least two word labels and a valid distance limit.")
        if controls and (profile != PHASE_WORD_PROFILE or any(item.label not in WORD_CONTROLS for item in controls)):
            raise ValueError("Control references must be withheld prompts in a phase model.")
        for template in (*templates, *controls):
            data = template.features
            if (template.hands not in (1, 2) or data.shape != (2, _STEPS, _CHANNELS)
                    or not np.isfinite(data).all() or not np.isin(data[..., 0], (0, 1)).all()
                    or (data[:template.hands, :, 0].sum(axis=1) < 4).any() or data[template.hands:].any()):
                raise ValueError("Invalid word template or hand count.")
        self.templates = templates
        self.controls = controls
        if profile not in WORD_PROFILES:
            raise ValueError("Unknown word recognition profile.")
        self.profile = profile
        self.face_context = None
        self._phases = []
        if profile == PHASE_WORD_PROFILE:
            for template in (*templates, *controls):
                if type(template.duration_ms) is not int or not _MIN_SIGN_MS <= template.duration_ms <= _MAX_SIGN_MS:
                    raise ValueError("A phase template requires an observed complete window duration.")
                self._phases.append((template, describe_phases(template.features[:template.hands])))
        self.distance_limit = distance_limit
        self.labels = tuple(label for label in WORDS if label in labels)
        self.disabled_labels = frozenset(disabled_labels)
        if not self.disabled_labels <= labels:
            raise ValueError("Disabled words must be fitted labels.")
        self.label_limits = dict(label_limits or {})
        if not self.label_limits.keys() <= labels or any(
            not 0 <= limit <= distance_limit for limit in self.label_limits.values()
        ):
            raise ValueError("A word distance limit must refer to a fitted label and be within the global limit.")

    def limit_for(self, label: str | None) -> float:
        return self.label_limits.get(label, self.distance_limit) if label is not None else self.distance_limit

    def template_distances(self, clip: WordClip) -> Iterator[tuple[WordTemplate, float]]:
        """Yield compatible observed references for recognition and leave-group-out ranking."""
        if self._phases:
            observed = describe_phases(clip.features[:clip.hands])
            for template, reference in self._phases:
                if clip.hands == template.hands:
                    yield template, phase_distance(observed, reference, clip.end_ms - clip.start_ms, template.duration_ms)
            return
        compare = pose_and_path_distance if self.profile == TEMPORAL_WORD_PROFILE else _distance
        for template in self.templates:
            if clip.hands != template.hands:
                continue
            distance = compare(clip.features, template.features)
            if clip.hands == 2:
                distance = min(distance, compare(clip.features, template.features[::-1]))
            if isfinite(distance):
                yield template, distance

    def predict(self, clip: WordClip) -> WordDecision:
        distances = {}
        for template, distance in self.template_distances(clip):
            distances[template.label] = min(distance, distances.get(template.label, inf))
        hand = rank_word(distances, self.label_limits, self.distance_limit, self.disabled_labels)
        if self.face_context is not None and clip.face is not None:
            return self.face_context.resolve(self._phases, clip, hand)
        return hand

    def document(self) -> dict:
        def encode(item: WordTemplate) -> dict:
            row = {"label": item.label, "hands": item.hands, "features": item.features.tolist()}
            if self._phases:
                row["duration_ms"] = item.duration_ms
            return row

        document = {"version": 1, "task": "isl_words", "distance_limit": self.distance_limit,
                    "templates": [encode(item) for item in self.templates]}
        if self.controls:
            document["controls"] = [encode(item) for item in self.controls]
        if self.label_limits:
            document["label_limits"] = self.label_limits
        if self.profile != LEGACY_WORD_PROFILE:
            document["profile"] = self.profile
        if self.disabled_labels:
            document["disabled_labels"] = sorted(self.disabled_labels)
        if self.face_context is not None:
            document["face_context"] = self.face_context.document()
        return document

    @classmethod
    def load(cls, path: Path) -> "WordModel":
        document = json.loads((path / "model.json").read_text(encoding="utf-8"))
        if document.get("task") == "isl_words_body":
            from recognition.word_body_model import BodyAwareWordModel
            return BodyAwareWordModel.from_document(document)
        if document.get("version") != 1 or document.get("task") != "isl_words":
            raise ValueError("Choose a fitted HandSign word model.")
        def decode(row: dict) -> WordTemplate:
            return WordTemplate(row["label"], row["hands"], np.asarray(row["features"], dtype=float), row.get("duration_ms"))

        model = cls(tuple(map(decode, document["templates"])), float(document["distance_limit"]),
                    label_limits=document.get("label_limits"), profile=document.get("profile", LEGACY_WORD_PROFILE),
                    disabled_labels=document.get("disabled_labels", ()),
                    controls=tuple(map(decode, document.get("controls", ()))))
        if "face_context" in document:
            from recognition.word_face import FaceContext

            model.face_context = FaceContext.load(document["face_context"], model._phases)
        return model

"""Recognize complete, isolated ISL word takes from hand trajectories."""

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import inf, isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from hand_features.geometry import FINGERTIP_IDS
from hand_tracking.landmarks import TrackedHand

if TYPE_CHECKING:
    from dataset.dynamic_webcam import Frame


WORDS = ("HELLO", "THANK YOU", "PLEASE", "SORRY", "YES", "NO", "HELP", "WATER", "FOOD", "GOODBYE")
WORD_CONTROLS = ("OTHER", "INCOMPLETE")
WORD_PROMPTS = (*WORDS, *WORD_CONTROLS)
DEFAULT_WORD_MODEL = Path("model/trained/word_signs_v1")
RELEASE_MS = 400
_MAX_GAP_MS = 180
_MIN_SIGN_MS = 360
_MAX_SIGN_MS = 6_000
_STEPS = 24
_POINTS = (0, 5, 9, 13, 17, *FINGERTIP_IDS)
_CHANNELS = 1 + len(_POINTS) * 2
MAX_WORD_DISTANCE = 1.6
_MARGIN = 0.10

type RecordingFrame = tuple[int, tuple[TrackedHand, ...]]


@dataclass(frozen=True, slots=True)
class WordClip:
    start_ms: int
    end_ms: int
    frames: int
    hands: int
    features: NDArray[np.float64]


def _encode(rows: list[RecordingFrame], aspect: float) -> WordClip | None:
    start, end = rows[0][0], rows[-1][0]
    if len(rows) < 6 or end - start < _MIN_SIGN_MS:
        return None

    observations: dict[int, list[tuple[int, NDArray[np.float64], float]]] = defaultdict(list)
    for timestamp, hands in rows:
        for hand in hands:
            points = hand.observation.landmarks
            xy = np.asarray([(points[index].x, aspect * points[index].y) for index in _POINTS])
            # Palm length and width provide a scale independent of finger extension.
            palm_scale = float((np.linalg.norm(xy[2] - xy[0]) + np.linalg.norm(xy[4] - xy[1])) / 2)
            if palm_scale >= 0.015:
                observations[hand.track_id].append((timestamp, xy, palm_scale))

    tracks = [track for track in observations.values() if len(track) >= 5 and len(track) >= 0.25 * len(rows)]
    if not 1 <= len(tracks) <= 2 or max(map(len, tracks)) < 0.65 * len(rows):
        return None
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
            return None
        features = ((np.asarray(points) - center) / scale).reshape(len(track), -1)
        data[index, visible, 0] = 1
        data[index, visible, 1:] = np.stack([np.interp(grid[visible], times, col) for col in features.T], axis=1)
    return WordClip(start, end, len(rows), len(tracks), data)


class WordSegmenter:
    """Find one isolated sign between visible hand-free intervals."""

    def __init__(self) -> None:
        self.status = "word_clear_view"
        self._last_time = -1
        self._last_valid = -1
        self._aspect: float | None = None
        self._armed = False
        self._blank_since = -1
        self._blank_frames = 0
        self._rows: list[RecordingFrame] = []

    def _reset(self) -> None:
        self._armed = False
        self._rows.clear()
        self._blank_since = -1
        self._blank_frames = 0

    def update(self, time_ms: int, hands: tuple[TrackedHand, ...], *, aspect: float,
               valid: bool = True) -> WordClip | None:
        if time_ms <= self._last_time or not isfinite(aspect) or aspect <= 0:
            raise ValueError("Word recognition requires increasing timestamps and a positive frame aspect.")
        self._last_time = time_ms
        if (self._aspect is not None and aspect != self._aspect
                or self._last_valid >= 0 and time_ms - self._last_valid > _MAX_GAP_MS):
            self._reset()
        self._aspect = aspect
        if not valid:
            self.status = "invalid_frame"
            self._blank_since = -1
            self._blank_frames = 0
            return None
        self._last_valid = time_ms

        if not hands:
            if self._blank_since < 0:
                self._blank_since = time_ms
            self._blank_frames += 1
            if self._blank_frames < 3 or time_ms - self._blank_since < RELEASE_MS:
                self.status = "word_releasing" if self._rows else "word_clear_view"
                return None
            self._armed = True
            rows, self._rows = self._rows, []
            clip = _encode(rows, aspect) if rows else None
            self.status = "word_incomplete" if rows and clip is None else "word_ready"
            return clip

        self._blank_since = -1
        self._blank_frames = 0
        if not self._armed:
            self.status = "word_clear_view"
            return None
        if self._rows and (time_ms - self._rows[-1][0] > _MAX_GAP_MS or time_ms - self._rows[0][0] > _MAX_SIGN_MS):
            self._reset()
            self.status = "word_incomplete"
            return None
        self._rows.append((time_ms, hands))
        self.status = "word_collecting"
        return None


def word_clips(frames: Iterable["Frame"], *, aspect: float) -> tuple[WordClip, ...]:
    segmenter = WordSegmenter()
    return tuple(clip for frame in frames
                 if (clip := segmenter.update(frame.timestamp_ms, frame.hands, aspect=aspect, valid=frame.valid)) is not None)


def encode_word_window(frames: Iterable["Frame"], *, aspect: float) -> WordClip | None:
    """Encode an isolated publisher or reviewer window without a webcam release gesture."""
    window = tuple(frames)
    rows = [(frame.timestamp_ms, frame.hands) for frame in window if frame.valid and frame.hands]
    if (not rows or len(rows) < 0.65 * len(window) or rows[-1][0] - rows[0][0] > _MAX_SIGN_MS
            or any(right[0] - left[0] > _MAX_GAP_MS for left, right in zip(rows, rows[1:]))):
        return None
    return _encode(rows, aspect)


@dataclass(frozen=True, slots=True)
class WordTemplate:
    label: str
    hands: int
    features: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class WordDecision:
    label: str | None
    candidate: str | None
    distance: float | None
    runner_up: str | None
    runner_up_distance: float | None
    reason: str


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
                 label_limits: dict[str, float] | None = None) -> None:
        labels = {template.label for template in templates}
        if len(labels) < 2 or not labels <= set(WORDS) or not 0 <= distance_limit <= MAX_WORD_DISTANCE:
            raise ValueError("A word model needs at least two word labels and a valid distance limit.")
        for template in templates:
            data = template.features
            if (template.hands not in (1, 2) or data.shape != (2, _STEPS, _CHANNELS)
                    or not np.isfinite(data).all() or not np.isin(data[..., 0], (0, 1)).all()
                    or (data[:template.hands, :, 0].sum(axis=1) < 4).any() or data[template.hands:].any()):
                raise ValueError("Invalid word template or hand count.")
        self.templates = templates
        self.distance_limit = distance_limit
        self.labels = tuple(label for label in WORDS if label in labels)
        self.label_limits = dict(label_limits or {})
        if not self.label_limits.keys() <= labels or any(
            not 0 <= limit <= distance_limit for limit in self.label_limits.values()
        ):
            raise ValueError("A word distance limit must refer to a fitted label and be within the global limit.")

    def limit_for(self, label: str | None) -> float:
        return self.label_limits.get(label, self.distance_limit) if label is not None else self.distance_limit

    def predict(self, clip: WordClip) -> WordDecision:
        distances: dict[str, float] = {}
        for template in self.templates:
            if clip.hands != template.hands:
                continue
            distance = _distance(clip.features, template.features)
            if clip.hands == 2:
                distance = min(distance, _distance(clip.features, template.features[::-1]))
            if isfinite(distance):
                distances[template.label] = min(distance, distances.get(template.label, inf))
        ranked = sorted(distances, key=lambda label: (distances[label], label))
        if not ranked:
            return WordDecision(None, None, None, None, None, "incompatible_hand_tracks")
        best = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        score, other = distances[best], distances.get(runner)
        if score > self.limit_for(best):
            reason = "word_unknown"
        elif other is not None and other - score <= _MARGIN * other:
            reason = "word_ambiguous"
        else:
            reason = "recognized"
        return WordDecision(best if reason == "recognized" else None, best, score, runner, other, reason)

    def document(self) -> dict:
        document = {"version": 1, "task": "isl_words", "distance_limit": self.distance_limit, "templates": [
            {"label": item.label, "hands": item.hands, "features": item.features.tolist()}
            for item in self.templates
        ]}
        if self.label_limits:
            document["label_limits"] = self.label_limits
        return document

    @classmethod
    def load(cls, path: Path) -> "WordModel":
        document = json.loads((path / "model.json").read_text(encoding="utf-8"))
        if document.get("version") != 1 or document.get("task") != "isl_words":
            raise ValueError("Choose a fitted HandSign word model.")
        templates = tuple(WordTemplate(row["label"], row["hands"], np.asarray(row["features"], dtype=float))
                          for row in document["templates"])
        return cls(templates, float(document["distance_limit"]), label_limits=document.get("label_limits"))

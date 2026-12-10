"""Hand continuity and return-to-rest detection for the temporal word model."""

from collections import Counter, defaultdict
from itertools import permutations

import numpy as np

from hand_tracking.landmarks import TrackedHand


PALM_POINTS = (0, 5, 9, 13, 17)
MIN_PALM_SCALE = 0.015
MAX_TRACK_GAP_MS = 440

type RecordingFrame = tuple[int, tuple[TrackedHand, ...]]
type Palm = tuple[np.ndarray, float]


def _palm(hand: TrackedHand, aspect: float) -> Palm:
    points = hand.observation.landmarks
    xy = np.asarray([(points[index].x, aspect * points[index].y) for index in PALM_POINTS])
    scale = float((np.linalg.norm(xy[2] - xy[0]) + np.linalg.norm(xy[4] - xy[1])) / 2)
    return xy.mean(axis=0), scale


def associate_hands(rows: list[RecordingFrame], aspect: float) -> list[RecordingFrame]:
    """Reconcile detector ID changes within an isolated window and keep hands distinct."""
    votes = defaultdict(Counter)
    observations = []
    for timestamp, hands in rows:
        visible = []
        for hand in hands:
            center, scale = _palm(hand, aspect)
            if scale < MIN_PALM_SCALE:
                continue
            label = hand.observation.handedness
            score = hand.observation.handedness_confidence or 0.0
            if label in ("Left", "Right") and score >= 0.65:
                votes[hand.track_id][label] += score
            visible.append((hand, center))
        if visible:
            observations.append((timestamp, visible))

    sides = {}
    for track_id, counts in votes.items():
        label, support = counts.most_common(1)[0]
        if support >= 0.72 * counts.total():
            sides[track_id] = 0 if label == "Left" else 1

    last = {}
    result = []
    for timestamp, visible in observations:
        def cost(slots: tuple[int, ...]) -> float:
            total = 0.0
            for slot, (hand, center) in zip(slots, visible, strict=True):
                if slot in last:
                    time, track_id, previous = last[slot]
                    # Long observed occlusions weaken the location evidence.
                    total += min(0.23 if timestamp - time > 180 else 0.35, float(np.linalg.norm(center - previous)))
                    if track_id == hand.track_id:
                        total -= 0.30
                else:
                    total += 0.09
                if hand.track_id in sides and sides[hand.track_id] != slot:
                    total += 0.24
            return total

        slots = min(permutations(range(2), len(visible)), key=cost)
        repaired = []
        for slot, (hand, center) in zip(slots, visible, strict=True):
            repaired.append(TrackedHand(slot + 1, hand.observation))
            last[slot] = timestamp, hand.track_id, center
        result.append((timestamp, tuple(repaired)))
    return result


def _displacement(reference: tuple[Palm, ...], current: tuple[Palm, ...]) -> float | None:
    if len(reference) != len(current):
        return None
    return min(max(float(np.linalg.norm(a - b)) / scale for (a, scale), (b, _) in zip(reference, order, strict=True))
               for order in permutations(current))


class RestBoundary:
    """Detect a return to the observed initial rest position after a hand excursion."""

    def __init__(self) -> None:
        self._reference: tuple[Palm, ...] = ()
        self._anchored = False
        self._anchor_since = 0
        self._away_since: int | None = None
        self._departed = False
        self._returned_since: int | None = None

    def pause(self) -> None:
        if not self._anchored:
            self._reference = ()
        self._away_since = self._returned_since = None

    def update(self, time_ms: int, hands: tuple[TrackedHand, ...], aspect: float) -> bool:
        palms = tuple(_palm(hand, aspect) for hand in hands)
        if not palms or any(scale < MIN_PALM_SCALE for _, scale in palms):
            self.pause()
            return False
        distance = _displacement(self._reference, palms)
        if not self._anchored:
            if distance is None or distance > 0.70:
                self._reference, self._anchor_since = palms, time_ms
            elif time_ms - self._anchor_since >= 120:
                self._anchored = True
            return False

        if distance is not None and distance >= 2.0:
            if self._away_since is None:
                self._away_since = time_ms
            self._departed |= time_ms - self._away_since >= 80
        else:
            self._away_since = None
        if not self._departed or distance is None or distance > 0.80:
            self._returned_since = None
            return False
        if self._returned_since is None:
            self._returned_since = time_ms
        return time_ms - self._returned_since >= 280


def pose_and_path_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Compare wrist-relative shape and whole-hand motion on shared observed samples."""
    left_seen, right_seen = left[..., 0] == 1, right[..., 0] == 1
    shared = left_seen & right_seen
    if shared.sum() < 8:
        return float("inf")
    x = left[..., 1:].reshape(*left.shape[:2], -1, 2)
    y = right[..., 1:].reshape(*right.shape[:2], -1, 2)
    left_wrist, right_wrist = x[..., :1, :], y[..., :1, :]
    path_error = (left_wrist - right_wrist) ** 2
    pose_error = ((x - left_wrist) - (y - right_wrist)) ** 2
    edges = shared.copy()
    edges[:, 4:-4] = False
    endpoints = np.sqrt(pose_error[edges].mean()) if edges.any() else 0.0
    return float(0.35 * np.sqrt(path_error[shared].mean()) + np.sqrt(pose_error[shared].mean())
                 + 0.18 * endpoints + 0.5 * np.mean(left_seen != right_seen))

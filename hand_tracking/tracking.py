"""Associate MediaPipe observations with short-lived session track IDs."""

from dataclasses import dataclass
from itertools import product
from math import dist

from hand_tracking.landmarks import HandObservation, TrackedHand

_MAX_HANDS = 2
_MAX_GAP_MS = 400
_MAX_DISTANCE = 0.20
_PALM_POINTS = (0, 5, 9, 13, 17)


@dataclass(frozen=True, slots=True)
class _Track:
    observation: HandObservation
    center: tuple[float, float]
    timestamp_ms: int


def _palm_center(hand: HandObservation) -> tuple[float, float]:
    points = [hand.landmarks[index] for index in _PALM_POINTS]
    return (sum(point.x for point in points) / len(points),
            sum(point.y for point in points) / len(points))


class HandTracker:
    """Match up to two observations by palm location and confident handedness."""

    def __init__(self) -> None:
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def update(
        self, observations: tuple[HandObservation, ...], timestamp_ms: int,
    ) -> tuple[TrackedHand, ...]:
        self._tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if timestamp_ms - track.timestamp_ms <= _MAX_GAP_MS
        }
        current = [
            _Track(hand, _palm_center(hand), timestamp_ms) for hand in observations[:_MAX_HANDS]
        ]
        choices = [self._matches(track) for track in current]
        assignments = (
            candidate for candidate in product(*choices)
            if len({track_id for track_id, _ in candidate if track_id is not None})
            == sum(track_id is not None for track_id, _ in candidate)
        )
        best = min(assignments, key=lambda candidate: sum(cost for _, cost in candidate))
        visible = []
        for track, (track_id, _) in zip(current, best, strict=True):
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
            self._tracks[track_id] = track
            visible.append(TrackedHand(track_id, track.observation))
        self._tracks = dict(sorted(
            self._tracks.items(), key=lambda item: item[1].timestamp_ms, reverse=True,
        )[:_MAX_HANDS])
        return tuple(visible)

    def _matches(self, track: _Track) -> list[tuple[int | None, float]]:
        candidates: list[tuple[int | None, float]] = [(None, 1.0)]
        for track_id, previous in self._tracks.items():
            distance = dist(track.center, previous.center)
            if distance <= _MAX_DISTANCE:
                current_hand = track.observation
                previous_hand = previous.observation
                mismatch = (
                    current_hand.handedness != previous_hand.handedness
                    and (current_hand.handedness_confidence or 0.0) >= 0.7
                    and (previous_hand.handedness_confidence or 0.0) >= 0.7
                )
                candidates.append((track_id, distance + (0.08 if mismatch else 0.0)))
        return candidates

"""Fixed feature columns and lossless masks for Phase 4 outputs."""

import csv
from math import isfinite
from pathlib import Path

import numpy as np

from hand_features.models import FINGER_NAMES, FrameFeatures, HandFeatures, TwoHandFeatures

_CATEGORIES = {
    "Left": 0, "Right": 1, "Unknown": 2,
    "extended": 0, "folded": 1, "partially_bent": 2, "unknown": 3,
    "approaching": 0, "moving_apart": 1, "stable": 2,
}
_FLOAT32_LIMIT = float(np.finfo(np.float32).max)


def _axes(prefix: str, length: int) -> tuple[str, ...]:
    return tuple(f"{prefix}.{index}" for index in range(length))


_HAND = (
    "handedness", "source.observation.handedness_confidence", *_axes("position", 2),
    *(f"normalized_landmarks.{i}.{axis}" for i in range(21) for axis in "xyz"),
    *(field for i in range(len(FINGER_NAMES)) for field in (
        *_axes(f"fingers.{i}.angles_deg", 2), *_axes(f"fingers.{i}.segment_lengths", 3),
        f"fingers.{i}.reach_ratio", f"fingers.{i}.state", *_axes(f"fingers.{i}.direction_in_palm", 3),
    )),
    *_axes("distances.thumb_to_tips", 4), *_axes("distances.adjacent_tips", 4),
    *_axes("distances.wrist_to_tips", 5), *_axes("orientation.across", 3),
    *_axes("orientation.forward", 3), *_axes("orientation.normal", 3), "orientation.roll_deg",
)
_MOTION = (
    "motion.elapsed_ms", *_axes("motion.displacement", 2), *_axes("motion.velocity_per_second", 2),
    "motion.speed_per_second", *_axes("motion.direction", 2), "motion.rotation_change_deg",
    *(field for i in range(len(FINGER_NAMES)) for field in _axes(f"motion.angle_changes_deg.{i}", 2)),
)
_PAIR = (
    *_axes("center_delta", 2), "center_distance", *_axes("corresponding_tip_distances", 5),
    "normal_angle_deg",
)
_PAIR_MOTION = ("separation_rate_per_second", "movement")


def _paths(fields: tuple[str, ...]) -> tuple[tuple[str | int, ...], ...]:
    return tuple(tuple(int(part) if part.isdigit() else part for part in field.split(".")) for field in fields)


_STATIC_HAND_PATHS = _paths(_HAND)
_DYNAMIC_HAND_PATHS = _paths(_HAND + _MOTION)
_STATIC_PAIR_PATHS = _paths(_PAIR)
_DYNAMIC_PAIR_PATHS = _paths(_PAIR + _PAIR_MOTION)


def _columns(hands: tuple[str, ...], pair: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"hand{slot}.{name}" for slot in range(2) for name in hands) + tuple(
        f"pair.{name}" for name in pair
    )


STATIC_COLUMNS = _columns(_HAND, _PAIR)
DYNAMIC_COLUMNS = _columns(_HAND + _MOTION, _PAIR + _PAIR_MOTION)


def export_schema() -> dict:
    return {
        "version": 1,
        "static_columns": STATIC_COLUMNS,
        "dynamic_columns": DYNAMIC_COLUMNS,
        "finger_order": FINGER_NAMES,
        "categorical_values": _CATEGORIES,
        "missing": {"csv": "blank cell", "npz": "zero value with valid=false"},
    }


def _encode(target, paths: tuple[tuple[str | int, ...], ...]) -> list[float | int | None]:
    values = []
    for path in paths:
        item = target
        for part in path:
            if item is None:
                break
            item = item[part] if isinstance(part, int) else getattr(item, part)
        values.append(_CATEGORIES[item] if isinstance(item, str) else item)
    return values


class FeatureSlots:
    """Track two clip-local slots through temporary missing observations."""

    def __init__(self) -> None:
        self._ids: list[int | None] = [None, None]
        self._last_seen = [-1, -1]

    def assign(self, frame: FrameFeatures) -> tuple[HandFeatures | None, HandFeatures | None]:
        hands = {hand.hand_id: hand for hand in frame.hands}
        candidates = [i for i, hand_id in enumerate(self._ids) if hand_id not in hands]
        candidates.sort(key=lambda i: (self._ids[i] is not None, self._last_seen[i], i))
        for hand_id in sorted(hands.keys() - set(self._ids)):
            self._ids[candidates.pop(0)] = hand_id
        for i, hand_id in enumerate(self._ids):
            if hand_id in hands:
                self._last_seen[i] = frame.timestamp_ms
        return hands.get(self._ids[0]), hands.get(self._ids[1])


def feature_row(
    slots: tuple[HandFeatures | None, HandFeatures | None], pair: TwoHandFeatures | None,
    *, dynamic: bool,
) -> list[float | int | None]:
    hand_paths = _DYNAMIC_HAND_PATHS if dynamic else _STATIC_HAND_PATHS
    pair_paths = _DYNAMIC_PAIR_PATHS if dynamic else _STATIC_PAIR_PATHS
    pair_values = _encode(pair, pair_paths)
    if pair is not None and slots[0] is not None and slots[0].hand_id != pair.hand_ids[0]:
        # Signed offsets in the dataset always point from slot 0 to slot 1.
        pair_values[:2] = [-value for value in pair.center_delta]
    return _encode(slots[0], hand_paths) + _encode(slots[1], hand_paths) + pair_values


def finite_values(row: list[float | int | None]) -> bool:
    return all(value is None or (isfinite(value) and abs(value) <= _FLOAT32_LIMIT) for value in row)


def static_writer(stream):
    writer = csv.writer(stream)
    writer.writerow(("sample_id", "timestamp_ms", *STATIC_COLUMNS))
    return writer


def save_sequence(
    path: Path, rows: list[list], timestamps: list[int], hand_present: list[tuple[bool, bool]],
    usable: list[bool],
) -> None:
    values = np.asarray([[0 if value is None else value for value in row] for row in rows], dtype=np.float32)
    valid = np.asarray([[value is not None for value in row] for row in rows], dtype=np.bool_)
    np.savez_compressed(
        path, values=values, valid=valid, timestamps_ms=np.asarray(timestamps, dtype=np.int64),
        hand_present=np.asarray(hand_present, dtype=np.bool_), usable=np.asarray(usable, dtype=np.bool_),
    )

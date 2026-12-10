"""Shared static feature layouts for training and inference."""

import csv
from math import isfinite
from pathlib import Path
from typing import Sequence

import numpy as np

from dataset.exports import STATIC_COLUMNS, feature_row
from hand_features import FrameFeatures

_CONTEXT_COLUMNS = {
    "hand0.handedness", "hand0.source.observation.handedness_confidence",
    "hand0.position.0", "hand0.position.1",
}
FEATURE_COLUMNS = tuple(
    column for column in STATIC_COLUMNS if column.startswith("hand0.") and column not in _CONTEXT_COLUMNS
)
_FEATURE_INDICES = tuple(STATIC_COLUMNS.index(column) for column in FEATURE_COLUMNS)
_SECOND_COLUMNS = tuple(column.replace("hand0.", "hand1.", 1) for column in FEATURE_COLUMNS)
_PAIR_COLUMNS = tuple(column for column in STATIC_COLUMNS if column.startswith("pair."))
TWO_HAND_COLUMNS = FEATURE_COLUMNS + _SECOND_COLUMNS + _PAIR_COLUMNS + ("hand1.present",)
_SECOND_INDICES = tuple(STATIC_COLUMNS.index(column) for column in _SECOND_COLUMNS)
_PAIR_INDICES = tuple(STATIC_COLUMNS.index(column) for column in _PAIR_COLUMNS)
_FIRST_SLOT = tuple(i for i, name in enumerate(STATIC_COLUMNS) if name.startswith("hand0."))
_SECOND_SLOT = tuple(i for i, name in enumerate(STATIC_COLUMNS) if name.startswith("hand1."))
_POSITIONS = tuple(tuple(STATIC_COLUMNS.index(f"hand{slot}.position.{axis}") for axis in (0, 1))
                   for slot in (0, 1))
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _number(value: object, column: str) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"Missing feature value for {column}.")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"Invalid feature value for {column}.") from error
    if isinstance(value, (bool, np.bool_)) or not isfinite(number) or abs(number) > _FLOAT32_MAX:
        raise ValueError(f"Invalid feature value for {column}.")
    return number


def validate_features(
    columns: Sequence[str], values: Sequence[object], expected: tuple[str, ...] = FEATURE_COLUMNS,
) -> tuple[float, ...]:
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError("Expected a sequence of static feature values.")
    if len(values) != len(expected):
        raise ValueError(f"Expected {len(expected)} feature values, got {len(values)}.")
    if tuple(columns) != expected:
        raise ValueError("Feature columns or order do not match the static schema.")
    values = tuple(_number(value, column) for column, value in zip(expected, values, strict=True))
    if expected == TWO_HAND_COLUMNS and (
        values[-1] not in (0.0, 1.0) or (values[-1] == 0.0 and any(values[len(FEATURE_COLUMNS):-1]))
    ):
        raise ValueError("Invalid second-hand presence or geometry.")
    return values


def feature_columns(hand_counts: tuple[int, ...]) -> tuple[str, ...]:
    if hand_counts not in {(1,), (2,), (1, 2)}:
        raise ValueError("Static models require one or two usable hands.")
    return TWO_HAND_COLUMNS if 2 in hand_counts else FEATURE_COLUMNS


def _geometry(values: Sequence, hand_counts: tuple[int, ...]) -> tuple[float, ...]:
    present = tuple(any(values[index] is not None for index in slot) for slot in (_FIRST_SLOT, _SECOND_SLOT))
    count = sum(present)
    pair = tuple(values[index] for index in _PAIR_INDICES)
    if hand_counts == (1,) and (present[1] or any(value is not None for value in pair)):
        raise ValueError("Expected a one-hand row with empty second-hand and pair columns.")
    if count not in hand_counts or (count == 1 and any(value is not None for value in pair)):
        raise ValueError("Hand count or pair data does not match the static model.")
    hands = tuple(tuple(values[index] for index in indices)
                  for indices in (_FEATURE_INDICES, _SECOND_INDICES))
    first = hands[0] if present[0] else hands[1]
    columns = feature_columns(hand_counts)
    if columns == FEATURE_COLUMNS:
        return validate_features(columns, first, columns)
    if count == 1:
        return validate_features(columns, first + (0.0,) * (len(columns) - len(first)), columns)
    position = tuple(tuple(_number(values[i], STATIC_COLUMNS[i]) for i in indices) for indices in _POSITIONS)
    first, second = hands
    # Use image position, then geometry as a deterministic tiebreaker. Track IDs
    # are local to each clip and cannot determine the meaning of a model slot.
    if position[1] < position[0] or (
        position[1] == position[0] and
        validate_features(FEATURE_COLUMNS, second) < validate_features(FEATURE_COLUMNS, first)
    ):
        first, second = second, first
        pair = tuple(-_number(value, column) for value, column in zip(pair[:2], _PAIR_COLUMNS[:2], strict=True)) + pair[2:]
    return validate_features(columns, first + second + pair + (1.0,), columns)


def frame_features(frame: FrameFeatures, hand_counts: tuple[int, ...] = (1,)) -> tuple[float, ...]:
    if len(frame.hands) not in hand_counts or any(hand.orientation is None for hand in frame.hands):
        if hand_counts == (1,):
            raise ValueError("Static prediction requires exactly one usable hand.")
        raise ValueError(f"Static prediction requires usable hands matching {hand_counts}.")
    slots = (frame.hands[0], frame.hands[1] if len(frame.hands) == 2 else None)
    return _geometry(feature_row(slots, frame.relationship, dynamic=False), hand_counts)


def read_feature_rows(
    path: Path, hand_counts: tuple[int, ...] = (1,), *, sample_id: str | None = None,
) -> dict[str, tuple[int, tuple[float, ...]]]:
    """Read a HandSign static CSV and retain its sample key and selected geometry."""
    header = ("sample_id", "timestamp_ms", *STATIC_COLUMNS)
    records = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != header:
            raise ValueError("Static feature CSV columns or order do not match the export schema.")
        for line, row in enumerate(reader, 2):
            if len(row) != len(header) or not row[0].strip():
                raise ValueError(f"Invalid static feature row at line {line}.")
            key, timestamp, *values = row
            if sample_id is not None and key != sample_id:
                continue
            if key in records:
                raise ValueError(f"Duplicate feature row for sample {key}.")
            if not timestamp.isascii() or not timestamp.isdecimal():
                raise ValueError(f"Invalid timestamp for sample {key}.")
            try:
                numbers = [
                    _number(value, column) if value.strip() else None
                    for column, value in zip(STATIC_COLUMNS, values, strict=True)
                ]
                records[key] = int(timestamp), _geometry(numbers, hand_counts)
            except ValueError as error:
                raise ValueError(f"Sample {key}: {error}") from error
    return records

"""Convert tracked observations to timestamped single- and two-hand features."""

from collections.abc import Sequence
from math import hypot

from hand_features.geometry import (
    FINGERTIP_IDS, finger_geometry, hand_position, normalize_landmarks,
    palm_orientation, rotation_change, vector_angle,
)
from hand_features.models import (
    FingerFeatures, FrameFeatures, HandFeatures, HandMotion, JointAngles,
    PalmOrientation, TwoHandFeatures, Vector2,
)
from hand_tracking.landmarks import TrackedHand

_MAX_HANDS = 2
_SEPARATION_DEADBAND = 0.025


def _image_delta(before: Vector2, after: Vector2, aspect: float) -> Vector2:
    return after[0] - before[0], (after[1] - before[1]) * aspect


def _angle_delta(before: JointAngles, after: JointAngles) -> JointAngles:
    a, b = before
    c, d = after
    return c - a if a is not None and c is not None else None, d - b if b is not None and d is not None else None


def _hand_motion(
    before: HandFeatures,
    position: Vector2,
    fingers: tuple[FingerFeatures, ...],
    orientation: PalmOrientation | None,
    timestamp_ms: int,
    aspect: float,
) -> HandMotion:
    elapsed_ms = timestamp_ms - before.timestamp_ms
    elapsed_seconds = elapsed_ms / 1000
    dx, dy = _image_delta(before.position, position, aspect)
    distance = hypot(dx, dy)
    return HandMotion(
        elapsed_ms=elapsed_ms,
        displacement=(dx, dy),
        velocity_per_second=(dx / elapsed_seconds, dy / elapsed_seconds),
        speed_per_second=distance / elapsed_seconds,
        direction=(dx / distance, dy / distance) if distance > 1e-9 else None,
        angle_changes_deg=tuple(
            _angle_delta(previous.angles_deg, current.angles_deg)
            for previous, current in zip(before.fingers, fingers, strict=True)
        ),
        rotation_change_deg=rotation_change(before.orientation, orientation),
    )


def _relationship(
    first: HandFeatures,
    second: HandFeatures,
    aspect: float,
    previous: tuple[int, TwoHandFeatures] | None,
) -> TwoHandFeatures:
    ids = (first.hand_id, second.hand_id)
    delta = _image_delta(first.position, second.position, aspect)
    distance = hypot(*delta)
    first_points = first.source.observation.landmarks
    second_points = second.source.observation.landmarks
    tips = tuple(
        hypot(second_points[i].x - first_points[i].x, (second_points[i].y - first_points[i].y) * aspect)
        for i in FINGERTIP_IDS
    )
    normal_angle = (
        vector_angle(first.orientation.normal, second.orientation.normal)
        if first.orientation is not None and second.orientation is not None else None
    )
    rate = movement = None
    if previous is not None and previous[1].hand_ids == ids:
        previous_timestamp, previous_pair = previous
        rate = (distance - previous_pair.center_distance) / ((first.timestamp_ms - previous_timestamp) / 1000)
        if rate < -_SEPARATION_DEADBAND:
            movement = "approaching"
        elif rate > _SEPARATION_DEADBAND:
            movement = "moving_apart"
        else:
            movement = "stable"
    return TwoHandFeatures(ids, delta, distance, tips, normal_angle, rate, movement)


class FeatureExtractor:
    """Keep one previous observation per retained ID and one previous hand pair."""

    def __init__(self, *, max_gap_ms: int = 400) -> None:
        if max_gap_ms <= 0:
            raise ValueError("The maximum history gap must be positive.")
        self._max_gap_ms = max_gap_ms
        self._last_timestamp: int | None = None
        self._aspect: float | None = None
        self._history: dict[int, HandFeatures] = {}
        self._pair: tuple[int, TwoHandFeatures] | None = None

    def extract(
        self,
        hands: Sequence[TrackedHand | None],
        *,
        frame_width: int,
        frame_height: int,
        timestamp_ms: int,
    ) -> FrameFeatures:
        """Extract geometry for visible hands and motion when prior data is usable."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame width and height must be positive.")
        if not isinstance(timestamp_ms, int) or timestamp_ms < 0:
            raise ValueError("Timestamp must be a nonnegative integer in milliseconds.")
        aspect = frame_height / frame_width
        advancing = self._last_timestamp is None or timestamp_ms > self._last_timestamp
        history: dict[int, HandFeatures] = {}
        previous_pair = None
        if advancing and aspect == self._aspect:
            history = {
                hand_id: earlier for hand_id, earlier in self._history.items()
                if timestamp_ms - earlier.timestamp_ms <= self._max_gap_ms
            }
            if self._pair is not None and timestamp_ms - self._pair[0] <= self._max_gap_ms:
                previous_pair = self._pair

        visible: dict[int, HandFeatures] = {}
        for hand in hands:
            if hand is None or hand.track_id in visible:
                continue
            if len(visible) == _MAX_HANDS:
                break
            pose = normalize_landmarks(
                hand.observation, frame_width=frame_width, frame_height=frame_height,
            )
            points = tuple((point.x, point.y, point.z) for point in pose)
            orientation = palm_orientation(points)
            fingers, distances = finger_geometry(points, orientation)
            position = hand_position(hand.observation)
            before = history.get(hand.track_id)
            motion = (
                _hand_motion(before, position, fingers, orientation, timestamp_ms, aspect)
                if before is not None else None
            )
            visible[hand.track_id] = HandFeatures(
                hand, timestamp_ms, pose, fingers, distances, orientation, position, motion,
            )

        current = tuple(visible[hand_id] for hand_id in sorted(visible))
        pair = _relationship(*current, aspect, previous_pair) if len(current) == _MAX_HANDS else None
        if advancing:
            self._last_timestamp = timestamp_ms
            self._aspect = aspect
            history.update(visible)
            self._history = dict(sorted(
                history.items(), key=lambda item: item[1].timestamp_ms, reverse=True,
            )[:_MAX_HANDS])
            self._pair = (timestamp_ms, pair) if pair is not None else previous_pair
        return FrameFeatures(timestamp_ms, (frame_width, frame_height), current, pair)

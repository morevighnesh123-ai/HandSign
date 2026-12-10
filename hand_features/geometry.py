"""Scale-normalized hand geometry and palm-local axes."""

from math import acos, atan2, degrees, dist, hypot

from hand_features.models import (
    FingerDistances, FingerFeatures, FingerState, PalmOrientation, Vector2, Vector3,
)
from hand_tracking.landmarks import HandObservation, Landmark

_EPSILON = 1e-9
_FINGER_CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
FINGERTIP_IDS = tuple(chain[-1] for chain in _FINGER_CHAINS)
_PALM_IDS = (0, 5, 9, 13, 17)


def normalize_landmarks(
    observation: HandObservation, *, frame_width: int, frame_height: int,
) -> tuple[Landmark, ...]:
    """Use the validated, aspect-corrected Phase 3 pose without changing the input."""
    return observation.normalized_pose(frame_width=frame_width, frame_height=frame_height)


def hand_position(observation: HandObservation) -> Vector2:
    """Return the palm center in image-normalized x/y coordinates."""
    points = [observation.landmarks[index] for index in _PALM_IDS]
    return (sum(point.x for point in points) / len(points),
            sum(point.y for point in points) / len(points))


def _subtract(a: Vector3, b: Vector3) -> Vector3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _dot(a: Vector3, b: Vector3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vector3, b: Vector3) -> Vector3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _unit(vector: Vector3) -> Vector3 | None:
    length = hypot(*vector)
    if length <= _EPSILON:
        return None
    return vector[0] / length, vector[1] / length, vector[2] / length


def vector_angle(a: Vector3, b: Vector3) -> float | None:
    left, right = _unit(a), _unit(b)
    if left is None or right is None:
        return None
    return degrees(atan2(hypot(*_cross(left, right)), _dot(left, right)))


def joint_angle(a: Vector3, vertex: Vector3, b: Vector3) -> float | None:
    """Return the interior joint angle in degrees, with 180° for a straight joint."""
    return vector_angle(_subtract(a, vertex), _subtract(b, vertex))


def palm_orientation(points: tuple[Vector3, ...]) -> PalmOrientation | None:
    """Return a right-handed basis from the palm landmarks."""
    forward = _unit(_subtract(points[9], points[0]))
    if forward is None:
        return None
    normal = _unit(_cross(_subtract(points[5], points[17]), forward))
    if normal is None:
        return None
    across = _cross(forward, normal)
    roll = degrees(atan2(forward[1], forward[0])) if hypot(*forward[:2]) > _EPSILON else None
    return PalmOrientation(across, forward, normal, roll)


def rotation_change(before: PalmOrientation | None, after: PalmOrientation | None) -> float | None:
    if before is None or after is None:
        return None
    trace = (
        _dot(before.across, after.across)
        + _dot(before.forward, after.forward)
        + _dot(before.normal, after.normal)
    )
    return degrees(acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def finger_state(first: float | None, second: float | None, reach: float | None) -> FingerState:
    if first is None or second is None or reach is None:
        return "unknown"
    bend = min(first, second)
    if bend >= 155.0 and reach >= 0.90:
        return "extended"
    if bend <= 115.0 and reach <= 0.80:
        return "folded"
    return "partially_bent"


def finger_geometry(
    points: tuple[Vector3, ...], orientation: PalmOrientation | None,
) -> tuple[tuple[FingerFeatures, ...], FingerDistances]:
    fingers = []
    for base, first, second, tip in _FINGER_CHAINS:
        a, b, c, d = points[base], points[first], points[second], points[tip]
        angles = (joint_angle(a, b, c), joint_angle(b, c, d))
        lengths = (dist(a, b), dist(b, c), dist(c, d))
        path = sum(lengths)
        reach = min(1.0, dist(a, d) / path) if path > _EPSILON else None
        direction = _unit(_subtract(d, a))
        relative = None
        if orientation is not None and direction is not None:
            relative = (
                _dot(direction, orientation.across),
                _dot(direction, orientation.forward),
                _dot(direction, orientation.normal),
            )
        fingers.append(FingerFeatures(angles, lengths, reach, finger_state(*angles, reach), relative))
    tips = tuple(points[index] for index in FINGERTIP_IDS)
    distances = FingerDistances(
        thumb_to_tips=tuple(dist(tips[0], tip) for tip in tips[1:]),
        adjacent_tips=tuple(dist(a, b) for a, b in zip(tips, tips[1:])),
        wrist_to_tips=tuple(dist(points[0], tip) for tip in tips),
    )
    return tuple(fingers), distances

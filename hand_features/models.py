"""Feature records for a timestamped frame of zero, one, or two hands."""

from dataclasses import dataclass
from typing import Literal

from hand_tracking.landmarks import Handedness, Landmark, TrackedHand

FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
type Vector2 = tuple[float, float]
type Vector3 = tuple[float, float, float]
type JointAngles = tuple[float | None, float | None]
type FingerState = Literal["extended", "folded", "partially_bent", "unknown"]
type PairMovement = Literal["approaching", "moving_apart", "stable"]


@dataclass(frozen=True, slots=True)
class PalmOrientation:
    across: Vector3
    forward: Vector3
    normal: Vector3
    roll_deg: float | None


@dataclass(frozen=True, slots=True)
class FingerFeatures:
    angles_deg: JointAngles
    segment_lengths: tuple[float, float, float]
    reach_ratio: float | None
    state: FingerState
    direction_in_palm: Vector3 | None


@dataclass(frozen=True, slots=True)
class FingerDistances:
    thumb_to_tips: tuple[float, ...]
    adjacent_tips: tuple[float, ...]
    wrist_to_tips: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class HandMotion:
    elapsed_ms: int
    displacement: Vector2
    velocity_per_second: Vector2
    speed_per_second: float
    direction: Vector2 | None
    angle_changes_deg: tuple[JointAngles, ...]
    rotation_change_deg: float | None


@dataclass(frozen=True, slots=True)
class HandFeatures:
    source: TrackedHand
    timestamp_ms: int
    normalized_landmarks: tuple[Landmark, ...]
    fingers: tuple[FingerFeatures, ...]
    distances: FingerDistances
    orientation: PalmOrientation | None
    position: Vector2
    motion: HandMotion | None

    @property
    def hand_id(self) -> int:
        return self.source.track_id

    @property
    def handedness(self) -> Handedness:
        return self.source.observation.handedness


@dataclass(frozen=True, slots=True)
class TwoHandFeatures:
    hand_ids: tuple[int, int]
    center_delta: Vector2
    center_distance: float
    corresponding_tip_distances: tuple[float, ...]
    normal_angle_deg: float | None
    separation_rate_per_second: float | None
    movement: PairMovement | None


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    timestamp_ms: int
    frame_size: tuple[int, int]
    hands: tuple[HandFeatures, ...]
    relationship: TwoHandFeatures | None

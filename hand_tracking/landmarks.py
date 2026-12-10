"""Hand landmark data in MediaPipe's image coordinate system."""

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Literal

LANDMARK_COUNT = 21
type Handedness = Literal["Left", "Right", "Unknown"]


@dataclass(frozen=True, slots=True)
class Landmark:
    """Image-normalized x/y and wrist-relative depth on MediaPipe's x scale."""

    id: int
    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class HandObservation:
    landmarks: tuple[Landmark, ...]
    handedness: Handedness
    handedness_confidence: float | None

    def __post_init__(self) -> None:
        if len(self.landmarks) != LANDMARK_COUNT or any(
            point.id != index for index, point in enumerate(self.landmarks)
        ):
            raise ValueError("A hand must contain the 21 landmarks in ID order (0 to 20).")
        if any(not all(map(isfinite, (point.x, point.y, point.z))) for point in self.landmarks):
            raise ValueError("Landmark coordinates must be finite.")

    def normalized_pose(self, *, frame_width: int, frame_height: int) -> tuple[Landmark, ...]:
        """Return a wrist-centered pose scaled by the farthest point from the wrist."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame width and height must be positive.")
        wrist = self.landmarks[0]
        aspect = frame_height / frame_width
        offsets = [
            (point.x - wrist.x, (point.y - wrist.y) * aspect, point.z - wrist.z)
            for point in self.landmarks
        ]
        scale = max(hypot(x, y, z) for x, y, z in offsets) or 1.0
        return tuple(
            Landmark(index, x / scale, y / scale, z / scale)
            for index, (x, y, z) in enumerate(offsets)
        )


@dataclass(frozen=True, slots=True)
class TrackedHand:
    track_id: int
    observation: HandObservation

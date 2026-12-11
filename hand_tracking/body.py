"""Optional shoulder coordinate system for Word Mode measurements."""

from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path

import cv2

from video_processing.frames import is_valid_frame


POSE_MODEL = Path(__file__).resolve().parents[1] / "model/assets/pose_landmarker_lite.task"
POSE_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
POSE_INTERVAL_MS = 200
type Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class BodyReference:
    origin: Point  # shoulder midpoint in image-width units, with aspect-corrected y
    across: Point  # unit vector along the shoulders, towards image right
    span: float
    chest: Point | None  # upper-torso proxy in the shoulder coordinate system

    def project(self, point: Point) -> Point:
        dx, dy = (point[0] - self.origin[0]) / self.span, (point[1] - self.origin[1]) / self.span
        x, y = self.across
        return x * dx + y * dy, -y * dx + x * dy

    @classmethod
    def from_mesh(cls, mesh, aspect: float) -> "BodyReference | None":
        def usable(p):
            return (p is not None and p.x is not None and p.y is not None and 0 <= p.x <= 1 and 0 <= p.y <= 1
                    and (p.visibility or 0.) >= .6 and (p.presence or 0.) >= .6)

        if mesh is None or len(mesh) < 13 or not isfinite(aspect) or aspect <= 0:
            return None
        left, right = mesh[11], mesh[12]
        if not usable(left) or not usable(right):
            return None
        dx, dy = right.x - left.x, aspect * (right.y - left.y)
        span = hypot(dx, dy)
        if span < .06 or abs(dx) < .7 * span:
            return None
        sign = 1 if dx > 0 else -1
        origin = (left.x + right.x) / 2, aspect * (left.y + right.y) / 2
        across = sign * dx / span, sign * dy / span
        shoulders = cls(origin, across, span, None)
        if len(mesh) >= 25 and all(usable(p) for p in mesh[23:25]):
            a, b = mesh[23:25]
            x, y = shoulders.project(((a.x + b.x) / 2, aspect * (a.y + b.y) / 2))
            if abs(x) <= 1 and .45 <= y <= 2.5:
                return cls(origin, across, span, (x / 3, y / 3))
        return shoulders


class BodyTracker:
    """Sample the upright full frame. Never carry a failed observation into the next sample."""

    def __init__(self, model: Path = POSE_MODEL):
        import mediapipe as mp

        self._mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=2, output_segmentation_masks=False,
        )
        self._task = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._shape = self._reference = None
        self._sample_ms = -POSE_INTERVAL_MS
        self.status = "no_pose"
        self.calls = 0

    def observe(self, frame, time_ms: int) -> BodyReference | None:
        if not is_valid_frame(frame):
            self._shape = self._reference = None
            self.status = "invalid_frame"
            return None
        if self._shape == frame.shape and 0 <= time_ms - self._sample_ms < POSE_INTERVAL_MS:
            return self._reference
        self._shape, self._sample_ms = frame.shape, time_ms
        self.calls += 1
        self._reference = None
        try:
            height, width = frame.shape[:2]
            scale = min(1., 640 / max(width, height))
            if scale < 1:
                frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                   interpolation=cv2.INTER_AREA)
            conversion = (cv2.COLOR_GRAY2RGB if frame.ndim == 2 or frame.shape[2] == 1 else
                          cv2.COLOR_BGRA2RGB if frame.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, conversion))
            poses = self._task.detect_for_video(image, time_ms).pose_landmarks
            if len(poses) == 1:
                self._reference = BodyReference.from_mesh(poses[0], height / width)
                self.status = ("unreliable_shoulders" if self._reference is None else
                               "shoulders_only" if self._reference.chest is None else "shoulders_and_chest")
            else:
                self.status = "multiple_people" if poses else "no_pose"
        except (ValueError, RuntimeError, cv2.error):
            self.status = "inference_error"
        return self._reference

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._task.close()

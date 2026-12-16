"""Shoulder, elbow, upper-torso, and chest landmark tracking for Word Mode."""

from dataclasses import dataclass
from math import acos, atan2, degrees, hypot, isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal

import cv2

from config.paths import model_path
from video_processing.frames import is_valid_frame


POSE_MODEL = model_path("assets", "pose_landmarker_lite.task")
POSE_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
POSE_INTERVAL_MS = 200
UPPER_BODY_INTERVAL_MS = 100
# Empirical median 1/3 shoulder-to-hip offset measured across 9,984 hip-visible frames
# in INCLUDE, Amrita, PES Greetings, and Emergency ISL.
CHEST_SHOULDER_OFFSET = 0.50
type Point = tuple[float, float]
type ChestSource = Literal["hips_and_shoulders", "estimated_from_shoulders"]


def _usable_point(p, *, min_conf: float = 0.6, lo: float = 0.0, hi: float = 1.0) -> bool:
    return (
        p is not None and p.x is not None and p.y is not None
        and isfinite(p.x) and isfinite(p.y)
        and lo <= p.x <= hi and lo <= p.y <= hi
        and (p.visibility or 0.) >= min_conf and (p.presence or 0.) >= min_conf
    )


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

    def unproject(self, point: Point, aspect: float) -> Point:
        """Convert a point in shoulder-span coordinates back into normalized image (x, y)."""
        cx, cy = point
        ax, ay = self.across
        dx = self.span * (ax * cx - ay * cy)
        dy = self.span * (ay * cx + ax * cy)
        return self.origin[0] + dx, (self.origin[1] + dy) / aspect

    @classmethod
    def from_mesh(cls, mesh, aspect: float) -> "BodyReference | None":
        def usable(p):
            return _usable_point(p, min_conf=0.6, lo=0.0, hi=1.0)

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


@dataclass(frozen=True, slots=True)
class UpperBodyLandmarks:
    """Upper-body pose landmarks with hip-measured or shoulder-estimated chest reference."""

    left_shoulder: Point
    right_shoulder: Point
    shoulder_midpoint: Point
    left_elbow: Point | None
    right_elbow: Point | None
    left_wrist: Point | None
    right_wrist: Point | None
    left_hip: Point | None
    right_hip: Point | None
    hip_midpoint: Point | None
    chest: Point
    chest_source: ChestSource
    reference: BodyReference
    shoulder_confidence: float
    elbows_available: bool

    @property
    def shoulder_tilt_deg(self) -> float:
        """Signed shoulder line tilt in degrees relative to horizontal image axis."""
        ax, ay = self.reference.across
        return degrees(atan2(ay, ax))

    def left_elbow_angle_deg(self, aspect: float) -> float | None:
        """Interior bend angle at the left elbow in degrees when shoulder/elbow/wrist exist."""
        return elbow_angle_deg(self.left_shoulder, self.left_elbow, self.left_wrist, aspect)

    def right_elbow_angle_deg(self, aspect: float) -> float | None:
        """Interior bend angle at the right elbow in degrees when shoulder/elbow/wrist exist."""
        return elbow_angle_deg(self.right_shoulder, self.right_elbow, self.right_wrist, aspect)

    @classmethod
    def from_mesh(cls, mesh, aspect: float, *, min_confidence: float = 0.35) -> "UpperBodyLandmarks | None":
        if mesh is None or len(mesh) < 13 or not isfinite(aspect) or aspect <= 0:
            return None
        l_sh, r_sh = mesh[11], mesh[12]
        if not _usable_point(l_sh, min_conf=min_confidence) or not _usable_point(r_sh, min_conf=min_confidence):
            return None
        dx, dy = r_sh.x - l_sh.x, aspect * (r_sh.y - l_sh.y)
        span = hypot(dx, dy)
        if span < 0.06 or abs(dx) < 0.65 * span:
            return None
        sign = 1 if dx > 0 else -1
        sh_mid_img = ((l_sh.x + r_sh.x) / 2, (l_sh.y + r_sh.y) / 2)
        origin = (sh_mid_img[0], aspect * sh_mid_img[1])
        across = (sign * dx / span, sign * dy / span)
        base_ref = BodyReference(origin, across, span, None)

        def opt_point(index: int, *, y_hi: float = 1.05) -> Point | None:
            if len(mesh) <= index:
                return None
            p = mesh[index]
            if not isfinite(p.x) or not isfinite(p.y):
                return None
            if not (-0.05 <= p.x <= 1.05 and -0.05 <= p.y <= y_hi):
                return None
            if (p.visibility or 0.) < min_confidence or (p.presence or 0.) < min_confidence:
                return None
            return (float(p.x), float(p.y))

        l_elbow = opt_point(13)
        r_elbow = opt_point(14)
        l_wrist = opt_point(15)
        r_wrist = opt_point(16)
        l_hip = opt_point(23, y_hi=1.18)
        r_hip = opt_point(24, y_hi=1.18)

        hip_mid = None
        chest_torso: Point = (0.0, CHEST_SHOULDER_OFFSET)
        chest_source: ChestSource = "estimated_from_shoulders"
        if l_hip is not None and r_hip is not None:
            hip_mid = ((l_hip[0] + r_hip[0]) / 2, (l_hip[1] + r_hip[1]) / 2)
            hx, hy = base_ref.project((hip_mid[0], aspect * hip_mid[1]))
            if abs(hx) <= 1.0 and 0.45 <= hy <= 2.5:
                chest_torso = (hx / 3, hy / 3)
                chest_source = "hips_and_shoulders"
        ref = BodyReference(origin, across, span, chest_torso)
        chest_img = ref.unproject(chest_torso, aspect)
        sh_conf = float(min(
            l_sh.visibility or 0., l_sh.presence or 0.,
            r_sh.visibility or 0., r_sh.presence or 0.,
        ))
        return cls(
            left_shoulder=(float(l_sh.x), float(l_sh.y)),
            right_shoulder=(float(r_sh.x), float(r_sh.y)),
            shoulder_midpoint=sh_mid_img,
            left_elbow=l_elbow,
            right_elbow=r_elbow,
            left_wrist=l_wrist,
            right_wrist=r_wrist,
            left_hip=l_hip,
            right_hip=r_hip,
            hip_midpoint=hip_mid,
            chest=chest_img,
            chest_source=chest_source,
            reference=ref,
            shoulder_confidence=sh_conf,
            elbows_available=(l_elbow is not None or r_elbow is not None),
        )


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


def elbow_angle_deg(
    shoulder: Point | None, elbow: Point | None, wrist: Point | None, aspect: float,
) -> float | None:
    """Compute interior joint angle (degrees) at `elbow` from image-normalized landmarks."""
    if shoulder is None or elbow is None or wrist is None or not isfinite(aspect) or aspect <= 0:
        return None
    ux, uy = shoulder[0] - elbow[0], aspect * (shoulder[1] - elbow[1])
    vx, vy = wrist[0] - elbow[0], aspect * (wrist[1] - elbow[1])
    nu, nv = hypot(ux, uy), hypot(vx, vy)
    if nu < 1e-6 or nv < 1e-6:
        return None
    cos_a = max(-1.0, min(1.0, (ux * vx + uy * vy) / (nu * nv)))
    return float(degrees(acos(cos_a)))


class UpperBodyTracker:
    """Simultaneous upper-body tracker for shoulders, elbows, torso frame, and chest reference."""

    def __init__(
        self,
        model: Path = POSE_MODEL,
        *,
        interval_ms: int = UPPER_BODY_INTERVAL_MS,
        min_confidence: float = 0.35,
        max_dim: int = 480,
        static_images: bool = False,
    ):
        import mediapipe as mp

        self._mp = mp
        self._interval_ms = interval_ms
        self._min_confidence = min_confidence
        self._max_dim = max_dim
        self._static_images = static_images
        mode = mp.tasks.vision.RunningMode.IMAGE if static_images else mp.tasks.vision.RunningMode.VIDEO
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mode,
            num_poses=2,
            min_pose_detection_confidence=min_confidence,
            min_pose_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
            output_segmentation_masks=False,
        )
        self._task = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._shape = None
        self._rgb = None
        self._latest: UpperBodyLandmarks | None = None
        self._sample_ms = -interval_ms
        self.status = "no_pose"
        self.calls = self.detected = self.errors = 0
        self.last_inference_ms: float | None = None

    def observe(self, frame, time_ms: int) -> UpperBodyLandmarks | None:
        if not is_valid_frame(frame):
            self._shape = None
            self._latest = None
            self.status = "invalid_frame"
            return None
        if not self._static_images and self._shape == frame.shape and 0 <= time_ms - self._sample_ms < self._interval_ms:
            return self._latest
        self._shape, self._sample_ms = frame.shape, time_ms
        self.calls += 1
        self._latest = None
        started = perf_counter()
        try:
            height, width = frame.shape[:2]
            aspect = height / width
            scale = min(1., self._max_dim / max(width, height))
            resized = (
                cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
                if scale < 1 else frame
            )
            conversion = (cv2.COLOR_GRAY2RGB if resized.ndim == 2 or resized.shape[2] == 1 else
                          cv2.COLOR_BGRA2RGB if resized.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            if conversion == cv2.COLOR_BGR2RGB and resized.ndim == 3 and resized.shape[2] == 3:
                buf = getattr(self, "_rgb", None)
                if buf is None or buf.shape != resized.shape:
                    buf = cv2.cvtColor(resized, conversion)
                else:
                    cv2.cvtColor(resized, conversion, dst=buf)
                self._rgb = buf
                rgb_view = buf
            else:
                rgb_view = cv2.cvtColor(resized, conversion)
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_view)
            poses = (self._task.detect(image) if self._static_images else self._task.detect_for_video(image, time_ms)).pose_landmarks
            if not poses:
                self.status = "no_pose"
            else:
                candidates = [
                    parsed for pose in poses
                    if (parsed := UpperBodyLandmarks.from_mesh(pose, aspect, min_confidence=self._min_confidence)) is not None
                ]
                if not candidates:
                    self.status = "unreliable_shoulders"
                elif len(candidates) == 1:
                    self._latest = candidates[0]
                    self.status = (
                        "shoulders_and_chest" if self._latest.chest_source == "hips_and_shoulders"
                        else "shoulders_and_estimated_chest"
                    )
                else:
                    candidates.sort(key=lambda item: item.reference.span, reverse=True)
                    if candidates[0].reference.span >= 1.6 * candidates[1].reference.span:
                        self._latest = candidates[0]
                        self.status = (
                            "shoulders_and_chest" if self._latest.chest_source == "hips_and_shoulders"
                            else "shoulders_and_estimated_chest"
                        )
                    else:
                        self.status = "multiple_people"
        except (ValueError, RuntimeError, cv2.error):
            self.errors += 1
            self.status = "inference_error"
        self.last_inference_ms = (perf_counter() - started) * 1000
        self.detected += self._latest is not None
        return self._latest

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._task.close()

"""Optional geometric face anchors in the same unmirrored image as the hands."""

from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path

import cv2

from video_processing.frames import is_valid_frame


FACE_MODEL = Path(__file__).resolve().parents[1] / "model/assets/face_landmarker.task"
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
FACE_INTERVAL_MS = 100
type Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class FaceAnchors:
    eye_a: Point
    eye_b: Point
    nose: Point
    mouth: Point
    chin: Point

    @classmethod
    def from_mesh(cls, mesh, roi=(0., 0., 1., 1.)) -> "FaceAnchors | None":
        if len(mesh) <= 263:
            return None
        x, y, width, height = roi
        eye_a, eye_b, nose, upper, lower, chin = [
            (x + width * mesh[i].x, y + height * mesh[i].y) for i in (33, 263, 1, 13, 14, 152)
        ]
        if not all(isfinite(value) for p in (eye_a, eye_b, nose, upper, lower, chin) for value in p):
            return None
        if dist(eye_a, eye_b) < 0.025:
            return None
        return cls(eye_a, eye_b, nose, ((upper[0] + lower[0]) / 2, (upper[1] + lower[1]) / 2), chin)


class FaceTracker:
    def __init__(self, model: Path = FACE_MODEL):
        import mediapipe as mp

        self._mp = mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2,
        )
        self._task = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._sample_ms = -FACE_INTERVAL_MS
        self._shape = None
        self._face = None
        self.calls = self.detected = self.errors = 0

    def observe(self, frame, timestamp_ms: int) -> FaceAnchors | None:
        if not is_valid_frame(frame):
            self._face = None
            return None
        if frame.shape == self._shape and 0 <= timestamp_ms - self._sample_ms < FACE_INTERVAL_MS:
            return self._face
        self._shape, self._sample_ms = frame.shape, timestamp_ms
        self.calls += 1
        self._face = None
        try:
            height, width = frame.shape[:2]
            # The short-range detector misses small faces in wide signing videos.
            # Use one fixed view per stream and map its mesh back to the hand coordinates.
            crop_h = max(1, round(height * 0.65))
            crop_w = min(width, max(1, round(height * 0.72)))
            left = (width - crop_w) // 2
            roi = left / width, 0., crop_w / width, crop_h / height
            frame = frame[:crop_h, left:left + crop_w]
            factor = min(1.0, 640 / max(crop_w, crop_h))
            if factor < 1:
                frame = cv2.resize(frame, (max(1, round(crop_w * factor)), max(1, round(crop_h * factor))),
                                   interpolation=cv2.INTER_AREA)
            conversion = (cv2.COLOR_GRAY2RGB if frame.ndim == 2 or frame.shape[2] == 1 else
                          cv2.COLOR_BGRA2RGB if frame.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, conversion))
            faces = self._task.detect_for_video(image, timestamp_ms).face_landmarks
            if len(faces) == 1:
                self._face = FaceAnchors.from_mesh(faces[0], roi)
        except (ValueError, RuntimeError, cv2.error):
            self.errors += 1
        self.detected += self._face is not None
        return self._face

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._task.close()

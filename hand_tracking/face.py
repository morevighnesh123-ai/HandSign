"""Geometric face landmarks in the same unmirrored image coordinate system as the hands."""

from dataclasses import dataclass
from math import atan2, degrees, dist, isfinite
from pathlib import Path
from time import perf_counter

import cv2

from config.paths import model_path
from video_processing.frames import is_valid_frame


FACE_MODEL = model_path("assets", "face_landmarker.task")
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
FACE_INTERVAL_MS = 100
type Point = tuple[float, float]

# Compact facial landmarks for contours and key face-relative signing anchors.
# Groups in `contour`: jaw (0..4), left brow (5..7), right brow (8..10),
# left eye (11..14), right eye (15..18), nose bridge (19..24), outer mouth (25..28).
_JAW_IDS = (234, 172, 152, 397, 454)
_LEFT_BROW_IDS = (70, 105, 107)
_RIGHT_BROW_IDS = (300, 334, 336)
_LEFT_EYE_IDS = (33, 159, 133, 145)
_RIGHT_EYE_IDS = (263, 386, 362, 374)
_NOSE_IDS = (168, 6, 197, 195, 5, 1)
_MOUTH_OUTER_IDS = (61, 0, 291, 17)
_CONTOUR_IDS = (
    *_JAW_IDS, *_LEFT_BROW_IDS, *_RIGHT_BROW_IDS,
    *_LEFT_EYE_IDS, *_RIGHT_EYE_IDS, *_NOSE_IDS, *_MOUTH_OUTER_IDS,
)
FACE_CONTOUR_SLICES = (
    (0, 5, False),   # jawline
    (5, 8, False),   # left brow
    (8, 11, False),  # right brow
    (11, 15, True),  # left eye
    (15, 19, True),  # right eye
    (19, 25, False), # nose bridge -> tip
    (25, 29, True),  # outer mouth
)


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


@dataclass(frozen=True, slots=True)
class FaceLandmarks:
    """Expanded face landmarks and visualization contours mapped to full-frame coordinates."""

    anchors: FaceAnchors
    mouth_left: Point
    mouth_right: Point
    forehead: Point
    left_cheek: Point
    right_cheek: Point
    contour: tuple[Point, ...]

    @property
    def eye_a(self) -> Point:
        return self.anchors.eye_a

    @property
    def eye_b(self) -> Point:
        return self.anchors.eye_b

    @property
    def nose(self) -> Point:
        return self.anchors.nose

    @property
    def mouth(self) -> Point:
        return self.anchors.mouth

    @property
    def chin(self) -> Point:
        return self.anchors.chin

    @property
    def head_tilt_deg(self) -> float:
        """Signed inter-ocular roll angle in image coordinates."""
        dx = self.eye_b[0] - self.eye_a[0]
        dy = self.eye_b[1] - self.eye_a[1]
        if dx < 0:
            dx, dy = -dx, -dy
        return float(degrees(atan2(dy, dx)))

    @classmethod
    def from_mesh(cls, mesh, roi=(0., 0., 1., 1.)) -> "FaceLandmarks | None":
        anchors = FaceAnchors.from_mesh(mesh, roi)
        if anchors is None:
            return None
        x, y, width, height = roi
        if len(mesh) <= max(*_CONTOUR_IDS, 10, 61, 291, 234, 454):
            # Preserve graceful support when only minimal 264+ landmark meshes exist.
            return cls(
                anchors=anchors,
                mouth_left=anchors.mouth,
                mouth_right=anchors.mouth,
                forehead=((anchors.eye_a[0] + anchors.eye_b[0]) / 2,
                          min(anchors.eye_a[1], anchors.eye_b[1])),
                left_cheek=anchors.eye_a,
                right_cheek=anchors.eye_b,
                contour=(),
            )

        def map_pt(index: int) -> Point:
            return x + width * mesh[index].x, y + height * mesh[index].y

        mouth_left, mouth_right = map_pt(61), map_pt(291)
        forehead, left_cheek, right_cheek = map_pt(10), map_pt(234), map_pt(454)
        contour = tuple(map_pt(index) for index in _CONTOUR_IDS)
        if not all(isfinite(value) for p in (mouth_left, mouth_right, forehead, left_cheek, right_cheek, *contour)
                   for value in p):
            return None
        return cls(anchors, mouth_left, mouth_right, forehead, left_cheek, right_cheek, contour)


class FaceTracker:
    def __init__(
        self,
        model: Path = FACE_MODEL,
        *,
        interval_ms: int = FACE_INTERVAL_MS,
        full_frame_fallback: bool = False,
        static_images: bool = False,
    ):
        import mediapipe as mp

        self._mp = mp
        self._model_path = model
        self._interval_ms = interval_ms
        self._full_frame_fallback = full_frame_fallback
        self._static_images = static_images
        mode = mp.tasks.vision.RunningMode.IMAGE if static_images else mp.tasks.vision.RunningMode.VIDEO
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mode, num_faces=2,
        )
        self._task = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._fallback_task = None
        self._last_fallback_ms = -300
        self._sample_ms = -interval_ms
        self._shape = None
        self._rgb = None
        self._face = None
        self.latest_landmarks: FaceLandmarks | None = None
        self.status = "no_face"
        self.last_inference_ms: float | None = None
        self.calls = self.detected = self.errors = 0

    def _to_image(self, frame):
        conversion = (cv2.COLOR_GRAY2RGB if frame.ndim == 2 or frame.shape[2] == 1 else
                      cv2.COLOR_BGRA2RGB if frame.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        if conversion == cv2.COLOR_BGR2RGB and frame.ndim == 3 and frame.shape[2] == 3:
            buf = getattr(self, "_rgb", None)
            if buf is None or buf.shape != frame.shape:
                buf = cv2.cvtColor(frame, conversion)
            else:
                cv2.cvtColor(frame, conversion, dst=buf)
            self._rgb = buf
            return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=buf)
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, conversion))

    def _detect_full_fallback(self, frame) -> FaceLandmarks | None:
        if self._fallback_task is None:
            options = self._mp.tasks.vision.FaceLandmarkerOptions(
                base_options=self._mp.tasks.BaseOptions(
                    model_asset_path=str(self._model_path),
                    delegate=self._mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=self._mp.tasks.vision.RunningMode.IMAGE,
                num_faces=2,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
            )
            self._fallback_task = self._mp.tasks.vision.FaceLandmarker.create_from_options(options)
        height, width = frame.shape[:2]
        factor = min(1.0, 480 / max(width, height))
        resized = (
            cv2.resize(frame, (max(1, round(width * factor)), max(1, round(height * factor))),
                       interpolation=cv2.INTER_AREA)
            if factor < 1.0 else frame
        )
        faces = self._fallback_task.detect(self._to_image(resized)).face_landmarks
        if len(faces) == 1:
            return FaceLandmarks.from_mesh(faces[0], (0., 0., 1., 1.))
        if len(faces) > 1:
            self.status = "multiple_faces"
        return None

    def observe(self, frame, timestamp_ms: int) -> FaceAnchors | None:
        if not is_valid_frame(frame):
            self._face = None
            self.latest_landmarks = None
            self.status = "invalid_frame"
            return None
        interval = getattr(self, "_interval_ms", FACE_INTERVAL_MS)
        if not getattr(self, "_static_images", False) and frame.shape == self._shape and 0 <= timestamp_ms - self._sample_ms < interval:
            return self._face
        self._shape, self._sample_ms = frame.shape, timestamp_ms
        self.calls += 1
        self._face = None
        self.latest_landmarks = None
        self.status = "no_face"
        started = perf_counter()
        try:
            height, width = frame.shape[:2]
            # The short-range detector misses small faces in wide signing videos.
            # Use one fixed view per stream and map its mesh back to the hand coordinates.
            crop_h = max(1, round(height * 0.65))
            crop_w = min(width, max(1, round(height * 0.72)))
            left = (width - crop_w) // 2
            roi = left / width, 0., crop_w / width, crop_h / height
            cropped = frame[:crop_h, left:left + crop_w]
            factor = min(1.0, 640 / max(crop_w, crop_h))
            if factor < 1:
                cropped = cv2.resize(cropped, (max(1, round(crop_w * factor)), max(1, round(crop_h * factor))),
                                     interpolation=cv2.INTER_AREA)
            faces = (
                self._task.detect(self._to_image(cropped))
                if getattr(self, "_static_images", False)
                else self._task.detect_for_video(self._to_image(cropped), timestamp_ms)
            ).face_landmarks
            if len(faces) == 1:
                landmarks = FaceLandmarks.from_mesh(faces[0], roi)
                if landmarks is not None:
                    self.latest_landmarks = landmarks
                    self._face = landmarks.anchors
                    self.status = "detected"
                else:
                    self.status = "unreliable_face"
            elif len(faces) > 1:
                self.status = "multiple_faces"
            elif getattr(self, "_full_frame_fallback", False) and (
                getattr(self, "_static_images", False) or timestamp_ms - getattr(self, "_last_fallback_ms", -300) >= 300
            ):
                self._last_fallback_ms = timestamp_ms
                landmarks = self._detect_full_fallback(frame)
                if landmarks is not None:
                    self.latest_landmarks = landmarks
                    self._face = landmarks.anchors
                    self.status = "detected_fallback"
        except (ValueError, RuntimeError, cv2.error):
            self.errors += 1
            self.status = "inference_error"
        self.last_inference_ms = (perf_counter() - started) * 1000
        self.detected += self._face is not None
        return self._face

    def observe_landmarks(self, frame, timestamp_ms: int) -> FaceLandmarks | None:
        """Observe and return expanded face landmarks on the same cadence as observe()."""
        anchors = self.observe(frame, timestamp_ms)
        if anchors is None:
            return None
        return self.latest_landmarks

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._task.close()
        if getattr(self, "_fallback_task", None) is not None:
            self._fallback_task.close()

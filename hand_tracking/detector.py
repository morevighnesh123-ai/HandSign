"""MediaPipe Hand Landmarker running on a stream of OpenCV frames."""

from pathlib import Path
from time import monotonic_ns
from types import TracebackType
from typing import Self

import cv2

from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from hand_tracking.tracking import HandTracker, OneEuroHandSmoother
from video_processing.frames import is_valid_frame


class HandTrackingError(RuntimeError):
    """The hand tracking backend could not start or process a frame."""


class HandDetector:
    """Own a CPU landmarker and its session-specific tracking state."""

    def __init__(
        self,
        model_path: Path,
        *,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_images: bool = False,
        smooth_landmarks: bool = False,
    ) -> None:
        for threshold in (min_detection_confidence, min_presence_confidence, min_tracking_confidence):
            if not 0 <= threshold <= 1:
                raise ValueError("Hand confidence thresholds must be between 0 and 1.")
        if not model_path.is_file():
            raise HandTrackingError(f"Hand model not found at {model_path}. See model/assets/README.md.")

        try:
            import mediapipe as mp
        except ImportError as error:
            raise HandTrackingError("MediaPipe could not be imported. See the setup in README.md.") from error

        self._mp = mp
        self._tracker = None if static_images else HandTracker()
        self._smoother = OneEuroHandSmoother() if (smooth_landmarks and not static_images) else None
        self._rgb = None
        self._last_timestamp = -1
        try:
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(model_path), delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=(mp.tasks.vision.RunningMode.IMAGE if static_images else mp.tasks.vision.RunningMode.VIDEO),
                num_hands=2,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except (AttributeError, OSError, RuntimeError, ValueError) as error:
            raise HandTrackingError(f"Could not initialize hand tracking with {model_path}: {error}") from error

    def detect(
        self, frame: object, *, timestamp_ms: int | None = None,
    ) -> tuple[TrackedHand, ...]:
        """Return hands visible in this frame, with IDs local to this detector."""
        if self._landmarker is None:
            raise HandTrackingError("The hand detector is closed.")
        if self._tracker is not None:
            timestamp = monotonic_ns() // 1_000_000 if timestamp_ms is None else timestamp_ms
            timestamp = max(timestamp, self._last_timestamp + 1)
            self._last_timestamp = timestamp
        if not is_valid_frame(frame):
            return self._tracker.update((), self._last_timestamp) if self._tracker is not None else ()

        if frame.ndim == 2 or frame.shape[2] == 1:
            conversion = cv2.COLOR_GRAY2RGB
        elif frame.shape[2] == 4:
            conversion = cv2.COLOR_BGRA2RGB
        else:
            conversion = cv2.COLOR_BGR2RGB
        self._rgb = cv2.cvtColor(frame, conversion, dst=self._rgb)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=self._rgb)

        try:
            result = (self._landmarker.detect(image) if self._tracker is None
                      else self._landmarker.detect_for_video(image, self._last_timestamp))
        except (RuntimeError, ValueError) as error:
            raise HandTrackingError(f"Hand tracking inference failed: {error}") from error

        observations = []
        for index, points in enumerate(result.hand_landmarks):
            categories = result.handedness[index] if index < len(result.handedness) else ()
            category = categories[0] if categories else None
            label = category.category_name if category else None
            if label not in ("Left", "Right"):
                label = "Unknown"
            try:
                observation = HandObservation(
                    tuple(Landmark(i, point.x, point.y, point.z) for i, point in enumerate(points)),
                    label,
                    category.score if label != "Unknown" else None,
                )
            except ValueError:
                # A malformed hand should not discard other observations in the frame.
                continue
            observations.append(observation)
        if self._tracker is None:
            return tuple(TrackedHand(index, hand) for index, hand in enumerate(observations[:2], 1))
        tracked = self._tracker.update(tuple(observations), self._last_timestamp)
        if self._smoother is not None:
            return self._smoother.smooth(tracked, self._last_timestamp)
        return tracked

    def reset_tracking(self) -> None:
        """Reset per-stream hand IDs and adaptive smoothing state."""
        if self._tracker is not None:
            self._tracker.reset()
        if self._smoother is not None:
            self._smoother.reset()

    def close(self) -> None:
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            landmarker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

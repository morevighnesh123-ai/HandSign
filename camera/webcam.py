"""OpenCV webcam capture and device lifetime management."""

from types import TracebackType
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray


class CameraError(RuntimeError):
    """A camera could not be opened or stopped providing frames."""


class Webcam:
    """Capture frames from a local camera at a requested resolution."""

    def __init__(self, index: int, *, width: int, height: int) -> None:
        if index < 0:
            raise ValueError("Camera index must be zero or greater.")
        if width <= 0 or height <= 0:
            raise ValueError("Frame width and height must be positive.")
        self._index = index
        self._width = width
        self._height = height
        self._capture: cv2.VideoCapture | None = None

    def start(self) -> None:
        """Open the camera and request its capture resolution."""
        if self._capture is not None:
            return

        message = (
            f"Could not open camera {self._index}. Check the camera index, "
            "Windows camera permissions, and whether another app is using it."
        )
        capture = None
        try:
            capture = cv2.VideoCapture()
            if not capture.open(self._index):
                raise CameraError(message)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            self._capture = capture
        except cv2.error as error:
            raise CameraError(message) from error
        finally:
            if capture is not None and self._capture is None:
                capture.release()

    def read(self) -> NDArray[np.uint8] | None:
        """Read one frame, returning None when the driver reports a failed read."""
        if self._capture is None:
            raise CameraError("Start the camera before reading frames.")
        try:
            success, frame = self._capture.read()
        except cv2.error as error:
            raise CameraError(
                f"Could not read from camera {self._index}. Check its connection "
                "and whether another app is using it."
            ) from error
        return frame if success else None

    def stop(self) -> None:
        """Release the device and allow it to be opened again."""
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

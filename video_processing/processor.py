"""Frame validation, FPS measurement, and the OpenCV webcam preview."""

from collections import deque
from collections.abc import Callable
from contextlib import suppress
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from camera.webcam import CameraError, Webcam
from video_processing.frames import is_valid_frame

_ESC_KEY = 27
_MAX_CONSECUTIVE_FAILURES = 20
_RETRY_DELAY_MS = 50


class FrameRate:
    """Estimate FPS from the most recent 30 valid frame timestamps."""

    def __init__(self) -> None:
        self._timestamps: deque[float] = deque(maxlen=30)

    def update(self, timestamp: float) -> float:
        self._timestamps.append(timestamp)
        elapsed = timestamp - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def _window_is_visible(title: str) -> bool:
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        # The Windows backend can raise when the close button removes the window.
        return False


def show_preview(
    camera: Webcam,
    *,
    title: str,
    annotate_frame: Callable[[NDArray[np.uint8]], int] | None = None,
) -> None:
    """Show valid camera frames until the user exits or the stream fails."""
    frame_rate = FrameRate()
    failures = 0
    window_requested = False
    try:
        with camera:
            window_requested = True
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            while True:
                frame = camera.read()
                if is_valid_frame(frame):
                    failures = 0
                    height, width = frame.shape[:2]
                    fps = frame_rate.update(perf_counter())
                    label = f"{width}x{height}  {fps:.1f} FPS"
                    if annotate_frame is not None:
                        label += f"  Hands: {annotate_frame(frame)}"
                    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                        cv2.putText(
                            frame, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, thickness, cv2.LINE_AA,
                        )
                    cv2.imshow(title, frame)
                else:
                    failures += 1

                key = cv2.waitKey(_RETRY_DELAY_MS if failures else 1)
                if key & 0xFF == _ESC_KEY or not _window_is_visible(title):
                    return
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    raise CameraError(
                        "The camera stopped providing usable frames. Check its "
                        "connection and whether another app is using it."
                    )
    finally:
        if window_requested:
            with suppress(cv2.error):
                cv2.destroyWindow(title)

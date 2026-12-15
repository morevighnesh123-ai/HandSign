"""Streaming, timestamped BGR input for offline preprocessing."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from video_processing.frames import is_valid_frame

_VIDEO_EXTENSIONS_WITH_AV = ("av", "FFmpegError")


def _load_av():
    """Import PyAV lazily so image and live-camera servers start cleanly without video codecs."""
    try:
        import av
    except ImportError as error:
        raise MediaError(
            "missing_dependency",
            "PyAV ('av') is required to decode uploaded video files. Install requirements-server.txt or requirements.txt.",
        ) from error
    return av

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".webm", ".mkv"})


class MediaError(ValueError):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class OfflineFrame:
    bgr: NDArray[np.uint8] | None
    index: int
    timestamp_ms: int
    source_pts: int | None
    time_base: Fraction | None
    timestamp_source: str
    end_timestamp_ms: int | None = None

    def timestamp_metadata(self) -> dict:
        base = self.time_base
        return {
            "frame_index": self.index,
            "timestamp_ms": self.timestamp_ms,
            "source_pts": self.source_pts,
            "time_base": [base.numerator, base.denominator] if base is not None else None,
            "timestamp_source": self.timestamp_source,
        }


def decode_image(payload: bytes) -> NDArray[np.uint8]:
    """Decode an image payload to BGR using the offline importer's settings."""
    try:
        pixels = np.frombuffer(payload, dtype=np.uint8)
        image = cv2.imdecode(pixels, cv2.IMREAD_COLOR) if pixels.size else None
    except cv2.error as error:
        raise MediaError("corrupt_image", str(error)) from error
    if not is_valid_frame(image):
        raise MediaError("corrupt_image", "Image could not be decoded.")
    return image


def _image_frames(path: Path) -> Iterator[OfflineFrame]:
    try:
        image = decode_image(path.read_bytes())
    except OSError as error:
        raise MediaError("corrupt_image", str(error)) from error
    yield OfflineFrame(image, 0, 0, None, None, "still_image")


def _video_frames(path: Path, on_frame_count: Callable[[int | None], None] | None) -> Iterator[OfflineFrame]:
    av = _load_av()
    ffmpeg_error = getattr(av, "FFmpegError", OSError)
    try:
        with av.open(str(path), format=None, options={"err_detect": "explode"}) as container:
            if not container.streams.video:
                raise MediaError("corrupt_video", "Media has no video stream.")
            stream = container.streams.video[0]
            if on_frame_count is not None:
                on_frame_count(stream.frames if stream.frames > 0 else None)
            origin = previous = None
            count = 0
            for index, frame in enumerate(container.decode(stream)):
                if frame.pts is None or frame.time_base is None:
                    raise MediaError("unusable_timestamps", f"Frame {index} has no presentation timestamp.")
                time_base = Fraction(frame.time_base)
                timestamp = frame.pts * time_base
                origin = timestamp if origin is None else origin
                relative_ms = int((timestamp - origin) * 1000)
                if previous is not None and relative_ms <= previous:
                    raise MediaError("unusable_timestamps", f"Frame {index} has non-increasing millisecond PTS.")
                if frame.is_corrupt:
                    raise MediaError("corrupt_video", f"Decoder flagged frame {index} as corrupt.")
                previous = relative_ms
                count += 1
                image = None
                if frame.width > 0 and frame.height > 0:
                    array = frame.to_ndarray(format="bgr24")
                    if is_valid_frame(array):
                        # Apply display-matrix rotation before passing pixels to the detector.
                        rotation = getattr(frame, "rotation", 0) or 0
                        image = np.ascontiguousarray(np.rot90(array, round(rotation / 90))) if rotation else array
                end_ms = None
                if frame.duration and frame.duration > 0:
                    candidate = int((timestamp - origin + frame.duration * time_base) * 1000)
                    if candidate > relative_ms:
                        end_ms = candidate
                yield OfflineFrame(image, index, relative_ms, frame.pts, time_base, "media_pts", end_ms)
            if count == 0:
                raise MediaError("corrupt_video", "Video has no decodable frames.")
            if stream.frames and count < stream.frames:
                raise MediaError("corrupt_video", f"Decoded {count} frames, header advertises {stream.frames}.")
    except (ffmpeg_error, OSError, cv2.error) as error:
        raise MediaError("corrupt_video", str(error)) from error


def frame_stream(
    path: Path, *, on_frame_count: Callable[[int | None], None] | None = None,
) -> Iterator[OfflineFrame]:
    """Yield decoded presentation-order BGR frames with their original clock."""
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        yield from _image_frames(path)
    elif suffix in VIDEO_EXTENSIONS:
        yield from _video_frames(path, on_frame_count)
    else:
        raise MediaError("unsupported_media", f"Unsupported file extension: {suffix}.")


def sampled_frames(frames: Iterable[OfflineFrame], min_interval_ms: int) -> Iterator[OfflineFrame]:
    """Sample by source time while retaining the first/last frame and empty observations."""
    if min_interval_ms < 0:
        raise ValueError("Sampling interval cannot be negative.")
    previous = last = None
    for current in frames:
        last = current
        if previous is None or current.bgr is None or current.timestamp_ms - previous.timestamp_ms >= min_interval_ms:
            yield current
            previous = current
    if last is not None and last is not previous:
        yield last

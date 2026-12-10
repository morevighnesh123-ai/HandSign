"""OpenCV preview for manually reviewing one frame from each recording."""

from collections import deque
from pathlib import Path
from textwrap import wrap
from time import monotonic
from typing import TYPE_CHECKING

import cv2
import numpy as np

from dataset.manifest import file_digest
from dataset.media import MediaError, OfflineFrame, frame_stream

if TYPE_CHECKING:
    from recognition.classifier import StaticClassifier
    from recognition.webcam_validation import FrameResult, Recording, ValidationRun

_TITLE = "HandSign - Webcam validation"
_KEYS = {
    27: "quit", 13: "select", 10: "select", 32: "play",
    2424832: "back", 2555904: "forward", 65361: "back", 65363: "forward",
    ord(","): "back", ord("."): "forward",
    ord("r"): "restart", ord("p"): "previous", ord("n"): "next",
}
_OUTCOMES = {
    "match": "Match: yes", "mismatch": "Match: no", "no_hand": "Match: no - no hand detected",
    "false_positive": "Neutral: false positive", "neutral_no_prediction": "Neutral: no sign predicted",
    "no_prediction": "Match: no - prediction withheld",
    "invalid_frame": "Invalid frame", "detector_error": "Detector error", "unusable_features": "Unusable features",
}


class FrameCursor:
    """Navigate presentation order with a small cache and exact replay for rewinds."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stream = frame_stream(path)
        self._cache: deque[OfflineFrame] = deque(maxlen=12)
        self._ended = False
        first = self._get(0)
        if first is None:
            self.close()
            raise MediaError("corrupt_video", "Video has no decodable frames.")
        self.current = first

    def _get(self, index: int) -> OfflineFrame | None:
        if self._cache and index < self._cache[0].index:
            self.close()
            self._stream = frame_stream(self._path)
            self._cache.clear()
            self._ended = False
        while not self._ended and (not self._cache or self._cache[-1].index < index):
            try:
                frame = next(self._stream, None)
            except MediaError:
                self._ended = True
                raise
            if frame is None:
                self._ended = True
            else:
                self._cache.append(frame)
        if self._cache and index <= self._cache[-1].index:
            return self._cache[index - self._cache[0].index]
        return None

    def following(self) -> OfflineFrame | None:
        return self._get(self.current.index + 1)

    def move(self, index: int) -> bool:
        frame = self._get(max(0, index))
        if frame is None:
            return False
        self.current = frame
        return True

    def close(self) -> None:
        self._stream.close()


def _text(image: np.ndarray, value: str, x: int, y: int, *, color=(226, 232, 240), size=0.55) -> None:
    cv2.putText(image, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _draw(recording: "Recording", frame: OfflineFrame | None, result: "FrameResult | None",
          position: str, playing: bool, status: str) -> np.ndarray:
    image = np.full((620, 1100, 3), (25, 22, 21), dtype=np.uint8)
    cv2.rectangle(image, (18, 52), (690, 531), (8, 8, 8), -1)
    if frame is not None and frame.bgr is not None:
        height, width = frame.bgr.shape[:2]
        scale = min(672 / width, 480 / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        preview = cv2.resize(frame.bgr, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x, y = 18 + (672 - size[0]) // 2, 52 + (480 - size[1]) // 2
        image[y:y + size[1], x:x + size[0]] = preview
    else:
        _text(image, "No decodable frame", 240, 290)

    accent = (255, 206, 108)
    _text(image, "HandSign  /  Webcam validation", 18, 33, color=accent, size=0.72)
    _text(image, position, 714, 32, color=accent)
    lines = wrap(recording.path.name, 36)
    lines.append(f"Participant: {recording.participant_id or 'unassigned'}")
    if recording.take_number is not None:
        lines.append(f"Take: {recording.take_number:02d}")
    lines.append(f"Actual: {recording.label or 'unassigned'}")
    if result is not None:
        lines.extend([
            "",
            f"Selected frame: {result.frame['frame_index']}  ({result.frame['timestamp_ms'] / 1000:.3f} s)",
            f"Predicted: {result.predicted_label or 'no prediction'}",
            f"Hands detected: {result.detected_hands if result.detected_hands is not None else 'unknown'}",
            _OUTCOMES[result.outcome],
        ])
        if result.probabilities:
            lines += [""] + [f"{label:>3}   {probability:6.1%}" for label, probability in result.probabilities.items()]
        if result.detail:
            lines += wrap(result.detail, 40)
    elif recording.issue:
        lines += ["", "Preview only", *wrap(recording.issue, 39)]
    else:
        lines += ["", "Pause on a clear frame.", "Press Enter to select it and save."]
    for index, line in enumerate(lines[:22]):
        _text(image, line, 714, 63 + index * 22)

    clock = f"Frame {frame.index} | {frame.timestamp_ms / 1000:.3f} s" if frame is not None else "Frame unavailable"
    _text(image, f"{'Playing' if playing else 'Paused'} | {clock}", 18, 557, color=accent)
    _text(image, status[:125], 18, 582, color=(161, 189, 247))
    _text(image, "Space  Play/Pause     Left/Right or ,/.  Step     R  Restart     Enter  Select     P/N  Video     Esc  Exit",
          18, 607, size=0.52)
    return image


def _review_recording(recording: "Recording", position: str, model: "StaticClassifier", run: "ValidationRun") -> str:
    cursor = None
    digest = ""
    status = ""
    result = run.results.get(recording.path, (None, None))[1]
    if result is not None:
        status = "Selection saved."
    playing_since = None
    start_timestamp = 0
    try:
        try:
            if recording.issue is None and result is None:
                digest = file_digest(recording.path)
            cursor = FrameCursor(recording.path)
        except (MediaError, OSError) as error:
            status = str(error)
            run.video_error(recording, status)

        redraw = True
        while True:
            if redraw:
                cv2.imshow(_TITLE, _draw(recording, cursor.current if cursor else None, result, position,
                                         playing_since is not None, status))
                redraw = False
            key = cv2.waitKeyEx(15 if playing_since is not None else 50)
            try:
                visible = cv2.getWindowProperty(_TITLE, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                return "quit"
            if visible < 1:
                return "quit"
            action = _KEYS.get(key + 32 if 65 <= key <= 90 else key)
            if action in {"quit", "previous", "next"}:
                return action
            if cursor is None:
                continue
            if action:
                redraw = True
            if action == "play":
                playing_since = monotonic() if playing_since is None else None
                start_timestamp = cursor.current.timestamp_ms
            elif action:
                playing_since = None
            try:
                if action == "restart":
                    cursor.move(0)
                    status = ""
                elif action in {"back", "forward"}:
                    moved = cursor.move(cursor.current.index + (-1 if action == "back" else 1))
                    status = "" if moved else "End of video. R restarts."
                elif action == "select":
                    if result is not None:
                        status = "This recording already has a saved frame."
                    elif recording.issue:
                        status = "This video is available for preview only."
                    else:
                        try:
                            result = run.select(recording, cursor.current, model, digest)
                            status = "Selection saved. Press N for the next video."
                        except ValueError as error:
                            status = str(error)
                if playing_since is not None:
                    following = cursor.following()
                    if following is None:
                        playing_since = None
                        status = "End of video. R restarts."
                        redraw = True
                    elif monotonic() - playing_since >= (following.timestamp_ms - start_timestamp) / 1000:
                        cursor.move(following.index)
                        redraw = True
            except MediaError as error:
                playing_since = None
                status = str(error)
                run.video_error(recording, status)
                redraw = True
    finally:
        if cursor is not None:
            cursor.close()


def review_videos(recordings: "list[Recording]", model: "StaticClassifier", run: "ValidationRun") -> None:
    cv2.namedWindow(_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    try:
        cv2.resizeWindow(_TITLE, 1100, 620)
        index = 0
        while True:
            action = _review_recording(recordings[index], f"Video {index + 1} / {len(recordings)}", model, run)
            if action == "quit":
                break
            index = (index + (1 if action == "next" else -1)) % len(recordings)
    finally:
        try:
            cv2.destroyWindow(_TITLE)
        except cv2.error:
            pass

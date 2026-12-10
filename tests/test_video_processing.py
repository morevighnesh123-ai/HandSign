from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from camera.webcam import CameraError, Webcam
from video_processing import processor


@pytest.fixture
def preview(monkeypatch):
    window = Mock()
    window.waitKey.return_value = -1
    window.getWindowProperty.return_value = 1.0
    window.putText = Mock(wraps=cv2.putText)
    for name in (
        "namedWindow", "waitKey", "getWindowProperty", "putText", "imshow", "destroyWindow"
    ):
        monkeypatch.setattr(cv2, name, getattr(window, name))
    return window


@pytest.mark.parametrize("shape", [(48, 64), (48, 64, 1), (48, 64, 3), (48, 64, 4)])
def test_valid_frame_layouts(shape):
    assert processor.is_valid_frame(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize(
    "frame",
    [None, np.array([], dtype=np.uint8), np.zeros((48, 64, 2), dtype=np.uint8),
     np.zeros((48, 64, 3), dtype=np.float32)],
)
def test_invalid_frames(frame):
    assert not processor.is_valid_frame(frame)


def test_fps_handles_first_frame_and_uses_recent_frames():
    fps = processor.FrameRate()
    assert fps.update(0.0) == 0.0
    assert fps.update(0.0) == 0.0

    for index in range(30):
        rate = fps.update(20.0 + index / 30)

    assert rate == pytest.approx(30.0)


def test_preview_recovers_from_invalid_frames_and_exits_on_escape(monkeypatch, device, preview):
    first = np.zeros((120, 320, 3), dtype=np.uint8)
    second = np.zeros_like(first)
    invalid = (True, np.empty((0, 320, 3), dtype=np.uint8))
    limit = processor._MAX_CONSECUTIVE_FAILURES
    device.read.side_effect = [
        *([invalid] * (limit - 1)), (True, first),
        *([invalid] * (limit - 1)), (True, second),
    ]
    preview.waitKey.side_effect = [-1] * (limit * 2 - 1) + [27]
    timestamps = iter([10.0, 10.05])
    monkeypatch.setattr(processor, "perf_counter", lambda: next(timestamps))

    processor.show_preview(Webcam(0, width=640, height=480), title="Preview")

    assert preview.imshow.call_count == 2
    labels = [draw.args[1] for draw in preview.putText.call_args_list]
    assert labels[::2] == ["320x120  0.0 FPS", "320x120  20.0 FPS"]
    preview.destroyWindow.assert_called_once_with("Preview")
    device.release.assert_called_once()


def test_preview_releases_device_after_repeated_failed_reads(device, preview):
    device.read.return_value = (False, None)

    with pytest.raises(CameraError, match="stopped providing usable frames"):
        processor.show_preview(Webcam(0, width=640, height=480), title="Preview")

    assert device.read.call_count == processor._MAX_CONSECUTIVE_FAILURES
    preview.imshow.assert_not_called()
    preview.destroyWindow.assert_called_once_with("Preview")
    device.release.assert_called_once()


def test_preview_releases_device_when_user_closes_window(device, preview):
    device.read.return_value = (True, np.zeros((48, 64, 3), dtype=np.uint8))
    preview.getWindowProperty.side_effect = cv2.error("Window was closed")
    preview.destroyWindow.side_effect = cv2.error("Window was closed")

    processor.show_preview(Webcam(0, width=640, height=480), title="Preview")

    assert preview.imshow.call_count == 1
    device.release.assert_called_once()


def test_preview_releases_device_when_display_fails(device, preview):
    device.read.return_value = (True, np.zeros((48, 64, 3), dtype=np.uint8))
    preview.imshow.side_effect = cv2.error("Unable to display frame")

    with pytest.raises(cv2.error, match="Unable to display frame"):
        processor.show_preview(Webcam(0, width=640, height=480), title="Preview")

    preview.destroyWindow.assert_called_once_with("Preview")
    device.release.assert_called_once()


def test_preview_runs_tracking_callback_for_valid_frames_and_displays_count(device, preview):
    frame = np.zeros((120, 320, 3), dtype=np.uint8)
    device.read.side_effect = [(False, None), (True, frame)]
    preview.waitKey.side_effect = [-1, 27]
    annotate = Mock(return_value=2)

    processor.show_preview(Webcam(0, width=640, height=480), title="Preview", annotate_frame=annotate)

    annotate.assert_called_once_with(frame)
    assert preview.putText.call_args.args[1].endswith("Hands: 2")
    device.release.assert_called_once()

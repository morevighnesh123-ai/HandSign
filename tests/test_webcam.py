from unittest.mock import call

import cv2
import numpy as np
import pytest

from camera.webcam import CameraError, Webcam


def test_capture_frame_and_restart(device):
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.read.side_effect = [(True, frame), (False, frame)]
    webcam = Webcam(1, width=1280, height=720)

    with webcam:
        webcam.start()
        device.open.assert_called_once_with(1)
        assert device.set.call_args_list == [
            call(cv2.CAP_PROP_FRAME_WIDTH, 1280),
            call(cv2.CAP_PROP_FRAME_HEIGHT, 720),
        ]
        assert webcam.read() is frame
        assert webcam.read() is None

    webcam.stop()
    device.release.assert_called_once()
    with pytest.raises(CameraError, match="Start the camera"):
        webcam.read()

    with webcam:
        assert device.open.call_count == 2
    assert device.release.call_count == 2


def test_unavailable_camera_releases_capture_and_can_retry(device):
    device.open.side_effect = [False, True]
    webcam = Webcam(0, width=640, height=480)

    with pytest.raises(CameraError, match="Could not open camera 0"):
        webcam.start()
    device.release.assert_called_once()
    device.set.assert_not_called()

    with webcam:
        assert device.open.call_count == 2
    assert device.release.call_count == 2


def test_configuration_error_releases_open_device(device):
    device.set.side_effect = cv2.error("Camera configuration failed")

    with pytest.raises(CameraError, match="Could not open camera 0"):
        Webcam(0, width=640, height=480).start()

    device.release.assert_called_once()


def test_read_error_releases_capture(device):
    device.read.side_effect = cv2.error("Device disconnected")
    webcam = Webcam(0, width=640, height=480)

    with pytest.raises(CameraError, match="Could not read from camera 0"), webcam:
        webcam.read()

    device.release.assert_called_once()

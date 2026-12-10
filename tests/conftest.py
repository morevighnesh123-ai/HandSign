from unittest.mock import Mock

import cv2
import pytest


@pytest.fixture
def device(monkeypatch):
    capture = Mock(spec=cv2.VideoCapture)
    capture.open.return_value = True
    monkeypatch.setattr(cv2, "VideoCapture", lambda: capture)
    return capture

"""Application and webcam defaults."""

import logging
from pathlib import Path

APP_NAME = "HandSign"
LOG_LEVEL = logging.INFO
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
HAND_MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "assets" / "hand_landmarker.task"
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_HAND_TRACKING_CONFIDENCE = 0.5

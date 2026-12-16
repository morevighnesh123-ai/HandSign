"""Application and webcam defaults."""

import logging

from config.paths import model_path

APP_NAME = "HandSign"
LOG_LEVEL = logging.INFO
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
HAND_MODEL_PATH = model_path("assets", "hand_landmarker.task")
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_HAND_TRACKING_CONFIDENCE = 0.5

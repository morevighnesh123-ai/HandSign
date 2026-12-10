"""Compact optional feature rows below the existing preview status line."""

from math import atan2, degrees

import cv2
import numpy as np
from numpy.typing import NDArray

from hand_features.models import FrameFeatures, HandMotion

_STATES = {"extended": "E", "folded": "F", "partially_bent": "P", "unknown": "?"}
_DIRECTIONS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")


def _movement_label(motion: HandMotion | None) -> str:
    if motion is None:
        return "--"
    if motion.direction is None or motion.speed_per_second < 0.025:
        return "still"
    dx, dy = motion.direction
    return _DIRECTIONS[round(degrees(atan2(dy, dx)) / 45) % len(_DIRECTIONS)]


def draw_feature_debug(frame: NDArray[np.uint8], features: FrameFeatures) -> None:
    """Show one line per visible hand, in thumb-to-little finger order."""
    height, width = frame.shape[:2]
    for row, hand in enumerate(features.hands):
        y = 48 + row * 22
        if y >= height or width <= 20:
            break
        states = " ".join(_STATES[finger.state] for finger in hand.fingers)
        selected = [hand.fingers[index].angles_deg[0] for index in (1, 2)]
        angles = "/".join("--" if angle is None else f"{angle:.0f}" for angle in selected)
        text = f"#{hand.hand_id} {hand.handedness}  {states}  PIP I/M {angles}  Move {_movement_label(hand.motion)}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, _), _ = cv2.getTextSize(text, font, 0.46, 1)
        scale = min(0.46, 0.46 * (width - 20) / text_width)
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(frame, text, (10, y), font, scale, color, thickness, cv2.LINE_AA)

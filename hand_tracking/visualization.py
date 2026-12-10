"""Draw hand tracking observations on a live OpenCV frame."""

import cv2
import numpy as np
from numpy.typing import NDArray

from hand_tracking.landmarks import TrackedHand

_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
)
_COLORS = ((255, 208, 64), (80, 224, 255))


def draw_hands(frame: NDArray[np.uint8], hands: tuple[TrackedHand, ...]) -> None:
    """Draw the landmarks, finger connections, handedness, and track IDs in place."""
    height, width = frame.shape[:2]
    for hand in hands:
        observation = hand.observation
        points = [
            (round(point.x * (width - 1)), round(point.y * (height - 1)))
            for point in observation.landmarks
        ]
        color = _COLORS[(hand.track_id - 1) % len(_COLORS)]
        for start, end in _CONNECTIONS:
            cv2.line(frame, points[start], points[end], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 3, (255, 255, 255), -1, cv2.LINE_AA)

        label = f"#{hand.track_id} {observation.handedness}"
        if observation.handedness_confidence is not None:
            label += f" {observation.handedness_confidence:.0%}"
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x = max(0, min(points[0][0] + 8, width - text_width - 4))
        y = min(max(points[0][1] + 18, text_height + 4), height - 4)
        for ink, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(
                frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, thickness, cv2.LINE_AA,
            )

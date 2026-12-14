"""Draw hand, face, upper-body, and reference-link overlays on an OpenCV frame."""

from math import hypot

import cv2
import numpy as np
from numpy.typing import NDArray

from hand_tracking.body import BodyReference, UpperBodyLandmarks
from hand_tracking.face import FACE_CONTOUR_SLICES, FaceAnchors, FaceLandmarks
from hand_tracking.landmarks import TrackedHand

_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
)
_COLORS = ((255, 208, 64), (80, 224, 255))
_PALM_IDS = (0, 5, 9, 13, 17)


def _px(point: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    return (
        max(0, min(width - 1, round(point[0] * (width - 1)))),
        max(0, min(height - 1, round(point[1] * (height - 1)))),
    )


def _dashed_line(
    frame: NDArray[np.uint8],
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
    dash: int = 8,
    gap: int = 6,
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if length < 2:
        return
    step = dash + gap
    pos = 0.0
    while pos < length:
        t0 = pos / length
        t1 = min(1.0, (pos + dash) / length)
        p0 = (round(start[0] + dx * t0), round(start[1] + dy * t0))
        p1 = (round(start[0] + dx * t1), round(start[1] + dy * t1))
        cv2.line(frame, p0, p1, color, thickness, cv2.LINE_AA)
        pos += step


def _tag(
    frame: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    *,
    scale: float = 0.42,
) -> None:
    height, width = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(2, min(origin[0], width - tw - 4))
    y = max(th + 4, min(origin[1], height - 4))
    for ink, thickness in (((16, 16, 16), 3), (color, 1)):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thickness, cv2.LINE_AA)


def draw_hands(frame: NDArray[np.uint8], hands: tuple[TrackedHand, ...]) -> None:
    """Draw the landmarks, finger connections, handedness, and track IDs in place."""
    height, width = frame.shape[:2]
    for hand in hands:
        observation = hand.observation
        points = [_px((point.x, point.y), width, height) for point in observation.landmarks]
        color = _COLORS[(hand.track_id - 1) % len(_COLORS)]
        for start, end in _CONNECTIONS:
            cv2.line(frame, points[start], points[end], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 3, (255, 255, 255), -1, cv2.LINE_AA)

        label = f"#{hand.track_id} {observation.handedness}"
        if observation.handedness_confidence is not None:
            label += f" {observation.handedness_confidence:.0%}"
        _tag(frame, label, (points[0][0] + 8, points[0][1] + 18), (255, 255, 255), scale=0.55)


def draw_face(
    frame: NDArray[np.uint8],
    face: FaceLandmarks | FaceAnchors | None,
    *,
    held: bool = False,
) -> None:
    """Draw face contours and key signing anchors (nose, mouth center/corners, chin)."""
    if face is None:
        return
    height, width = frame.shape[:2]
    contour_color = (165, 115, 195) if held else (225, 150, 255)
    mouth_color = (145, 100, 210) if held else (180, 120, 255)
    chin_color = (110, 160, 210) if held else (140, 200, 255)

    if isinstance(face, FaceLandmarks) and face.contour:
        pts = [_px(p, width, height) for p in face.contour]
        for start, end, closed in FACE_CONTOUR_SLICES:
            segment = pts[start:end]
            for a, b in zip(segment, segment[1:]):
                cv2.line(frame, a, b, contour_color, 1, cv2.LINE_AA)
            if closed and len(segment) >= 3:
                cv2.line(frame, segment[-1], segment[0], contour_color, 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 2, contour_color, -1, cv2.LINE_AA)
        m_left = _px(face.mouth_left, width, height)
        m_right = _px(face.mouth_right, width, height)
        cv2.circle(frame, m_left, 3, mouth_color, -1, cv2.LINE_AA)
        cv2.circle(frame, m_right, 3, mouth_color, -1, cv2.LINE_AA)

    for eye in (face.eye_a, face.eye_b):
        cv2.circle(frame, _px(eye, width, height), 3, contour_color, -1, cv2.LINE_AA)

    nose_px = _px(face.nose, width, height)
    mouth_px = _px(face.mouth, width, height)
    chin_px = _px(face.chin, width, height)
    cv2.circle(frame, nose_px, 4, (255, 150, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, mouth_px, 4, mouth_color, -1, cv2.LINE_AA)
    cv2.circle(frame, chin_px, 5, chin_color, 2, cv2.LINE_AA)
    cv2.circle(frame, chin_px, 2, (255, 255, 255), -1, cv2.LINE_AA)
    _tag(frame, "CHIN", (chin_px[0] + 8, chin_px[1] + 4), chin_color)


def draw_upper_body(
    frame: NDArray[np.uint8],
    body: UpperBodyLandmarks | BodyReference | None,
    *,
    held: bool = False,
) -> None:
    """Draw shoulders, shoulder midpoint, elbows, upper torso, and chest reference."""
    if body is None:
        return
    height, width = frame.shape[:2]
    aspect = height / width
    line_color = (70, 155, 95) if held else (90, 225, 130)
    mid_color = (120, 200, 150) if held else (160, 255, 195)
    chest_color = (40, 145, 210) if held else (0, 185, 255)

    if isinstance(body, BodyReference):
        sh_mid = body.unproject((0.0, 0.0), aspect)
        l_sh = body.unproject((-0.5, 0.0), aspect)
        r_sh = body.unproject((0.5, 0.0), aspect)
        chest_pt = body.unproject(body.chest, aspect) if body.chest is not None else None
        l_elbow = r_elbow = l_wrist = r_wrist = hip_mid = None
        chest_label = "CHEST"
    else:
        sh_mid = body.shoulder_midpoint
        l_sh, r_sh = body.left_shoulder, body.right_shoulder
        l_elbow, r_elbow = body.left_elbow, body.right_elbow
        l_wrist, r_wrist = body.left_wrist, body.right_wrist
        hip_mid = body.hip_midpoint
        chest_pt = body.chest
        chest_label = "CHEST" if body.chest_source == "hips_and_shoulders" else "CHEST (est)"

    l_sh_px, r_sh_px = _px(l_sh, width, height), _px(r_sh, width, height)
    sh_mid_px = _px(sh_mid, width, height)
    cv2.line(frame, l_sh_px, r_sh_px, line_color, 2, cv2.LINE_AA)
    for pt in (l_sh_px, r_sh_px):
        cv2.circle(frame, pt, 5, line_color, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 5, (20, 40, 25), 1, cv2.LINE_AA)

    for shoulder_px, elbow, wrist in ((l_sh_px, l_elbow, l_wrist), (r_sh_px, r_elbow, r_wrist)):
        if elbow is not None:
            el_px = _px(elbow, width, height)
            cv2.line(frame, shoulder_px, el_px, line_color, 2, cv2.LINE_AA)
            cv2.circle(frame, el_px, 4, line_color, -1, cv2.LINE_AA)
            if wrist is not None:
                wr_px = _px(wrist, width, height)
                _dashed_line(frame, el_px, wr_px, line_color, thickness=1)

    if hip_mid is not None and not isinstance(body, BodyReference) and body.left_hip and body.right_hip:
        l_hip_px, r_hip_px = _px(body.left_hip, width, height), _px(body.right_hip, width, height)
        hip_mid_px = _px(hip_mid, width, height)
        _dashed_line(frame, l_sh_px, l_hip_px, line_color, thickness=1)
        _dashed_line(frame, r_sh_px, r_hip_px, line_color, thickness=1)
        _dashed_line(frame, sh_mid_px, hip_mid_px, line_color, thickness=1)

    # Shoulder midpoint diamond
    cv2.drawMarker(frame, sh_mid_px, mid_color, cv2.MARKER_DIAMOND, 10, 2, cv2.LINE_AA)
    _tag(frame, "SH", (sh_mid_px[0] + 8, sh_mid_px[1] - 4), mid_color)

    if chest_pt is not None:
        chest_px = _px(chest_pt, width, height)
        if hip_mid is None:
            _dashed_line(frame, sh_mid_px, chest_px, line_color, thickness=1)
        cv2.circle(frame, chest_px, 8, chest_color, 2, cv2.LINE_AA)
        cv2.circle(frame, chest_px, 3, (255, 255, 255), -1, cv2.LINE_AA)
        _tag(frame, chest_label, (chest_px[0] + 10, chest_px[1] + 4), chest_color)


def draw_hand_body_links(
    frame: NDArray[np.uint8],
    hands: tuple[TrackedHand, ...],
    *,
    face: FaceLandmarks | FaceAnchors | None = None,
    upper_body: UpperBodyLandmarks | BodyReference | None = None,
) -> None:
    """Draw thin reference lines connecting hands to nearest relevant face/torso anchors."""
    if not hands or (face is None and upper_body is None):
        return
    height, width = frame.shape[:2]
    aspect = height / width
    anchors: list[tuple[str, tuple[float, float], tuple[int, int, int]]] = []
    if face is not None:
        anchors.append(("chin", face.chin, (140, 200, 255)))
        anchors.append(("mouth", face.mouth, (180, 120, 255)))
    if upper_body is not None:
        if isinstance(upper_body, BodyReference):
            if upper_body.chest is not None:
                anchors.append(("chest", upper_body.unproject(upper_body.chest, aspect), (0, 185, 255)))
            anchors.append(("sh", upper_body.unproject((0.0, 0.0), aspect), (160, 255, 195)))
        else:
            anchors.append(("chest", upper_body.chest, (0, 185, 255)))
            anchors.append(("sh", upper_body.shoulder_midpoint, (160, 255, 195)))
    if not anchors:
        return

    for hand in hands:
        marks = hand.observation.landmarks
        palm = (sum(marks[i].x for i in _PALM_IDS) / len(_PALM_IDS),
                sum(marks[i].y for i in _PALM_IDS) / len(_PALM_IDS))
        tip = ((marks[8].x + marks[12].x) / 2, (marks[8].y + marks[12].y) / 2)
        best_name, best_pt, best_color, best_src = min(
            ((name, pt, color, tip if name in ("chin", "mouth") else palm)
             for name, pt, color in anchors),
            key=lambda item: hypot(item[3][0] - item[1][0], aspect * (item[3][1] - item[1][1])),
        )
        _dashed_line(frame, _px(best_src, width, height), _px(best_pt, width, height),
                     best_color, thickness=1, dash=6, gap=6)


def draw_holistic_overlay(
    frame: NDArray[np.uint8],
    *,
    hands: tuple[TrackedHand, ...] = (),
    face: FaceLandmarks | FaceAnchors | None = None,
    upper_body: UpperBodyLandmarks | BodyReference | None = None,
    face_held: bool = False,
    pose_held: bool = False,
    show_links: bool = True,
) -> None:
    """Render upper body, face, optional hand-body links, and hand skeletons cleanly."""
    draw_upper_body(frame, upper_body, held=pose_held)
    draw_face(frame, face, held=face_held)
    if show_links:
        draw_hand_body_links(frame, hands, face=face, upper_body=upper_body)
    draw_hands(frame, hands)

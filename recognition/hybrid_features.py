"""Modular, versioned hybrid feature groups combining hands, body, face, and temporal motion."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite, log
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from hand_features.geometry import FINGERTIP_IDS
from hand_features.models import FrameFeatures, HandFeatures
from hand_tracking.body import CHEST_SHOULDER_OFFSET, UpperBodyLandmarks
from hand_tracking.face import FaceAnchors, FaceLandmarks
from hand_tracking.landmarks import TrackedHand
from recognition.static_features import TWO_HAND_COLUMNS, frame_features
from recognition.word_temporal import MIN_PALM_SCALE, PALM_POINTS

HYBRID_SCHEMA_VERSION = "hybrid_v1"
_EPS = 1e-6

HYBRID_HAND_COLUMNS: tuple[str, ...] = TWO_HAND_COLUMNS
HYBRID_HAND_SUMMARY_COLUMNS: tuple[str, ...] = (
    "hand_present",
    "hand_count",
    "active_finger_openness",
    "active_thumb_ext",
    "active_tip_spread",
    "active_palm_vert",
    "active_palm_horiz_abs",
    "active_palm_normal_z",
    "active_thumb_bend",
    "active_index_bend",
    "active_middle_bend",
    "active_ring_bend",
    "active_little_bend",
    "two_hands_present",
    "inter_hand_center_dist",
    "inter_hand_vert_gap",
    "secondary_finger_openness",
    "palm_normal_angle_norm",
)
HYBRID_BODY_COLUMNS: tuple[str, ...] = (
    "body_present",
    "chest_present",
    "chest_from_hips",
    "elbows_present",
    "hand_to_left_shoulder_dist",
    "hand_to_right_shoulder_dist",
    "hand_to_nearest_shoulder_dist",
    "hand_to_shoulder_mid_dist",
    "hand_to_chest_dist",
    "wrist_to_chest_dist",
    "hand_torso_x_abs",
    "hand_torso_y",
    "hand_height_above_shoulders",
    "second_hand_present",
    "second_hand_to_chest_dist",
    "second_hand_torso_y",
    "left_elbow_present",
    "left_elbow_angle_norm",
    "right_elbow_present",
    "right_elbow_angle_norm",
    "shoulder_tilt_sin",
    "shoulder_tilt_cos",
)
HYBRID_FACE_COLUMNS: tuple[str, ...] = (
    "face_present",
    "hand_to_nose_dist",
    "hand_to_mouth_dist",
    "hand_to_chin_dist",
    "hand_to_forehead_dist",
    "palm_to_chin_dist",
    "hand_face_x_abs",
    "hand_face_y",
    "chin_below_nose_span",
    "head_tilt_sin",
    "head_tilt_cos",
)
HYBRID_TEMPORAL_COLUMNS: tuple[str, ...] = (
    "temporal_valid",
    "duration_ms_log",
    "speed_palm_per_s",
    "accel_palm_per_s2",
    "velocity_dx",
    "velocity_dy",
    "excursion_palm",
    "path_straightness",
    "inter_hand_approach_rate",
    "body_rel_speed",
    "body_rel_dy",
    "face_rel_speed",
)


@dataclass(frozen=True, slots=True)
class HandFeatureGroup:
    """Handshape, orientation, fingertip geometry, and two-hand relationship features."""

    hand_count: int
    static_vector: tuple[float, ...]
    summary_vector: tuple[float, ...]
    primary_palm: tuple[float, float]
    primary_scale: float

    def named_features(self) -> dict[str, float]:
        out = dict(zip(HYBRID_HAND_COLUMNS, self.static_vector, strict=True))
        out.update(zip(HYBRID_HAND_SUMMARY_COLUMNS, self.summary_vector, strict=True))
        return out


@dataclass(frozen=True, slots=True)
class BodyRelativeHandGroup:
    """Upper-body pose geometry normalized by shoulder span."""

    values: tuple[float, ...]
    chest_source: str
    elbows_available: bool

    def named_features(self) -> dict[str, float]:
        return dict(zip(HYBRID_BODY_COLUMNS, self.values, strict=True))


@dataclass(frozen=True, slots=True)
class FaceContextGroup:
    """Face-anchor proximity and roll-corrected coordinates in outer-eye spans."""

    values: tuple[float, ...]

    def named_features(self) -> dict[str, float]:
        return dict(zip(HYBRID_FACE_COLUMNS, self.values, strict=True))


@dataclass(frozen=True, slots=True)
class TemporalHybridGroup:
    """Short-horizon hand/body/face motion trajectory and kinematics."""

    values: tuple[float, ...]

    def named_features(self) -> dict[str, float]:
        return dict(zip(HYBRID_TEMPORAL_COLUMNS, self.values, strict=True))


@dataclass(frozen=True, slots=True)
class HybridObservation:
    """Logically separated, versioned hybrid features with safe missing-modality fallback."""

    schema_version: str
    timestamp_ms: int
    hand_count: int
    hands: HandFeatureGroup | None
    body: BodyRelativeHandGroup | None
    face: FaceContextGroup | None
    temporal: TemporalHybridGroup | None

    @property
    def modalities_used(self) -> tuple[str, ...]:
        mods = []
        if self.hands is not None:
            mods.append("hands")
        if self.body is not None:
            mods.append("body")
        if self.face is not None:
            mods.append("face")
        if self.temporal is not None:
            mods.append("temporal")
        return tuple(mods)

    @property
    def missing_modalities(self) -> tuple[str, ...]:
        present = set(self.modalities_used)
        return tuple(m for m in ("hands", "body", "face", "temporal") if m not in present)

    def limitations(self) -> tuple[str, ...]:
        notes = []
        if self.hands is None:
            notes.append("No usable hand landmarks detected.")
        if self.body is None:
            notes.append("Upper-body/shoulder landmarks unavailable; falling back to hand landmarks without torso context.")
        elif not self.body.elbows_available:
            notes.append("Elbow landmarks partially occluded; using shoulders and chest reference.")
        if self.face is None:
            notes.append("Facial landmarks unavailable or cropped; facial proximity cues omitted.")
        if self.temporal is None:
            notes.append("Single-frame snapshot; temporal velocity/trajectory features unavailable.")
        return tuple(notes)

    def named_features(self, *, include_defaults_for_missing: bool = False) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.hands is not None:
            out.update(self.hands.named_features())
        elif include_defaults_for_missing:
            out.update(dict.fromkeys(HYBRID_HAND_COLUMNS, 0.0))
            out.update(dict.fromkeys(HYBRID_HAND_SUMMARY_COLUMNS, 0.0))

        if self.body is not None:
            out.update(self.body.named_features())
        elif include_defaults_for_missing:
            out.update(dict.fromkeys(HYBRID_BODY_COLUMNS, 0.0))

        if self.face is not None:
            out.update(self.face.named_features())
        elif include_defaults_for_missing:
            out.update(dict.fromkeys(HYBRID_FACE_COLUMNS, 0.0))

        if self.temporal is not None:
            out.update(self.temporal.named_features())
        elif include_defaults_for_missing:
            out.update(dict.fromkeys(HYBRID_TEMPORAL_COLUMNS, 0.0))
        return out

    def vector_for(
        self,
        columns: tuple[str, ...],
        *,
        fill_missing: bool = False,
    ) -> NDArray[np.float64] | None:
        """Assemble any versioned feature schema vector safely."""
        named = self.named_features(include_defaults_for_missing=fill_missing)
        try:
            vec = np.array([named[col] for col in columns], dtype=float)
        except KeyError:
            return None
        return vec if np.isfinite(vec).all() else None


def _palm_and_scale(hand: TrackedHand, aspect: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    pts = hand.observation.landmarks
    xy = np.asarray([(p.x, aspect * p.y) for p in pts], dtype=float)
    if not np.isfinite(xy).all():
        return None
    wrist = xy[0]
    palm = xy[list(PALM_POINTS)].mean(axis=0)
    tip = (xy[8] + xy[12]) / 2.0
    scale = float((np.linalg.norm(xy[9] - wrist) + np.linalg.norm(xy[17] - xy[5])) / 2.0)
    if scale < MIN_PALM_SCALE:
        return None
    return palm, scale, wrist, tip


def _hand_summary_metrics(
    hf: HandFeatures, aspect: float,
) -> tuple[float, float, float, float, float, float, tuple[float, ...]]:
    pts = hf.source.observation.landmarks
    xy = np.asarray([(p.x, aspect * p.y) for p in pts], dtype=float)
    wrist = xy[0]
    scale = max(float((np.linalg.norm(xy[9] - wrist) + np.linalg.norm(xy[17] - xy[5])) / 2.0), MIN_PALM_SCALE)
    mcp_dist = max(float(np.linalg.norm(xy[9] - wrist)), MIN_PALM_SCALE)
    openness = float(np.mean([np.linalg.norm(xy[i] - wrist) / mcp_dist for i in (8, 12, 16, 20)]))
    thumb_ext = float(np.linalg.norm(xy[4] - xy[17]) / scale)
    tips = xy[list(FINGERTIP_IDS[1:])]
    tip_spread = float(np.linalg.norm(tips[:, None, :] - tips[None, :, :], axis=-1).sum() / (12.0 * scale))
    palm_vec = xy[9] - wrist
    palm_len = max(float(np.linalg.norm(palm_vec)), _EPS)
    palm_vert = float(-palm_vec[1] / palm_len)
    palm_horiz_abs = float(abs(palm_vec[0]) / palm_len)
    normal_z = float(hf.orientation.normal[2]) if hf.orientation is not None else 0.0
    bends = []
    for finger in hf.fingers:
        a0, a1 = finger.angles_deg
        vals = [a for a in (a0, a1) if a is not None and isfinite(a)]
        bends.append(float(np.mean(vals) / 180.0) if vals else 0.5)
    return openness, thumb_ext, tip_spread, palm_vert, palm_horiz_abs, normal_z, tuple(bends)


def _extract_hand_group(
    frame_feat: FrameFeatures, aspect: float,
) -> HandFeatureGroup | None:
    if not frame_feat.hands:
        return None
    static_vec = frame_features(frame_feat, (1, 2))
    if static_vec is None:
        return None
    h0 = frame_feat.hands[0]
    parsed0 = _palm_and_scale(h0.source, aspect)
    if parsed0 is None:
        return None
    palm0, scale0, _, _ = parsed0
    open0, thumb0, spread0, pvert0, phoriz0, nz0, bends0 = _hand_summary_metrics(h0, aspect)
    two_hands = 1.0 if len(frame_feat.hands) >= 2 else 0.0
    inter_dist = 0.0
    vert_gap = 0.0
    sec_open = open0
    normal_ang = 0.0
    if len(frame_feat.hands) >= 2:
        h1 = frame_feat.hands[1]
        parsed1 = _palm_and_scale(h1.source, aspect)
        if parsed1 is not None:
            palm1, scale1, _, _ = parsed1
            ref_scale = max((scale0 + scale1) / 2.0, MIN_PALM_SCALE)
            inter_dist = min(8.0, float(np.linalg.norm(palm1 - palm0) / ref_scale))
            vert_gap = min(4.0, float(abs(palm1[1] - palm0[1]) / ref_scale))
            sec_open = _hand_summary_metrics(h1, aspect)[0]
        if frame_feat.relationship is not None and frame_feat.relationship.normal_angle_deg is not None:
            normal_ang = float(frame_feat.relationship.normal_angle_deg / 180.0)
    summary = (
        1.0,
        float(len(frame_feat.hands)),
        open0,
        thumb0,
        spread0,
        pvert0,
        phoriz0,
        nz0,
        *bends0,
        two_hands,
        inter_dist,
        vert_gap,
        sec_open,
        normal_ang,
    )
    return HandFeatureGroup(
        hand_count=len(frame_feat.hands),
        static_vector=tuple(float(v) for v in static_vec),
        summary_vector=tuple(float(v) for v in summary),
        primary_palm=(float(palm0[0]), float(palm0[1])),
        primary_scale=float(scale0),
    )


def _extract_body_group(
    hands: tuple[TrackedHand, ...], body: UpperBodyLandmarks | None, aspect: float,
) -> BodyRelativeHandGroup | None:
    if body is None or not hands:
        return None
    parsed = [p for h in hands if (p := _palm_and_scale(h, aspect)) is not None]
    if not parsed:
        return None
    ref = body.reference
    chest_pt = ref.chest if ref.chest is not None else (0.0, CHEST_SHOULDER_OFFSET)
    l_sh = ref.project((body.left_shoulder[0], aspect * body.left_shoulder[1]))
    r_sh = ref.project((body.right_shoulder[0], aspect * body.right_shoulder[1]))

    # Choose the primary active hand closest to chest/shoulders or highest (lowest y).
    projected = []
    for palm, _, wrist, _ in parsed:
        px, py = ref.project((float(palm[0]), float(palm[1])))
        wx, wy = ref.project((float(wrist[0]), float(wrist[1])))
        d_chest = hypot(px - chest_pt[0], py - chest_pt[1])
        projected.append((py, px, py, wx, wy, d_chest))
    projected.sort(key=lambda row: row[0])  # smallest y = highest hand in camera frame
    _, px, py, wx, wy, p_chest = projected[0]
    w_chest = hypot(wx - chest_pt[0], wy - chest_pt[1])
    d_lsh = hypot(px - l_sh[0], py - l_sh[1])
    d_rsh = hypot(px - r_sh[0], py - r_sh[1])
    d_sh_min = min(d_lsh, d_rsh)
    d_sh_mid = hypot(px, py)

    sec_present = 1.0 if len(projected) >= 2 else 0.0
    sec_chest = projected[1][5] if len(projected) >= 2 else p_chest
    sec_y = projected[1][2] if len(projected) >= 2 else py

    le_ang = body.left_elbow_angle_deg(aspect)
    re_ang = body.right_elbow_angle_deg(aspect)
    tilt_rad = float(np.radians(body.shoulder_tilt_deg))
    vals = (
        1.0,
        1.0,
        1.0 if body.chest_source == "hips_and_shoulders" else 0.0,
        1.0 if body.elbows_available else 0.0,
        min(5.0, float(d_lsh)),
        min(5.0, float(d_rsh)),
        min(5.0, float(d_sh_min)),
        min(5.0, float(d_sh_mid)),
        min(5.0, float(p_chest)),
        min(5.0, float(w_chest)),
        min(4.0, float(abs(px))),
        max(-3.0, min(3.0, float(py))),
        max(-3.0, min(3.0, float(-py))),
        sec_present,
        min(5.0, float(sec_chest)),
        max(-3.0, min(3.0, float(sec_y))),
        1.0 if le_ang is not None else 0.0,
        float(le_ang / 180.0) if le_ang is not None else 0.5,
        1.0 if re_ang is not None else 0.0,
        float(re_ang / 180.0) if re_ang is not None else 0.5,
        float(np.sin(tilt_rad)),
        float(np.cos(tilt_rad)),
    )
    if not all(isfinite(v) for v in vals):
        return None
    return BodyRelativeHandGroup(
        values=vals,
        chest_source=body.chest_source,
        elbows_available=body.elbows_available,
    )


def _extract_face_group(
    hands: tuple[TrackedHand, ...], face: FaceLandmarks | FaceAnchors | None, aspect: float,
) -> FaceContextGroup | None:
    if face is None or not hands:
        return None
    parsed = [p for h in hands if (p := _palm_and_scale(h, aspect)) is not None]
    if not parsed:
        return None
    anchors = face.anchors if isinstance(face, FaceLandmarks) else face
    eye_a = np.array([anchors.eye_a[0], aspect * anchors.eye_a[1]], dtype=float)
    eye_b = np.array([anchors.eye_b[0], aspect * anchors.eye_b[1]], dtype=float)
    across = eye_b - eye_a
    span = float(np.linalg.norm(across))
    if not np.isfinite([eye_a, eye_b]).all() or span < 0.025:
        return None
    across /= span
    if across[0] < 0:
        across = -across
    down = np.array([-across[1], across[0]], dtype=float)
    axes = np.vstack([across, down])
    nose = np.array([anchors.nose[0], aspect * anchors.nose[1]], dtype=float)
    chin = np.array([anchors.chin[0], aspect * anchors.chin[1]], dtype=float)
    mouth_pts = [np.array([anchors.mouth[0], aspect * anchors.mouth[1]], dtype=float)]
    if isinstance(face, FaceLandmarks):
        mouth_pts.append(np.array([face.mouth_left[0], aspect * face.mouth_left[1]], dtype=float))
        mouth_pts.append(np.array([face.mouth_right[0], aspect * face.mouth_right[1]], dtype=float))
        forehead = np.array([face.forehead[0], aspect * face.forehead[1]], dtype=float)
    else:
        forehead = nose - down * (0.95 * span)

    # Pick hand nearest face anchors so idle secondary hand never obscures face cue.
    best_palm, _, _, best_tip = min(
        parsed,
        key=lambda row: min(
            float(np.linalg.norm(row[3] - nose)),
            float(np.linalg.norm(row[3] - chin)),
            *(float(np.linalg.norm(row[3] - mp)) for mp in mouth_pts),
        ),
    )
    d_nose = float(np.arcsinh(np.linalg.norm(best_tip - nose) / span))
    d_mouth = float(np.arcsinh(min(np.linalg.norm(best_tip - mp) / span for mp in mouth_pts)))
    d_chin = float(np.arcsinh(np.linalg.norm(best_tip - chin) / span))
    d_fore = float(np.arcsinh(np.linalg.norm(best_tip - forehead) / span))
    d_palm_chin = float(np.arcsinh(np.linalg.norm(best_palm - chin) / span))
    rel_x, rel_y = axes @ (best_tip - nose) / span
    chin_span = float((axes @ (chin - nose) / span)[1])
    vals = (
        1.0,
        d_nose,
        d_mouth,
        d_chin,
        d_fore,
        d_palm_chin,
        float(np.arcsinh(abs(float(rel_x)))),
        float(np.arcsinh(float(rel_y))),
        max(0.0, min(4.0, chin_span)),
        float(across[1]),
        float(across[0]),
    )
    if not all(isfinite(v) for v in vals):
        return None
    return FaceContextGroup(vals)


@dataclass(frozen=True, slots=True)
class _TemporalSample:
    ts: int
    palm: np.ndarray
    scale: float
    body_palm: np.ndarray | None
    face_d_chin: float | None
    inter_dist: float | None


class TemporalHybridTracker:
    """Rolling trajectory tracker for instantaneous speed, acceleration, direction, and body-relative motion."""

    def __init__(self, *, window_ms: int = 800, max_gap_ms: int = 300) -> None:
        self._window_ms = window_ms
        self._max_gap_ms = max_gap_ms
        self._history: deque[_TemporalSample] = deque()

    def reset(self) -> None:
        self._history.clear()

    def update(
        self,
        timestamp_ms: int,
        hands: tuple[TrackedHand, ...],
        *,
        body: UpperBodyLandmarks | None = None,
        face: FaceLandmarks | FaceAnchors | None = None,
        aspect: float,
    ) -> TemporalHybridGroup | None:
        if not hands or not isfinite(aspect) or aspect <= 0:
            if self._history and timestamp_ms - self._history[-1].ts > self._max_gap_ms:
                self._history.clear()
            return None
        parsed = [p for h in hands if (p := _palm_and_scale(h, aspect)) is not None]
        if not parsed:
            return None
        if self._history and (timestamp_ms <= self._history[-1].ts or timestamp_ms - self._history[-1].ts > self._max_gap_ms):
            if timestamp_ms <= self._history[-1].ts or timestamp_ms - self._history[-1].ts > self._max_gap_ms:
                self._history.clear()
        palm, scale, _, tip = parsed[0]
        body_palm = np.array(body.reference.project((float(palm[0]), float(palm[1]))), dtype=float) if body is not None else None
        face_d = None
        if face is not None:
            anchors = face.anchors if isinstance(face, FaceLandmarks) else face
            eye_span = hypot(anchors.eye_b[0] - anchors.eye_a[0], aspect * (anchors.eye_b[1] - anchors.eye_a[1]))
            if eye_span >= 0.025:
                chin_xy = np.array([anchors.chin[0], aspect * anchors.chin[1]], dtype=float)
                face_d = float(np.linalg.norm(tip - chin_xy) / eye_span)
        inter_d = float(np.linalg.norm(parsed[1][0] - palm) / scale) if len(parsed) >= 2 else None
        self._history.append(_TemporalSample(timestamp_ms, palm, scale, body_palm, face_d, inter_d))
        while len(self._history) > 1 and timestamp_ms - self._history[0].ts > self._window_ms:
            self._history.popleft()
        if len(self._history) < 2:
            return None

        rows = list(self._history)
        med_scale = max(float(np.median([r.scale for r in rows])), MIN_PALM_SCALE)
        duration_ms = max(1, rows[-1].ts - rows[0].ts)
        palms = np.array([r.palm / med_scale for r in rows], dtype=float)
        times = np.array([r.ts for r in rows], dtype=float)
        dt = np.diff(times) / 1000.0
        steps = np.linalg.norm(np.diff(palms, axis=0), axis=1)
        valid_dt = dt > 1e-4
        speeds = (steps[valid_dt] / dt[valid_dt]) if valid_dt.any() else np.array([0.0])
        latest_speed = float(speeds[-1]) if len(speeds) else 0.0
        if len(speeds) >= 2 and valid_dt[-1]:
            accel = float((speeds[-1] - speeds[-2]) / max(dt[-1], 1e-2))
        else:
            accel = 0.0
        last_dt = max(float((rows[-1].ts - rows[-2].ts) / 1000.0), 1e-2)
        d_last = (palms[-1] - palms[-2]) / last_dt
        excursion = float(np.linalg.norm(palms.max(axis=0) - palms.min(axis=0)))
        path_len = float(steps.sum())
        net_len = float(np.linalg.norm(palms[-1] - palms[0]))
        straightness = float(net_len / max(path_len, 0.05))

        approach_rate = 0.0
        if rows[-1].inter_dist is not None and rows[-2].inter_dist is not None:
            approach_rate = float((rows[-1].inter_dist - rows[-2].inter_dist) / last_dt)

        body_speed = 0.0
        body_dy = 0.0
        body_pts = [(r.ts, r.body_palm) for r in rows if r.body_palm is not None]
        if len(body_pts) >= 2:
            b_dt = max((body_pts[-1][0] - body_pts[0][0]) / 1000.0, 1e-2)
            b_disp = body_pts[-1][1] - body_pts[0][1]
            body_speed = float(np.linalg.norm(b_disp) / b_dt)
            body_dy = float(b_disp[1])

        face_speed = 0.0
        face_pts = [(r.ts, r.face_d_chin) for r in rows if r.face_d_chin is not None]
        if len(face_pts) >= 2:
            f_dt = max((face_pts[-1][0] - face_pts[0][0]) / 1000.0, 1e-2)
            face_speed = float(abs(face_pts[-1][1] - face_pts[0][1]) / f_dt)

        vals = (
            1.0,
            float(log(max(duration_ms, 20) / 1000.0)),
            min(25.0, latest_speed),
            max(-50.0, min(50.0, accel)),
            max(-25.0, min(25.0, float(d_last[0]))),
            max(-25.0, min(25.0, float(d_last[1]))),
            min(10.0, excursion),
            max(0.0, min(1.0, straightness)),
            max(-15.0, min(15.0, approach_rate)),
            min(15.0, body_speed),
            max(-4.0, min(4.0, body_dy)),
            min(15.0, face_speed),
        )
        return TemporalHybridGroup(vals)


def extract_hybrid_observation(
    frame_feat: FrameFeatures,
    hands: tuple[TrackedHand, ...],
    *,
    face: FaceLandmarks | FaceAnchors | None = None,
    upper_body: UpperBodyLandmarks | None = None,
    aspect: float,
    temporal: TemporalHybridGroup | None = None,
) -> HybridObservation:
    """Build logically separated hybrid feature groups with graceful missing-modality fallback."""
    hand_group = _extract_hand_group(frame_feat, aspect) if hands else None
    body_group = _extract_body_group(hands, upper_body, aspect) if (hands and upper_body is not None) else None
    face_group = _extract_face_group(hands, face, aspect) if (hands and face is not None) else None
    return HybridObservation(
        schema_version=HYBRID_SCHEMA_VERSION,
        timestamp_ms=frame_feat.timestamp_ms,
        hand_count=len(hands),
        hands=hand_group,
        body=body_group,
        face=face_group,
        temporal=temporal,
    )

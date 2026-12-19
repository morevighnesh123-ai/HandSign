"""Body-scale-normalized, mirror-invariant features for hand, face, and upper-body Word Mode."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import atan2, hypot, isfinite, log, tau

import numpy as np
from numpy.typing import NDArray

from hand_tracking.body import CHEST_SHOULDER_OFFSET, UpperBodyLandmarks
from hand_tracking.face import FaceAnchors, FaceLandmarks
from hand_tracking.landmarks import TrackedHand
from recognition.word_temporal import MIN_PALM_SCALE, PALM_POINTS, associate_hands

MIN_EYE_SPAN = 0.025
_MAX_PAIR_GAP_MS = 180
_EPS = 1e-6

HAND_FEATURE_NAMES = (
    "open_med",
    "open_t0",
    "open_t1",
    "open_t2",
    "thumb_ext_med",
    "tip_spread_med",
    "palm_vert_med",
    "palm_horiz_abs_med",
    "excursion_palm",
    "net_dy_palm",
    "net_dx_abs_palm",
    "peak_rise_palm",
    "end_drop_palm",
    "path_len_palm",
    "straightness",
    "speed_med_palm",
    "speed_p90_palm",
    "duration_log",
    "two_hand_fraction",
    "both_moving_ratio",
    "hand_sep_p10_palm",
    "hand_sep_med_palm",
    "hand_sep_t0_palm",
    "hand_sep_t2_palm",
    "hand_near_fraction",
    "hand_vert_gap_med_palm",
    "two_open_min",
    "two_open_max",
    "two_open_gap",
    "lower_minus_higher_open",
    "two_motion_sync",
)

FACE_FEATURE_NAMES = (
    "chin_p10",
    "chin_t0",
    "chin_t1",
    "chin_t2",
    "mouth_p10",
    "mouth_t0",
    "mouth_t1",
    "mouth_t2",
    "nose_p10",
    "nose_t0",
    "nose_t1",
    "nose_t2",
    "forehead_p10",
    "tip_y_rel_nose_p10",
    "tip_y_rel_nose_t0",
    "tip_y_rel_nose_t1",
    "tip_y_rel_nose_t2",
    "tip_x_abs_nose_p10",
    "tip_x_abs_nose_t1",
    "tip_x_abs_nose_t2",
    "chin_outward_delta",
    "dwell_near_chin_mouth",
    "dwell_above_eyes",
    "dwell_below_chin",
)

BODY_FEATURE_NAMES = (
    "palm_torso_y_p10",
    "palm_torso_y_p50",
    "palm_torso_y_t0",
    "palm_torso_y_t1",
    "palm_torso_y_t2",
    "palm_torso_x_abs_p10",
    "palm_torso_x_abs_p50",
    "palm_shoulder_dist_p10",
    "palm_shoulder_mid_dist_p10",
    "palm_chest_dist_p10",
    "palm_chest_dist_p50",
    "palm_chest_dist_t0",
    "palm_chest_dist_t1",
    "palm_chest_dist_t2",
    "wrist_chest_dist_p10",
    "dwell_near_chest",
    "dwell_above_shoulders",
    "torso_excursion",
    "torso_disp_y",
    "torso_disp_abs_x",
    "torso_speed_med",
    "chest_turns_abs",
    "chest_circular_score",
    "elbow_rel_y_min",
)

# Webcam-resilient v2 feature schemas (preserve base tuples above for v1 backwards compatibility).
HAND_ACTIVE_V2_FEATURES = (
    *(f for f in HAND_FEATURE_NAMES[:18] if f != "straightness"),
    "open_p85",
    "open_p15",
    "tip_spread_p85",
)
HAND_ACTIVE_V3_FEATURES = (
    *HAND_ACTIVE_V2_FEATURES,
    "index_sel_med",
    "index_sel_p85",
    "index_only_frac",
    "index_fwd_z_med",
    "index_fwd_z_p15",
    "pinky_ext_med",
)
HAND_ACTIVE_V4_FEATURES = (
    *HAND_ACTIVE_V3_FEATURES,
    "open_rise_delta",
    "spread_rise_delta",
    "index_fwd_z_delta",
    "thumb_ext_t2_minus_t0",
    "open_peak_phase",
)
HAND_PAIR_V2_FEATURES = (
    *HAND_FEATURE_NAMES[18:],
    "sep_outward_delta",
)
FACE_V2_FEATURES = (
    "chin_p10",
    "chin_p50",
    "mouth_p10",
    "mouth_p50",
    "nose_p10",
    "forehead_p10",
    "mouth_chin_min",
    "chin_exit_away",
    "chin_end_vs_peak",
    "chin_outward_delta",
    "mouth_exit_away",
    "tip_y_rel_nose_p10",
    "tip_y_rel_nose_p50",
    "tip_y_rel_nose_p90",
    "tip_y_rel_nose_span",
    "dwell_near_chin_mouth",
    "dwell_above_eyes",
    "dwell_below_chin",
    "face_away_half_delta",
)
FACE_V3_FEATURES = (
    *FACE_V2_FEATURES,
    "tip_x_abs_nose_p50",
    "chin_approach_rise",
    "dwell_face_upper",
    "face_side_dwell",
)
BODY_V2_FEATURES = (
    "palm_torso_y_p10",
    "palm_torso_y_p50",
    "palm_torso_y_p90",
    "torso_vert_span",
    "palm_torso_x_abs_p10",
    "palm_torso_x_abs_p50",
    "palm_shoulder_dist_p10",
    "palm_shoulder_mid_dist_p10",
    "palm_shoulder_mid_dist_p50",
    "palm_chest_dist_p10",
    "palm_chest_dist_p50",
    "wrist_chest_dist_p10",
    "chest_leave_delta",
    "chest_vs_sh_advantage",
    "dwell_near_chest",
    "dwell_above_shoulders",
    "dwell_upper_torso",
    "torso_excursion",
    "torso_disp_y",
    "torso_speed_med",
    "chest_turns_abs",
    "chest_circular_score",
    "elbow_rel_y_min",
)


@dataclass(frozen=True, slots=True)
class BodyAwareFeatures:
    """Extracted hand, face, and upper-body features plus explicit modality coverage."""

    start_ms: int
    end_ms: int
    duration_ms: int
    hand_count: int
    active_hand_count: int
    frames: int
    hand_coverage: float
    face_coverage: float
    body_coverage: float
    chest_coverage: float
    two_hand_coverage: float
    elbows_coverage: float
    hand_vector: NDArray[np.float64]
    face_vector: NDArray[np.float64] | None
    body_vector: NDArray[np.float64] | None
    named_features: Mapping[str, float] | None = field(default=None, repr=False)

    @property
    def face_available(self) -> bool:
        return self.face_vector is not None

    @property
    def body_available(self) -> bool:
        return self.body_vector is not None

    @property
    def modalities_used(self) -> tuple[str, ...]:
        names = ["hands"]
        if self.face_vector is not None:
            names.append("face")
        if self.body_vector is not None:
            names.append("body")
        return tuple(names)

    def vector_for(self, names: tuple[str, ...]) -> NDArray[np.float64] | None:
        """Assemble a feature vector matching any saved channel expert's ordered schema."""
        if names == HAND_FEATURE_NAMES[:18]:
            return self.hand_vector[:18]
        if names == HAND_FEATURE_NAMES[18:]:
            return self.hand_vector[18:]
        if names == FACE_FEATURE_NAMES:
            return self.face_vector
        if names == BODY_FEATURE_NAMES:
            return self.body_vector
        if self.named_features is None:
            return None
        try:
            vec = np.array([self.named_features[n] for n in names], dtype=float)
        except KeyError:
            return None
        return vec if np.isfinite(vec).all() else None


@dataclass(frozen=True, slots=True)
class _HandSample:
    ts: int
    wrist: np.ndarray
    palm: np.ndarray
    tip: np.ndarray
    scale: float
    openness: float
    thumb_ext: float
    tip_spread: float
    palm_vert: float
    palm_horiz_abs: float
    index_sel: float
    index_fwd_z: float
    pinky_ext: float


def _sample_hand(ts: int, hand: TrackedHand, aspect: float) -> _HandSample | None:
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
    mcp_dist = max(float(np.linalg.norm(xy[9] - wrist)), MIN_PALM_SCALE)
    finger_dists = [float(np.linalg.norm(xy[i] - wrist)) / mcp_dist for i in (8, 12, 16, 20)]
    openness = float(np.mean(finger_dists))
    thumb_ext = float(np.linalg.norm(xy[4] - xy[17]) / scale)
    tips = xy[[8, 12, 16, 20]]
    diffs = tips[:, None, :] - tips[None, :, :]
    tip_spread = float(np.linalg.norm(diffs, axis=-1).sum() / (12.0 * scale))
    palm_vec = xy[9] - wrist
    palm_len = max(float(np.linalg.norm(palm_vec)), _EPS)
    palm_vert = float(-palm_vec[1] / palm_len)  # positive = pointing upward
    palm_horiz_abs = float(abs(palm_vec[0]) / palm_len)
    index_sel = float(finger_dists[0] - (finger_dists[1] + finger_dists[2] + finger_dists[3]) / 3.0)
    dz = float(getattr(pts[8], "z", 0.0) - getattr(pts[0], "z", 0.0))
    index_fwd_z = float(dz / scale) if isfinite(dz) else 0.0
    pinky_ext = float(finger_dists[3])
    return _HandSample(
        ts, wrist, palm, tip, scale, openness, thumb_ext, tip_spread,
        palm_vert, palm_horiz_abs, index_sel, index_fwd_z, pinky_ext,
    )


def _thirds_indices(times: np.ndarray, start_ms: int, end_ms: int) -> list[np.ndarray]:
    span = max(1, end_ms - start_ms)
    bins = np.minimum(2, np.maximum(0, (times.astype(np.int64) - start_ms) * 3 // span))
    result = []
    for i in range(3):
        mask = bins == i
        if not mask.any():
            # Keep deterministic phase fallback if an edge third has zero observations.
            pos = min(len(times) - 1, max(0, round(i * (len(times) - 1) / 2)))
            mask = np.zeros(len(times), dtype=bool)
            mask[pos] = True
        result.append(mask)
    return result


def _face_axes(face: FaceLandmarks | FaceAnchors, aspect: float):
    anchors = face.anchors if isinstance(face, FaceLandmarks) else face
    eye_a = np.array([anchors.eye_a[0], aspect * anchors.eye_a[1]], dtype=float)
    eye_b = np.array([anchors.eye_b[0], aspect * anchors.eye_b[1]], dtype=float)
    across = eye_b - eye_a
    span = float(np.linalg.norm(across))
    if not np.isfinite([eye_a, eye_b]).all() or span < MIN_EYE_SPAN:
        return None
    across = across / span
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
    if not np.isfinite([nose, chin, forehead, *mouth_pts]).all():
        return None
    return axes, span, nose, chin, mouth_pts, forehead


def extract_body_aware_features(
    frames: list[tuple[int, tuple[TrackedHand, ...], FaceLandmarks | FaceAnchors | None, UpperBodyLandmarks | None, bool]],
    *,
    aspect: float,
    start_ms: int | None = None,
    end_ms: int | None = None,
    require_phase_coverage: bool = True,
) -> BodyAwareFeatures | None:
    """Extract normalized, mirror-invariant hand/face/body features for a sign window.

    `frames` is a chronological sequence of `(timestamp_ms, hands, face, upper_body, valid)`.
    Missing face or pose observations never crash or produce non-finite outputs.
    """
    if not frames or not isfinite(aspect) or aspect <= 0:
        return None
    if start_ms is None:
        start_ms = frames[0][0]
    if end_ms is None:
        end_ms = frames[-1][0]
    if end_ms <= start_ms:
        return None

    window = [row for row in frames if start_ms <= row[0] <= end_ms]
    if len(window) < 5:
        return None
    valid_hand_rows = [(ts, hands) for ts, hands, _, _, valid in window if valid and hands]
    hand_coverage = len(valid_hand_rows) / len(window)
    if len(valid_hand_rows) < 5 or hand_coverage < 0.45:
        return None

    associated = dict(associate_hands(valid_hand_rows, aspect))
    if not associated:
        return None

    # Build aligned per-slot sequences across the window.
    by_slot: dict[int, list[_HandSample]] = {1: [], 2: []}
    frame_samples: list[tuple[int, dict[int, _HandSample], FaceLandmarks | FaceAnchors | None, UpperBodyLandmarks | None]] = []
    for ts, _, face, body, valid in window:
        if not valid:
            continue
        hands = associated.get(ts, ())
        slot_map: dict[int, _HandSample] = {}
        for h in hands:
            s = _sample_hand(ts, h, aspect)
            if s is not None:
                slot_map[h.track_id] = s
                by_slot[h.track_id].append(s)
        if slot_map:
            frame_samples.append((ts, slot_map, face, body))

    eligible_slots = {tid: lst for tid, lst in by_slot.items() if len(lst) >= 4}
    if not eligible_slots:
        return None

    # Identify active hand by palm excursion + elevation (smaller y = higher in frame).
    def _slot_activity(lst: list[_HandSample]) -> float:
        palms = np.array([s.palm for s in lst])
        scale = max(float(np.median([s.scale for s in lst])), MIN_PALM_SCALE)
        exc = float(np.linalg.norm(np.quantile(palms, 0.9, axis=0) - np.quantile(palms, 0.1, axis=0)) / scale)
        elev = float(-np.quantile(palms[:, 1], 0.1) / scale)
        return exc + 0.15 * elev

    active_tid = max(sorted(eligible_slots), key=lambda tid: _slot_activity(eligible_slots[tid]))
    active_list = eligible_slots[active_tid]
    other_tids = [tid for tid in eligible_slots if tid != active_tid]
    other_tid = other_tids[0] if other_tids else None
    hand_count = len(eligible_slots)

    # --- Channel 1: Hand shape, motion, and two-hand interaction ---
    a_times = np.array([s.ts for s in active_list], dtype=float)
    a_palms = np.array([s.palm for s in active_list], dtype=float)
    a_scales = np.array([s.scale for s in active_list], dtype=float)
    med_scale = max(float(np.median(a_scales)), MIN_PALM_SCALE)
    a_thirds = _thirds_indices(a_times, start_ms, end_ms)

    a_open = np.array([s.openness for s in active_list], dtype=float)
    a_thumb = np.array([s.thumb_ext for s in active_list], dtype=float)
    a_spread = np.array([s.tip_spread for s in active_list], dtype=float)
    a_pvert = np.array([s.palm_vert for s in active_list], dtype=float)
    a_phoriz = np.array([s.palm_horiz_abs for s in active_list], dtype=float)

    norm_palms = a_palms / med_scale
    p_thirds = [np.median(norm_palms[m], axis=0) for m in a_thirds]
    excursion_palm = float(np.linalg.norm(np.quantile(norm_palms, 0.9, axis=0) - np.quantile(norm_palms, 0.1, axis=0)))
    net_disp = p_thirds[2] - p_thirds[0]
    net_dy_palm = float(net_disp[1])
    net_dx_abs_palm = float(abs(net_disp[0]))
    min_y_palm = float(np.quantile(norm_palms[:, 1], 0.05))
    peak_rise_palm = float(max(0.0, p_thirds[0][1] - min_y_palm))
    end_drop_palm = float(max(0.0, p_thirds[2][1] - min_y_palm))

    dt = np.diff(a_times)
    connected = (dt > 0) & (dt <= _MAX_PAIR_GAP_MS)
    step_dists = np.linalg.norm(np.diff(norm_palms, axis=0), axis=1)
    path_len_palm = float(step_dists[connected].sum()) if connected.any() else float(np.linalg.norm(net_disp))
    straightness = float(np.linalg.norm(norm_palms[-1] - norm_palms[0]) / max(path_len_palm, 0.05))
    speeds = (step_dists[connected] * 1000.0 / dt[connected]) if connected.any() else np.array([0.0])
    speed_med_palm = float(np.median(speeds))
    speed_p90_palm = float(np.quantile(speeds, 0.9))
    duration_ms = end_ms - start_ms
    duration_log = float(log(max(duration_ms, 100) / 1000.0))

    # Two-hand interactions across frames where both eligible slots are present
    paired_two = [(ts, slot_map[active_tid], slot_map[other_tid], body)
                  for ts, slot_map, _, body in frame_samples
                  if other_tid is not None and active_tid in slot_map and other_tid in slot_map]
    two_hand_coverage = len(paired_two) / len(frame_samples) if frame_samples else 0.0

    if len(paired_two) >= 3:
        two_frac = float(len(paired_two) / len(frame_samples))
        o_list = eligible_slots[other_tid]
        o_palms = np.array([s.palm for s in o_list], dtype=float)
        o_scale = max(float(np.median([s.scale for s in o_list])), MIN_PALM_SCALE)
        other_exc = float(np.linalg.norm(np.quantile(o_palms, 0.9, axis=0) - np.quantile(o_palms, 0.1, axis=0)) / o_scale)
        both_moving_ratio = float(min(excursion_palm, other_exc) / max(excursion_palm, other_exc, 0.1))

        t2_times = np.array([row[0] for row in paired_two], dtype=float)
        t2_thirds = _thirds_indices(t2_times, start_ms, end_ms)
        pair_scale = np.array([(a.scale + b.scale) / 2.0 for _, a, b, _ in paired_two], dtype=float)
        seps = np.array([min(6.0, float(np.linalg.norm(a.palm - b.palm) / s))
                         for (_, a, b, _), s in zip(paired_two, pair_scale, strict=True)], dtype=float)
        vert_gaps = np.array([min(6.0, float(abs(a.palm[1] - b.palm[1]) / s))
                              for (_, a, b, _), s in zip(paired_two, pair_scale, strict=True)], dtype=float)
        sep_p10 = float(np.quantile(seps, 0.1))
        sep_med = float(np.median(seps))
        sep_t0 = float(np.median(seps[t2_thirds[0]]))
        sep_t2 = float(np.median(seps[t2_thirds[2]]))
        hand_near_frac = float(np.mean(seps <= 1.8))
        vert_gap_med = float(np.median(vert_gaps))

        open_a_med = float(np.median([a.openness for _, a, _, _ in paired_two]))
        open_b_med = float(np.median([b.openness for _, _, b, _ in paired_two]))
        two_open_min = min(open_a_med, open_b_med)
        two_open_max = max(open_a_med, open_b_med)
        two_open_gap = two_open_max - two_open_min
        # Lower hand minus higher hand openness (strongly positive for HELP!).
        lower_minus_higher = []
        for _, a, b, _ in paired_two:
            if a.palm[1] > b.palm[1]:  # larger y = lower in frame
                lower_minus_higher.append(a.openness - b.openness)
            else:
                lower_minus_higher.append(b.openness - a.openness)
        lower_minus_higher_open = float(np.median(lower_minus_higher))

        # Motion synchrony between the two hands
        sync_vals = []
        for idx in range(len(paired_two) - 1):
            t_cur, a_cur, b_cur, _ = paired_two[idx]
            t_nxt, a_nxt, b_nxt, _ = paired_two[idx + 1]
            if 0 < t_nxt - t_cur <= _MAX_PAIR_GAP_MS:
                va = (a_nxt.palm - a_cur.palm) / pair_scale[idx]
                vb = (b_nxt.palm - b_cur.palm) / pair_scale[idx]
                na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                if na > 0.03 and nb > 0.03:
                    sync_vals.append(float(np.dot(va, vb) / (na * nb)))
        two_motion_sync = float(np.median(sync_vals)) if sync_vals else 0.0
    else:
        two_frac = 0.0
        both_moving_ratio = 0.0
        sep_p10 = sep_med = sep_t0 = sep_t2 = 4.0
        hand_near_frac = 0.0
        vert_gap_med = 2.0
        two_open_min = float(np.median(a_open))
        two_open_max = two_open_min
        two_open_gap = 0.0
        lower_minus_higher_open = 0.0
        two_motion_sync = 0.0

    hand_vec = np.array([
        float(np.median(a_open)),
        *(float(np.median(a_open[m])) for m in a_thirds),
        float(np.median(a_thumb)),
        float(np.median(a_spread)),
        float(np.median(a_pvert)),
        float(np.median(a_phoriz)),
        excursion_palm,
        net_dy_palm,
        net_dx_abs_palm,
        peak_rise_palm,
        end_drop_palm,
        min(40.0, path_len_palm),
        straightness,
        min(20.0, speed_med_palm),
        min(35.0, speed_p90_palm),
        duration_log,
        two_frac,
        both_moving_ratio,
        sep_p10,
        sep_med,
        sep_t0,
        sep_t2,
        hand_near_frac,
        vert_gap_med,
        two_open_min,
        two_open_max,
        two_open_gap,
        lower_minus_higher_open,
        two_motion_sync,
    ], dtype=float)

    named_extra: dict[str, float] = {
        name: float(val) for name, val in zip(HAND_FEATURE_NAMES, hand_vec, strict=True)
    }
    named_extra["open_p85"] = float(np.quantile(a_open, 0.85))
    named_extra["open_p15"] = float(np.quantile(a_open, 0.15))
    named_extra["tip_spread_p85"] = float(np.quantile(a_spread, 0.85))
    named_extra["sep_outward_delta"] = float(sep_t2 - sep_t0)
    a_isel = np.array([s.index_sel for s in active_list], dtype=float)
    a_fwd_z = np.array([s.index_fwd_z for s in active_list], dtype=float)
    a_pinky = np.array([s.pinky_ext for s in active_list], dtype=float)
    named_extra["index_sel_med"] = float(np.median(a_isel))
    named_extra["index_sel_p85"] = float(np.quantile(a_isel, 0.85))
    named_extra["index_only_frac"] = float(np.mean(a_isel > 0.35))
    named_extra["index_fwd_z_med"] = float(np.median(a_fwd_z))
    named_extra["index_fwd_z_p15"] = float(np.quantile(a_fwd_z, 0.15))
    named_extra["pinky_ext_med"] = float(np.median(a_pinky))
    named_extra["open_rise_delta"] = float(np.median(a_open[a_thirds[2]]) - np.median(a_open[a_thirds[0]]))
    named_extra["spread_rise_delta"] = float(np.median(a_spread[a_thirds[2]]) - np.median(a_spread[a_thirds[0]]))
    named_extra["index_fwd_z_delta"] = float(np.median(a_fwd_z[a_thirds[2]]) - np.median(a_fwd_z[a_thirds[0]]))
    named_extra["thumb_ext_t2_minus_t0"] = float(np.median(a_thumb[a_thirds[2]]) - np.median(a_thumb[a_thirds[0]]))
    named_extra["open_peak_phase"] = float(np.argmax(a_open) / max(1, len(a_open) - 1))

    # --- Channel 2: Face-aware spatial & temporal features ---
    face_rows = []
    for ts, slot_map, face, _ in frame_samples:
        if face is None:
            continue
        parsed = _face_axes(face, aspect)
        if parsed is None:
            continue
        axes, span, nose, chin, mouth_pts, forehead = parsed
        # Pick the hand nearest to the mouth/nose/chin so an idle hand never hides face interaction.
        best_sample = min(
            slot_map.values(),
            key=lambda s: min(
                float(np.linalg.norm(s.tip - nose)),
                float(np.linalg.norm(s.tip - chin)),
                *(float(np.linalg.norm(s.tip - mp)) for mp in mouth_pts),
            ),
        )
        d_chin = float(np.linalg.norm(best_sample.tip - chin) / span)
        d_mouth = min(float(np.linalg.norm(best_sample.tip - mp) / span) for mp in mouth_pts)
        d_nose = float(np.linalg.norm(best_sample.tip - nose) / span)
        d_forehead = float(np.linalg.norm(best_sample.tip - forehead) / span)
        rel_x, rel_y = axes @ (best_sample.tip - nose) / span
        chin_y = float((axes @ (chin - nose) / span)[1])
        face_rows.append((ts, d_chin, d_mouth, d_nose, d_forehead, abs(float(rel_x)), float(rel_y), chin_y))

    face_coverage = len(face_rows) / len(frame_samples) if frame_samples else 0.0
    face_vector = None
    if len(face_rows) >= 6 and face_coverage >= 0.55:
        f_times = np.array([r[0] for r in face_rows], dtype=np.int64)
        f_bins = np.minimum(2, np.maximum(0, (f_times - start_ms) * 3 // max(1, duration_ms)))
        if not require_phase_coverage or min(np.bincount(f_bins, minlength=3)) >= 2:
            f_thirds = _thirds_indices(f_times, start_ms, end_ms)
            arr = np.array([r[1:] for r in face_rows], dtype=float)
            # Compress distant rest positions with arcsinh while preserving fine resolution near face.
            d_chin_c = np.arcsinh(arr[:, 0])
            d_mouth_c = np.arcsinh(arr[:, 1])
            d_nose_c = np.arcsinh(arr[:, 2])
            d_fore_c = np.arcsinh(arr[:, 3])
            rel_x_c = np.arcsinh(arr[:, 4])
            rel_y_c = np.arcsinh(arr[:, 5])
            chin_phases = [float(np.median(d_chin_c[m])) for m in f_thirds]
            mouth_phases = [float(np.median(d_mouth_c[m])) for m in f_thirds]
            nose_phases = [float(np.median(d_nose_c[m])) for m in f_thirds]
            rely_phases = [float(np.median(rel_y_c[m])) for m in f_thirds]
            relx_phases = [float(np.median(rel_x_c[m])) for m in f_thirds]
            chin_outward = float(chin_phases[2] - min(chin_phases[0], chin_phases[1]))
            dwell_chin_mouth = float(np.mean(np.minimum(arr[:, 0], arr[:, 1]) <= 1.15))
            dwell_above_eyes = float(np.mean(arr[:, 5] <= -0.25))
            dwell_below_chin = float(np.mean(arr[:, 5] >= (arr[:, 6] + 0.65)))
            face_vector = np.array([
                float(np.quantile(d_chin_c, 0.1)), *chin_phases,
                float(np.quantile(d_mouth_c, 0.1)), *mouth_phases,
                float(np.quantile(d_nose_c, 0.1)), *nose_phases,
                float(np.quantile(d_fore_c, 0.1)),
                float(np.quantile(rel_y_c, 0.1)), *rely_phases,
                float(np.quantile(rel_x_c, 0.1)), relx_phases[1], relx_phases[2],
                chin_outward,
                dwell_chin_mouth,
                dwell_above_eyes,
                dwell_below_chin,
            ], dtype=float)
            chin_q10 = float(np.quantile(d_chin_c, 0.1))
            mouth_q10 = float(np.quantile(d_mouth_c, 0.1))
            rely_q10 = float(np.quantile(rel_y_c, 0.1))
            rely_q90 = float(np.quantile(rel_y_c, 0.9))
            half = max(1, len(d_chin_c) // 2)
            named_extra.update({
                name: float(val) for name, val in zip(FACE_FEATURE_NAMES, face_vector, strict=True)
            })
            named_extra.update({
                "chin_p50": float(np.median(d_chin_c)),
                "mouth_p50": float(np.median(d_mouth_c)),
                "mouth_chin_min": min(chin_q10, mouth_q10),
                "chin_approach_rise": float(chin_phases[0] - chin_q10),
                "chin_exit_away": float(max(chin_phases[1], chin_phases[2]) - chin_q10),
                "chin_end_vs_peak": float(chin_phases[2] - chin_q10),
                "mouth_exit_away": float(max(mouth_phases[1], mouth_phases[2]) - mouth_q10),
                "tip_y_rel_nose_p50": float(np.median(rel_y_c)),
                "tip_y_rel_nose_p90": rely_q90,
                "tip_y_rel_nose_span": float(rely_q90 - rely_q10),
                "tip_x_abs_nose_p50": float(np.median(rel_x_c)),
                "dwell_face_upper": float(np.mean(arr[:, 3] <= 1.25)),
                "face_side_dwell": float(np.mean((arr[:, 4] >= 0.45) & (arr[:, 4] <= 2.20) & (arr[:, 5] >= -0.45) & (arr[:, 5] <= 1.20))),
                "face_away_half_delta": float(np.mean(d_chin_c[half:]) - np.mean(d_chin_c[:half])),
            })

    # --- Channel 3: Upper-body, chest, shoulder, and elbow features ---
    body_rows = []
    chest_frames = 0
    elbow_vals = []
    both_above_waist = []

    for ts, slot_map, _, body in frame_samples:
        if body is None or active_tid not in slot_map:
            continue
        a_sample = slot_map[active_tid]
        ref = body.reference
        px, py = ref.project((float(a_sample.palm[0]), float(a_sample.palm[1])))
        wx, wy = ref.project((float(a_sample.wrist[0]), float(a_sample.wrist[1])))
        l_sh = ref.project((body.left_shoulder[0], aspect * body.left_shoulder[1]))
        r_sh = ref.project((body.right_shoulder[0], aspect * body.right_shoulder[1]))
        sh_dist = min(hypot(px - l_sh[0], py - l_sh[1]), hypot(px - r_sh[0], py - r_sh[1]))
        sh_mid_dist = hypot(px, py)
        chest_pt = ref.chest if ref.chest is not None else (0.0, CHEST_SHOULDER_OFFSET)
        chest_frames += 1
        palm_chest = hypot(px - chest_pt[0], py - chest_pt[1])
        wrist_chest = hypot(wx - chest_pt[0], wy - chest_pt[1])
        body_rows.append((ts, px, py, sh_dist, sh_mid_dist, palm_chest, wrist_chest))

        if body.left_elbow is not None:
            elbow_vals.append(ref.project((body.left_elbow[0], aspect * body.left_elbow[1]))[1])
        if body.right_elbow is not None:
            elbow_vals.append(ref.project((body.right_elbow[0], aspect * body.right_elbow[1]))[1])

        if other_tid is not None and other_tid in slot_map:
            o_sample = slot_map[other_tid]
            _, oy = ref.project((float(o_sample.palm[0]), float(o_sample.palm[1])))
            both_above_waist.append(float(py <= 0.85 and oy <= 0.85))

    body_coverage = len(body_rows) / len(frame_samples) if frame_samples else 0.0
    chest_coverage = chest_frames / len(frame_samples) if frame_samples else 0.0
    elbows_coverage = len(elbow_vals) / max(1, 2 * len(frame_samples))
    body_vector = None

    if len(body_rows) >= 6 and body_coverage >= 0.55:
        b_times = np.array([r[0] for r in body_rows], dtype=np.int64)
        b_bins = np.minimum(2, np.maximum(0, (b_times - start_ms) * 3 // max(1, duration_ms)))
        if not require_phase_coverage or min(np.bincount(b_bins, minlength=3)) >= 2:
            b_thirds = _thirds_indices(b_times, start_ms, end_ms)
            b_arr = np.array([r[1:] for r in body_rows], dtype=float)
            px_arr, py_arr = b_arr[:, 0], b_arr[:, 1]
            abs_px = np.abs(px_arr)
            sh_dists = b_arr[:, 2]
            sh_mid_dists = b_arr[:, 3]
            p_chest = b_arr[:, 4]
            w_chest = b_arr[:, 5]

            py_phases = [float(np.median(py_arr[m])) for m in b_thirds]
            chest_phases = [float(np.median(p_chest[m])) for m in b_thirds]
            torso_exc = float(np.linalg.norm(
                np.quantile(b_arr[:, :2], 0.9, axis=0) - np.quantile(b_arr[:, :2], 0.1, axis=0)
            ))
            torso_disp_y = py_phases[2] - py_phases[0]
            torso_disp_abs_x = float(np.median(abs_px[b_thirds[2]]) - np.median(abs_px[b_thirds[0]]))
            b_dt = np.diff(b_times)
            b_conn = (b_dt > 0) & (b_dt <= _MAX_PAIR_GAP_MS)
            b_step = np.linalg.norm(np.diff(b_arr[:, :2], axis=0), axis=1)
            torso_speed = float(np.median(b_step[b_conn] * 1000.0 / b_dt[b_conn])) if b_conn.any() else 0.0

            # Measure circular/turning motion when hand path covers measurable extent near chest.
            chest_turns_abs = 0.0
            chest_circular = 0.0
            if b_conn.all() and len(b_times) >= 8:
                pts_2d = b_arr[:, :2]
                diam = float(np.linalg.norm(np.ptp(pts_2d, axis=0)))
                center_2d = (pts_2d.min(axis=0) + pts_2d.max(axis=0)) / 2.0
                radial = pts_2d - center_2d
                if diam >= 0.10 and float(np.min(np.linalg.norm(radial, axis=1))) >= 0.025:
                    a, b = radial[:-1], radial[1:]
                    angles = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
                    turns = abs(float(angles.sum() / tau))
                    closure = float(np.linalg.norm(pts_2d[0] - pts_2d[-1]) / diam)
                    chest_turns_abs = min(3.0, turns)
                    chest_circular = float(max(0.0, min(1.0, turns)) * max(0.0, 1.0 - closure))

            elbow_y_min = float(np.quantile(elbow_vals, 0.1)) if elbow_vals else 0.75

            body_vector = np.array([
                float(np.quantile(py_arr, 0.1)),
                float(np.median(py_arr)),
                *py_phases,
                float(np.quantile(abs_px, 0.1)),
                float(np.median(abs_px)),
                float(np.quantile(sh_dists, 0.1)),
                float(np.quantile(sh_mid_dists, 0.1)),
                float(np.quantile(p_chest, 0.1)),
                float(np.median(p_chest)),
                *chest_phases,
                float(np.quantile(w_chest, 0.1)),
                float(np.mean(p_chest <= 0.55)),
                float(np.mean(py_arr <= -0.25)),
                min(4.0, torso_exc),
                torso_disp_y,
                torso_disp_abs_x,
                min(6.0, torso_speed),
                chest_turns_abs,
                chest_circular,
                elbow_y_min,
            ], dtype=float)
            py_q10 = float(np.quantile(py_arr, 0.1))
            py_q90 = float(np.quantile(py_arr, 0.9))
            named_extra.update({
                name: float(val) for name, val in zip(BODY_FEATURE_NAMES, body_vector, strict=True)
            })
            named_extra.update({
                "palm_torso_y_p90": py_q90,
                "torso_vert_span": float(py_q90 - py_q10),
                "palm_shoulder_mid_dist_p50": float(np.median(sh_mid_dists)),
                "chest_leave_delta": float(np.quantile(p_chest, 0.85) - np.quantile(p_chest, 0.10)),
                "chest_vs_sh_advantage": float(np.quantile(sh_mid_dists, 0.15) - np.quantile(p_chest, 0.15)),
                "dwell_upper_torso": float(np.mean(py_arr <= 0.10)),
            })

    # Determine active_hand_count (ignore stationary below-waist OR far-away idle off-hands).
    active_hand_count = hand_count
    if hand_count == 2:
        low_waist = bool(both_above_waist) and float(np.mean(both_above_waist)) < 0.25 and both_moving_ratio < 0.35
        idle_distant = (len(paired_two) >= 3 and other_exc < 0.45 and both_moving_ratio < 0.30
                        and hand_near_frac < 0.15 and sep_p10 > 2.0)
        too_brief_pair = len(paired_two) < 3
        if low_waist or idle_distant or too_brief_pair:
            active_hand_count = 1

    if not np.isfinite(hand_vec).all():
        return None
    if face_vector is not None and not np.isfinite(face_vector).all():
        face_vector = None
    if body_vector is not None and not np.isfinite(body_vector).all():
        body_vector = None

    named_extra = {k: float(v) for k, v in named_extra.items() if isfinite(float(v))}
    return BodyAwareFeatures(
        start_ms=start_ms,
        end_ms=end_ms,
        duration_ms=duration_ms,
        hand_count=hand_count,
        active_hand_count=active_hand_count,
        frames=len(window),
        hand_coverage=float(hand_coverage),
        face_coverage=float(face_coverage),
        body_coverage=float(body_coverage),
        chest_coverage=float(chest_coverage),
        two_hand_coverage=float(two_hand_coverage),
        elbows_coverage=float(elbows_coverage),
        hand_vector=hand_vec,
        face_vector=face_vector,
        body_vector=body_vector,
        named_features=named_extra,
    )

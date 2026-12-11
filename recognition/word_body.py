"""Diagnostic hand trajectories relative to observed shoulders and an optional upper-torso proxy."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import dist, tau

import numpy as np

from hand_tracking.body import BodyReference, Point
from hand_tracking.landmarks import TrackedHand
from recognition.word_temporal import PALM_POINTS, associate_hands


MAX_STEP_MS = 180
CHEST_RADIUS = .5  # shoulder spans in the image plane


@dataclass(frozen=True, slots=True)
class BodyHand:
    track_id: int
    wrist: Point
    palm: Point
    chest: Point | None
    detector_id: int


def body_positions(hands: tuple[TrackedHand, ...], body: BodyReference | None, aspect: float,
                   *, detector_ids=None) -> tuple[BodyHand, ...]:
    if body is None:
        return ()
    result = []
    for hand in hands:
        marks = hand.observation.landmarks
        wrist = body.project((marks[0].x, aspect * marks[0].y))
        palm = body.project((sum(marks[i].x for i in PALM_POINTS) / len(PALM_POINTS),
                             aspect * sum(marks[i].y for i in PALM_POINTS) / len(PALM_POINTS)))
        detector_id = detector_ids[id(hand.observation)] if detector_ids is not None else hand.track_id
        result.append(BodyHand(hand.track_id, wrist, palm, body.chest, detector_id))
    return tuple(result)


def _winding(times, palms, start, end, continuous):
    """Measure net turns only on a continuous path with observable extent and radius."""
    if not continuous:
        return None
    bins = np.minimum(11, (times - start) * 12 // (end - start))
    if len(np.unique(bins)) != 12:
        return None
    points = np.array([np.median(palms[bins == i], axis=0) for i in range(12)])
    diameter = np.linalg.norm(np.ptp(points, axis=0))
    radial = points - (points.min(axis=0) + points.max(axis=0)) / 2
    if diameter < .10 or np.min(np.linalg.norm(radial, axis=1)) < .025:
        return None
    a, b = radial[:-1], radial[1:]
    angle = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
    turns = float(angle.sum() / tau)
    closure = float(np.linalg.norm(points[0] - points[-1]) / diameter)
    return {"signed_turns": turns, "closure_ratio": closure, "near_closed_turn": abs(turns) >= .75 and closure <= .45}


def _track_summary(samples, start, end):
    times = np.array([ts for _, ts, _ in samples])
    phases = np.minimum(2, (times - start) * 3 // (end - start))
    dt = np.diff(times)
    connected = ((dt <= MAX_STEP_MS) & (np.diff([idx for idx, _, _ in samples]) == 1)
                 & (np.diff([h.detector_id for _, _, h in samples]) == 0))
    observed_ms = int(dt[connected].sum())
    if (len(times) < 6 or observed_ms < .65 * (end - start)
            or min(np.bincount(phases, minlength=3)) < 2):
        return None
    palms = np.array([h.palm for _, _, h in samples])
    wrists = np.array([h.wrist for _, _, h in samples])
    first, last = (np.median(palms[phases == i], axis=0) for i in (0, 2))
    chest = np.array([dist(h.palm, h.chest) if h.chest is not None else np.nan for _, _, h in samples])
    at_chest = connected & np.isfinite(chest[:-1]) & np.isfinite(chest[1:])
    chest_ms = int(dt[at_chest].sum())
    near_ms = int(dt[at_chest & (chest[:-1] <= CHEST_RADIUS) & (chest[1:] <= CHEST_RADIUS)].sum())
    chest_summary = None
    if chest_ms >= .65 * (end - start):
        chest_summary = {"palm_distance_p10": float(np.nanquantile(chest, .1)),
                         "wrist_distance_p10": float(np.quantile(
                             [dist(h.wrist, h.chest) for _, _, h in samples if h.chest is not None], .1)),
                         "near_ms": near_ms, "observed_ms": chest_ms, "near_fraction": near_ms / chest_ms}
    # Require two consecutive observations close to the actual end for an endpoint.
    # A last-third median alone can describe a hand which has already disappeared.
    terminal = times >= end - min(MAX_STEP_MS, (end - start) / 6)
    endpoint = np.median(palms[terminal], axis=0).tolist() if np.any(terminal[:-1] & connected) else None
    return {"track_id": samples[0][2].track_id, "detector_ids": sorted({h.detector_id for _, _, h in samples}),
            "observed_ms": observed_ms, "palm_y_p10": float(np.quantile(palms[:, 1], .1)),
            "palm_shoulder_distance_p10": float(np.quantile(np.linalg.norm(palms, axis=1), .1)),
            "wrist_shoulder_distance_p10": float(np.quantile(np.linalg.norm(wrists, axis=1), .1)),
            "palm_displacement_xy": (last - first).tolist(), "terminal_palm_xy": endpoint,
            "palm_excursion": float(np.linalg.norm(np.quantile(palms, .9, axis=0) - np.quantile(palms, .1, axis=0))),
            "chest": chest_summary, "winding": _winding(times, palms, start, end, connected.all())}


def body_window(rows, start_ms, end_ms):
    """Keep each sufficiently observed hand separate and break motion evidence at raw ID changes."""
    tracks = defaultdict(list)
    final_pairs = defaultdict(list)
    for index, (ts, hands) in enumerate(rows):
        if start_ms <= ts <= end_ms:
            for hand in hands:
                tracks[hand.track_id].append((index, ts, hand))
            if len(hands) == 2 and ts >= end_ms - min(MAX_STEP_MS, (end_ms - start_ms) / 6):
                ids = tuple(sorted(h.track_id for h in hands))
                raw_ids = tuple(h.detector_id for h in sorted(hands, key=lambda h: h.track_id))
                final_pairs[ids].append((index, ts, dist(hands[0].palm, hands[1].palm), raw_ids))
    retained = []
    if end_ms > start_ms:
        retained = [s for key in sorted(tracks) if (s := _track_summary(tracks[key], start_ms, end_ms)) is not None]
    # Keep both descriptors. Use the more mobile hand only for per-video comparisons.
    active = max(retained, key=lambda s: s["palm_excursion"]) if retained else None
    pair = final_pairs.get(tuple(s["track_id"] for s in retained), ())
    paired_end = any(b[0] == a[0] + 1 and b[1] - a[1] <= MAX_STEP_MS and b[3] == a[3] for a, b in zip(pair, pair[1:]))
    return {"status": "available" if retained else "insufficient_coverage" if tracks else "no_paired_hands",
            "tracks": retained, "active_id": active["track_id"] if active else None,
            "final_palm_separation": float(np.median([p[2] for p in pair])) if paired_end else None}


def associated_body_window(frames, start_ms, end_ms, aspect):
    """Use v5's hand slots within this window. Preserve raw ID breaks when measuring motion."""
    frames = [(t, hands, b) for t, hands, b in frames if start_ms <= t <= end_ms]
    slots = dict(associate_hands([(t, hands) for t, hands, _ in frames if hands], aspect))
    rows = []
    for t, hands, body in frames:
        # associate_hands retains the original observation while assigning a temporary slot ID.
        detector_ids = {id(hand.observation): hand.track_id for hand in hands}
        rows.append((t, body_positions(slots.get(t, ()), body, aspect, detector_ids=detector_ids)))
    return body_window(rows, start_ms, end_ms)


class LiveBodyTrace:
    """Follow the window already scored by v5, including its release dwell."""

    def __init__(self):
        self.rows = deque()

    def update(self, time_ms, hands, body, aspect, clip):
        positions = body_positions(hands, body, aspect)
        self.rows.append((time_ms, hands, body))
        while time_ms - self.rows[0][0] > 7_000:
            self.rows.popleft()
        summary = associated_body_window(self.rows, clip.start_ms, clip.end_ms, aspect) if clip is not None else None
        return positions, summary

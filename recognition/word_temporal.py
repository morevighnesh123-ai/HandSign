"""Hand continuity and return-to-rest detection for the temporal word model."""

from collections import Counter, defaultdict
from itertools import permutations

import numpy as np

from hand_features.geometry import FINGERTIP_IDS
from hand_tracking.landmarks import TrackedHand


PALM_POINTS = (0, 5, 9, 13, 17)
MIN_PALM_SCALE = 0.015
MAX_TRACK_GAP_MS = 440

type RecordingFrame = tuple[int, tuple[TrackedHand, ...]]
type Palm = tuple[np.ndarray, float]


def _palm(hand: TrackedHand, aspect: float) -> Palm:
    points = hand.observation.landmarks
    xy = np.asarray([(points[index].x, aspect * points[index].y) for index in PALM_POINTS])
    scale = float((np.linalg.norm(xy[2] - xy[0]) + np.linalg.norm(xy[4] - xy[1])) / 2)
    return xy.mean(axis=0), scale


def associate_hands(rows: list[RecordingFrame], aspect: float) -> list[RecordingFrame]:
    """Reconcile detector ID changes within an isolated window and keep hands distinct."""
    votes = defaultdict(Counter)
    observations = []
    for timestamp, hands in rows:
        visible = []
        for hand in hands:
            center, scale = _palm(hand, aspect)
            if scale < MIN_PALM_SCALE:
                continue
            label = hand.observation.handedness
            score = hand.observation.handedness_confidence or 0.0
            if label in ("Left", "Right") and score >= 0.65:
                votes[hand.track_id][label] += score
            visible.append((hand, center))
        if visible:
            observations.append((timestamp, visible))

    sides = {}
    for track_id, counts in votes.items():
        label, support = counts.most_common(1)[0]
        if support >= 0.72 * counts.total():
            sides[track_id] = 0 if label == "Left" else 1

    last = {}
    result = []
    for timestamp, visible in observations:
        def cost(slots: tuple[int, ...]) -> float:
            total = 0.0
            for slot, (hand, center) in zip(slots, visible, strict=True):
                if slot in last:
                    time, track_id, previous = last[slot]
                    # Long observed occlusions weaken the location evidence.
                    total += min(0.23 if timestamp - time > 180 else 0.35, float(np.linalg.norm(center - previous)))
                    if track_id == hand.track_id:
                        total -= 0.30
                else:
                    total += 0.09
                if hand.track_id in sides and sides[hand.track_id] != slot:
                    total += 0.24
            return total

        slots = min(permutations(range(2), len(visible)), key=cost)
        repaired = []
        for slot, (hand, center) in zip(slots, visible, strict=True):
            repaired.append(TrackedHand(slot + 1, hand.observation))
            last[slot] = timestamp, hand.track_id, center
        result.append((timestamp, tuple(repaired)))
    return result


def _displacement(reference: tuple[Palm, ...], current: tuple[Palm, ...]) -> float | None:
    if len(reference) != len(current):
        return None
    return min(max(float(np.linalg.norm(a - b)) / scale for (a, scale), (b, _) in zip(reference, order, strict=True))
               for order in permutations(current))


class RestBoundary:
    """Detect a return to the observed initial rest position after a hand excursion."""

    def __init__(
        self,
        *,
        track_height: bool = False,
        require_settled: bool = False,
        body_aware: bool = False,
        complete_on_all_lowered: bool = False,
    ) -> None:
        self._reference: tuple[Palm, ...] = ()
        self._anchored = False
        self._anchor_since = 0
        self._away_since: int | None = None
        self._departed = False
        self._returned_since: int | None = None
        self._complete_on_all_lowered = complete_on_all_lowered
        self.height = (
            LoweringBoundary(
                require_settled=require_settled,
                body_aware=body_aware,
                complete_on_all_lowered=complete_on_all_lowered,
            )
            if track_height
            else None
        )
        self.boundary = "returned_to_rest"

    def pause(self) -> None:
        if not self._anchored:
            self._reference = ()
        self._away_since = self._returned_since = None
        if self.height is not None:
            self.height.pause()

    def update(
        self,
        time_ms: int,
        hands: tuple[TrackedHand, ...],
        aspect: float,
        *,
        allow_completion: bool = True,
    ) -> bool:
        palms = tuple(_palm(hand, aspect) for hand in hands)
        if not palms or any(scale < MIN_PALM_SCALE for _, scale in palms):
            self.pause()
            return False
        if self.height is not None:
            height_done = self.height.update(time_ms, palms, aspect=aspect)
            if height_done and allow_completion:
                self.boundary = "lowered_to_rest"
                return True
        if self._complete_on_all_lowered:
            # Continuous live sessions complete strictly when hands lower or clear out of view,
            # preventing premature chest-height "returned_to_rest" cuts mid-gesture.
            self._returned_since = None
            return False
        distance = _displacement(self._reference, palms)
        if not self._anchored:
            if distance is None or distance > 0.70:
                self._reference, self._anchor_since = palms, time_ms
            elif time_ms - self._anchor_since >= 120:
                self._anchored = True
            return False

        if distance is not None and distance >= 2.0:
            if self._away_since is None:
                self._away_since = time_ms
            self._departed |= time_ms - self._away_since >= 80
        else:
            self._away_since = None
        if not self._departed or distance is None or distance > 0.80:
            self._returned_since = None
            return False
        if self._returned_since is None:
            self._returned_since = time_ms
        return time_ms - self._returned_since >= 280


class LoweringBoundary:
    """Track the highest visible palm even as the other hand enters or leaves."""

    def __init__(
        self,
        *,
        require_settled: bool = False,
        body_aware: bool = False,
        complete_on_all_lowered: bool = False,
    ) -> None:
        self._require_settled = require_settled
        self._body_aware = body_aware
        self._complete_on_all_lowered = complete_on_all_lowered
        self._start: Palm | None = None
        self._highest_y: float | None = None
        self._max_hands = 0
        self._lifted_since: int | None = None
        self._returned_since: int | None = None
        self._return_anchor: tuple[np.ndarray, float] | None = None
        self._lifted = False
        self.lowered = False

    def pause(self) -> None:
        self._lifted_since = self._returned_since = None
        self._return_anchor = None

    def update(self, time_ms: int, palms: tuple[Palm, ...], *, aspect: float = 0.75) -> bool:
        center, scale = min(palms, key=lambda palm: palm[0][1])
        if self._start is None:
            self._start = center, scale
        y = float(center[1])
        self._highest_y = y if self._highest_y is None else min(self._highest_y, y)
        self._max_hands = max(self._max_hands, len(palms))
        anchor, unit = self._start
        self.lowered = y - self._highest_y >= (1.6 if self._body_aware else 2.0) * unit
        if self._complete_on_all_lowered:
            # In continuous live mode, require every currently visible hand to drop clearly below peak
            # AND into lower frame rest, without requiring the original peak hand count to remain visible
            # (so lowering 2->1->0 hands still completes reliably).
            norm_y = y / max(0.2, aspect)
            anchor_norm_y = float(anchor[1]) / max(0.2, aspect)
            lift = (anchor[1] - y) / unit
            started_in_signing = anchor_norm_y <= 0.62
            if lift >= 1.3 or started_in_signing:
                if self._lifted_since is None:
                    self._lifted_since = time_ms
                self._lifted |= (time_ms - self._lifted_since >= 90) or started_in_signing
            else:
                self._lifted_since = None
            all_lowered = self.lowered and norm_y >= 0.66 and (y - anchor[1]) / unit >= -0.9
            if not self._lifted or not all_lowered:
                self._returned_since = None
                self._return_anchor = None
                return False
            if self._return_anchor is None or float(np.linalg.norm(center - self._return_anchor[0])) / unit > 0.35:
                self._return_anchor = (center, unit)
                self._returned_since = time_ms
                return False
            return time_ms - self._returned_since >= 160

        lift = (anchor[1] - y) / unit
        min_lift = 1.8 if self._body_aware else 4.0
        min_lift_ms = 90 if self._body_aware else 120
        if lift >= min_lift:
            if self._lifted_since is None:
                self._lifted_since = time_ms
            self._lifted |= time_ms - self._lifted_since >= min_lift_ms
        else:
            self._lifted_since = None
        # A disappearing active hand can leave just the resting support hand in view.
        # Require the full observed hand count during the return dwell.
        if not self._lifted or lift > (1.2 if self._body_aware else 1.0) or len(palms) != self._max_hands:
            self._returned_since = None
            self._return_anchor = None
            return False
        if self._require_settled:
            if self._return_anchor is None or float(np.linalg.norm(center - self._return_anchor[0])) / unit > 0.35:
                self._return_anchor = (center, unit)
                self._returned_since = time_ms
                return False
        elif self._returned_since is None:
            self._returned_since = time_ms
        return time_ms - self._returned_since >= (160 if self._body_aware else 240)


class EndPoseHold:
    """A small movement between two observed holds, with the same hands in view."""

    def __init__(self) -> None:
        self._ids = ()
        self._quiet = self._origin = None
        self._since = 0
        self._away_since = None
        self._moved = False
        self._finished = False

    def pause(self) -> None:
        # Preserve the one-proposal limit across interruptions within this sign.
        self._ids = ()
        self._quiet = self._origin = None
        self._away_since = None
        self._moved = False

    def update(self, time_ms: int, hands: tuple[TrackedHand, ...], aspect: float) -> bool:
        if self._finished:
            return False
        ordered = sorted(hands, key=lambda h: h.track_id)
        ids = tuple(h.track_id for h in ordered)
        sizes = np.array([_palm(h, aspect)[1] for h in ordered])
        if not ids or np.any(sizes < MIN_PALM_SCALE):
            self.pause()
            return False
        # Require most observed points on one hand to move. A noisy fingertip or
        # a still support hand alone cannot establish completion.
        poses = np.array([[(h.observation.landmarks[i].x, aspect * h.observation.landmarks[i].y)
                           for i in (0, *FINGERTIP_IDS)] for h in ordered])
        if ids != self._ids:
            self.pause()
            self._ids = ids

        def displacement(reference):
            points, scales = reference
            return float(np.max(np.median(np.linalg.norm(poses - points, axis=2), axis=1) / scales))

        if self._quiet is None or displacement(self._quiet) > 0.14:
            self._quiet, self._since = (poses, sizes), time_ms
        if self._origin is None:
            if time_ms - self._since >= 240:
                self._origin = self._quiet
            return False
        distance = displacement(self._origin)
        if distance >= 2.0:
            # The ordinary return/release detector handles large excursions. A
            # held position halfway up a greeting is unsafe as an extra endpoint.
            self._finished = True
            return False
        if distance >= 0.35:
            if self._away_since is None:
                self._away_since = time_ms
            if not self._moved and time_ms - self._away_since >= 100:
                self._moved = True
                self._quiet, self._since = (poses, sizes), time_ms
        else:
            self._away_since = None
        self._finished = self._moved and time_ms - self._since >= 500
        return self._finished


class BodyEndPoseHold:
    """Detect a steady terminal hold after motion without failing on entry movement or brief hand flickers."""

    def __init__(self, *, min_duration_ms: int = 560, min_excursion_palms: float = 0.32,
                 hold_ms: int = 400, settle_tolerance: float = 0.16) -> None:
        self._min_duration_ms = min_duration_ms
        self._min_excursion = min_excursion_palms
        self._hold_ms = hold_ms
        self._settle_tolerance = settle_tolerance
        self._first_ms: int | None = None
        self._bounds: dict[int, tuple[np.ndarray, np.ndarray, list[float]]] = {}
        self._moved_since: int | None = None
        self._moved = False
        self._hold_ids: tuple[int, ...] = ()
        self._hold_ref: tuple[np.ndarray, np.ndarray] | None = None
        self._hold_since = 0
        self._latched_hold = False

    def pause(self) -> None:
        self._hold_ids = ()
        self._hold_ref = None
        self._latched_hold = False

    def update(self, time_ms: int, hands: tuple[TrackedHand, ...], aspect: float) -> bool:
        ordered = sorted(hands, key=lambda h: h.track_id)
        if not ordered:
            self.pause()
            return False
        palms_and_scales = [_palm(h, aspect) for h in ordered]
        if any(scale < MIN_PALM_SCALE for _, scale in palms_and_scales):
            self.pause()
            return False
        if self._first_ms is None:
            self._first_ms = time_ms

        # Track cumulative spatial bounding excursion across any seen track IDs
        # so starting mid-motion or a brief 1-hand drop never erases motion progress.
        max_excursion = 0.0
        for h, (palm_xy, scale) in zip(ordered, palms_and_scales, strict=True):
            # Track by handedness bucket when confident so track ID reassignments keep continuity.
            key = (0 if h.observation.handedness == "Left" and (h.observation.handedness_confidence or 0.0) >= 0.65
                   else 1 if h.observation.handedness == "Right" and (h.observation.handedness_confidence or 0.0) >= 0.65
                   else 10 + h.track_id)
            if key not in self._bounds:
                self._bounds[key] = (palm_xy.copy(), palm_xy.copy(), [scale])
            else:
                lo, hi, scales = self._bounds[key]
                np.minimum(lo, palm_xy, out=lo)
                np.maximum(hi, palm_xy, out=hi)
                scales.append(scale)
            lo, hi, scales = self._bounds[key]
            med_scale = float(np.median(scales))
            max_excursion = max(max_excursion, float(np.linalg.norm(hi - lo) / max(med_scale, MIN_PALM_SCALE)))

        if max_excursion >= self._min_excursion:
            if self._moved_since is None:
                self._moved_since = time_ms
            if time_ms - self._moved_since >= 100:
                self._moved = True

        ids = tuple(h.track_id for h in ordered)
        sizes = np.array([scale for _, scale in palms_and_scales])
        poses = np.array([[(h.observation.landmarks[i].x, aspect * h.observation.landmarks[i].y)
                           for i in (0, *FINGERTIP_IDS)] for h in ordered])

        if ids != self._hold_ids or self._hold_ref is None:
            self._hold_ids = ids
            self._hold_ref = (poses, sizes)
            self._hold_since = time_ms
            self._latched_hold = False
            return False

        ref_poses, ref_sizes = self._hold_ref
        disp = float(np.max(np.median(np.linalg.norm(poses - ref_poses, axis=2), axis=1) / ref_sizes))
        if disp > self._settle_tolerance:
            self._hold_ref = (poses, sizes)
            self._hold_since = time_ms
            self._latched_hold = False
            return False

        if (not self._latched_hold and self._moved
                and time_ms - self._first_ms >= self._min_duration_ms
                and time_ms - self._hold_since >= self._hold_ms):
            self._latched_hold = True
            return True
        return False


def pose_and_path_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Compare wrist-relative shape and whole-hand motion on shared observed samples."""
    left_seen, right_seen = left[..., 0] == 1, right[..., 0] == 1
    shared = left_seen & right_seen
    if shared.sum() < 8:
        return float("inf")
    x = left[..., 1:].reshape(*left.shape[:2], -1, 2)
    y = right[..., 1:].reshape(*right.shape[:2], -1, 2)
    left_wrist, right_wrist = x[..., :1, :], y[..., :1, :]
    path_error = (left_wrist - right_wrist) ** 2
    pose_error = ((x - left_wrist) - (y - right_wrist)) ** 2
    edges = shared.copy()
    edges[:, 4:-4] = False
    endpoints = np.sqrt(pose_error[edges].mean()) if edges.any() else 0.0
    return float(0.35 * np.sqrt(path_error[shared].mean()) + np.sqrt(pose_error[shared].mean())
                 + 0.18 * endpoints + 0.5 * np.mean(left_seen != right_seen))

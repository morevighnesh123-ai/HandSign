"""Associate MediaPipe observations with session track IDs and adaptive smoothing."""

from dataclasses import dataclass
from itertools import product
from math import dist, exp, hypot, tau

from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand

_MAX_HANDS = 2
_MAX_GAP_MS = 400
_BASE_DISTANCE = 0.22
_MAX_ADAPTIVE_DISTANCE = 0.36
_PALM_POINTS = (0, 5, 9, 13, 17)


def _exp_alpha(cutoff_hz: float, dt_s: float) -> float:
    te = 1.0 / max(1e-4, tau * cutoff_hz)
    return 1.0 / (1.0 + te / max(1e-4, dt_s))


@dataclass(frozen=True, slots=True)
class _Track:
    observation: HandObservation
    center: tuple[float, float]
    timestamp_ms: int
    velocity: tuple[float, float] = (0.0, 0.0)


def _palm_center(hand: HandObservation) -> tuple[float, float]:
    points = [hand.landmarks[index] for index in _PALM_POINTS]
    return (sum(point.x for point in points) / len(points),
            sum(point.y for point in points) / len(points))


class HandTracker:
    """Match up to two observations by velocity-predicted palm location and confident handedness."""

    def __init__(self) -> None:
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Clear active hand tracks while keeping session state reusable."""
        self._tracks.clear()

    def update(
        self, observations: tuple[HandObservation, ...], timestamp_ms: int,
    ) -> tuple[TrackedHand, ...]:
        self._tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if timestamp_ms - track.timestamp_ms <= _MAX_GAP_MS
        }
        current = [
            _Track(hand, _palm_center(hand), timestamp_ms) for hand in observations[:_MAX_HANDS]
        ]
        choices = [self._matches(track) for track in current]
        assignments = (
            candidate for candidate in product(*choices)
            if len({track_id for track_id, _ in candidate if track_id is not None})
            == sum(track_id is not None for track_id, _ in candidate)
        )
        best = min(assignments, key=lambda candidate: sum(cost for _, cost in candidate))
        visible = []
        for track, (track_id, _) in zip(current, best, strict=True):
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                next_vel = (0.0, 0.0)
            else:
                prev = self._tracks[track_id]
                dt_s = max(0.0, timestamp_ms - prev.timestamp_ms) / 1000.0
                if 0.005 <= dt_s <= 0.25:
                    vx = (track.center[0] - prev.center[0]) / dt_s
                    vy = (track.center[1] - prev.center[1]) / dt_s
                    next_vel = (
                        0.55 * vx + 0.45 * prev.velocity[0],
                        0.55 * vy + 0.45 * prev.velocity[1],
                    )
                else:
                    next_vel = (0.0, 0.0)
            self._tracks[track_id] = _Track(track.observation, track.center, timestamp_ms, next_vel)
            visible.append(TrackedHand(track_id, track.observation))
        self._tracks = dict(sorted(
            self._tracks.items(), key=lambda item: item[1].timestamp_ms, reverse=True,
        )[:_MAX_HANDS])
        return tuple(visible)

    def _matches(self, track: _Track) -> list[tuple[int | None, float]]:
        candidates: list[tuple[int | None, float]] = [(None, 1.0)]
        for track_id, previous in self._tracks.items():
            dt_s = max(0.0, track.timestamp_ms - previous.timestamp_ms) / 1000.0
            extra_t = min(dt_s, 0.16)
            pred_x = previous.center[0] + previous.velocity[0] * extra_t
            pred_y = previous.center[1] + previous.velocity[1] * extra_t
            raw_dist = dist(track.center, previous.center)
            pred_dist = dist(track.center, (pred_x, pred_y))
            match_dist = min(raw_dist, pred_dist)

            speed = hypot(previous.velocity[0], previous.velocity[1])
            allowed = min(_MAX_ADAPTIVE_DISTANCE, _BASE_DISTANCE + 0.08 * min(1.5, speed * dt_s * 3.0))
            if match_dist <= allowed:
                current_hand = track.observation
                previous_hand = previous.observation
                mismatch = (
                    current_hand.handedness != previous_hand.handedness
                    and current_hand.handedness != "Unknown"
                    and previous_hand.handedness != "Unknown"
                    and (current_hand.handedness_confidence or 0.0) >= 0.65
                    and (previous_hand.handedness_confidence or 0.0) >= 0.65
                )
                candidates.append((track_id, match_dist + (0.12 if mismatch else 0.0)))
        return candidates


@dataclass(slots=True)
class _FilterState:
    timestamp_ms: int
    coords: list[tuple[float, float, float]]
    derivs: list[tuple[float, float, float]]
    handedness: str
    handedness_confidence: float | None


class OneEuroHandSmoother:
    """Speed-adaptive per-track smoother eliminating steady jitter with low fast-motion lag."""

    def __init__(
        self,
        *,
        min_cutoff_hz: float = 2.2,
        beta: float = 0.09,
        d_cutoff_hz: float = 1.0,
        reset_gap_ms: int = 200,
        jump_reset_threshold: float = 0.42,
    ) -> None:
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.d_cutoff_hz = d_cutoff_hz
        self.reset_gap_ms = reset_gap_ms
        self.jump_reset_threshold = jump_reset_threshold
        self._states: dict[int, _FilterState] = {}

    def reset(self) -> None:
        self._states.clear()

    def smooth(self, tracked: tuple[TrackedHand, ...], timestamp_ms: int) -> tuple[TrackedHand, ...]:
        """Smooth tracked hands while keeping dynamic peaks, trajectories, and recovery responsive."""
        self._states = {
            tid: st for tid, st in self._states.items()
            if timestamp_ms - st.timestamp_ms <= _MAX_GAP_MS
        }
        output: list[TrackedHand] = []
        for item in tracked:
            obs = item.observation
            raw_pts = [(p.x, p.y, p.z) for p in obs.landmarks]
            state = self._states.get(item.track_id)

            handedness = obs.handedness
            h_conf = obs.handedness_confidence
            if (
                state is not None
                and handedness == "Unknown"
                and state.handedness != "Unknown"
                and (state.handedness_confidence or 0.0) >= 0.70
                and 0 <= timestamp_ms - state.timestamp_ms <= 260
            ):
                handedness = state.handedness
                h_conf = state.handedness_confidence

            if state is None or timestamp_ms <= state.timestamp_ms or (timestamp_ms - state.timestamp_ms) > self.reset_gap_ms:
                self._states[item.track_id] = _FilterState(
                    timestamp_ms=timestamp_ms,
                    coords=list(raw_pts),
                    derivs=[(0.0, 0.0, 0.0)] * 21,
                    handedness=handedness,
                    handedness_confidence=h_conf,
                )
                if handedness != obs.handedness:
                    obs = HandObservation(obs.landmarks, handedness, h_conf)  # type: ignore[arg-type]
                output.append(TrackedHand(item.track_id, obs))
                continue

            dt_s = max(1e-3, (timestamp_ms - state.timestamp_ms) / 1000.0)
            palm_jump = hypot(raw_pts[9][0] - state.coords[9][0], raw_pts[9][1] - state.coords[9][1])
            if palm_jump > self.jump_reset_threshold and dt_s <= 0.08:
                # Re-acquire immediately on sudden genuine position swap / recovery instead of rubber-banding.
                self._states[item.track_id] = _FilterState(
                    timestamp_ms=timestamp_ms,
                    coords=list(raw_pts),
                    derivs=[(0.0, 0.0, 0.0)] * 21,
                    handedness=handedness,
                    handedness_confidence=h_conf,
                )
                if handedness != obs.handedness:
                    obs = HandObservation(obs.landmarks, handedness, h_conf)  # type: ignore[arg-type]
                output.append(TrackedHand(item.track_id, obs))
                continue

            alpha_d = _exp_alpha(self.d_cutoff_hz, dt_s)
            next_derivs: list[tuple[float, float, float]] = []
            speeds: list[float] = []
            for idx, (rx, ry, rz) in enumerate(raw_pts):
                px, py, pz = state.coords[idx]
                pdx, pdy, pdz = state.derivs[idx]
                dx = alpha_d * ((rx - px) / dt_s) + (1.0 - alpha_d) * pdx
                dy = alpha_d * ((ry - py) / dt_s) + (1.0 - alpha_d) * pdy
                dz = alpha_d * ((rz - pz) / dt_s) + (1.0 - alpha_d) * pdz
                next_derivs.append((dx, dy, dz))
                if idx in _PALM_POINTS or idx in (4, 8, 12, 16, 20):
                    speeds.append(hypot(dx, dy))

            speeds.sort()
            med_speed = speeds[len(speeds) // 2] if speeds else 0.0
            # Fast speed dynamically opens bandwidth (high cutoff -> near-zero lag).
            cutoff = self.min_cutoff_hz + self.beta * (med_speed * 22.0)
            alpha = _exp_alpha(cutoff, dt_s)
            # Soft velocity blend: near instantaneous during very rapid whip motion.
            if med_speed > 1.8:
                alpha = max(alpha, 0.88 - 0.15 * exp(-(med_speed - 1.8)))

            next_coords: list[tuple[float, float, float]] = []
            smoothed_lms: list[Landmark] = []
            for idx, (rx, ry, rz) in enumerate(raw_pts):
                px, py, pz = state.coords[idx]
                sx = alpha * rx + (1.0 - alpha) * px
                sy = alpha * ry + (1.0 - alpha) * py
                sz = alpha * rz + (1.0 - alpha) * pz
                next_coords.append((sx, sy, sz))
                smoothed_lms.append(Landmark(idx, sx, sy, sz))

            self._states[item.track_id] = _FilterState(
                timestamp_ms=timestamp_ms,
                coords=next_coords,
                derivs=next_derivs,
                handedness=handedness,
                handedness_confidence=h_conf,
            )
            output.append(
                TrackedHand(
                    item.track_id,
                    HandObservation(tuple(smoothed_lms), handedness, h_conf),  # type: ignore[arg-type]
                )
            )
        return tuple(output)

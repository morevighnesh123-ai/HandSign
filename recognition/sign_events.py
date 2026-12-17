"""Group compatible static predictions on the source video's timeline."""

from collections import Counter, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import hypot, isfinite
from string import ascii_uppercase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hand_tracking.landmarks import TrackedHand
    from recognition.confidence_state import ConfidenceDecision
    from recognition.video_analysis import FramePrediction

# Observed hand counts in the accepted training manifest for static_signs.
STATIC_SIGN_HAND_COUNTS = {"1": 1, "2": 1, "3": 1, "4": 1, "5": 1, "A": 2, "B": 2, "D": 2}
ALPHABET_LABELS = tuple(ascii_uppercase)
DYNAMIC_LETTERS = frozenset({"J", "Z"})
STATIC_EVIDENCE_HAND_COUNTS = {label: (count,) for label, count in STATIC_SIGN_HAND_COUNTS.items()}
LIVE_EVIDENCE_HAND_COUNTS = {
    label: STATIC_EVIDENCE_HAND_COUNTS.get(label, (1, 2))
    for label in sorted(set(STATIC_SIGN_HAND_COUNTS) | (set(ALPHABET_LABELS) - DYNAMIC_LETTERS))
}


@dataclass(frozen=True, slots=True)
class StabilizationOptions:
    min_support_ms: int = 240
    min_support_frames: int = 3
    max_gap_ms: int = 150
    max_frame_span_ms: int = 150
    min_support_ratio: float = 2 / 3
    min_model_score: float = 0.30

    def __post_init__(self) -> None:
        if self.min_support_ms <= 0 or self.min_support_frames < 2:
            raise ValueError("An event requires positive support time and at least two frames.")
        if self.max_gap_ms < 0 or self.max_frame_span_ms <= 0:
            raise ValueError("The gap must be nonnegative and the frame span must be positive.")
        if not 0.5 < self.min_support_ratio <= 1:
            raise ValueError("The support ratio must be above 0.5 and at most 1.")
        if not 0 <= self.min_model_score <= 1:
            raise ValueError("The model score floor must be between 0 and 1.")


DEFAULT_STABILIZATION = StabilizationOptions()


@dataclass(frozen=True, slots=True)
class SignEvent:
    label: str
    start_ms: int
    end_ms: int
    duration_ms: int
    supporting_frames: int
    support_duration_ms: int
    average_model_score: float | None
    detected_hands: int


@dataclass(frozen=True, slots=True)
class UncertainInterval:
    start_ms: int
    end_ms: int
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Span:
    start_ms: int
    end_ms: int
    reason: str
    label: str | None = None
    score: float | None = None
    detected_hands: int = 0


def frame_evidence_rejection(
    row: "FramePrediction", options: StabilizationOptions,
    *, hand_counts: Mapping[str, tuple[int, ...]] = STATIC_EVIDENCE_HAND_COUNTS,
) -> str | None:
    if row.status != "predicted":
        return row.status
    label = row.predicted_label
    if label is None:
        return "no_prediction"
    if label not in hand_counts:
        return "unsupported_label"
    if row.detected_hands not in hand_counts[label]:
        return "incompatible_hand_count"
    if row.model_score is not None and not options.min_model_score <= row.model_score <= 1:
        return "low_model_score"
    return None


def _span_for_frame(
    row: "FramePrediction", next_start: int | None, options: StabilizationOptions,
    *, hand_counts: Mapping[str, tuple[int, ...]] = STATIC_EVIDENCE_HAND_COUNTS,
) -> Iterator[_Span]:
    start = row.timestamp_ms
    if next_start is not None and next_start <= start:
        raise ValueError("Frame timestamps must be strictly increasing.")

    end = row.end_timestamp_ms
    if end is None or end <= start:
        # Infer a span only from a nearby following timestamp.
        end = next_start if next_start is not None and next_start - start <= options.max_frame_span_ms else start
    if next_start is not None:
        end = min(end, next_start)
    observed_end = min(end, start + options.max_frame_span_ms)

    rejection = frame_evidence_rejection(row, options, hand_counts=hand_counts)
    if rejection is not None:
        yield _Span(start, observed_end, rejection)
    else:
        yield _Span(start, observed_end, "insufficient_stable_support", row.predicted_label, row.model_score,
                    row.detected_hands or 0)

    timeline_end = next_start if next_start is not None else end
    if timeline_end > observed_end:
        yield _Span(observed_end, timeline_end, "timestamp_gap")


def _spans(rows: Sequence["FramePrediction"], options: StabilizationOptions) -> Iterator[_Span]:
    for index, row in enumerate(rows):
        next_start = rows[index + 1].timestamp_ms if index + 1 < len(rows) else None
        yield from _span_for_frame(row, next_start, options)


@dataclass(slots=True)
class _Candidate:
    label: str
    start_ms: int
    end_ms: int
    supporting_frames: int = 0
    support_ms: int = 0
    score_sum: float = 0.0
    scored_frames: int = 0
    hands: Counter[int] = field(default_factory=Counter)

    def add(self, span: _Span) -> None:
        self.end_ms = span.end_ms
        self.supporting_frames += 1
        self.support_ms += span.end_ms - span.start_ms
        self.hands[span.detected_hands] += 1
        if span.score is not None:
            self.score_sum += span.score
            self.scored_frames += 1

    def consistent_with(self, span: _Span, ratio: float, *, grace_ms: int) -> bool:
        new_support = self.support_ms + span.end_ms - span.start_ms
        return new_support >= ratio * (span.end_ms - self.start_ms - grace_ms)

    def ready(self, options: StabilizationOptions) -> bool:
        return (self.supporting_frames >= options.min_support_frames
                and self.support_ms >= options.min_support_ms
                and self.support_ms >= options.min_support_ratio * (self.end_ms - self.start_ms))

    def event(self) -> SignEvent:
        score = self.score_sum / self.scored_frames if self.scored_frames else None
        return SignEvent(
            self.label, self.start_ms, self.end_ms, self.end_ms - self.start_ms,
            self.supporting_frames, self.support_ms, score, self.hands.most_common(1)[0][0],
        )


class _EventTracker:
    def __init__(self, options: StabilizationOptions, *, continuation_grace_ms: int = 0) -> None:
        self.options = options
        self._continuation_grace_ms = continuation_grace_ms
        self.active: _Candidate | None = None
        self.pending: dict[str, _Candidate] = {}

    def expire(self, now: int) -> _Candidate | None:
        if self.active is not None and now - self.active.end_ms > self.options.max_gap_ms:
            expired, self.active = self.active, None
            return expired
        return None

    def offer(self, span: _Span) -> _Candidate | None:
        finished = self.expire(span.start_ms)
        if span.label is None:
            return finished
        if self.active is not None and span.label == self.active.label:
            if self.active.consistent_with(span, self.options.min_support_ratio,
                                           grace_ms=self._continuation_grace_ms):
                self.active.add(span)
                self.pending.clear()
                return finished
            finished, self.active = self.active, None

        candidate = self.pending.get(span.label)
        if candidate is None or span.start_ms - candidate.end_ms > self.options.max_gap_ms:
            candidate = self.pending[span.label] = _Candidate(span.label, span.start_ms, span.start_ms)
        candidate.add(span)
        if candidate.ready(self.options):
            finished = self.active or finished
            self.active = candidate
            self.pending.clear()
        return finished


class _LiveEventTracker(_EventTracker):
    """Confirm fresh holds and bridge brief interruptions in a confirmed sign."""

    def __init__(self, options: StabilizationOptions) -> None:
        # Set a single time allowance for active-sign coverage so short gaps can
        # recover and sustained sparse votes still lose support. Expiry still
        # checks the time since the last supporting frame.
        super().__init__(options, continuation_grace_ms=options.max_gap_ms)
        self._contiguous: _Candidate | None = None

    def offer(self, span: _Span) -> _Candidate | None:
        finished = super().offer(span)
        if span.label is None or (self.active is not None and self.active.label == span.label):
            self._contiguous = None
            return finished

        candidate = self._contiguous
        if candidate is None or candidate.label != span.label or candidate.end_ms != span.start_ms:
            candidate = self._contiguous = _Candidate(span.label, span.start_ms, span.start_ms)
        candidate.add(span)
        if candidate.ready(self.options):
            finished = self.active or finished
            self.active, self._contiguous = candidate, None
            self.pending.clear()
        return finished


def _events(spans: Iterator[_Span], options: StabilizationOptions) -> Iterator[SignEvent]:
    tracker = _EventTracker(options)
    for span in spans:
        if (finished := tracker.offer(span)) is not None:
            yield finished.event()
    if tracker.active is not None:
        yield tracker.active.event()


class LiveSignStabilizer:
    """Confirm events as they start, retaining only one previous prediction."""

    def __init__(self, options: StabilizationOptions = DEFAULT_STABILIZATION,
                 *, hand_counts: Mapping[str, tuple[int, ...]] = STATIC_EVIDENCE_HAND_COUNTS) -> None:
        self._tracker = _LiveEventTracker(options)
        self._hand_counts = hand_counts
        self._previous: "FramePrediction | None" = None

    @property
    def current_label(self) -> str | None:
        active = self._tracker.active
        return active.label if active is not None else None

    @property
    def current_event(self) -> SignEvent | None:
        active = self._tracker.active
        return active.event() if active is not None else None

    @property
    def stabilization_status(self) -> str:
        """Describe whether stabilization is holding an active event, building support, or idle."""
        if self._tracker.active is not None:
            return "active_hold"
        if self._tracker.pending:
            return "building"
        return "idle"

    def support_counts(self, label: str) -> tuple[int, int, int]:
        """Return the supporting frames, support duration, and total candidate span."""
        candidate = self._tracker.active
        if candidate is None or candidate.label != label:
            candidate = self._tracker.pending.get(label)
        if candidate is None or (self._previous is not None
                                 and self._previous.timestamp_ms - candidate.end_ms > self._tracker.options.max_gap_ms):
            return 0, 0, 0
        return candidate.supporting_frames, candidate.support_ms, candidate.end_ms - candidate.start_ms

    def update(self, row: "FramePrediction") -> SignEvent | None:
        before = self._tracker.active
        if self._previous is not None:
            for span in _span_for_frame(self._previous, row.timestamp_ms, self._tracker.options,
                                        hand_counts=self._hand_counts):
                self._tracker.offer(span)
        self._previous = row
        self._tracker.expire(row.timestamp_ms)
        active = self._tracker.active
        return active.event() if active is not None and active is not before else None


def _unrecognized(spans: Iterator[_Span], events: tuple[SignEvent, ...]) -> Iterator[UncertainInterval]:
    """Collect time outside the accepted events, with reasons from that span."""
    event_index = 0
    start = end = None
    reasons: set[str] = set()
    for span in spans:
        if span.end_ms <= span.start_ms:
            continue
        while event_index < len(events) and events[event_index].end_ms <= span.start_ms:
            event_index += 1
        if event_index < len(events) and events[event_index].start_ms <= span.start_ms:
            if start is not None:
                yield UncertainInterval(start, end, tuple(sorted(reasons)))
                start = end = None
                reasons.clear()
        else:
            start = span.start_ms if start is None else start
            end = span.end_ms
            reasons.add(span.reason)
    if start is not None:
        yield UncertainInterval(start, end, tuple(sorted(reasons)))


def stabilize_predictions(
    frames: Sequence["FramePrediction"], options: StabilizationOptions = DEFAULT_STABILIZATION,
) -> tuple[tuple[SignEvent, ...], tuple[UncertainInterval, ...]]:
    """Return events and their complement within the observed timeline."""
    events = tuple(_events(_spans(frames, options), options))
    return events, tuple(_unrecognized(_spans(frames, options), events))


class StaticEventLifecycleState(StrEnum):
    """Explicit event lifecycle enforcing GREY live candidates and GREEN completion events."""

    WAITING = "WAITING"
    IDLE = "WAITING"
    SIGNING = "SIGNING"
    CANDIDATE = "CANDIDATE"
    FINALIZING = "FINALIZING"
    CONFIRMED = "CONFIRMED"
    LOCKED = "LOCKED"
    REARMING = "REARMING"


@dataclass(frozen=True, slots=True)
class StaticStateMachineOptions:
    """Configurable temporal, hand-lowering, and pose-transition rules for Alphabet / Number events."""

    complete_on_lower: bool = True
    confirm_min_frames: int = 3
    confirm_min_ms: int = 120
    tentative_promote_min_frames: int = 3
    tentative_promote_min_ms: int = 140
    tentative_promote_min_avg_confidence: float = 0.44
    min_dominant_ratio: float = 0.65
    brief_gap_tolerance_ms: int = 360
    abandon_gap_ms: int = 920
    neutral_lower_ms: int = 120
    lower_torso_y: float = 0.80
    lower_drop_torso_y: float = 0.24
    lower_drop_palms: float = 1.35
    lower_frame_y: float = 0.62
    unlock_release_ms: int = 220
    unlock_pose_shift_palms: float = 0.36
    switch_label_min_frames: int = 3
    switch_label_min_ms: int = 150
    switch_min_prior_frames: int = 5
    switch_min_prior_ms: int = 360
    rearm_settle_ms: int = 100
    confirm_display_hold_ms: int = 900
    history_window_ms: int = 480


def hand_pose_signature(
    hands: Sequence["TrackedHand"], aspect: float = 0.75,
) -> tuple[float, ...] | None:
    """Compact palm-normalized finger/wrist signature to detect real gesture transitions."""
    if not hands or not isfinite(aspect) or aspect <= 0:
        return None
    primary = hands[0].observation.landmarks
    wrist = primary[0]
    mcp_mid = primary[9]
    index_mcp = primary[5]
    pinky_mcp = primary[17]
    palm_span = (
        hypot(mcp_mid.x - wrist.x, aspect * (mcp_mid.y - wrist.y))
        + hypot(pinky_mcp.x - index_mcp.x, aspect * (pinky_mcp.y - index_mcp.y))
    ) * 0.5
    if not isfinite(palm_span) or palm_span < 0.015:
        return None
    feats: list[float] = [
        len(hands) * 0.5,
        (wrist.x - 0.5) / max(0.08, palm_span),
        (aspect * (wrist.y - 0.5)) / max(0.08, palm_span),
    ]
    for tip_id in (4, 8, 12, 16, 20):
        pt = primary[tip_id]
        feats.append((pt.x - wrist.x) / palm_span)
        feats.append((aspect * (pt.y - wrist.y)) / palm_span)
    return tuple(round(v, 4) for v in feats)


def _signature_distance(a: tuple[float, ...] | None, b: tuple[float, ...] | None) -> float:
    if a is None or b is None or len(a) != len(b):
        return 0.0
    # Ignore small whole-frame translation weight; emphasize finger shape + hand count deltas.
    finger_deltas = [abs(a[i] - b[i]) for i in range(3, len(a))]
    shape_delta = sum(finger_deltas) / max(1, len(finger_deltas))
    count_delta = abs(a[0] - b[0]) * 2.0
    return float(shape_delta + count_delta)


def _hand_vertical_kinematics(
    hands: Sequence["TrackedHand"],
    upper_body: object | None,
    aspect: float,
) -> tuple[float, float, float, float | None] | None:
    """Return `(raw_palm_y, scaled_palm_y, palm_scale, torso_y)` for highest visible hand."""
    if not hands or not isfinite(aspect) or aspect <= 0:
        return None
    best: tuple[float, float, float, float | None] | None = None
    ref = getattr(upper_body, "reference", None)
    for hand in hands:
        pts = hand.observation.landmarks
        cx = sum(pts[idx].x for idx in (0, 5, 9, 13, 17)) / 5.0
        raw_y = sum(pts[idx].y for idx in (0, 5, 9, 13, 17)) / 5.0
        scaled_y = aspect * raw_y
        scale = max(
            0.015,
            0.5 * (
                hypot(pts[9].x - pts[0].x, aspect * (pts[9].y - pts[0].y))
                + hypot(pts[17].x - pts[5].x, aspect * (pts[17].y - pts[5].y))
            ),
        )
        torso_y: float | None = None
        if ref is not None:
            try:
                _, ty = ref.project((cx, scaled_y))
                if isfinite(ty):
                    torso_y = float(ty)
            except (TypeError, ValueError, ZeroDivisionError):
                torso_y = None
        if best is None or scaled_y < best[1]:
            best = (raw_y, scaled_y, scale, torso_y)
    return best


class StaticSignEventStateMachine:
    """Temporal static sign event engine with GREY candidate hold and GREEN completion confirmation."""

    def __init__(
        self,
        options: StaticStateMachineOptions = StaticStateMachineOptions(),
        *,
        hand_counts: Mapping[str, tuple[int, ...]] = LIVE_EVIDENCE_HAND_COUNTS,
    ) -> None:
        self.options = options
        self._hand_counts = hand_counts
        self.state: StaticEventLifecycleState = StaticEventLifecycleState.WAITING
        self._votes: deque[tuple[int, str | None, float, bool, int]] = deque()
        # Complete-on-lower active segment history:
        # (ts, eligible_label, score, is_direct, hands_count, is_tail_transition, pose_signature, raw_decision)
        self._seg_frames: list[tuple[int, str | None, float, bool, int, bool, tuple[float, ...] | None, "ConfidenceDecision"]] = []
        self._seg_active: bool = False
        self._had_raised_peak: bool = False
        self._min_scaled_y: float | None = None
        self._min_torso_y: float | None = None
        self._last_kin_ts: int | None = None
        self._last_kin: tuple[float, float, float, float | None] | None = None
        self._last_down_vel: float = 0.0
        self._lower_since_ms: int | None = None
        self._absent_since_ms: int | None = None
        self._resting_floor_scaled_y: float | None = None
        self._resting_floor_torso_y: float | None = None
        self._recent_confirmed_until_ms: int = -1
        self._recent_confirmed_dec: "ConfidenceDecision | None" = None
        self._recent_confirmed_event: SignEvent | None = None
        self._candidate_label: str | None = None
        self._candidate_start_ms: int = 0
        self._candidate_last_ms: int = 0
        self._locked_label: str | None = None
        self._locked_event: SignEvent | None = None
        self._locked_confidence: float = 0.0
        self._locked_signature: tuple[float, ...] | None = None
        self._locked_seen_ms: int = 0
        self._missing_since_ms: int | None = None
        self._shift_since_ms: int | None = None
        self._alt_label: str | None = None
        self._alt_since_ms: int | None = None
        self._rearm_since_ms: int | None = None

    @property
    def locked_label(self) -> str | None:
        return self._locked_label

    @property
    def current_event(self) -> SignEvent | None:
        return self._locked_event or self._recent_confirmed_event

    def reset(self) -> None:
        self.state = StaticEventLifecycleState.WAITING
        self._votes.clear()
        self._reset_segment_buffers()
        self._recent_confirmed_until_ms = -1
        self._recent_confirmed_dec = None
        self._recent_confirmed_event = None
        self._candidate_label = None
        self._candidate_start_ms = 0
        self._candidate_last_ms = 0
        self._locked_label = None
        self._locked_event = None
        self._locked_confidence = 0.0
        self._locked_signature = None
        self._locked_seen_ms = 0
        self._missing_since_ms = None
        self._shift_since_ms = None
        self._alt_label = None
        self._alt_since_ms = None
        self._rearm_since_ms = None

    def _reset_segment_buffers(self, *, keep_resting_floor: bool = False) -> None:
        self._seg_frames.clear()
        self._seg_active = False
        self._had_raised_peak = False
        self._min_scaled_y = None
        self._min_torso_y = None
        self._last_kin_ts = None
        self._last_kin = None
        self._last_down_vel = 0.0
        self._lower_since_ms = None
        self._absent_since_ms = None
        if not keep_resting_floor:
            self._resting_floor_scaled_y = None
            self._resting_floor_torso_y = None

    def force_rearm(self, timestamp_ms: int) -> None:
        """Move cleanly into REARMING (used after Dynamic J/Z steals focus)."""
        self._votes.clear()
        self._reset_segment_buffers()
        self._recent_confirmed_until_ms = -1
        self._recent_confirmed_dec = None
        self._recent_confirmed_event = None
        self._candidate_label = None
        self._locked_label = None
        self._locked_event = None
        self._locked_signature = None
        self._missing_since_ms = None
        self._shift_since_ms = None
        self._alt_label = None
        self._alt_since_ms = None
        self._rearm_since_ms = timestamp_ms
        self.state = StaticEventLifecycleState.REARMING

    def update(
        self,
        timestamp_ms: int,
        raw_decision: "ConfidenceDecision",
        *,
        detected_hands: int,
        pose_signature: tuple[float, ...] | None = None,
        suppress_confirm: bool = False,
        hands: Sequence["TrackedHand"] = (),
        upper_body: object | None = None,
        aspect: float = 0.75,
    ) -> tuple["ConfidenceDecision", SignEvent | None, StaticEventLifecycleState, SignEvent | None]:
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        opts = self.options
        eligible_label: str | None = None
        eligible_score = raw_decision.confidence if raw_decision.confidence is not None else 0.0
        is_direct_confirm = (
            raw_decision.state is RecognitionState.CONFIRMED
            and raw_decision.label is not None
        )
        is_tentative = (
            raw_decision.state is RecognitionState.TENTATIVE
            and raw_decision.candidate is not None
            and raw_decision.margin >= 0.05
        )
        raw_cand = raw_decision.label if is_direct_confirm else (raw_decision.candidate if is_tentative else None)
        if raw_cand is not None and raw_cand in self._hand_counts and detected_hands in self._hand_counts[raw_cand]:
            eligible_label = raw_cand

        if opts.complete_on_lower:
            return self._update_complete_on_lower(
                timestamp_ms,
                raw_decision,
                eligible_label=eligible_label,
                eligible_score=eligible_score,
                is_direct_confirm=is_direct_confirm,
                detected_hands=detected_hands,
                pose_signature=pose_signature,
                suppress_confirm=suppress_confirm,
                hands=hands,
                upper_body=upper_body,
                aspect=aspect,
            )

        # Prune vote buffer to sliding window (legacy mode).
        while self._votes and timestamp_ms - self._votes[0][0] > opts.history_window_ms:
            self._votes.popleft()

        # --- LOCKED: Hold single emission cleanly until deliberate neutral release, pose shift, or new stable sign ---
        if self.state in (StaticEventLifecycleState.CONFIRMED, StaticEventLifecycleState.LOCKED):
            self.state = StaticEventLifecycleState.LOCKED
            assert self._locked_label is not None
            locked_lbl = self._locked_label

            # Update baseline tracking if hand is visible and showing the locked pose.
            hand_absent_or_unknown = (
                detected_hands <= 0
                or raw_decision.state is RecognitionState.UNKNOWN
                or suppress_confirm
            )
            if not hand_absent_or_unknown:
                self._missing_since_ms = None
                self._locked_seen_ms = timestamp_ms
            else:
                if self._missing_since_ms is None:
                    self._missing_since_ms = timestamp_ms
                if timestamp_ms - self._missing_since_ms >= opts.unlock_release_ms:
                    self._enter_rearming(timestamp_ms, clear_votes=True)
                    return self._rearming_decision(raw_decision, detected_hands), None, self.state, None
                # Brief gap tolerance (< unlock_release_ms): preserve locked display without dropping/re-emitting.
                return self._locked_decision(raw_decision, reason="locked_brief_gap"), None, self.state, self._locked_event

            # Check pose shift relative to locked signature (allows deliberate neutral finger relax without hiding hands).
            if pose_signature is not None and self._locked_signature is not None:
                delta = _signature_distance(pose_signature, self._locked_signature)
                if delta >= opts.unlock_pose_shift_palms and eligible_label != locked_lbl:
                    if self._shift_since_ms is None:
                        self._shift_since_ms = timestamp_ms
                    elif timestamp_ms - self._shift_since_ms >= opts.rearm_settle_ms:
                        seed_votes = eligible_label is not None
                        self._enter_rearming(timestamp_ms, clear_votes=not seed_votes)
                        if eligible_label is not None:
                            self._record_vote(timestamp_ms, eligible_label, eligible_score, is_direct_confirm, detected_hands)
                        return self._rearming_decision(raw_decision, detected_hands), None, self.state, None
                else:
                    self._shift_since_ms = None

            # Check sustained competing different sign (direct A -> B transition).
            if eligible_label is not None and eligible_label != locked_lbl:
                if self._alt_label != eligible_label:
                    self._alt_label = eligible_label
                    self._alt_since_ms = timestamp_ms
                elif self._alt_since_ms is not None and timestamp_ms - self._alt_since_ms >= opts.switch_label_min_ms:
                    self._enter_rearming(timestamp_ms, clear_votes=True)
                    self._record_vote(timestamp_ms, eligible_label, eligible_score, is_direct_confirm, detected_hands)
                    self._candidate_label = eligible_label
                    self._candidate_start_ms = timestamp_ms
                    self._candidate_last_ms = timestamp_ms
                    self.state = StaticEventLifecycleState.CANDIDATE
                    return self._candidate_decision(raw_decision, eligible_label, 0.35), None, self.state, None
            else:
                self._alt_label = None
                self._alt_since_ms = None

            # Minor landmark noise (1-2 frames wrong guess or slight score dip): stay calmly LOCKED on locked_lbl!
            return self._locked_decision(raw_decision, reason="locked_hold"), None, self.state, self._locked_event

        # --- REARMING: Settle briefly after release/transition before enabling next confirmation ---
        if self.state is StaticEventLifecycleState.REARMING:
            if self._rearm_since_ms is None:
                self._rearm_since_ms = timestamp_ms
            elapsed_rearm = timestamp_ms - self._rearm_since_ms
            if detected_hands <= 0 or raw_decision.state is RecognitionState.UNKNOWN:
                # Neutral / empty hand accelerates ready state cleanly once settle period passes.
                if elapsed_rearm >= opts.rearm_settle_ms:
                    self.state = StaticEventLifecycleState.IDLE
                    self._rearm_since_ms = None
                    return raw_decision, None, self.state, None
                return self._rearming_decision(raw_decision, detected_hands), None, self.state, None
            if elapsed_rearm >= opts.rearm_settle_ms:
                self.state = StaticEventLifecycleState.IDLE
                self._rearm_since_ms = None
                # Fall through into IDLE/CANDIDATE evaluation on this frame!
            else:
                return self._rearming_decision(raw_decision, detected_hands), None, self.state, None

        # --- IDLE / CANDIDATE ---
        if detected_hands <= 0 or suppress_confirm:
            if self.state is StaticEventLifecycleState.CANDIDATE and timestamp_ms - self._candidate_last_ms <= opts.brief_gap_tolerance_ms:
                return (
                    ConfidenceDecision(
                        state=RecognitionState.TENTATIVE,
                        label=None,
                        candidate=self._candidate_label,
                        confidence=raw_decision.confidence,
                        raw_score=raw_decision.raw_score,
                        runner_up=raw_decision.runner_up,
                        runner_up_confidence=raw_decision.runner_up_confidence,
                        margin=raw_decision.margin,
                        reason="candidate_brief_gap",
                        promotion_progress=self._candidate_progress(timestamp_ms),
                    ),
                    None,
                    self.state,
                    None,
                )
            self._clear_candidate()
            self.state = StaticEventLifecycleState.IDLE
            return raw_decision, None, self.state, None

        if eligible_label is None:
            if raw_decision.state is RecognitionState.UNKNOWN:
                self._votes.append((timestamp_ms, None, 0.0, False, detected_hands))
            if self.state is StaticEventLifecycleState.CANDIDATE and timestamp_ms - self._candidate_last_ms <= opts.brief_gap_tolerance_ms:
                return self._candidate_decision(raw_decision, self._candidate_label or "", self._candidate_progress(timestamp_ms)), None, self.state, None
            self._clear_candidate()
            self.state = StaticEventLifecycleState.IDLE
            return raw_decision, None, self.state, None

        self._record_vote(timestamp_ms, eligible_label, eligible_score, is_direct_confirm, detected_hands)

        # Evaluate dominant label across recent voting window to avoid flickering.
        recent_valid = [v for v in self._votes if timestamp_ms - v[0] <= opts.history_window_ms and v[1] is not None]
        counts = Counter(v[1] for v in recent_valid if v[1] is not None)
        if not counts:
            self._clear_candidate()
            self.state = StaticEventLifecycleState.IDLE
            return raw_decision, None, self.state, None

        winner, win_count = counts.most_common(1)[0]
        total_recent = len([v for v in self._votes if timestamp_ms - v[0] <= opts.history_window_ms])
        dominance = win_count / max(1, total_recent)

        if self._candidate_label != winner:
            # Switch candidate only if new label beats previous cleanly or previous expired.
            if self._candidate_label is None or win_count >= 2 or timestamp_ms - self._candidate_last_ms > opts.brief_gap_tolerance_ms:
                matching = [v[0] for v in recent_valid if v[1] == winner]
                self._candidate_label = winner
                self._candidate_start_ms = matching[0] if matching else timestamp_ms
        self._candidate_last_ms = timestamp_ms
        self.state = StaticEventLifecycleState.CANDIDATE

        winner_votes = [v for v in recent_valid if v[1] == winner]
        support_frames = len(winner_votes)
        support_span_ms = (winner_votes[-1][0] - winner_votes[0][0]) if support_frames >= 2 else 0
        avg_conf = sum(v[2] for v in winner_votes) / max(1, support_frames)
        has_direct = any(v[3] for v in winner_votes[-2:])
        last_two_agree = len(winner_votes) >= 2 and recent_valid[-1][1] == winner and recent_valid[-2][1] == winner

        ready_direct = (
            has_direct
            and last_two_agree
            and dominance >= opts.min_dominant_ratio
            and support_frames >= opts.confirm_min_frames
            and support_span_ms >= opts.confirm_min_ms
        )
        ready_tentative = (
            last_two_agree
            and dominance >= opts.min_dominant_ratio
            and support_frames >= opts.tentative_promote_min_frames
            and support_span_ms >= opts.tentative_promote_min_ms
            and avg_conf >= opts.tentative_promote_min_avg_confidence
        )

        if (ready_direct or ready_tentative) and not suppress_confirm:
            hands_mode = Counter(v[4] for v in winner_votes).most_common(1)[0][0]
            start_ms = winner_votes[0][0]
            event = SignEvent(
                label=winner,
                start_ms=start_ms,
                end_ms=timestamp_ms,
                duration_ms=max(1, timestamp_ms - start_ms),
                supporting_frames=support_frames,
                support_duration_ms=support_span_ms,
                average_model_score=round(avg_conf, 4),
                detected_hands=hands_mode,
            )
            self._locked_label = winner
            self._locked_event = event
            self._locked_confidence = round(avg_conf, 4)
            self._locked_signature = pose_signature
            self._locked_seen_ms = timestamp_ms
            self._missing_since_ms = None
            self._shift_since_ms = None
            self._alt_label = None
            self._alt_since_ms = None
            self._clear_candidate()
            self.state = StaticEventLifecycleState.CONFIRMED
            confirmed_dec = ConfidenceDecision(
                state=RecognitionState.CONFIRMED,
                label=winner,
                candidate=winner,
                confidence=round(avg_conf, 4),
                raw_score=raw_decision.raw_score,
                runner_up=raw_decision.runner_up,
                runner_up_confidence=raw_decision.runner_up_confidence,
                margin=raw_decision.margin,
                reason="confirmed" if ready_direct else "tentative_promoted",
                promotion_progress=1.0,
            )
            return confirmed_dec, event, self.state, event

        progress = self._candidate_progress(timestamp_ms, support_frames=support_frames, support_span_ms=support_span_ms)
        return self._candidate_decision(raw_decision, self._candidate_label or winner, progress), None, self.state, None

    def _record_vote(self, timestamp_ms: int, label: str, conf: float, is_direct: bool, hands: int) -> None:
        self._votes.append((timestamp_ms, label, conf, is_direct, hands))

    def _clear_candidate(self) -> None:
        self._candidate_label = None
        self._candidate_start_ms = 0
        self._candidate_last_ms = 0

    def _enter_rearming(self, timestamp_ms: int, *, clear_votes: bool) -> None:
        if clear_votes:
            self._votes.clear()
        self._clear_candidate()
        self._locked_label = None
        self._locked_event = None
        self._locked_signature = None
        self._missing_since_ms = None
        self._shift_since_ms = None
        self._alt_label = None
        self._alt_since_ms = None
        self._rearm_since_ms = timestamp_ms
        self.state = StaticEventLifecycleState.REARMING

    def _candidate_progress(
        self,
        timestamp_ms: int,
        *,
        support_frames: int | None = None,
        support_span_ms: int | None = None,
    ) -> float:
        opts = self.options
        span = support_span_ms if support_span_ms is not None else max(0, timestamp_ms - self._candidate_start_ms)
        frames = support_frames if support_frames is not None else 1
        p_time = span / max(1, opts.confirm_min_ms)
        p_frames = frames / max(1, opts.confirm_min_frames)
        return round(float(max(0.08, min(0.95, min(p_time, p_frames)))), 3)

    def _candidate_decision(
        self,
        raw_decision: "ConfidenceDecision",
        candidate: str,
        progress: float,
    ) -> "ConfidenceDecision":
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        return ConfidenceDecision(
            state=RecognitionState.TENTATIVE,
            label=None,
            candidate=candidate,
            confidence=raw_decision.confidence,
            raw_score=raw_decision.raw_score,
            runner_up=raw_decision.runner_up,
            runner_up_confidence=raw_decision.runner_up_confidence,
            margin=raw_decision.margin,
            reason="candidate_stabilizing",
            promotion_progress=progress,
        )

    def _locked_decision(
        self,
        raw_decision: "ConfidenceDecision",
        *,
        reason: str,
    ) -> "ConfidenceDecision":
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        conf = raw_decision.confidence if (raw_decision.candidate == self._locked_label and raw_decision.confidence is not None) else self._locked_confidence
        return ConfidenceDecision(
            state=RecognitionState.CONFIRMED,
            label=self._locked_label,
            candidate=self._locked_label,
            confidence=conf,
            raw_score=raw_decision.raw_score,
            runner_up=raw_decision.runner_up,
            runner_up_confidence=raw_decision.runner_up_confidence,
            margin=raw_decision.margin,
            reason=reason,
            promotion_progress=1.0,
        )

    def _rearming_decision(
        self,
        raw_decision: "ConfidenceDecision",
        detected_hands: int,
    ) -> "ConfidenceDecision":
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        if detected_hands <= 0:
            return ConfidenceDecision(
                state=RecognitionState.UNKNOWN,
                label=None,
                candidate=None,
                confidence=None,
                raw_score=None,
                runner_up=None,
                runner_up_confidence=None,
                margin=0.0,
                reason="rearming_released",
            )
        return ConfidenceDecision(
            state=RecognitionState.UNCERTAIN,
            label=None,
            candidate=raw_decision.candidate,
            confidence=raw_decision.confidence,
            raw_score=raw_decision.raw_score,
            runner_up=raw_decision.runner_up,
            runner_up_confidence=raw_decision.runner_up_confidence,
            margin=raw_decision.margin,
            reason="rearming_transition",
        )

    def _update_complete_on_lower(
        self,
        timestamp_ms: int,
        raw_decision: "ConfidenceDecision",
        *,
        eligible_label: str | None,
        eligible_score: float,
        is_direct_confirm: bool,
        detected_hands: int,
        pose_signature: tuple[float, ...] | None,
        suppress_confirm: bool,
        hands: Sequence["TrackedHand"],
        upper_body: object | None,
        aspect: float,
    ) -> tuple["ConfidenceDecision", SignEvent | None, StaticEventLifecycleState, SignEvent | None]:
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        opts = self.options

        if self.state is StaticEventLifecycleState.REARMING:
            if self._rearm_since_ms is None:
                self._rearm_since_ms = timestamp_ms
            if timestamp_ms - self._rearm_since_ms >= opts.rearm_settle_ms:
                self._rearm_since_ms = None
                self.state = StaticEventLifecycleState.WAITING
            elif detected_hands <= 0:
                if timestamp_ms <= self._recent_confirmed_until_ms and self._recent_confirmed_dec is not None:
                    return self._recent_confirmed_dec, None, StaticEventLifecycleState.CONFIRMED, self._recent_confirmed_event
                return self._rearming_decision(raw_decision, detected_hands), None, StaticEventLifecycleState.REARMING, None

        if suppress_confirm and not self._seg_active:
            return raw_decision, None, StaticEventLifecycleState.WAITING, None

        kin = _hand_vertical_kinematics(hands, upper_body, aspect) if detected_hands > 0 else None

        # 1. No usable hands visible: distinguish clean downward lowering exit vs transient occlusion gap.
        if detected_hands <= 0:
            self._resting_floor_scaled_y = None
            self._resting_floor_torso_y = None
            if self._seg_active:
                if self._absent_since_ms is None:
                    self._absent_since_ms = timestamp_ms
                absent_ms = timestamp_ms - self._absent_since_ms
                last_raw_y = self._last_kin[0] if self._last_kin is not None else 0.0
                last_scaled_y = self._last_kin[1] if self._last_kin is not None else 0.0
                last_scale = self._last_kin[2] if self._last_kin is not None else 0.08
                last_torso_y = self._last_kin[3] if self._last_kin is not None else None
                drop_palms = ((last_scaled_y - self._min_scaled_y) / max(0.015, last_scale)) if self._min_scaled_y is not None else 0.0
                exited_downward = bool(
                    self._lower_since_ms is not None
                    or (
                        self._had_raised_peak
                        and (
                            last_raw_y >= min(opts.lower_frame_y, 0.56)
                            or (last_torso_y is not None and last_torso_y >= 0.60)
                            or drop_palms >= 0.60
                            or self._last_down_vel >= 0.80
                        )
                    )
                )
                lower_elapsed = (
                    timestamp_ms - self._lower_since_ms
                    if self._lower_since_ms is not None
                    else absent_ms
                )
                if exited_downward and (lower_elapsed >= opts.neutral_lower_ms or absent_ms >= 60):
                    return self._finalize_segment(timestamp_ms, raw_decision, reason_prefix="lowered_exit")
                if absent_ms > opts.brief_gap_tolerance_ms and absent_ms >= 420:
                    core_check = self._core_summary()
                    if (
                        core_check is not None
                        and core_check[1] >= max(opts.confirm_min_frames, 4)
                        and core_check[2] >= max(opts.confirm_min_ms, 180)
                        and core_check[6] >= 0.65
                        and (core_check[4] >= 1 or core_check[3] >= max(opts.tentative_promote_min_avg_confidence, 0.48))
                    ):
                        return self._finalize_segment(timestamp_ms, raw_decision, reason_prefix="withdrawn_completed")
                if not exited_downward and absent_ms <= opts.brief_gap_tolerance_ms:
                    live_cand = self._current_core_candidate()
                    if live_cand is not None:
                        return self._pending_candidate_decision(
                            raw_decision, live_cand, self._candidate_progress_core(timestamp_ms), reason="candidate_brief_gap",
                        ), None, StaticEventLifecycleState.CANDIDATE, None
                if absent_ms >= opts.abandon_gap_ms or (not exited_downward and absent_ms > opts.brief_gap_tolerance_ms):
                    self._reset_segment_buffers()
                    self.state = StaticEventLifecycleState.WAITING
                    return raw_decision, None, self.state, None

            if timestamp_ms <= self._recent_confirmed_until_ms and self._recent_confirmed_dec is not None:
                return self._recent_confirmed_dec, None, StaticEventLifecycleState.CONFIRMED, self._recent_confirmed_event
            self.state = StaticEventLifecycleState.WAITING
            return raw_decision, None, StaticEventLifecycleState.WAITING, None

        # 2. Hands visible: analyze vertical kinematics for raised signing vs hand lowered.
        self._absent_since_ms = None
        down_vel = 0.0
        is_lowered_now = False
        if kin is not None:
            raw_y, scaled_y, palm_scale, torso_y = kin
            if self._last_kin is not None and self._last_kin_ts is not None and timestamp_ms > self._last_kin_ts:
                dt_s = max(0.015, (timestamp_ms - self._last_kin_ts) / 1000.0)
                down_vel = (scaled_y - self._last_kin[1]) / max(0.015, palm_scale) / dt_s
            self._last_kin = kin
            self._last_kin_ts = timestamp_ms
            self._last_down_vel = down_vel

            pose_raised = torso_y is not None and torso_y <= 0.78
            if torso_y is not None:
                self._min_torso_y = torso_y if self._min_torso_y is None else min(self._min_torso_y, torso_y)
            self._min_scaled_y = scaled_y if self._min_scaled_y is None else min(self._min_scaled_y, scaled_y)
            if pose_raised or len(self._seg_frames) >= 2:
                self._had_raised_peak = True

            pose_lowered = bool(
                torso_y is not None
                and self._had_raised_peak
                and self._min_torso_y is not None
                and (
                    (torso_y >= opts.lower_torso_y and (torso_y - self._min_torso_y) >= opts.lower_drop_torso_y)
                    or torso_y >= 1.05
                )
            )
            drop_palms = (scaled_y - self._min_scaled_y) / max(0.015, palm_scale)
            palm_lowered = bool(
                self._had_raised_peak
                and drop_palms >= opts.lower_drop_palms
                and (raw_y >= opts.lower_frame_y or torso_y is None)
            )
            is_lowered_now = pose_lowered or palm_lowered

            # If a previous sign already lowered to rest and the hand stays still down low, do not start a phantom sign.
            still_at_rest_floor = False
            if not self._seg_active:
                if self._resting_floor_torso_y is not None and torso_y is not None:
                    still_at_rest_floor = torso_y >= min(opts.lower_torso_y, self._resting_floor_torso_y - 0.12)
                elif self._resting_floor_scaled_y is not None:
                    still_at_rest_floor = scaled_y >= self._resting_floor_scaled_y - 0.65 * palm_scale
                if still_at_rest_floor:
                    is_lowered_now = True
                else:
                    self._resting_floor_scaled_y = None
                    self._resting_floor_torso_y = None
        else:
            # No geometry kwargs supplied cleanly -> infer active peak once >= 2 valid candidate frames collected
            if len(self._seg_frames) >= 2:
                self._had_raised_peak = True

        # Hand is currently lowered cleanly after active signing -> complete once neutral hold met.
        if is_lowered_now:
            if self._seg_active:
                if self._lower_since_ms is None:
                    self._lower_since_ms = timestamp_ms
                if timestamp_ms - self._lower_since_ms >= opts.neutral_lower_ms:
                    if kin is not None:
                        self._resting_floor_scaled_y = kin[1]
                        self._resting_floor_torso_y = kin[3]
                    return self._finalize_segment(timestamp_ms, raw_decision, reason_prefix="hand_lowered", keep_resting_floor=True)
                live_cand = self._current_core_candidate()
                self.state = StaticEventLifecycleState.FINALIZING
                return self._pending_candidate_decision(
                    raw_decision, live_cand or raw_decision.candidate, 0.96, reason="finalizing_hand_lower",
                ), None, StaticEventLifecycleState.FINALIZING, None
            if timestamp_ms <= self._recent_confirmed_until_ms and self._recent_confirmed_dec is not None:
                return self._recent_confirmed_dec, None, StaticEventLifecycleState.CONFIRMED, self._recent_confirmed_event
            self.state = StaticEventLifecycleState.WAITING
            return ConfidenceDecision(
                state=RecognitionState.UNKNOWN, label=None, candidate=None,
                confidence=raw_decision.confidence, raw_score=raw_decision.raw_score,
                runner_up=None, runner_up_confidence=None, margin=0.0, reason="hands_lowered_neutral",
            ), None, StaticEventLifecycleState.WAITING, None

        # Hand is actively raised: clear previous post-confirm display hold so next GREY candidate takes focus!
        self._lower_since_ms = None
        self._recent_confirmed_until_ms = -1
        self._recent_confirmed_dec = None
        self._recent_confirmed_event = None
        if suppress_confirm:
            # A dynamic J/Z stroke is underway while hand stays raised: freeze static votes without discarding prior settled core,
            # allowing hand-lowering completion above to still work cleanly if this drop is a lowering stroke.
            if self._seg_active and (live_cand := self._current_core_candidate()) is not None:
                return (
                    self._pending_candidate_decision(
                        raw_decision, live_cand, self._candidate_progress_core(timestamp_ms), reason="candidate_motion_paused",
                    ),
                    None,
                    StaticEventLifecycleState.CANDIDATE,
                    None,
                )
            return raw_decision, None, StaticEventLifecycleState.SIGNING, None
        if not self._seg_active:
            self._seg_active = True

        is_tail = down_vel >= 2.2
        self._seg_frames.append((
            timestamp_ms, eligible_label, eligible_score, is_direct_confirm,
            detected_hands, is_tail, pose_signature, raw_decision,
        ))
        if len(self._seg_frames) > 120:
            self._seg_frames.pop(0)

        # Continuous signing fallback: if a clear prior settled sign transitions cleanly into a distinct pose
        # without full hand lowering, finalize the prior segment ONCE and seed the new candidate!
        if len(self._seg_frames) >= opts.switch_min_prior_frames + opts.switch_label_min_frames:
            newest_lbl = self._seg_frames[-1][1]
            if newest_lbl is not None:
                run_start = len(self._seg_frames) - 1
                while run_start > 0 and self._seg_frames[run_start - 1][1] == newest_lbl:
                    run_start -= 1
                tail_slice = self._seg_frames[run_start:]
                if (
                    len(tail_slice) >= opts.switch_label_min_frames
                    and (tail_slice[-1][0] - tail_slice[0][0]) >= opts.switch_label_min_ms
                ):
                    prior_rows = self._seg_frames[:run_start]
                    prior_cand = self._core_summary(prior_rows)
                    if (
                        prior_cand is not None
                        and prior_cand[0] != newest_lbl
                        and prior_cand[1] >= opts.switch_min_prior_frames
                        and prior_cand[2] >= opts.switch_min_prior_ms
                    ):
                        sig_before = next((r[6] for r in reversed(prior_rows) if r[6] is not None), None)
                        sig_now = tail_slice[-1][6]
                        shifted = sig_before is None or sig_now is None or _signature_distance(sig_before, sig_now) >= 0.18
                        if shifted:
                            conf_dec, ev, _, _ = self._finalize_segment(
                                tail_slice[0][0] - 1,
                                raw_decision,
                                override_rows=prior_rows,
                                reason_prefix="sign_transition",
                                keep_recent_hold=False,
                            )
                            if ev is not None:
                                # Immediately seed new candidate B cleanly in GREY so UI doesn't flash dead space.
                                self._seg_active = True
                                self._seg_frames = list(tail_slice)
                                self._had_raised_peak = True
                                self._candidate_label = newest_lbl
                                return conf_dec, ev, StaticEventLifecycleState.CONFIRMED, ev

        live_cand = self._current_core_candidate()
        if live_cand is not None:
            self._candidate_label = live_cand
            self.state = StaticEventLifecycleState.CANDIDATE
            return (
                self._pending_candidate_decision(
                    raw_decision, live_cand, self._candidate_progress_core(timestamp_ms), reason="live_candidate_signing",
                ),
                None,
                StaticEventLifecycleState.CANDIDATE,
                None,
            )

        self.state = StaticEventLifecycleState.SIGNING
        signing_dec = ConfidenceDecision(
            state=raw_decision.state if raw_decision.state in (RecognitionState.UNCERTAIN, RecognitionState.UNKNOWN) else RecognitionState.UNCERTAIN,
            label=None,
            candidate=raw_decision.candidate,
            confidence=raw_decision.confidence,
            raw_score=raw_decision.raw_score,
            runner_up=raw_decision.runner_up,
            runner_up_confidence=raw_decision.runner_up_confidence,
            margin=raw_decision.margin,
            reason=raw_decision.reason or "signing_in_progress",
            promotion_progress=0.15,
        )
        return signing_dec, None, StaticEventLifecycleState.SIGNING, None

    def _core_rows(self, rows: list | None = None) -> list:
        src = self._seg_frames if rows is None else rows
        core = [r for r in src if not r[5]]
        return core if len(core) >= 2 else src

    def _core_summary(self, rows: list | None = None) -> tuple[str, int, int, float, int, int, float, int, "ConfidenceDecision"] | None:
        core = self._core_rows(rows)
        valid = [r for r in core if r[1] is not None]
        if not valid:
            return None
        weights: Counter[str] = Counter()
        for r in valid:
            weights[r[1]] += 1
        winner, win_count = weights.most_common(1)[0]
        win_rows = [r for r in valid if r[1] == winner]
        span_ms = (win_rows[-1][0] - win_rows[0][0]) if len(win_rows) >= 2 else 0
        avg_conf = sum(r[2] for r in win_rows) / max(1, len(win_rows))
        direct_cnt = sum(1 for r in win_rows if r[3])
        hands_mode = Counter(r[4] for r in win_rows).most_common(1)[0][0]
        dominance = win_count / max(1, len(core))
        last_dec = win_rows[-1][7]
        return winner, win_count, span_ms, avg_conf, direct_cnt, hands_mode, dominance, win_rows[0][0], last_dec

    def _current_core_candidate(self) -> str | None:
        summary = self._core_summary()
        if summary is None:
            return None
        return summary[0]

    def _candidate_progress_core(self, timestamp_ms: int) -> float:
        summary = self._core_summary()
        if summary is None:
            return 0.15
        _, win_count, span_ms, _, _, _, _, _, _ = summary
        p_frames = win_count / max(1, self.options.confirm_min_frames)
        p_time = span_ms / max(1, self.options.confirm_min_ms)
        return round(float(max(0.15, min(0.95, min(p_frames, p_time)))), 3)

    def _pending_candidate_decision(
        self,
        raw_decision: "ConfidenceDecision",
        candidate: str | None,
        progress: float,
        *,
        reason: str,
    ) -> "ConfidenceDecision":
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        return ConfidenceDecision(
            state=RecognitionState.TENTATIVE if candidate else raw_decision.state,
            label=None,
            candidate=candidate,
            confidence=raw_decision.confidence,
            raw_score=raw_decision.raw_score,
            runner_up=raw_decision.runner_up,
            runner_up_confidence=raw_decision.runner_up_confidence,
            margin=raw_decision.margin,
            reason=reason,
            promotion_progress=progress,
        )

    def _finalize_segment(
        self,
        timestamp_ms: int,
        raw_decision: "ConfidenceDecision",
        *,
        override_rows: list | None = None,
        reason_prefix: str = "completed",
        keep_recent_hold: bool = True,
        keep_resting_floor: bool = False,
    ) -> tuple["ConfidenceDecision", SignEvent | None, StaticEventLifecycleState, SignEvent | None]:
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        opts = self.options
        summary = self._core_summary(override_rows)
        if override_rows is None:
            self._reset_segment_buffers(keep_resting_floor=keep_resting_floor)

        if summary is None:
            self.state = StaticEventLifecycleState.WAITING
            return ConfidenceDecision(
                state=RecognitionState.UNKNOWN, label=None, candidate=raw_decision.candidate,
                confidence=raw_decision.confidence, raw_score=raw_decision.raw_score,
                runner_up=raw_decision.runner_up, runner_up_confidence=raw_decision.runner_up_confidence,
                margin=raw_decision.margin, reason=f"{reason_prefix}_unclear",
            ), None, StaticEventLifecycleState.WAITING, None

        winner, win_count, span_ms, avg_conf, direct_cnt, hands_mode, dominance, start_ms, sample_dec = summary
        core_valid_count = sum(1 for r in self._core_rows(override_rows) if r[1] is not None)
        valid_dominance = win_count / max(1, core_valid_count)
        dominance_ok = dominance >= opts.min_dominant_ratio or (
            valid_dominance >= 0.72 and dominance >= max(0.50, opts.min_dominant_ratio - 0.12)
        )
        strong_enough = (
            win_count >= opts.confirm_min_frames
            and span_ms >= opts.confirm_min_ms
            and dominance_ok
            and (direct_cnt >= 1 or (win_count >= opts.tentative_promote_min_frames and avg_conf >= opts.tentative_promote_min_avg_confidence))
        )
        if not strong_enough:
            self._rearm_since_ms = timestamp_ms
            self.state = StaticEventLifecycleState.REARMING
            unc_dec = ConfidenceDecision(
                state=RecognitionState.TENTATIVE if win_count >= 2 and avg_conf >= 0.45 else RecognitionState.UNCERTAIN,
                label=None,
                candidate=winner,
                confidence=round(avg_conf, 4),
                raw_score=sample_dec.raw_score,
                runner_up=sample_dec.runner_up,
                runner_up_confidence=sample_dec.runner_up_confidence,
                margin=sample_dec.margin,
                reason=f"{reason_prefix}_insufficient_confidence",
                promotion_progress=round(min(0.9, avg_conf), 3),
            )
            return unc_dec, None, StaticEventLifecycleState.REARMING, None

        end_ms = max(start_ms + 1, timestamp_ms)
        event = SignEvent(
            label=winner,
            start_ms=start_ms,
            end_ms=end_ms,
            duration_ms=end_ms - start_ms,
            supporting_frames=win_count,
            support_duration_ms=span_ms,
            average_model_score=round(avg_conf, 4),
            detected_hands=hands_mode,
        )
        conf_dec = ConfidenceDecision(
            state=RecognitionState.CONFIRMED,
            label=winner,
            candidate=winner,
            confidence=round(avg_conf, 4),
            raw_score=sample_dec.raw_score,
            runner_up=sample_dec.runner_up,
            runner_up_confidence=sample_dec.runner_up_confidence,
            margin=sample_dec.margin,
            reason=f"{reason_prefix}_confirmed",
            promotion_progress=1.0,
        )
        if keep_recent_hold:
            self._recent_confirmed_until_ms = timestamp_ms + opts.confirm_display_hold_ms
            self._recent_confirmed_dec = conf_dec
            self._recent_confirmed_event = event
        self._rearm_since_ms = timestamp_ms
        self.state = StaticEventLifecycleState.CONFIRMED
        return conf_dec, event, StaticEventLifecycleState.CONFIRMED, event

    def finalize_eof(self, timestamp_ms: int) -> tuple["ConfidenceDecision", SignEvent | None]:
        """Flush a settled raised sign at video EOF without inventing weak fragments."""
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        if not self._seg_active or not self._seg_frames:
            return ConfidenceDecision(
                state=RecognitionState.UNKNOWN, label=None, candidate=None,
                confidence=None, raw_score=None, runner_up=None,
                runner_up_confidence=None, margin=0.0, reason="eof_empty",
            ), None
        dec, ev, _, _ = self._finalize_segment(
            timestamp_ms,
            self._seg_frames[-1][7],
            reason_prefix="eof_completed",
            keep_recent_hold=False,
        )
        return dec, ev

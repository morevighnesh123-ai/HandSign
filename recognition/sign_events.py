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
    """Explicit event lifecycle preventing duplicate emissions and noise flickering."""

    IDLE = "IDLE"
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"
    LOCKED = "LOCKED"
    REARMING = "REARMING"


@dataclass(frozen=True, slots=True)
class StaticStateMachineOptions:
    """Configurable temporal & pose-transition rules for static Alphabet / Number events."""

    confirm_min_frames: int = 4
    confirm_min_ms: int = 240
    tentative_promote_min_frames: int = 6
    tentative_promote_min_ms: int = 340
    tentative_promote_min_avg_confidence: float = 0.52
    min_dominant_ratio: float = 0.72
    brief_gap_tolerance_ms: int = 240
    unlock_release_ms: int = 220
    unlock_pose_shift_palms: float = 0.36
    switch_label_min_ms: int = 180
    rearm_settle_ms: int = 100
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


class StaticSignEventStateMachine:
    """Temporal static sign event engine: IDLE -> CANDIDATE -> CONFIRMED -> LOCKED -> REARMING."""

    def __init__(
        self,
        options: StaticStateMachineOptions = StaticStateMachineOptions(),
        *,
        hand_counts: Mapping[str, tuple[int, ...]] = LIVE_EVIDENCE_HAND_COUNTS,
    ) -> None:
        self.options = options
        self._hand_counts = hand_counts
        self.state: StaticEventLifecycleState = StaticEventLifecycleState.IDLE
        self._votes: deque[tuple[int, str | None, float, bool, int]] = deque()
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
        return self._locked_event

    def reset(self) -> None:
        self.state = StaticEventLifecycleState.IDLE
        self._votes.clear()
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

    def force_rearm(self, timestamp_ms: int) -> None:
        """Move cleanly into REARMING (used after Dynamic J/Z steals focus)."""
        self._votes.clear()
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
    ) -> tuple["ConfidenceDecision", SignEvent | None, StaticEventLifecycleState, SignEvent | None]:
        from recognition.confidence_state import ConfidenceDecision, RecognitionState

        opts = self.options

        # Prune vote buffer to sliding window.
        while self._votes and timestamp_ms - self._votes[0][0] > opts.history_window_ms:
            self._votes.popleft()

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

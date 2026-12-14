"""Group compatible static predictions on the source video's timeline."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from string import ascii_uppercase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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

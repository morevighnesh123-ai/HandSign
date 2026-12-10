"""Measure the existing static recognizer against explicitly chosen prompts."""

import csv
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import monotonic_ns

from recognition.sign_events import (
    LIVE_EVIDENCE_HAND_COUNTS, STATIC_EVIDENCE_HAND_COUNTS, LiveSignStabilizer, SignEvent, StabilizationOptions,
    frame_evidence_rejection,
)
from recognition.video_analysis import FramePrediction

_LOG = logging.getLogger(__name__)

CONTROL_PROMPTS = {
    "no_hands": "No hands visible",
    "neutral": "Neutral hand position",
    "one_fist": "One closed fist",
    "two_fists": "Two closed fists",
    "relaxed_hands": "Both hands relaxed",
    "random_two_hands": "Random two-hand positions",
    "unsupported_pose": "Out-of-vocabulary pose",
    "transition": "Transition between two gestures",
    "rapid_changes": "Quick hand-position changes",
}
_NEGATIVE_CONTROLS = {
    "no_hands", "neutral", "one_fist", "two_fists", "relaxed_hands", "random_two_hands", "unsupported_pose",
}


@dataclass(frozen=True, slots=True)
class TrialResult:
    prompt: str
    intended_gesture: str | None
    started_at_utc: str
    duration_ms: int
    outcome: str
    predicted_gesture: str | None
    uncalibrated_model_score: float | None
    detected_hands: int | None
    detected_hand_counts: dict[str, int]
    frames_observed: int
    raw_model_vote_frames: int
    frames_with_predictions: int
    incorrect_prediction_frames: int | None
    withheld_frames: int
    accepted_events: tuple[SignEvent, ...]
    stabilization: StabilizationOptions
    vocabulary: str | None = None


@dataclass(slots=True)
class _ActiveTrial:
    prompt: str
    started_at_utc: str
    started_ns: int
    stabilizer: LiveSignStabilizer
    vocabulary: str | None
    hands: Counter[str] = field(default_factory=Counter)
    events: list[SignEvent] = field(default_factory=list)
    first_frame_ms: int | None = None
    last_frame_ms: int | None = None
    vote_frames: int = 0
    predicted_frames: int = 0
    incorrect_frames: int = 0


class TrialCapture:
    """Count every processed observation in a trial, independently of the preview refresh rate."""

    def __init__(self, options: StabilizationOptions,
                 *, hand_counts: Mapping[str, tuple[int, ...]] = STATIC_EVIDENCE_HAND_COUNTS,
                 diagnostics: bool = False) -> None:
        self.options = options
        self._hand_counts = hand_counts
        self._diagnostics = diagnostics
        self._lock = Lock()
        self._trial: _ActiveTrial | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._trial is not None

    def start(self, prompt: str, *, vocabulary: str | None = None) -> None:
        if prompt not in self._hand_counts and prompt not in CONTROL_PROMPTS:
            raise ValueError("Choose a supported gesture or a validation scenario.")
        with self._lock:
            if self._trial is not None:
                raise RuntimeError("A validation trial is already active.")
            self._trial = _ActiveTrial(
                prompt, datetime.now(UTC).isoformat(), monotonic_ns(),
                LiveSignStabilizer(self.options, hand_counts=self._hand_counts), vocabulary,
            )

    def observe(self, row: FramePrediction, captured_at_ns: int) -> None:
        with self._lock:
            trial = self._trial
            if trial is None or captured_at_ns < trial.started_ns:
                return
            if trial.first_frame_ms is None:
                trial.first_frame_ms = row.timestamp_ms
            trial.last_frame_ms = row.timestamp_ms
            hands = row.detected_hands
            trial.hands[str(hands) if hands is not None else "unknown"] += 1
            trial.vote_frames += row.raw_model_label is not None
            eligible = frame_evidence_rejection(row, self.options, hand_counts=self._hand_counts) is None
            trial.predicted_frames += eligible
            trial.incorrect_frames += eligible and row.predicted_label != trial.prompt
            if (event := trial.stabilizer.update(row)) is not None:
                trial.events.append(event)

    def stop(self, *, interrupted: bool = False) -> TrialResult | None:
        with self._lock:
            stopped_ns = monotonic_ns()
            trial, self._trial = self._trial, None
        if trial is None:
            return None
        intended = trial.prompt if trial.prompt in self._hand_counts else None
        observed = trial.hands.total()
        labels = {event.label for event in trial.events}
        if interrupted:
            outcome = "interrupted"
        elif not observed:
            outcome = "no_frames"
        elif intended is not None:
            outcome = "no_prediction" if not labels else "correct" if labels == {intended} else "incorrect"
        elif trial.prompt in _NEGATIVE_CONTROLS:
            outcome = "false_accept" if labels else "no_acceptance"
        else:
            outcome = "observed"
        # Event times are relative to the first captured frame in this trial.
        offset = trial.first_frame_ms or 0
        events = tuple(
            replace(event, start_ms=event.start_ms - offset, end_ms=event.end_ms - offset)
            for event in trial.events
        )
        primary = events[0] if events else None
        result = TrialResult(
            trial.prompt, intended, trial.started_at_utc, (stopped_ns - trial.started_ns) // 1_000_000, outcome,
            primary.label if primary else None, primary.average_model_score if primary else None,
            primary.detected_hands if primary else None, dict(sorted(trial.hands.items())), observed,
            trial.vote_frames, trial.predicted_frames, trial.incorrect_frames if intended else None,
            observed - trial.predicted_frames, events, self.options, trial.vocabulary,
        )
        if self._diagnostics:
            _LOG.info("live_trial %s", json.dumps({
                "prompt": result.prompt, "intended_gesture": result.intended_gesture,
                "vocabulary": result.vocabulary, "first_frame_ms": trial.first_frame_ms,
                "last_frame_ms": trial.last_frame_ms, "outcome": result.outcome,
                "frames_observed": result.frames_observed, "detected_hand_counts": result.detected_hand_counts,
                "frames_with_predictions": result.frames_with_predictions,
                "accepted_labels": [event.label for event in result.accepted_events],
            }, separators=(",", ":")))
        return result


def summarize_trials(trials: Sequence[TrialResult]) -> dict:
    outcomes = ("correct", "incorrect", "no_prediction")
    counts = {label: Counter() for label in LIVE_EVIDENCE_HAND_COUNTS}
    controls = {name: Counter() for name in CONTROL_PROMPTS}
    columns = (*LIVE_EVIDENCE_HAND_COUNTS, "Mixed", "No prediction")
    matrix = {label: dict.fromkeys(columns, 0) for label in LIVE_EVIDENCE_HAND_COUNTS}
    for trial in trials:
        if trial.intended_gesture is None:
            controls[trial.prompt][trial.outcome] += 1
        elif trial.outcome in outcomes:
            label = trial.intended_gesture
            counts[label][trial.outcome] += 1
            predictions = {event.label for event in trial.accepted_events}
            column = "Mixed" if len(predictions) > 1 else trial.predicted_gesture or "No prediction"
            matrix[label][column] += 1

    def accuracy(row: Counter) -> dict:
        total = row.total()
        return {"scored_trials": total, **{key: row[key] for key in outcomes},
                "observed_accuracy": row["correct"] / total if total else None}

    overall = accuracy(sum(counts.values(), Counter()))
    return {
        "total_trials": len(trials),
        **overall,
        "per_gesture": {name: accuracy(row) for name, row in counts.items()},
        "controls": {name: dict(row) for name, row in controls.items()},
        "excluded_trials": sum(trial.outcome in {"interrupted", "no_frames"} for trial in trials),
        "confusion_matrix": matrix if overall["scored_trials"] else None,
    }


def export_trials(destination: Path, trials: Sequence[TrialResult]) -> None:
    rows = [asdict(trial) for trial in trials]
    if destination.suffix.lower() == ".json":
        payload = {"schema_version": 1, "summary": summarize_trials(trials), "trials": rows}
        destination.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif destination.suffix.lower() == ".csv":
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[item.name for item in fields(TrialResult)])
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(value, allow_nan=False) if isinstance(value, (dict, list, tuple)) else value
                    for key, value in row.items()
                })
    else:
        raise ValueError("Choose a .csv or .json filename.")

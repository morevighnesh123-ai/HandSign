"""Predictions and per-frame decisions from the static classifiers."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Prediction:
    label: str
    probabilities: dict[str, float]


@dataclass(frozen=True, slots=True)
class PoseDecision:
    vote: Prediction
    rejection: str | None
    margin: float

    @property
    def score(self) -> float:
        return self.vote.probabilities[self.vote.label]


@dataclass(slots=True)
class LiveFrameTrace:
    """Optional telemetry for the work actually attempted on one camera frame."""

    stage: str | None = None
    features_extracted: bool = False
    feature_count: int | None = None
    legacy: PoseDecision | None = None
    alphabet: PoseDecision | None = None
    alphabet_status: str = "not_run"
    alphabet_score_floor: float | None = None
    routed_model: str | None = None
    feature_slot_track_ids: tuple[int, ...] | None = None

"""Controlled four-state confidence decisions, validation calibration, and temporal accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import exp, isfinite, log

import numpy as np

from recognition.sign_events import SignEvent


class RecognitionState(StrEnum):
    """Four-state output separating confirmed output from plausible and rejected signs."""

    CONFIRMED = "CONFIRMED"
    TENTATIVE = "TENTATIVE"
    UNCERTAIN = "UNCERTAIN"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class ConfidenceCalibration:
    """Monotonic logistic calibrator mapping raw scores into empirical confidence in [0, 1]."""

    slope: float = 1.0
    intercept: float = 0.0
    passthrough: bool = True

    def calibrate(self, raw_score: float | None) -> float | None:
        if raw_score is None or not isfinite(raw_score):
            return None
        clipped = max(0.0, min(1.0, float(raw_score)))
        if self.passthrough:
            return clipped
        logit = log(max(clipped, 1e-4) / max(1.0 - clipped, 1e-4))
        z = self.slope * logit + self.intercept
        z = max(-20.0, min(20.0, z))
        return float(1.0 / (1.0 + exp(-z)))


def fit_platt_calibrator(raw_scores: np.ndarray, is_correct: np.ndarray) -> ConfidenceCalibration:
    """Fit a monotonic logistic calibration curve strictly on validation predictions."""
    scores = np.asarray(raw_scores, dtype=float)
    labels = np.asarray(is_correct, dtype=int)
    if len(scores) < 20 or len(np.unique(labels)) < 2:
        return ConfidenceCalibration(passthrough=True)
    from sklearn.linear_model import LogisticRegression

    clipped = np.clip(scores, 1e-4, 1.0 - 1e-4)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(C=2.0, solver="lbfgs")
    lr.fit(logits, labels)
    slope = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])
    if not isfinite(slope) or slope <= 0.05:
        return ConfidenceCalibration(passthrough=True)
    return ConfidenceCalibration(slope=slope, intercept=intercept, passthrough=False)


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    """Bounded thresholds separating CONFIRMED, TENTATIVE, UNCERTAIN, and UNKNOWN."""

    name: str
    confirm_confidence: float
    tentative_confidence: float
    confirm_margin: float
    tentative_margin: float
    calibrator: ConfidenceCalibration = ConfidenceCalibration()


# Validation-calibrated conservative profiles for each HandSign recognition route.
DEFAULT_STATIC_ALPHABET_PROFILE = CalibrationProfile(
    name="static_alphabet",
    confirm_confidence=0.56,
    tentative_confidence=0.40,
    confirm_margin=0.12,
    tentative_margin=0.08,
)
DEFAULT_NUMBER_PROFILE = CalibrationProfile(
    name="numbers",
    confirm_confidence=0.72,
    tentative_confidence=0.48,
    confirm_margin=0.18,
    tentative_margin=0.10,
)
DEFAULT_DYNAMIC_JZ_PROFILE = CalibrationProfile(
    name="dynamic_jz",
    confirm_confidence=0.60,
    tentative_confidence=0.40,
    confirm_margin=0.08,
    tentative_margin=0.05,
)
DEFAULT_WORD_PROFILE = CalibrationProfile(
    name="word_mode",
    confirm_confidence=0.55,
    tentative_confidence=0.40,
    confirm_margin=0.12,
    tentative_margin=0.06,
)


@dataclass(frozen=True, slots=True)
class ConfidenceDecision:
    """Standardized 4-state output usable by live UI, Sentence Builder, images, and videos."""

    state: RecognitionState
    label: str | None  # Populated ONLY when state == RecognitionState.CONFIRMED
    candidate: str | None
    confidence: float | None
    raw_score: float | None
    runner_up: str | None
    runner_up_confidence: float | None
    margin: float
    reason: str
    promotion_progress: float = 0.0

    @property
    def display_label(self) -> str:
        if self.state is RecognitionState.CONFIRMED and self.label:
            return self.label
        if self.state is RecognitionState.TENTATIVE and self.candidate:
            return self.candidate
        if self.state is RecognitionState.UNCERTAIN:
            return "Uncertain sign"
        return "Unknown sign"

    @property
    def status_badge(self) -> str:
        return self.state.value


def classify_confidence_state(
    probabilities: dict[str, float] | None,
    *,
    profile: CalibrationProfile,
    confirm_override: float | None = None,
    hard_rejection: str | None = None,
    ood_rejected: bool = False,
    ood_near_miss: bool = False,
) -> ConfidenceDecision:
    """Assign CONFIRMED, TENTATIVE, UNCERTAIN, or UNKNOWN from top-two scores & controls."""
    if not probabilities or hard_rejection in ("no_hands", "invalid_frame"):
        return ConfidenceDecision(
            state=RecognitionState.UNKNOWN if hard_rejection else RecognitionState.UNCERTAIN,
            label=None,
            candidate=None,
            confidence=None,
            raw_score=None,
            runner_up=None,
            runner_up_confidence=None,
            margin=0.0,
            reason=hard_rejection or "no_prediction",
        )

    ranked = sorted(
        ((label, float(prob)) for label, prob in probabilities.items() if isfinite(prob)),
        key=lambda item: (-item[1], item[0]),
    )
    if not ranked:
        return ConfidenceDecision(
            state=RecognitionState.UNKNOWN,
            label=None,
            candidate=None,
            confidence=None,
            raw_score=None,
            runner_up=None,
            runner_up_confidence=None,
            margin=0.0,
            reason="non_finite_probabilities",
        )

    best_label, raw_best = ranked[0]
    runner_label, raw_runner = ranked[1] if len(ranked) > 1 else (None, 0.0)
    cal_best = profile.calibrator.calibrate(raw_best)
    cal_runner = profile.calibrator.calibrate(raw_runner) if runner_label is not None else 0.0
    conf = cal_best if cal_best is not None else raw_best
    runner_conf = cal_runner if cal_runner is not None else raw_runner
    margin = float(max(0.0, raw_best - raw_runner))
    confirm_floor = profile.confirm_confidence if confirm_override is None else float(confirm_override)
    tentative_floor = min(profile.tentative_confidence, confirm_floor)

    if hard_rejection in (
        "incompatible_hand_count", "unsupported_pose", "outside_selected_vocabulary",
        "word_control_match", "unrelated_motion",
    ) or ood_rejected:
        return ConfidenceDecision(
            state=RecognitionState.UNKNOWN,
            label=None,
            candidate=best_label if conf >= tentative_floor else None,
            confidence=conf,
            raw_score=raw_best,
            runner_up=runner_label,
            runner_up_confidence=runner_conf,
            margin=margin,
            reason=hard_rejection or "ood_rejected",
        )

    if hard_rejection in ("requires_motion", "number_letter_conflict", "unusable_features", "word_incomplete"):
        return ConfidenceDecision(
            state=RecognitionState.UNCERTAIN,
            label=None,
            candidate=best_label if conf >= tentative_floor else None,
            confidence=conf,
            raw_score=raw_best,
            runner_up=runner_label,
            runner_up_confidence=runner_conf,
            margin=margin,
            reason=hard_rejection,
        )

    # Normal confirmation requires clearing confirm floor, margin, and no hard ambiguity/disagreement.
    if (
        hard_rejection is None
        and not ood_near_miss
        and raw_best >= confirm_floor
        and margin >= profile.confirm_margin
    ):
        return ConfidenceDecision(
            state=RecognitionState.CONFIRMED,
            label=best_label,
            candidate=best_label,
            confidence=conf,
            raw_score=raw_best,
            runner_up=runner_label,
            runner_up_confidence=runner_conf,
            margin=margin,
            reason="confirmed",
            promotion_progress=1.0,
        )

    # Ambiguity guard: top two candidates too close -> UNCERTAIN instead of guessing arbitrarily.
    if hard_rejection == "ambiguous_model_vote" or margin < profile.tentative_margin:
        if raw_best < tentative_floor * 0.7:
            return ConfidenceDecision(
                state=RecognitionState.UNKNOWN,
                label=None,
                candidate=None,
                confidence=conf,
                raw_score=raw_best,
                runner_up=runner_label,
                runner_up_confidence=runner_conf,
                margin=margin,
                reason="low_confidence_unknown",
            )
        return ConfidenceDecision(
            state=RecognitionState.UNCERTAIN,
            label=None,
            candidate=best_label,
            confidence=conf,
            raw_score=raw_best,
            runner_up=runner_label,
            runner_up_confidence=runner_conf,
            margin=margin,
            reason=hard_rejection or "ambiguous_top_two",
        )

    # Bounded tentative band: below confirm floor (or marginal OOD/margin), above tentative floor with clear margin.
    if raw_best >= tentative_floor and margin >= profile.tentative_margin:
        span = max(confirm_floor - tentative_floor, 0.05)
        progress = max(0.05, min(0.95, (raw_best - tentative_floor) / span))
        return ConfidenceDecision(
            state=RecognitionState.TENTATIVE,
            label=None,
            candidate=best_label,
            confidence=conf,
            raw_score=raw_best,
            runner_up=runner_label,
            runner_up_confidence=runner_conf,
            margin=margin,
            reason=hard_rejection or "tentative_candidate",
            promotion_progress=float(progress),
        )

    if raw_best >= tentative_floor * 0.65:
        return ConfidenceDecision(
            state=RecognitionState.UNCERTAIN,
            label=None,
            candidate=best_label,
            confidence=conf,
            raw_score=raw_best,
            runner_up=runner_label,
            runner_up_confidence=runner_conf,
            margin=margin,
            reason=hard_rejection or "low_confidence",
        )

    return ConfidenceDecision(
        state=RecognitionState.UNKNOWN,
        label=None,
        candidate=None,
        confidence=conf,
        raw_score=raw_best,
        runner_up=runner_label,
        runner_up_confidence=runner_conf,
        margin=margin,
        reason=hard_rejection or "unknown_sign",
    )


def distance_to_confidence(
    distance: float | None,
    max_distance: float,
    runner_distance: float | None = None,
) -> tuple[float, float]:
    """Convert template distance into a monotonic [0, 1] confidence anchored at `max_distance`."""
    if distance is None or not isfinite(distance) or max_distance <= 0:
        return 0.0, 0.0
    d = max(0.0, float(distance))
    ratio = d / max_distance
    # Anchored piecewise curve: in-bound distances map to [0.62, 1.00], near-misses decay through TENTATIVE.
    if ratio <= 1.0:
        score = 1.0 - 0.38 * ratio
    else:
        score = 0.60 * exp(-2.0 * (ratio - 1.0))
    score = max(0.0, min(1.0, score))
    if runner_distance is not None and isfinite(runner_distance):
        rratio = max(0.0, float(runner_distance)) / max_distance
        runner_score = (1.0 - 0.38 * rratio) if rratio <= 1.0 else (0.60 * exp(-2.0 * (rratio - 1.0)))
        margin = max(0.0, score - max(0.0, min(1.0, runner_score)))
    else:
        margin = score
    return float(score), float(margin)


class TemporalConfidenceAccumulator:
    """Aggregate consecutive frame evidence so steady tentative candidates promote safely."""

    def __init__(
        self,
        *,
        promote_min_frames: int = 5,
        promote_min_ms: int = 240,
        promote_min_avg_confidence: float = 0.50,
        max_gap_ms: int = 220,
        release_ms: int = 280,
    ) -> None:
        self.promote_min_frames = promote_min_frames
        self.promote_min_ms = promote_min_ms
        self.promote_min_avg_confidence = promote_min_avg_confidence
        self.max_gap_ms = max_gap_ms
        self.release_ms = release_ms
        self._candidate: str | None = None
        self._start_ms: int = 0
        self._last_ms: int = 0
        self._support_frames: int = 0
        self._score_sum: float = 0.0
        self._hands_sum: int = 0
        self._promoted_label: str | None = None
        self._promoted_last_ms: int = 0
        self._non_matching_since_ms: int | None = None

    def reset(self) -> None:
        self._candidate = None
        self._start_ms = 0
        self._last_ms = 0
        self._support_frames = 0
        self._score_sum = 0.0
        self._hands_sum = 0
        self._non_matching_since_ms = None

    def update(
        self,
        timestamp_ms: int,
        decision: ConfidenceDecision,
        *,
        detected_hands: int = 1,
    ) -> tuple[ConfidenceDecision, SignEvent | None]:
        """Feed one frame's 4-state decision; return possibly promoted decision and new SignEvent."""
        if self._promoted_label is not None and timestamp_ms - self._promoted_last_ms > self.release_ms:
            self._promoted_label = None

        if decision.state is RecognitionState.CONFIRMED and decision.label is not None:
            self.reset()
            self._promoted_label = decision.label
            self._promoted_last_ms = timestamp_ms
            return decision, None

        if decision.state is RecognitionState.UNKNOWN:
            self.reset()
            return decision, None

        if decision.state is not RecognitionState.TENTATIVE or decision.candidate is None:
            # Tolerate brief tracking drops; expire accumulator once gap exceeds max_gap_ms.
            if self._candidate is not None and timestamp_ms - self._last_ms > self.max_gap_ms:
                self.reset()
            return decision, None

        cand = decision.candidate
        score = decision.confidence if decision.confidence is not None else 0.0
        if self._candidate != cand or (timestamp_ms - self._last_ms > self.max_gap_ms):
            self._candidate = cand
            self._start_ms = timestamp_ms
            self._last_ms = timestamp_ms
            self._support_frames = 1
            self._score_sum = score
            self._hands_sum = detected_hands
        else:
            self._last_ms = timestamp_ms
            self._support_frames += 1
            self._score_sum += score
            self._hands_sum += detected_hands

        span_ms = self._last_ms - self._start_ms
        avg_conf = self._score_sum / self._support_frames
        frame_progress = self._support_frames / max(1, self.promote_min_frames)
        time_progress = span_ms / max(1, self.promote_min_ms)
        progress = max(decision.promotion_progress, min(1.0, min(frame_progress, time_progress)))

        # Avoid duplicate rapid re-emission while holding same promoted sign before release pause.
        already_holding = self._promoted_label == cand
        if (
            not already_holding
            and self._support_frames >= self.promote_min_frames
            and span_ms >= self.promote_min_ms
            and avg_conf >= self.promote_min_avg_confidence
        ):
            event = SignEvent(
                label=cand,
                start_ms=self._start_ms,
                end_ms=self._last_ms,
                duration_ms=span_ms,
                supporting_frames=self._support_frames,
                support_duration_ms=span_ms,
                average_model_score=round(avg_conf, 4),
                detected_hands=max(1, round(self._hands_sum / self._support_frames)),
            )
            self._promoted_label = cand
            self._promoted_last_ms = timestamp_ms
            promoted = ConfidenceDecision(
                state=RecognitionState.CONFIRMED,
                label=cand,
                candidate=cand,
                confidence=round(avg_conf, 4),
                raw_score=decision.raw_score,
                runner_up=decision.runner_up,
                runner_up_confidence=decision.runner_up_confidence,
                margin=decision.margin,
                reason="tentative_promoted",
                promotion_progress=1.0,
            )
            return promoted, event

        updated = ConfidenceDecision(
            state=decision.state,
            label=None,
            candidate=cand,
            confidence=decision.confidence,
            raw_score=decision.raw_score,
            runner_up=decision.runner_up,
            runner_up_confidence=decision.runner_up_confidence,
            margin=decision.margin,
            reason="tentative_building_support" if self._support_frames > 1 else decision.reason,
            promotion_progress=round(progress, 3),
        )
        return updated, None

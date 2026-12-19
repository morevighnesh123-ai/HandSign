"""Bridge live Alphabet, 0-9 Numbers, Dynamic J/Z, and Word decisions to 4-state confidence."""

from __future__ import annotations

from pathlib import Path

from config.paths import model_path
from recognition.classifier import StaticClassifier
from recognition.confidence_state import (
    CalibrationProfile,
    DEFAULT_DYNAMIC_JZ_PROFILE,
    DEFAULT_NUMBER_PROFILE,
    DEFAULT_STATIC_ALPHABET_PROFILE,
    DEFAULT_WORD_PROFILE,
    ConfidenceDecision,
    RecognitionState,
    classify_confidence_state,
    distance_to_confidence,
)
from recognition.dynamic_jz import DynamicModel, MotionDecision
from recognition.live_models import (
    ALPHABET_MIN_MODEL_SCORE,
    ALPHABET_SCORE_FLOORS,
    LETTERS_ONLY_SCORE_FLOORS,
    LiveVocabulary,
)
from recognition.prediction import PoseDecision
from recognition.static_features import TWO_HAND_COLUMNS
from recognition.word_body_model import BodyAwareWordModel, BodyWordDecision
from recognition.word_recognition import WordDecision, WordModel

DIGITS_0_9 = frozenset("0123456789")
DEFAULT_NUMBERS_V1_MODEL = model_path("trained", "static_numbers_v1")


def load_numbers_v1_model(directory: Path = DEFAULT_NUMBERS_V1_MODEL) -> StaticClassifier | None:
    """Load the 0-9 digit model when available locally, returning None otherwise."""
    if not (directory / "model.json").is_file():
        return None
    clf = StaticClassifier.load(directory)
    if set(clf.classes) != DIGITS_0_9 or clf.columns != TWO_HAND_COLUMNS:
        raise ValueError("Saved static_numbers_v1 model schema mismatch.")
    return clf


def static_pose_confidence(
    decision: PoseDecision | None,
    *,
    vocabulary: LiveVocabulary,
    status: str | None = None,
) -> ConfidenceDecision:
    """Convert a static live PoseDecision (Alphabet / Numbers / All) into a 4-state ConfidenceDecision."""
    if decision is None:
        return classify_confidence_state(
            None,
            profile=DEFAULT_NUMBER_PROFILE if vocabulary is LiveVocabulary.NUMBERS else DEFAULT_STATIC_ALPHABET_PROFILE,
            hard_rejection=status or "no_hands",
        )

    vote = decision.vote
    probs = dict(vote.probabilities)
    is_numbers = vocabulary is LiveVocabulary.NUMBERS or vote.label in DIGITS_0_9
    profile = DEFAULT_NUMBER_PROFILE if is_numbers else DEFAULT_STATIC_ALPHABET_PROFILE

    if is_numbers:
        confirm_override = None
    else:
        floor = ALPHABET_SCORE_FLOORS.get(vote.label, ALPHABET_MIN_MODEL_SCORE)
        if vocabulary is LiveVocabulary.LETTERS:
            floor = LETTERS_ONLY_SCORE_FLOORS.get(vote.label, floor)
            confirm_override = min(floor, DEFAULT_STATIC_ALPHABET_PROFILE.confirm_confidence)
        else:
            confirm_override = floor

    hard_rej = decision.rejection
    # Treat `low_model_score` and marginal `ambiguous_model_vote` inside classify_confidence_state
    # so bounded tentative / uncertain bands operate consistently without weakening confirm thresholds.
    if hard_rej == "low_model_score":
        hard_rej = None
    return classify_confidence_state(
        probs,
        profile=profile,
        confirm_override=confirm_override,
        hard_rejection=hard_rej,
    )


def dynamic_motion_confidence(
    decision: MotionDecision,
    model: DynamicModel,
) -> ConfidenceDecision:
    """Convert Dynamic J/Z MotionDecision into a 4-state ConfidenceDecision."""
    conf, margin = distance_to_confidence(decision.distance, model.max_distance, decision.runner_up_distance)
    probs = {decision.candidate: conf} if decision.candidate else None
    if probs and decision.runner_up:
        probs[decision.runner_up] = max(0.0, conf - margin)
    hard_rej = None if decision.reason == "recognized" else decision.reason
    return classify_confidence_state(
        probs,
        profile=DEFAULT_DYNAMIC_JZ_PROFILE,
        hard_rejection=hard_rej,
    )


def word_confidence_decision(
    decision: BodyWordDecision | WordDecision | None,
    model: BodyAwareWordModel | WordModel,
    *,
    fallback_status: str | None = None,
) -> ConfidenceDecision:
    """Convert Word Mode decision into a 4-state ConfidenceDecision with bounded OOD checks."""
    if decision is None:
        return ConfidenceDecision(
            state=RecognitionState.UNCERTAIN if fallback_status in (
                "word_collecting", "word_collecting_end_hold", "word_releasing", "word_ready",
            ) else RecognitionState.UNKNOWN,
            label=None,
            candidate=None,
            confidence=None,
            raw_score=None,
            runner_up=None,
            runner_up_confidence=None,
            margin=0.0,
            reason=fallback_status or "word_idle",
        )

    if isinstance(decision, BodyWordDecision) and isinstance(model, BodyAwareWordModel):
        probs = {}
        if decision.candidate and decision.confidence is not None:
            probs[decision.candidate] = decision.confidence
            if decision.runner_up and decision.runner_up_distance is not None:
                probs[decision.runner_up] = max(0.0, 1.0 - decision.runner_up_distance)
        hard_rej = None
        if decision.reason == "word_control_match":
            hard_rej = "word_control_match"
        elif decision.reason in ("word_ambiguous", "word_modality_disagreement"):
            hard_rej = "ambiguous_model_vote"
        elif decision.reason != "recognized":
            hard_rej = decision.reason
        # Never promote a model-rejected word_unknown decision into CONFIRMED; keep <= TENTATIVE.
        if hard_rej == "word_unknown" and decision.label is not None:
            hard_rej = None
        raw_floor = model.min_confidence.get(decision.candidate, model.default_min_confidence) if decision.candidate else 0.55
        raw_ood_ceil = model.max_ood.get(decision.candidate, model.default_max_ood) if decision.candidate else 2.8
        ood_val = decision.ood_distance if decision.ood_distance is not None else 0.0
        if decision.reason == "recognized" and decision.label is not None and hard_rej is None:
            # Respect the model's validation-calibrated per-class confidence, margin, and OOD envelope
            # so a recognized live candidate is not silently trapped below a stricter hardcoded override.
            floor = max(0.46, min(0.92, float(raw_floor)))
            eff_margin = min(DEFAULT_WORD_PROFILE.confirm_margin, max(0.05, float(model.word_margin)))
            profile = CalibrationProfile(
                name=DEFAULT_WORD_PROFILE.name,
                confirm_confidence=floor,
                tentative_confidence=min(DEFAULT_WORD_PROFILE.tentative_confidence, max(0.32, floor - 0.12)),
                confirm_margin=eff_margin,
                tentative_margin=min(DEFAULT_WORD_PROFILE.tentative_margin, eff_margin),
                calibrator=DEFAULT_WORD_PROFILE.calibrator,
            )
            ood_ceil = max(1.65, min(float(raw_ood_ceil), 2.35))
        else:
            floor = max(DEFAULT_WORD_PROFILE.confirm_confidence, float(raw_floor))
            profile = DEFAULT_WORD_PROFILE
            ood_ceil = min(float(raw_ood_ceil), 1.65)
        ood_rejected = ood_val > ood_ceil * 1.15
        ood_near = ood_val > ood_ceil and not ood_rejected
        return classify_confidence_state(
            probs or None,
            profile=profile,
            confirm_override=floor,
            hard_rejection=hard_rej,
            ood_rejected=ood_rejected,
            ood_near_miss=ood_near,
        )

    # Legacy template-based WordDecision
    conf, margin = distance_to_confidence(decision.distance, model.distance_limit, decision.runner_up_distance)
    probs = {decision.candidate: conf} if decision.candidate else None
    if probs and decision.runner_up:
        probs[decision.runner_up] = max(0.0, conf - margin)
    hard_rej = None if decision.reason == "recognized" else decision.reason
    return classify_confidence_state(
        probs,
        profile=DEFAULT_WORD_PROFILE,
        hard_rejection=hard_rej,
    )

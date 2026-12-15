"""Route live static predictions using each model's own evidence."""

from dataclasses import replace
from enum import StrEnum
from pathlib import Path

from hand_features import FrameFeatures
from recognition.classifier import StaticClassifier
from recognition.pose_rejection import MIN_VOTE_MARGIN, rejection_reason, vote_margin
from recognition.prediction import LiveFrameTrace, PoseDecision
from recognition.sign_events import ALPHABET_LABELS, DYNAMIC_LETTERS, LIVE_EVIDENCE_HAND_COUNTS, STATIC_EVIDENCE_HAND_COUNTS
from recognition.static_features import TWO_HAND_COLUMNS, frame_features

OVERLAPPING_LETTERS = frozenset({"A", "B", "D"})
# The general floor retains just one correct Y vote in RealSign validation.
ALPHABET_MIN_MODEL_SCORE = 0.65
ALPHABET_SCORE_FLOORS = {"Y": 0.55}
# These floors recovered M, S, and W poses in RealSign validation with the existing vote margin and zero false accepts.
LETTERS_ONLY_SCORE_FLOORS = {"M": 0.60, "S": 0.50, "W": 0.55}


class LiveVocabulary(StrEnum):
    ALL = "All signs"
    LETTERS = "Letters only"
    NUMBERS = "Numbers only"

    def includes(self, label: str) -> bool:
        return (self is LiveVocabulary.ALL
                or (self is LiveVocabulary.LETTERS and label.isalpha())
                or (self is LiveVocabulary.NUMBERS and label.isdigit()))


def vocabulary_hand_counts(
    vocabulary: LiveVocabulary,
    *,
    alphabet_ready: bool,
    numbers_0_9_ready: bool = False,
) -> dict[str, tuple[int, ...]]:
    if vocabulary is LiveVocabulary.NUMBERS and numbers_0_9_ready:
        return {str(d): (1,) for d in range(10)}
    counts = LIVE_EVIDENCE_HAND_COUNTS if alphabet_ready else STATIC_EVIDENCE_HAND_COUNTS
    return {label: allowed for label, allowed in counts.items() if vocabulary.includes(label)}


def load_alphabet_model(path: Path) -> StaticClassifier:
    model = StaticClassifier.load(path)
    if model.classes != ALPHABET_LABELS or model.hand_counts != (1, 2):
        raise ValueError("The alphabet model must contain A–Z in order and use the two-slot static feature schema.")
    return model


def classify_live_pose(
    frame: FrameFeatures, *, legacy: StaticClassifier, alphabet: StaticClassifier | None,
    vocabulary: LiveVocabulary, minimum_score: float, trace: LiveFrameTrace | None = None,
    numbers_v1: StaticClassifier | None = None,
) -> PoseDecision:
    """Check a single geometry vector against the applicable models for this session."""
    if trace is not None:
        trace.stage = "feature_vector"
    values = frame_features(frame, (1, 2))
    if trace is not None:
        trace.feature_count = len(values)
        # Exact position ties require the encoder's geometry tiebreaker.
        if len({hand.position for hand in frame.hands}) == len(frame.hands):
            ordered = sorted(frame.hands, key=lambda hand: hand.position)
            trace.feature_slot_track_ids = tuple(hand.hand_id for hand in ordered)
        if vocabulary is LiveVocabulary.NUMBERS and numbers_v1 is not None:
            trace.stage = "numbers_prediction"
            n_vote = numbers_v1.predict(TWO_HAND_COLUMNS, values)
            if len(frame.hands) != 1:
                num_rej, num_mar = "incompatible_hand_count", vote_margin(n_vote)
            elif n_vote.label in {"1", "2", "3", "4", "5"}:
                num_rej, num_mar = rejection_reason(frame, n_vote)
            else:
                num_mar = vote_margin(n_vote)
                num_rej = "ambiguous_model_vote" if num_mar < MIN_VOTE_MARGIN else None
            num_dec = PoseDecision(n_vote, num_rej, num_mar)
            floor = max(0.72, minimum_score)
            if num_dec.rejection is None and not floor <= num_dec.score <= 1:
                num_dec = replace(num_dec, rejection="low_model_score")
            trace.legacy = num_dec
            trace.alphabet_status = "skipped_numbers_only"
            trace.routed_model = "numbers" if num_dec.rejection is None else None
            return num_dec
        trace.stage = "legacy_prediction"
    if vocabulary is LiveVocabulary.NUMBERS and numbers_v1 is not None:
        n_vote = numbers_v1.predict(TWO_HAND_COLUMNS, values)
        if len(frame.hands) != 1:
            num_rej, num_mar = "incompatible_hand_count", vote_margin(n_vote)
        elif n_vote.label in {"1", "2", "3", "4", "5"}:
            num_rej, num_mar = rejection_reason(frame, n_vote)
        else:
            num_mar = vote_margin(n_vote)
            num_rej = "ambiguous_model_vote" if num_mar < MIN_VOTE_MARGIN else None
        num_dec = PoseDecision(n_vote, num_rej, num_mar)
        floor = max(0.72, minimum_score)
        if num_dec.rejection is None and not floor <= num_dec.score <= 1:
            num_dec = replace(num_dec, rejection="low_model_score")
        return num_dec
    vote = legacy.predict(TWO_HAND_COLUMNS, values)
    rejection, margin = rejection_reason(frame, vote)
    existing = PoseDecision(vote, rejection, margin)
    if existing.rejection is None:
        if not vocabulary.includes(vote.label):
            existing = replace(existing, rejection="outside_selected_vocabulary")
        elif not minimum_score <= existing.score <= 1:
            existing = replace(existing, rejection="low_model_score")

    if trace is not None:
        trace.legacy = existing
    if alphabet is None or vocabulary is LiveVocabulary.NUMBERS:
        if trace is not None:
            trace.alphabet_status = ("skipped_numbers_only" if vocabulary is LiveVocabulary.NUMBERS
                                     else "skipped_model_unavailable")
            trace.routed_model = "eight_class" if existing.rejection is None else None
        return existing
    if trace is not None:
        trace.stage = "alphabet_prediction"
        trace.alphabet_status = "prediction_error"
    vote = alphabet.predict(TWO_HAND_COLUMNS, values)
    if vote.label in DYNAMIC_LETTERS:
        rejection, margin = "requires_motion", vote_margin(vote)
    elif vote.label in OVERLAPPING_LETTERS:
        rejection, margin = rejection_reason(frame, vote)
    else:
        margin = vote_margin(vote)
        rejection = "ambiguous_model_vote" if margin < MIN_VOTE_MARGIN else None
    letter = PoseDecision(vote, rejection, margin)
    alphabet_floor = ALPHABET_SCORE_FLOORS.get(vote.label, ALPHABET_MIN_MODEL_SCORE)
    if vocabulary is LiveVocabulary.LETTERS:
        alphabet_floor = LETTERS_ONLY_SCORE_FLOORS.get(vote.label, alphabet_floor)
    alphabet_floor = max(alphabet_floor, minimum_score)
    if letter.rejection is None and not alphabet_floor <= letter.score <= 1:
        letter = replace(letter, rejection="low_model_score")
    if trace is not None:
        trace.alphabet = letter
        trace.alphabet_status = "evaluated"
        trace.alphabet_score_floor = alphabet_floor
    if letter.rejection is not None:
        # Keep eligible eight-class candidates and surface motion requirements otherwise.
        use_existing = existing.rejection is None or (
            vocabulary is LiveVocabulary.ALL and letter.rejection != "requires_motion"
        )
        decision = existing if use_existing else letter
    elif existing.rejection is None and existing.vote.label.isdigit():
        decision = replace(existing, rejection="number_letter_conflict")
    elif existing.rejection is None and vote.label in OVERLAPPING_LETTERS:
        decision = existing
    else:
        decision = letter

    if trace is not None and decision.rejection is None:
        trace.routed_model = "alphabet" if decision is letter else "eight_class"
    return decision

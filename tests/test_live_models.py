from pathlib import Path
from unittest.mock import Mock

import pytest

from hand_features import FeatureExtractor
from recognition.live_models import LiveVocabulary, classify_live_pose, load_alphabet_model
from recognition.prediction import LiveFrameTrace, Prediction
from recognition.sign_events import STATIC_SIGN_HAND_COUNTS, stabilize_predictions
from recognition.static_features import FEATURE_COLUMNS, TWO_HAND_COLUMNS, frame_features
from recognition.video_analysis import load_static_sign_model
from tests.pose_fixtures import shaped_hand, signing_a, signing_b, signing_d
from tests.test_hand_features import extract, make_hand
from tests.test_sign_events import frame


def forest_vote(label, alternate, score):
    model = Mock()
    model.predict.return_value = Prediction(label, {label: score, alternate: 1 - score})
    return model


def route(hands, legacy, alphabet, mode=LiveVocabulary.ALL):
    pose = extract(FeatureExtractor(), *hands)
    return classify_live_pose(pose, legacy=legacy, alphabet=alphabet, vocabulary=mode, minimum_score=0.30)


def test_saved_eight_class_and_alphabet_models_load_independently():
    root = Path(__file__).resolve().parents[1] / "model/trained"
    legacy_path, alphabet_path = root / "static_signs", root / "static_alphabet_v1"
    if not all((path / "model.json").is_file() for path in (legacy_path, alphabet_path)):
        pytest.skip("The saved forests are local project artifacts.")
    legacy = load_static_sign_model(legacy_path)
    alphabet = load_alphabet_model(alphabet_path)
    assert legacy is not alphabet
    assert set(legacy.classes) == set(STATIC_SIGN_HAND_COUNTS)
    assert alphabet.classes == tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert legacy.hand_counts == alphabet.hand_counts == (1, 2)
    assert legacy.columns == alphabet.columns == TWO_HAND_COLUMNS and len(alphabet.columns) == 282
    with pytest.raises(ValueError, match="alphabet model must contain A–Z"):
        load_alphabet_model(legacy_path)
    with pytest.raises(ValueError, match="Saved model labels"):
        load_static_sign_model(alphabet_path)


@pytest.mark.parametrize("label,hand", [
    ("1", shaped_hand(straight=(1,))),
    ("2", shaped_hand(straight=(1, 2))),
    ("3", shaped_hand(straight=(1, 2, 3))),
    ("4", shaped_hand(straight=(1, 2, 3, 4))),
    ("5", make_hand()),
])
def test_all_mode_keeps_unambiguous_numbers_and_uses_one_feature_vector(label, hand):
    legacy, alphabet = forest_vote(label, "A", 0.86), forest_vote("V", "U", 0.60)
    result = route((hand,), legacy, alphabet)
    assert result.rejection is None and result.vote.label == label
    legacy_columns, values = legacy.predict.call_args.args
    alphabet_columns, same_values = alphabet.predict.call_args.args
    assert legacy_columns == alphabet_columns == TWO_HAND_COLUMNS
    assert values is same_values and len(values) == 282 and values[-1] == 0


@pytest.mark.parametrize(("second_x", "slots"), [(0.30, (2, 1)), (0.70, (1, 2)), (0.50, None)])
def test_slot_diagnostics_follow_the_encoded_image_order(second_x, slots):
    hands = (shaped_hand(straight=(1,), x=0.50), shaped_hand(straight=(3,), hand_id=2, x=second_x))
    legacy, alphabet = forest_vote("D", "B", 0.95), forest_vote("M", "N", 0.92)
    trace = LiveFrameTrace()
    classify_live_pose(extract(FeatureExtractor(), *hands[::-1]), legacy=legacy, alphabet=alphabet,
                       vocabulary=LiveVocabulary.LETTERS, minimum_score=0.30, trace=trace)

    assert trace.feature_slot_track_ids == slots
    if slots is not None:
        first_hand = hands[slots[0] - 1]
        single = frame_features(extract(FeatureExtractor(), first_hand), (1, 2))
        _, encoded = alphabet.predict.call_args.args
        assert encoded[:len(FEATURE_COLUMNS)] == single[:len(FEATURE_COLUMNS)]


@pytest.mark.parametrize("label,hands", [("A", signing_a()), ("B", signing_b()), ("D", signing_d())])
def test_shared_letters_prefer_shape_checked_legacy_and_can_use_a_shape_checked_fallback(label, hands):
    alternate = "D" if label != "D" else "A"
    legacy, agreement = forest_vote(label, alternate, 0.85), forest_vote(label, "X", 0.99)
    original = route(hands, legacy, agreement)
    assert (original.vote.label, original.rejection, original.score) == (label, None, 0.85)
    agreement.predict.assert_called_once()

    competing = forest_vote(alternate, "X", 0.99)
    assert route(hands, legacy, competing).vote.label == label
    competing.predict.assert_called_once()

    weak = forest_vote("X", label, 0.60)
    result = route(hands, legacy, weak, LiveVocabulary.LETTERS)
    assert result.rejection is None and result.vote.label == label

    ambiguous = forest_vote(label, alternate, 0.53)
    alphabet = forest_vote(label, alternate, 0.96)
    fallback = route(hands, ambiguous, alphabet)
    assert (fallback.vote.label, fallback.rejection, fallback.score) == (label, None, 0.96)
    assert alphabet.predict.call_args.args[1][-1] == 1


@pytest.mark.parametrize("mode", (LiveVocabulary.ALL, LiveVocabulary.LETTERS))
def test_validated_legacy_d_cannot_preempt_qualified_alphabet_x(mode):
    legacy = forest_vote("D", "B", 0.96)
    alphabet = forest_vote("X", "D", 0.86)
    pose = extract(FeatureExtractor(), *signing_d())
    trace = LiveFrameTrace()

    result = classify_live_pose(pose, legacy=legacy, alphabet=alphabet, vocabulary=mode,
                                minimum_score=0.30, trace=trace)

    assert result.rejection is None and result.vote.label == "X"
    legacy.predict.assert_called_once()
    alphabet.predict.assert_called_once()
    assert alphabet.predict.call_args.args[1] is legacy.predict.call_args.args[1]
    assert trace.legacy.vote.label == "D" and trace.legacy.rejection is None
    assert trace.alphabet_status == "evaluated" and trace.routed_model == "alphabet"


def test_alphabet_vote_cannot_accept_two_closed_fists_as_d():
    hands = (shaped_hand(straight=()), shaped_hand(straight=(), hand_id=2, x=0.60))
    legacy, alphabet = forest_vote("D", "A", 0.98), forest_vote("D", "X", 0.99)
    for mode in (LiveVocabulary.ALL, LiveVocabulary.LETTERS):
        result = route(hands, legacy, alphabet, mode)
        assert result.rejection == "unsupported_pose"
        assert result.vote.label == "D"


@pytest.mark.parametrize("label,hands", [
    ("C", (shaped_hand(straight=()),)),
    ("X", (shaped_hand(straight=()), shaped_hand(straight=(), hand_id=2, x=0.60))),
])
def test_new_letters_can_be_selected_with_one_or_two_visible_hands(label, hands):
    legacy, alphabet = forest_vote("D", "B", 0.95), forest_vote(label, "O", 0.88)
    result = route(hands, legacy, alphabet)
    assert result.rejection is None and result.vote.label == label
    assert alphabet.predict.call_args.args[1][-1] == len(hands) - 1


def test_digit_letter_conflict_is_withheld_in_all_mode_and_resolved_by_context():
    hands = (shaped_hand(straight=(1, 2)),)
    legacy, alphabet = forest_vote("2", "1", 0.81), forest_vote("V", "U", 0.96)
    assert route(hands, legacy, alphabet).rejection == "number_letter_conflict"
    letters = route(hands, legacy, alphabet, LiveVocabulary.LETTERS)
    assert letters.rejection is None and letters.vote.label == "V"
    called = alphabet.predict.call_count
    numbers = route(hands, legacy, alphabet, LiveVocabulary.NUMBERS)
    assert numbers.rejection is None and numbers.vote.label == "2"
    assert alphabet.predict.call_count == called


@pytest.mark.parametrize("score,reason", [(0.52, "ambiguous_model_vote"), (0.60, "low_model_score")])
def test_uncertain_alphabet_votes_are_withheld(score, reason):
    hands = (shaped_hand(straight=()),)
    legacy, alphabet = forest_vote("D", "A", 0.95), forest_vote("C", "O", score)
    assert route(hands, legacy, alphabet, LiveVocabulary.LETTERS).rejection == reason
    assert route(hands, legacy, alphabet).rejection is not None


def test_y_has_its_own_validation_based_score_floor():
    hands = (shaped_hand(straight=()),)
    legacy, alphabet = forest_vote("D", "A", 0.95), forest_vote("Y", "C", 0.58)
    y = route(hands, legacy, alphabet)
    assert y.vote.label == "Y" and y.rejection is None
    result = route(hands, legacy, forest_vote("C", "Y", 0.58), LiveVocabulary.LETTERS)
    assert result.rejection == "low_model_score"


@pytest.mark.parametrize(("label", "score"), [("M", 0.60), ("S", 0.50), ("W", 0.55)])
def test_letters_only_uses_targeted_cutoff_and_keeps_the_vote_margin(label, score):
    hands = (shaped_hand(straight=()),)
    legacy = forest_vote("D", "B", 0.95)
    alphabet = Mock()
    alphabet.predict.return_value = Prediction(label, {label: score, "O": 0.30, "V": 0.70 - score})
    result = route(hands, legacy, alphabet, LiveVocabulary.LETTERS)
    assert result.vote.label == label and result.rejection is None
    assert route(hands, legacy, alphabet, LiveVocabulary.ALL).rejection is not None

    alphabet.predict.return_value = Prediction(label, {label: score, "O": score - 0.08, "V": 1.08 - 2 * score})
    assert route(hands, legacy, alphabet, LiveVocabulary.LETTERS).rejection == "ambiguous_model_vote"


@pytest.mark.parametrize("letter", ("J", "Z"))
def test_motion_vote_keeps_a_valid_legacy_fallback(letter):
    legacy = forest_vote("D", "B", 0.90)
    alphabet = forest_vote(letter, "X", 0.92)
    result = route(signing_d(), legacy, alphabet, LiveVocabulary.LETTERS)
    assert result.rejection is None and result.vote.label == "D"


def test_recorded_stabilization_keeps_its_eight_class_vocabulary():
    events, intervals = stabilize_predictions([frame(t, "C", t + 50) for t in range(0, 500, 50)])
    assert not events and intervals[0].reasons == ("unsupported_label",)

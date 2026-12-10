import json
from dataclasses import replace
from pathlib import Path
from time import monotonic_ns
from unittest.mock import Mock

import numpy as np
import pytest

from dataset.media import OfflineFrame
from hand_features import FeatureExtractor
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from recognition.classifier import StaticClassifier
from recognition.live_validation import TrialCapture
from recognition.pose_rejection import rejection_reason
from recognition.prediction import Prediction
from recognition.sign_events import DEFAULT_STABILIZATION, LiveSignStabilizer, stabilize_predictions
from recognition.video_analysis import observe_frame
from tests.pose_fixtures import shaped_hand, signing_a, signing_b, signing_d
from tests.test_hand_features import extract, make_hand


@pytest.mark.parametrize("label,hands", [
    ("1", (shaped_hand(straight=(1,)),)),
    ("2", (shaped_hand(straight=(1, 2)),)),
    ("3", (shaped_hand(straight=(1, 2, 3)),)),
    ("4", (shaped_hand(straight=(1, 2, 3, 4)),)),
    ("5", (make_hand(),)),
    ("A", signing_a()),
    ("B", signing_b()),
    ("D", signing_d()),
])
def test_supported_shapes_can_still_be_accepted(label, hands):
    frame = extract(FeatureExtractor(), *hands)
    assert rejection_reason(frame, Prediction(label, {label: 0.9, "2" if label != "2" else "1": 0.1})) == (None, 0.8)


@pytest.mark.parametrize("label,hands", [
    ("D", (shaped_hand(straight=()), shaped_hand(straight=(), hand_id=2, x=0.60))),
    ("1", (shaped_hand(straight=()),)),
    ("B", (make_hand(1, bend="partial"), make_hand(2, x=0.80))),
    ("A", (shaped_hand(straight=(0,)), shaped_hand(straight=(0,), hand_id=2, x=0.70))),
    ("D", (signing_d()[0], shaped_hand(straight=(1,), hand_id=2, x=0.80, rotation=-90))),
    ("2", (make_hand(bend="partial"),)),
])
def test_pose_mismatch_is_withheld_even_for_a_strong_vote(label, hands):
    frame = extract(FeatureExtractor(), *hands)
    reason, margin = rejection_reason(frame, Prediction(label, {label: 0.96, "5": 0.04}))
    assert reason == "unsupported_pose" and margin > 0.9


def test_score_margin_can_withhold_a_compatible_pose():
    frame = extract(FeatureExtractor(), *signing_d())
    reason, margin = rejection_reason(frame, Prediction("D", {"D": 0.49, "B": 0.44, "1": 0.07}))
    assert reason == "ambiguous_model_vote"
    assert margin == pytest.approx(0.05)


def test_folded_fingers_with_only_straight_thumb_have_no_forced_class():
    hand = shaped_hand(straight=(0,))
    frame = extract(FeatureExtractor(), hand)
    for label in "12345ABD":
        assert rejection_reason(frame, Prediction(label, {label: 1.0}))[0] is not None


def test_two_fists_never_feed_d_to_events_or_validation_even_when_the_forest_votes_d():
    frame = OfflineFrame(np.zeros((48, 64, 3), dtype=np.uint8), 0, 0, None, None, "monotonic")
    detector, forest = Mock(), Mock()
    detector.detect.return_value = (shaped_hand(straight=()), shaped_hand(straight=(), hand_id=2, x=0.61))
    forest.predict_frame.return_value = Prediction("D", {"D": 0.95, "A": 0.05})
    trial = TrialCapture(DEFAULT_STABILIZATION)
    trial.start("two_fists")
    stabilizer = LiveSignStabilizer()
    extractor = FeatureExtractor()
    rows = []
    for t in range(0, 1000, 50):
        prediction, hands, error = observe_frame(replace(frame, timestamp_ms=t), detector, extractor, forest)
        assert len(hands) == 2 and error is None
        assert prediction.raw_model_label == "D" and prediction.model_score == 0.95
        assert prediction.predicted_label is None and prediction.status == "unsupported_pose"
        assert stabilizer.update(prediction) is None
        rows.append(prediction)
        trial.observe(prediction, monotonic_ns())
    events, uncertain = stabilize_predictions(rows)
    assert not events and uncertain[0].reasons == ("unsupported_pose",)
    result = trial.stop()
    assert result.outcome == "no_acceptance" and result.raw_model_vote_frames == result.withheld_frames == 20


def test_shipped_model_retains_the_eight_publisher_classes():
    project = Path(__file__).resolve().parents[1]
    corpus = project / "dataset/processed/static_signs"
    manifest = corpus / "manifests/samples.jsonl"
    model_path = project / "model/trained/static_signs"
    if not manifest.is_file() or not (model_path / "model.json").is_file():
        pytest.skip("The publisher data and saved eight-class model are local artifacts.")
    forest = StaticClassifier.load(model_path)
    seen = set()
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        record = json.loads(line)
        if record["status"] != "accepted":
            continue
        path = corpus / "landmarks" / f"{record['sample_id']}.jsonl"
        row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        hands = tuple(
            TrackedHand(slot["track_id"], HandObservation(
                tuple(Landmark(*point) for point in slot["landmarks"]),
                slot["handedness"], slot["handedness_confidence"],
            )) for slot in row["slots"] if slot is not None
        )
        width, height = row["frame_size"]
        features = extract(FeatureExtractor(), *hands, width=width, height=height)
        vote = forest.predict_frame(features)
        assert vote.label == record["label"]
        assert rejection_reason(features, vote)[0] is None, record["sample_id"]
        seen.add(vote.label)
    assert seen == set(forest.classes)

import json
import logging
from itertools import count
from threading import Event
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from camera.webcam import CameraError
from hand_tracking.detector import HandTrackingError
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from recognition import live_recognition as live, video_analysis
from recognition.live_models import LiveVocabulary
from recognition.prediction import Prediction
from recognition.sign_events import LIVE_EVIDENCE_HAND_COUNTS, LiveSignStabilizer
from tests.pose_fixtures import digit_one, shaped_hand, signing_b, signing_d
from tests.test_hand_features import make_hand
from tests.test_sign_events import frame
from tests.test_video_analysis import model_files


def test_live_stabilization_suppresses_blips_and_allows_repeat_after_release():
    stream = LiveSignStabilizer()
    labels = ["1"] * 6 + ["2", "1", None, "1"] + [None] * 5 + ["1"] * 7 + ["B"] * 7
    accepted = []
    for index, label in enumerate(labels):
        event = stream.update(frame(index * 50, label))
        if event:
            accepted.append((event.label, event.start_ms, index * 50))
        if index in (6, 8):
            assert stream.current_label == "1"
        if index == 14:
            assert stream.current_label is None
    assert accepted == [("1", 0, 250), ("1", 750, 1000), ("B", 1100, 1350)]


def test_live_stabilization_uses_source_time_and_rejects_incompatible_and_weak_frames():
    stream = LiveSignStabilizer()
    for tick in range(0, 450, 50):
        assert stream.update(frame(tick, "B", hands=1)) is None
    for tick in range(450, 900, 50):
        assert stream.update(frame(tick, "1", score=0.20)) is None
    assert stream.update(frame(900, "B")) is None
    assert stream.update(frame(1150, "B")) is None
    assert stream.update(frame(1210, "B")) is None
    assert stream.update(frame(1300, "B")) is None
    event = stream.update(frame(1390, "B"))
    assert event.label == "B" and event.start_ms == 1150


@pytest.mark.parametrize("letter", tuple("IKMNRSTY"))
def test_confirmed_letter_recovers_after_a_short_gap_without_repeating(letter):
    stream = LiveSignStabilizer(hand_counts=LIVE_EVIDENCE_HAND_COUNTS)
    accepted = []
    for timestamp in (0, 40, 80, 120, 240, 280, 320, 360, 480, 520):
        label = None if timestamp in (120, 360) else letter
        if event := stream.update(frame(timestamp, label)):
            accepted.append((event.label, timestamp))

    assert accepted == [(letter, 360)]
    assert stream.current_label == letter
    assert stream.current_event.support_duration_ms == 280


def test_short_gap_allowance_cannot_keep_a_sign_alive_on_sparse_votes():
    stream = LiveSignStabilizer()
    for timestamp in range(0, 240, 40):
        assert stream.update(frame(timestamp, "1")) is None
    assert stream.update(frame(240, None)).label == "1"

    for timestamp, label in ((380, "1"), (390, None), (530, "1"), (540, None), (680, "1"), (690, None)):
        assert stream.update(frame(timestamp, label)) is None

    assert stream.current_label is None


@pytest.fixture
def setup_camera(monkeypatch, model_files):
    monkeypatch.setattr(live, "MODEL_PATH", video_analysis.MODEL_PATH)
    camera = MagicMock()
    camera.__enter__.return_value = camera
    monkeypatch.setattr(live, "Webcam", Mock(return_value=camera))
    clocks = count(start=0, step=50_000_000)
    monkeypatch.setattr(live, "monotonic_ns", lambda: next(clocks))
    detector = MagicMock()
    detector.__enter__.return_value = detector
    monkeypatch.setattr(live, "HandDetector", Mock(return_value=detector))
    return camera, detector


def test_camera_pipeline_uses_real_model_order_for_one_and_two_hands(monkeypatch, setup_camera):
    camera, detector = setup_camera
    detections = [(digit_one(),)] * 7 + [()] * 5 + [signing_b()[::-1]] * 7
    detector.detect.side_effect = detections
    images = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in detections]
    camera.read.side_effect = images
    load = Mock(wraps=live.load_static_sign_model)
    features = Mock(wraps=live.FeatureExtractor)
    monkeypatch.setattr(live, "load_static_sign_model", load)
    monkeypatch.setattr(live, "FeatureExtractor", features)
    stop = Event()
    updates = []

    def publish(update):
        updates.append(update)
        if len(updates) == len(detections):
            stop.set()

    live.run_live_camera(live.LiveCameraSettings(), stop, publish)
    signs = [update.accepted.label for update in updates if update.accepted]
    assert signs == ["1", "B"]
    assert updates[8].detected_hands == 0 and updates[8].status == "no_hands"
    assert updates[-1].status == "stable" and updates[-1].detected_hands == 2
    assert images[-1].any()
    assert updates[-1].fps > 0 and updates[-1].processing_ms >= 0
    features.assert_called_once_with()
    load.assert_called_once()
    live.HandDetector.assert_called_once()
    detector.__exit__.assert_called_once()
    camera.__exit__.assert_called_once()


def test_one_hand_model_vote_for_b_is_withheld(setup_camera, model_files):
    model_files(one_hand_label="B")
    camera, detector = setup_camera
    camera.read.return_value = np.zeros((48, 64, 3), dtype=np.uint8)
    detector.detect.return_value = (make_hand(),)
    stop = Event()
    updates = []

    def publish(update):
        updates.append(update)
        if len(updates) == 8:
            stop.set()

    live.run_live_camera(live.LiveCameraSettings(), stop, publish)
    assert all(update.status == "incompatible_hand_count" and update.accepted is None for update in updates)


def test_camera_unavailable_does_not_start_detector(setup_camera):
    camera, _ = setup_camera
    camera.__enter__.side_effect = CameraError("Check Windows camera permissions.")
    with pytest.raises(CameraError, match="permissions"):
        live.run_live_camera(live.LiveCameraSettings(), Event(), Mock())
    live.HandDetector.assert_not_called()


def test_camera_and_detector_release_after_inference_failure(setup_camera):
    camera, detector = setup_camera
    camera.read.return_value = np.zeros((48, 64, 3), dtype=np.uint8)
    detector.detect.side_effect = HandTrackingError("Inference failed")
    with pytest.raises(HandTrackingError, match="Inference failed"):
        live.run_live_camera(live.LiveCameraSettings(), Event(), Mock())
    camera.__exit__.assert_called_once()
    detector.__exit__.assert_called_once()


@pytest.mark.parametrize(("letter", "expected_status"), [("K", "stable"), ("J", "requires_motion"), ("Z", "requires_motion")])
def test_alphabet_flows_through_single_detector_and_extractor_into_live_events(
    setup_camera, monkeypatch, letter, expected_status,
):
    camera, detector = setup_camera
    hands = (shaped_hand(straight=()), shaped_hand(straight=(), hand_id=2, x=0.68))
    detections = [()] * 2 + [hands] * 8 + [()] * 6
    detector.detect.side_effect = detections
    camera.read.side_effect = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in detections]
    alphabet = Mock()
    alphabet.predict.return_value = Prediction(letter, {letter: 0.94, "X": 0.06})
    load = Mock(return_value=alphabet)
    monkeypatch.setattr(live, "load_alphabet_model", load)
    extractor = Mock(wraps=live.FeatureExtractor())
    factory = Mock(return_value=extractor)
    monkeypatch.setattr(live, "FeatureExtractor", factory)
    stop = Event()
    updates = []

    def publish(update):
        updates.append(update)
        if len(updates) == len(detections):
            stop.set()

    live.run_live_camera(live.LiveCameraSettings(), stop, publish)
    load.assert_called_once_with(live.ALPHABET_MODEL_PATH)
    live.HandDetector.assert_called_once()
    factory.assert_called_once_with()
    assert detector.detect.call_count == len(detections)
    assert alphabet.predict.call_count == extractor.extract.call_count == 8
    events = [update.accepted for update in updates if update.accepted is not None]
    assert updates[9].status == expected_status and updates[9].prediction.raw_model_label == letter
    if expected_status == "stable":
        assert [event.label for event in events] == [letter] and events[0].detected_hands == 2
        assert updates[9].current_model_score == pytest.approx(0.94)
    else:
        assert not events and updates[9].current_label is None
    assert updates[-1].status == "no_hands" and updates[-1].detected_hands == 0
    assert updates[-1].current_label is None and updates[-1].current_model_score is None


def test_missing_alphabet_model_reports_legacy_fallback(setup_camera, monkeypatch):
    camera, detector = setup_camera
    camera.read.return_value = np.zeros((48, 64, 3), dtype=np.uint8)
    detector.detect.return_value = (digit_one(),)
    monkeypatch.setattr(live, "load_alphabet_model", Mock(side_effect=FileNotFoundError("metadata.json is missing")))
    stop, updates = Event(), []

    def publish(update):
        updates.append(update)
        if len(updates) == 8:
            stop.set()

    live.run_live_camera(live.LiveCameraSettings(), stop, publish)
    assert updates[-1].current_label == "1"
    assert updates[-1].supported_labels == ("1", "2", "3", "4", "5", "A", "B", "D")
    assert "Alphabet model unavailable" in updates[-1].model_warning
    assert "metadata.json is missing" in updates[-1].model_warning


def test_invalid_eight_class_model_identifies_model_before_opening_camera(setup_camera, monkeypatch):
    monkeypatch.setattr(live, "load_static_sign_model", Mock(side_effect=ValueError("Checksum mismatch")))
    with pytest.raises(ValueError, match="eight-class model.*Checksum mismatch"):
        live.run_live_camera(live.LiveCameraSettings(), Event(), Mock())
    live.Webcam.assert_not_called()
    live.HandDetector.assert_not_called()


def _frame_logs(caplog):
    prefix = "live_frame "
    return [json.loads(record.message.removeprefix(prefix))
            for record in caplog.records if record.message.startswith(prefix)]


@pytest.mark.parametrize(("mode", "diagnostics"), [
    (LiveVocabulary.ALL, True),
    (LiveVocabulary.LETTERS, True),
    (LiveVocabulary.LETTERS, False),
])
def test_live_diagnostics_separate_routing_and_stabilization(
    setup_camera, model_files, monkeypatch, caplog, mode, diagnostics,
):
    camera, detector = setup_camera
    model_files(one_hand_label="2")
    hand = shaped_hand(straight=(1, 2))
    detections = [()] + [(hand,)] * 7 + [()]
    detector.detect.side_effect = detections
    camera.read.side_effect = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in detections]
    alphabet = Mock()
    alphabet.predict.return_value = Prediction("V", {"V": 0.96, "C": 0.04})
    monkeypatch.setattr(live, "load_alphabet_model", Mock(return_value=alphabet))
    caplog.set_level(logging.INFO, logger=live.__name__)
    stop, updates = Event(), []

    def publish(update):
        updates.append(update)
        if len(updates) == len(detections):
            stop.set()

    live.run_live_camera(live.LiveCameraSettings(vocabulary=mode, diagnostics=diagnostics), stop, publish)
    signs = [update.accepted.label for update in updates if update.accepted]
    assert signs == (["V"] if mode is LiveVocabulary.LETTERS else [])
    assert alphabet.predict.call_count == 7
    rows = _frame_logs(caplog)
    if not diagnostics:
        assert not rows and not any(record.message.startswith("live_session ") for record in caplog.records)
        return

    prefix = "live_session "
    session, = [json.loads(record.message.removeprefix(prefix))
                for record in caplog.records if record.message.startswith(prefix)]
    assert session["detector_mode"] == "VIDEO" and session["input_mirrored_by_app"] is False
    assert len(rows) == len(detections)
    assert rows[0]["hand_detected"] == "no" and rows[0]["feature_extraction"] == "skipped"
    assert rows[0]["tracked_hands"] == []
    initial, final = rows[1], rows[-2]
    assert initial["hand_detected"] == "yes" and initial["feature_extraction"] == "success"
    assert initial["tracked_hands"] == [{
        "track_id": hand.track_id, "handedness": hand.observation.handedness,
        "handedness_confidence": hand.observation.handedness_confidence, "landmark_count": 21,
    }]
    assert initial["feature_vector"] == "success" and initial["feature_count"] == 282
    assert initial["feature_slot_track_ids"] == [hand.track_id]
    assert initial["alphabet_vote"]["raw_label"] == "V" and initial["alphabet_vote"]["score"] == 0.96
    assert initial["alphabet_vote"]["runner_up_label"] == "C" and initial["alphabet_vote"]["runner_up_score"] == 0.04
    assert initial["alphabet_vote"]["rejection"] is None and initial["alphabet_score_floor"] == 0.65
    assert initial["legacy_vote"]["raw_label"] == "2"
    assert initial["display_candidate"] is None and initial["display_state"] == "blank"
    event_records = [row["accepted_event"] for row in rows if row["accepted_event"] is not None]
    if mode is LiveVocabulary.ALL:
        assert initial["rejection_reason"] == final["rejection_reason"] == "number_letter_conflict"
        assert final["routed_label"] is None and final["routed_model"] is None and final["support"] is None
        assert event_records == []
    else:
        assert initial["mode"] == "alphabet" and initial["vocabulary"] == mode.value
        assert initial["tracking_status"] == "hands:1"
        assert initial["stabilization_status"] in ("building", "idle")
        assert initial["dynamic_status"] == {"enabled": False}
        assert initial["rejection_reason"] == "insufficient_stable_support"
        assert final["rejection_reason"] is None and final["display_candidate"] == "V"
        assert final["stabilization_status"] == "active_hold"
        assert final["routed_model"] == "alphabet"
        assert final["support"]["frames"] >= 3 and final["support"]["ms"] >= 240
        event, = event_records
        assert event["label"] == "V" and event["support_duration_ms"] >= 240
        assert final["display_state"] == "stable"
        assert rows[-1]["display_candidate"] == "V" and rows[-1]["display_state"] == "holding"
        assert rows[-1]["rejection_reason"] == "no_hands" and rows[-1]["feature_slot_track_ids"] is None


def test_shared_legacy_vote_and_new_letter_produce_one_live_event(setup_camera, model_files, monkeypatch):
    camera, detector = setup_camera
    model_files(two_hand_label="D")
    detector.detect.return_value = signing_d()
    camera.read.return_value = np.zeros((48, 64, 3), dtype=np.uint8)
    alphabet = Mock()
    alphabet.predict.return_value = Prediction("X", {"X": 0.86, "D": 0.14})
    monkeypatch.setattr(live, "load_alphabet_model", Mock(return_value=alphabet))
    stop, updates = Event(), []

    def publish(update):
        updates.append(update)
        if len(updates) == 9:
            stop.set()

    live.run_live_camera(live.LiveCameraSettings(), stop, publish)

    assert [update.accepted.label for update in updates if update.accepted] == ["X"]
    assert updates[-1].current_label == "X" and updates[-1].status == "stable"
    assert alphabet.predict.call_count == detector.detect.call_count == 9


@pytest.mark.parametrize("letter", tuple("IKMNRSTY"))
def test_fresh_target_hold_matures_after_sparse_earlier_votes(letter):
    stabilizer = LiveSignStabilizer(hand_counts=LIVE_EVIDENCE_HAND_COUNTS)
    accepted = []
    for timestamp in range(0, 921, 40):
        label = letter if timestamp >= 640 or timestamp % 160 == 0 else None
        if event := stabilizer.update(frame(timestamp, label)):
            accepted.append((event.label, event.start_ms, timestamp))

    assert accepted == [(letter, 640, 880)]
    assert stabilizer.current_label == letter


def test_target_transitions_and_empty_view_keep_one_event_per_hold():
    stabilizer = LiveSignStabilizer(hand_counts=LIVE_EVIDENCE_HAND_COUNTS)
    poses = ["I"] * 10 + [None] + ["I"] * 2 + ["Y"] * 9 + [None] * 8 + ["N"] * 10
    accepted = []
    for index, label in enumerate(poses):
        if event := stabilizer.update(frame(index * 40, label)):
            assert label is not None
            accepted.append(event.label)
        if index == 29:
            assert stabilizer.current_label is None

    assert accepted == ["I", "Y", "N"]


@pytest.mark.parametrize("stage", ["feature_extraction", "feature_vector", "alphabet_prediction"])
def test_live_diagnostics_pinpoint_unusable_feature_stage(stage, setup_camera, model_files, monkeypatch, caplog):
    camera, detector = setup_camera
    model_files(one_hand_label="B")
    hand = make_hand()
    if stage == "feature_extraction":
        extractor = Mock()
        extractor.extract.side_effect = ValueError("Geometry extraction failed")
        monkeypatch.setattr(live, "FeatureExtractor", Mock(return_value=extractor))
    elif stage == "feature_vector":
        observation = HandObservation(tuple(Landmark(i, 0.5, 0.5, 0.0) for i in range(21)), "Unknown", None)
        hand = TrackedHand(1, observation)
    alphabet = Mock()
    alphabet.predict.side_effect = ValueError("Geometry failed model validation")
    monkeypatch.setattr(live, "load_alphabet_model", Mock(return_value=alphabet))
    camera.read.return_value = np.zeros((48, 64, 3), dtype=np.uint8)
    detector.detect.return_value = (hand,)
    caplog.set_level(logging.INFO, logger=live.__name__)
    stop = Event()

    def publish(update):
        assert update.status == "unusable_features" and update.current_label is None
        stop.set()

    live.run_live_camera(live.LiveCameraSettings(diagnostics=True), stop, publish)
    row, = _frame_logs(caplog)
    assert row["hand_detected"] == "yes" and row["rejection_reason"] == "unusable_features"
    assert row["failure_stage"] == stage and row["error"] and row["display_candidate"] is None
    assert row["feature_extraction"] == ("failure" if stage == "feature_extraction" else "success")
    expected_vector = {"feature_extraction": "skipped", "feature_vector": "failure", "alphabet_prediction": "success"}
    assert row["feature_vector"] == expected_vector[stage]
    if stage == "alphabet_prediction":
        assert row["alphabet_status"] == "prediction_error" and row["feature_count"] == 282
        alphabet.predict.assert_called_once()
    else:
        alphabet.predict.assert_not_called()

import csv
import json
import logging
from types import SimpleNamespace

import pytest

from recognition import live_validation as validation
from recognition.sign_events import DEFAULT_STABILIZATION, LIVE_EVIDENCE_HAND_COUNTS, STATIC_SIGN_HAND_COUNTS
from tests.test_sign_events import frame


@pytest.fixture
def make_trials(monkeypatch):
    time = SimpleNamespace(ns=1_000_000_000)
    monkeypatch.setattr(validation, "monotonic_ns", lambda: time.ns)
    capture = validation.TrialCapture(DEFAULT_STABILIZATION)

    def run(prompt, rows, *, interrupted=False):
        capture.start(prompt)
        start = time.ns
        for row in rows:
            time.ns = start + row.timestamp_ms * 1_000_000
            capture.observe(row, time.ns)
        time.ns += 50_000_000
        return capture.stop(interrupted=interrupted)

    return run


def hold(label, start=0, end=500, **kwargs):
    return [frame(t, label, **kwargs) for t in range(start, end, 50)]


@pytest.mark.parametrize("label", STATIC_SIGN_HAND_COUNTS)
def test_supported_trials_record_stable_predictions(make_trials, label):
    trial = make_trials(label, hold(label, end=3500))
    assert trial.outcome == "correct" and trial.predicted_gesture == label
    assert trial.uncalibrated_model_score == pytest.approx(0.70)
    assert trial.detected_hands == STATIC_SIGN_HAND_COUNTS[label]
    assert trial.detected_hand_counts == {str(STATIC_SIGN_HAND_COUNTS[label]): 70}
    assert trial.duration_ms == 3500 and trial.started_at_utc.endswith("+00:00")
    assert trial.frames_with_predictions == trial.raw_model_vote_frames == 70
    assert trial.incorrect_prediction_frames == trial.withheld_frames == 0
    assert len(trial.accepted_events) == 1


def test_eligible_errors_withheld_and_mixed_trial_are_distinct(make_trials):
    rows = hold("1") + hold("B", 500, 700, hands=1) + hold("3", 700, 800, score=0.20)
    rows += hold(None, 800, 1000) + hold("2", 1000, 1500)
    trial = make_trials("1", rows)
    assert trial.outcome == "incorrect"
    assert trial.predicted_gesture == "1"
    assert [event.label for event in trial.accepted_events] == ["1", "2"]
    assert trial.raw_model_vote_frames == 26 and trial.frames_with_predictions == 20
    assert trial.incorrect_prediction_frames == 10 and trial.withheld_frames == 10
    assert validation.summarize_trials([trial])["confusion_matrix"]["1"]["Mixed"] == 1


def test_controls_are_separate_from_static_accuracy(make_trials):
    rejected = make_trials("no_hands", hold(None))
    neutral = make_trials("neutral", hold("1"))
    unsupported = make_trials("unsupported_pose", hold("5"))
    transition = make_trials("transition", hold("1") + hold("B", 500, 1000))
    rapid = make_trials("rapid_changes", [frame(t, "1" if t % 100 == 0 else "2") for t in range(0, 600, 50)])
    no_prediction = make_trials("D", hold(None))
    correct = make_trials("D", hold("D"))
    wrong = make_trials("D", hold("B"))
    report = validation.summarize_trials([
        rejected, neutral, unsupported, transition, rapid, no_prediction, correct, wrong,
    ])
    assert rejected.outcome == "no_acceptance" and rejected.detected_hand_counts == {"0": 10}
    assert unsupported.intended_gesture is None and unsupported.predicted_gesture == "5"
    assert unsupported.outcome == neutral.outcome == "false_accept"
    assert unsupported.incorrect_prediction_frames is None
    assert transition.outcome == rapid.outcome == "observed"
    assert [event.label for event in transition.accepted_events] == ["1", "B"]
    assert not rapid.accepted_events
    assert report["total_trials"] == 8 and report["scored_trials"] == 3
    assert report["observed_accuracy"] == pytest.approx(1 / 3)
    assert report["per_gesture"]["A"]["observed_accuracy"] is None
    assert report["confusion_matrix"]["D"]["No prediction"] == report["confusion_matrix"]["D"]["B"] == 1


def test_partial_empty_and_pretrial_frames_do_not_give_false_accuracy(make_trials, monkeypatch):
    partial = make_trials("1", hold("1"), interrupted=True)
    empty = make_trials("2", [])
    report = validation.summarize_trials([partial, empty])
    assert report["excluded_trials"] == 2 and report["observed_accuracy"] is None
    assert report["confusion_matrix"] is None
    monkeypatch.setattr(validation, "monotonic_ns", lambda: 1_000_000_000)
    capture = validation.TrialCapture(DEFAULT_STABILIZATION)
    with pytest.raises(ValueError):
        capture.start("C")
    capture.start("1")
    with pytest.raises(RuntimeError):
        capture.start("2")
    capture.observe(frame(0, "1"), 999_999_999)
    assert capture.stop().frames_observed == 0
    capture.observe(frame(100, "1"), 1_100_000_000)
    assert capture.stop() is None


def test_csv_and_json_exports_contain_actual_results(make_trials, tmp_path):
    trials = [make_trials("B", hold("B")), make_trials("unsupported_pose", hold("A"))]
    json_path = tmp_path / "trial.json"
    csv_path = tmp_path / "trial.csv"
    validation.export_trials(json_path, trials)
    validation.export_trials(csv_path, trials)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["controls"]["unsupported_pose"] == {"false_accept": 1}
    assert payload["trials"][0]["accepted_events"][0]["label"] == "B"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["detected_hands"] == "2"
    assert rows[1]["outcome"] == "false_accept" and rows[1]["intended_gesture"] == ""
    assert json.loads(rows[1]["accepted_events"])[0]["label"] == "A"


def test_alphabet_trial_records_letter_vocab_and_observed_hand_count(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "monotonic_ns", lambda: 10_000)
    capture = validation.TrialCapture(DEFAULT_STABILIZATION, hand_counts=LIVE_EVIDENCE_HAND_COUNTS)
    capture.start("O", vocabulary="Letters only")
    for index in range(10):
        capture.observe(frame(index * 50, "O", hands=1 if index < 2 else 2, score=0.82), 10_000)
    trial = capture.stop()
    assert trial.outcome == "correct" and trial.predicted_gesture == "O"
    assert trial.detected_hands == 2 and trial.detected_hand_counts == {"1": 2, "2": 8}
    path = tmp_path / "trial.json"
    validation.export_trials(path, [trial])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["summary"]["confusion_matrix"]["O"]["O"] == 1
    assert report["trials"][0]["vocabulary"] == "Letters only"


@pytest.mark.parametrize("diagnostics", [False, True])
def test_live_trial_log_correlates_prompt_to_camera_frames(diagnostics, monkeypatch, caplog):
    monkeypatch.setattr(validation, "monotonic_ns", lambda: 10_000)
    caplog.set_level(logging.INFO, logger=validation.__name__)
    capture = validation.TrialCapture(DEFAULT_STABILIZATION, hand_counts=LIVE_EVIDENCE_HAND_COUNTS,
                                      diagnostics=diagnostics)
    capture.start("P", vocabulary="Letters only")
    capture.observe(frame(1000, "P", score=0.82), 9_999)
    for row in hold("P", start=1050, end=1550, score=0.82):
        capture.observe(row, 10_000)
    assert capture.stop().outcome == "correct"
    capture.start("P", vocabulary="Letters only")
    assert capture.stop().outcome == "no_frames"

    prefix = "live_trial "
    rows = [json.loads(record.message.removeprefix(prefix)) for record in caplog.records
            if record.message.startswith(prefix)]
    if diagnostics:
        assert rows[0] == {
            "prompt": "P", "intended_gesture": "P", "vocabulary": "Letters only",
            "first_frame_ms": 1050, "last_frame_ms": 1500, "outcome": "correct",
            "frames_observed": 10, "detected_hand_counts": {"1": 10},
            "frames_with_predictions": 10, "accepted_labels": ["P"],
        }
        assert rows[1]["first_frame_ms"] is None and rows[1]["last_frame_ms"] is None
    else:
        assert rows == []

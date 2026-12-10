"""Exercise word boundaries and fitting with temporary numerical fixtures only."""

import json
from dataclasses import replace
from itertools import count
from threading import Event
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import main
from dataset import dynamic_webcam as capture
from recognition import live_recognition as live
from recognition.__main__ import main as recognition_cli
from recognition.word_recognition import WORDS, WordModel, WordSegmenter, WordTemplate, word_clips
from recognition.word_training import train_words
from tests.test_hand_features import make_hand

_SIZE = (640, 480)


def take(label, *, shape="hold", two=False, shift=0.0, step=40, hand_ms=800, gap=(), valid_end=True):
    frames = []
    start = 520
    for tick in range(0, start + hand_ms + 600, step):
        inside = start <= tick < start + hand_ms and tick not in gap
        if inside:
            progress = (tick - start) / hand_ms
            dx, dy, rotation = 0.0, 0.0, 0.0
            if shape == "move":
                dx, dy, rotation = 0.24 * progress, 0.14 * progress ** 2, 40 * progress
            elif shape == "other":
                dx, dy, rotation = -0.19 * progress, -0.16 * progress, 170
            main_hand = make_hand(1, x=0.35 + shift + dx, y=0.48 + dy, rotation=rotation)
            hands = (main_hand, make_hand(2, x=0.70 + shift, y=0.60, rotation=-25)) if two else (main_hand,)
        else:
            hands = ()
        frames.append(capture.Frame(tick, hands, valid_end or tick < start + hand_ms))
    return capture.Take(label, "2026-12-11T00:00:00Z", *_SIZE, tuple(frames))


def clips(sample):
    return word_clips(sample.frames, aspect=sample.height / sample.width)


def make_model(two=False):
    held, = clips(take("HELLO", two=two))
    moving, = clips(take("THANK YOU", two=two, shape="move"))
    return WordModel((WordTemplate("HELLO", held.hands, held.features),
                      WordTemplate("THANK YOU", moving.hands, moving.features)), 0.32)


@pytest.mark.parametrize("two", (False, True))
def test_words_compare_static_and_moving_signs_in_one_or_two_hands(two):
    model = make_model(two=two)
    for label, shape in (("HELLO", "hold"), ("THANK YOU", "move")):
        sample = take(label, shape=shape, two=two, shift=0.065, step=25, hand_ms=920, gap=(825, 850, 875))
        candidate, = clips(sample)
        assert candidate.hands == (2 if two else 1)
        score = model.predict(candidate)
        assert score.label == label and score.runner_up is not None
        if two:
            swapped = replace(candidate, features=candidate.features[::-1])
            assert model.predict(swapped).label == label


def test_word_boundaries_wait_for_clear_view_and_rearm_once():
    sample = take("HELLO", hand_ms=1_000)
    detector = WordSegmenter()
    found = []
    for frame in sample.frames:
        clip = detector.update(frame.timestamp_ms, frame.hands, aspect=0.75)
        if clip is not None:
            found.append((frame.timestamp_ms, clip))
    assert len(found) == 1
    emitted, result = found[0]
    assert emitted - result.end_ms >= 400
    assert clips(take("HELLO", hand_ms=200)) == ()
    assert clips(take("HELLO", valid_end=False)) == ()
    starts_visible = tuple(replace(frame, hands=(make_hand(),))
                           if frame.timestamp_ms < 520 else frame for frame in sample.frames)
    assert word_clips(starts_visible, aspect=0.75) == ()
    repeat = tuple(replace(frame, timestamp_ms=frame.timestamp_ms + 2_200) for frame in sample.frames)
    assert len(word_clips(sample.frames + repeat, aspect=0.75)) == 2


def test_word_classifier_rejects_unrelated_incompatible_and_ambiguous_clips():
    model = make_model()
    unknown, = clips(take("OTHER", shape="other"))
    assert model.predict(unknown).reason == "word_unknown"
    incompatible, = clips(take("OTHER", two=True))
    assert model.predict(incompatible).reason == "incompatible_hand_tracks"
    ambiguous = WordModel((model.templates[0], replace(model.templates[0], label="THANK YOU")), 0.32)
    held, = clips(take("HELLO"))
    assert ambiguous.predict(held).reason == "word_ambiguous"


def test_word_collection_reuses_recorder_and_preserves_multiword_label(tmp_path, monkeypatch):
    source = take("THANK YOU", shape="move", two=True)
    monkeypatch.setattr(capture, "_now_ms", lambda ticks=count(step=40): next(ticks))
    camera, detector = MagicMock(), MagicMock()
    camera.__enter__.return_value = camera
    detector.__enter__.return_value = detector
    camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.detect.side_effect = [*(frame.hands for frame in source.frames), ()]
    monkeypatch.setattr(capture, "HandDetector", lambda _: detector)
    for name in ("namedWindow", "imshow", "destroyWindow", "putText"):
        monkeypatch.setattr(capture.cv2, name, Mock())
    monkeypatch.setattr(capture.cv2, "getWindowProperty", lambda *_: 1)
    keys = iter([ord("n"), 32, *([-1] * (len(source.frames) - 3)), 32, 13, 27])
    monkeypatch.setattr(capture.cv2, "waitKey", lambda *_: next(keys))

    session = capture.open_session(tmp_path, "p1", "words1", split="training", consent_ref="consent1")
    counts = capture.capture_dynamic(camera, session, tmp_path / "landmarker", WORDS[:2], word_mode=True)
    assert counts["THANK YOU"] == 1
    (take_id, saved), = list(capture.session_takes(session))
    assert saved.label == "THANK YOU" and capture.completed_count(saved, word_mode=True) == 1
    assert capture.load_take(session, take_id).frames == saved.frames
    capture.delete_take(session, take_id)
    assert list(capture.session_takes(session)) == []
    with pytest.raises(ValueError, match="different split"):
        capture.open_session(tmp_path, "p1", "words1", split="testing", consent_ref="consent1")


def test_word_trainer_uses_separate_sessions_and_reports_unknown_and_incomplete(tmp_path, capsys):
    raw, output = tmp_path / "records", tmp_path / "model"
    for split in ("training", "validation", "testing"):
        session = capture.open_session(raw, "p1", split, split=split, consent_ref="p1")
        for speed in ((680, 800, 920) if split == "training" else (860,)):
            capture.save_take(session, take("HELLO", hand_ms=speed))
            capture.save_take(session, take("THANK YOU", shape="move", two=True, hand_ms=speed))
        if split != "training":
            capture.save_take(session, take("OTHER", shape="other"))
            capture.save_take(session, take("INCOMPLETE", shape="move", two=True, hand_ms=200))
    assert recognition_cli(["train-words", "--labels", "HELLO", "THANK YOU",
                            "--raw", str(raw), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["labels"] == ["HELLO", "THANK YOU"] and not report["signer_disjoint_splits"]
    assert report["training_templates"] == {"HELLO": 3, "THANK YOU": 3}
    assert report["sessions"]["testing"] == [["p1", "testing"]]
    for split in ("validation", "testing"):
        scored = report[split]
        assert scored["classification_report"]["HELLO"]["recall"] == 1
        assert scored["classification_report"]["THANK YOU"]["precision"] == 1
        assert scored["controls"] == {"OTHER": {"recordings": 1, "false_accepts": 0},
                                      "INCOMPLETE": {"recordings": 1, "false_accepts": 0}}
    model = WordModel.load(output)
    assert model.labels == ("HELLO", "THANK YOU")
    assert model.predict(clips(take("THANK YOU", shape="move", two=True))[0]).label == "THANK YOU"
    with pytest.raises(FileExistsError):
        train_words(raw, output, WORDS[:2])


def test_empty_word_sessions_leave_no_model(tmp_path):
    output = tmp_path / "words"
    with pytest.raises(ValueError, match="training session"):
        train_words(tmp_path / "empty", output, WORDS[:2])
    assert not output.exists()


@pytest.mark.parametrize("fitted", (False, True))
def test_word_live_camera_skips_all_alphabet_models_and_keeps_one_detector(tmp_path, monkeypatch, caplog, fitted):
    if fitted:
        (tmp_path / "model.json").write_text(json.dumps(make_model().document()), encoding="utf-8")
    camera, tracker = MagicMock(), MagicMock()
    camera.__enter__.return_value = camera
    camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    tracker.__enter__.return_value = tracker
    frames = take("HELLO").frames
    tracker.detect.side_effect = [frame.hands for frame in frames]
    monkeypatch.setattr(live, "Webcam", lambda *_, **__: camera)
    create_detector = Mock(return_value=tracker)
    monkeypatch.setattr(live, "HandDetector", create_detector)
    monkeypatch.setattr(live, "monotonic_ns", lambda ticks=count(step=40_000_000): next(ticks))
    for loader in ("load_alphabet_model", "load_static_sign_model"):
        monkeypatch.setattr(live, loader, lambda _: pytest.fail("Alphabet model called in Word Mode"))
    monkeypatch.setattr(live.DynamicModel, "load", lambda _: pytest.fail("J/Z model called in Word Mode"))

    caplog.set_level("INFO", logger=live.__name__)
    stopped, updates = Event(), []
    def publish(update):
        updates.append(update)
        if len(updates) == len(frames):
            stopped.set()

    settings = live.LiveCameraSettings(mode=live.LiveMode.WORD, word_model=tmp_path, dynamic_model=tmp_path,
                                       diagnostics=True)
    live.run_live_camera(settings, stopped, publish)
    create_detector.assert_called_once()
    assert tracker.detect.call_count == len(frames)
    assert all(update.prediction is None for update in updates)
    labels = [event.label for update in updates for event in update.accepted_events]
    assert labels == (["HELLO"] if fitted else [])
    if fitted:
        assert updates[-1].supported_labels == ("HELLO", "THANK YOU")
        assert any(record.message.startswith("live_word ") and '"label":"HELLO"' in record.message
                   for record in caplog.records)
    else:
        assert updates[-1].supported_labels == ()
        assert "train-words" in updates[-1].model_warning


def test_main_passes_word_mode_and_model_path(tmp_path, monkeypatch):
    from video_processing import desktop

    start = Mock(return_value=0)
    monkeypatch.setattr(desktop, "show_desktop", start)
    assert main.main(["--live-recognition", "--live-mode", "word", "--live-word-model", str(tmp_path)]) == 0
    settings = start.call_args.kwargs["settings"]
    assert settings.mode is live.LiveMode.WORD and settings.word_model == tmp_path

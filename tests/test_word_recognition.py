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
from recognition.word_recognition import (
    PHASE_WORD_PROFILE, TEMPORAL_WORD_PROFILE, WORDS, WordDecision, WordModel, WordSegmenter, WordTemplate,
    assess_word_window, word_clips,
)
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


def test_temporal_profile_relinks_one_hand_and_keeps_two_simultaneous_hands():
    sample = take("HELLO", shape="move", hand_ms=1_200)
    rows = [replace(frame, hands=(replace(frame.hands[0], track_id=index // 10 + 1),))
            for index, frame in enumerate(frame for frame in sample.frames if frame.hands)]
    assert assess_word_window(rows, aspect=0.75).reason == "fragmented_tracks"
    repaired = assess_word_window(rows, aspect=0.75, profile=TEMPORAL_WORD_PROFILE).clip
    assert repaired is not None and repaired.hands == 1
    assert repaired.features[0, -1, 1] > repaired.features[0, 0, 1]
    assert repaired.features[0, :, 0].all()

    two = take("THANK YOU", shape="move", two=True)
    result, = word_clips(two.frames, aspect=0.75, profile=TEMPORAL_WORD_PROFILE)
    assert result.hands == 2 and result.features[1, :, 0].sum() >= 4


def test_temporal_profile_masks_observed_gaps_but_does_not_bridge_camera_loss():
    ticks = tuple(range(880, 1_120, 40))
    sample = take("HELLO", shape="move", hand_ms=1_200, gap=ticks)
    assert word_clips(sample.frames, aspect=0.75) == ()
    clip, = word_clips(sample.frames, aspect=0.75, profile=TEMPORAL_WORD_PROFILE)
    assert (clip.start_ms, clip.end_ms) == (520, 1_680)
    assert np.any(clip.features[0, 4:-4, 0] == 0)
    missing_frames = tuple(frame for frame in sample.frames if frame.timestamp_ms not in ticks)
    assert word_clips(missing_frames, aspect=0.75, profile=TEMPORAL_WORD_PROFILE) == ()


def test_temporal_return_requires_an_excursion_and_holds_result_until_release():
    frames = tuple(capture.Frame(t, (make_hand(x=0.65 if 200 <= t < 640 else 0.35),)) for t in range(0, 1_400, 40))
    assert word_clips(frames, aspect=0.75) == ()
    clip, = word_clips(frames, aspect=0.75, profile=TEMPORAL_WORD_PROFILE)
    assert clip.end_ms == 920
    reference, = clips(take("THANK YOU", shape="other"))
    model = WordModel((WordTemplate("HELLO", clip.hands, clip.features),
                       WordTemplate("THANK YOU", reference.hands, reference.features)), 0.25,
                      profile=TEMPORAL_WORD_PROFILE)
    words = live._LiveWords(model, diagnostics=False)
    updates = [words.update(frame.timestamp_ms, frame.hands, 0.75, valid=frame.valid) for frame in frames]
    accepted = [event for _, event, _, _ in updates if event is not None]
    assert [event.label for event in accepted] == ["HELLO"]
    assert updates[-1][0].label == "HELLO"
    still = tuple(replace(frame, hands=(make_hand(x=0.35),)) for frame in frames)
    assert word_clips(still, aspect=0.75, profile=TEMPORAL_WORD_PROFILE) == ()
    short = take("HELLO", hand_ms=200)
    assert word_clips(short.frames, aspect=0.75, profile=TEMPORAL_WORD_PROFILE) == ()


def test_phase_return_with_changing_hand_count_requires_visible_return():
    support = make_hand(2, x=0.75, y=0.85)
    raised = make_hand(y=0.20)
    lowered = make_hand(y=0.85)
    frames = []
    for time_ms in range(0, 1_600, 40):
        hands = (support,)
        if 200 <= time_ms < 520:
            hands += (raised,)
        elif time_ms >= 840:
            hands += (lowered,)
        frames.append(capture.Frame(time_ms, hands))
    assert word_clips(frames, aspect=0.75, profile=TEMPORAL_WORD_PROFILE) == ()
    assert word_clips(frames[:21], aspect=0.75, profile=PHASE_WORD_PROFILE) == ()
    result, = word_clips(frames, aspect=0.75, profile=PHASE_WORD_PROFILE)
    assert result.end_ms == 1_080 and result.hands == 2


def test_lowered_then_clear_boundary_needs_real_blank_frames_and_rearms_once():
    def hand_at(time_ms):
        return (make_hand(y=0.28 if time_ms < 360 else 0.78),) if time_ms < 720 else ()

    frames = tuple(capture.Frame(t, hand_at(t)) for t in range(0, 1_200, 40))
    assert word_clips(frames[:26], aspect=0.75, profile=PHASE_WORD_PROFILE) == ()
    assert word_clips(frames[:27], aspect=0.75, profile=TEMPORAL_WORD_PROFILE) == ()
    failed_camera = tuple(replace(f, valid=bool(f.hands)) for f in frames)
    assert word_clips(failed_camera, aspect=0.75, profile=PHASE_WORD_PROFILE) == ()
    detector = WordSegmenter(profile=PHASE_WORD_PROFILE)
    boundaries = []
    for offset in (0, 1_200):
        for f in frames:
            if detector.update(f.timestamp_ms + offset, f.hands, aspect=0.75):
                boundaries.append((detector.boundary, f.timestamp_ms))
    assert boundaries == [("lowered_then_clear", 1_040)] * 2


def _held_finish(two=False, travel=0.045):
    frames = []
    for t in range(0, 1_800, 40):
        x = .4 + travel * min(1., max(0., (t - 400) / 280))
        hands = (make_hand(x=x),)
        if two:
            hands += (make_hand(2, x=.75),)
            if t % 80:
                hands = hands[::-1]
        frames.append(capture.Frame(t, hands))
    return frames


@pytest.mark.parametrize("two", (False, True))
def test_small_motion_needs_a_visible_terminal_hold_and_a_real_release_to_repeat(two):
    frames = _held_finish(two)
    assert word_clips(frames, aspect=.75, profile=PHASE_WORD_PROFILE) == ()
    model = Mock(profile=PHASE_WORD_PROFILE, face_context=None)
    model.predict.return_value = WordDecision("HELP", "HELP", .2, "HELLO", .6, "recognized")
    stream = live._LiveWords(model, False, end_hold=True)
    blank = [capture.Frame(t, ()) for t in range(1_800, 2_400, 40)]
    repeated = [replace(f, timestamp_ms=f.timestamp_ms + 2_400) for f in frames]
    events = []
    for frame in frames + blank + repeated:
        _, event, _, _ = stream.update(frame.timestamp_ms, frame.hands, .75, valid=True)
        if event:
            events.append((frame.timestamp_ms, event))
    assert [event.label for _, event in events] == ["HELP", "HELP"]
    assert 1_000 < events[0][0] < 1_800 and events[1][0] == events[0][0] + 2_400
    assert model.predict.call_count == 2
    assert model.predict.call_args.args[0].hands == len(frames[0].hands)


@pytest.mark.parametrize("case", ("still", "mid_motion", "invalid", "identity_change", "missing_hand", "large_motion"))
def test_end_hold_requires_continuous_completion_evidence(case):
    frames = _held_finish(two=True, travel={"still": 0., "large_motion": .25}.get(case, .045))
    if case == "mid_motion":
        frames = frames[:17]
    if case == "invalid":
        frames = [replace(f, valid=False) if f.timestamp_ms == 840 else f for f in frames]
    if case == "identity_change":
        frames = [replace(f, hands=tuple(replace(h, track_id=h.track_id + 2) for h in f.hands))
                  if f.timestamp_ms >= 840 else f for f in frames]
    if case == "missing_hand":
        frames = [replace(f, hands=tuple(h for h in f.hands if h.track_id == 2))
                  if f.timestamp_ms >= 840 else f for f in frames]
    segmenter = WordSegmenter(profile=PHASE_WORD_PROFILE, end_hold=True)
    assert not any(segmenter.update(f.timestamp_ms, f.hands, aspect=.75, valid=f.valid) for f in frames)


def test_rejected_end_hold_keeps_observations_for_the_normal_release():
    model = Mock(profile=PHASE_WORD_PROFILE, face_context=None)
    model.predict.side_effect = [WordDecision(None, "HELP", .6, None, None, "word_unknown"),
                                 WordDecision("HELP", "HELP", .2, None, None, "recognized")]
    words = live._LiveWords(model, False, end_hold=True)
    frames = _held_finish() + [capture.Frame(t, ()) for t in range(1_800, 2_400, 40)]
    scored = []
    for f in frames:
        _, event, status, _ = words.update(f.timestamp_ms, f.hands, .75, valid=True)
        if words.scored_clip is not None:
            scored.append((words.scored_clip, status, event))
    (proposal, status, first), (released, _, accepted) = scored
    assert first is None and status == "word_unknown"
    assert accepted.label == "HELP" and released.start_ms == proposal.start_ms == 0
    assert released.end_ms == 1_760 and proposal.end_ms < released.end_ms


@pytest.mark.parametrize("two", (False, True))
def test_phase_model_preserves_duration_and_never_emits_control_references(tmp_path, two):
    held, = clips(take("HELLO", two=two))
    moving, = clips(take("THANK YOU", shape="move", two=two))
    templates = tuple(WordTemplate(label, sample.hands, sample.features, sample.end_ms - sample.start_ms)
                      for label, sample in (("HELLO", held), ("THANK YOU", moving)))
    control = replace(templates[0], label="OTHER")
    model = WordModel(templates, 1.6, profile=PHASE_WORD_PROFILE, controls=(control,))
    (tmp_path / "model.json").write_text(json.dumps(model.document()))
    loaded = WordModel.load(tmp_path)
    assert loaded.labels == ("HELLO", "THANK YOU")
    assert loaded.predict(held).label is None and loaded.predict(held).reason == "word_control_match"
    assert loaded.predict(moving).label == "THANK YOU"
    if two:
        assert loaded.predict(replace(moving, features=moving.features[::-1])).label == "THANK YOU"
    faster = replace(moving, end_ms=moving.start_ms + (moving.end_ms - moving.start_ms) // 2)
    assert loaded.predict(faster).distance > loaded.predict(moving).distance
    with pytest.raises(ValueError, match="duration"):
        WordModel((replace(templates[0], duration_ms=None), templates[1]), 1.6, profile=PHASE_WORD_PROFILE)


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


@pytest.mark.parametrize("hold", (False, True))
def test_main_passes_word_mode_and_model_path(tmp_path, monkeypatch, hold):
    from video_processing import desktop

    start = Mock(return_value=0)
    monkeypatch.setattr(desktop, "show_desktop", start)
    flags = ["--live-word-end-hold"] if hold else []
    assert main.main(["--live-recognition", "--live-mode", "word", "--live-word-model", str(tmp_path), *flags]) == 0
    settings = start.call_args.kwargs["settings"]
    assert settings.mode is live.LiveMode.WORD and settings.word_model == tmp_path
    assert settings.word_end_hold is hold


def test_continuous_live_words_rearms_and_emits_consecutive_signs_without_hand_release():
    model = Mock(profile=PHASE_WORD_PROFILE, face_context=None)
    model.predict.side_effect = [
        WordDecision("HELLO", "HELLO", 0.12, None, None, "recognized"),
        WordDecision("SORRY", "SORRY", 0.14, None, None, "recognized"),
    ]
    words = live._LiveWords(model, False, end_hold=True, continuous=True)
    first_stroke = _held_finish()
    t_gap_start = first_stroke[-1].timestamp_ms + 40
    # Second stroke starts with continuous tracking (hands stay visible, no 400 ms empty gap).
    second_stroke = [
        replace(frame, timestamp_ms=t_gap_start + idx * 40)
        for idx, frame in enumerate(_held_finish())
    ]
    emitted_labels: list[str] = []
    for frame in [*first_stroke, *second_stroke]:
        _, event, _, _ = words.update(frame.timestamp_ms, frame.hands, 0.75, valid=True)
        if event is not None:
            emitted_labels.append(event.label)
    assert emitted_labels == ["HELLO", "SORRY"]


def test_continuous_word_temporal_consistency_blocks_low_excursion_and_tentative_glitches():
    from unittest.mock import MagicMock
    from recognition.word_body_model import BodyAwareWordModel, BodyWordDecision

    model = MagicMock(spec=BodyAwareWordModel)
    model.min_duration_ms = 280
    model.min_excursion_palm = 0.25
    model.word_margin = 0.10
    model.other_margin = 0.08
    model.min_confidence = {"FOOD": 0.45}
    model.default_min_confidence = 0.55
    model.max_ood = {"FOOD": 2.2}
    model.default_max_ood = 1.6
    # Borderline score 0.52 (< 0.55 runtime confirm floor!) -> must NEVER accept.
    model.predict_features.return_value = BodyWordDecision("FOOD", "FOOD", 0.48, "HELLO", 0.62, "recognized", "hands+face", confidence=0.52)

    words = live._LiveWords(model, diagnostics=True, end_hold=False, continuous=True)
    for step in range(24):
        ts = step * 40
        h = make_hand(1, x=0.45 + 0.03 * np.sin(step * 0.4), y=0.50)
        dec, event, _, _ = words.update(ts, (h,), 0.75, valid=True)
        assert event is None
        assert dec is None or dec.label is None

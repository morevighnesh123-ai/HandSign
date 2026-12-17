"""Word-only face geometry, missing observations and live/offline agreement."""

import json
from dataclasses import astuple, replace
from itertools import count
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from dataset import word_faces
from dataset.word_import import load_entries, load_sequence
from hand_tracking.face import FaceAnchors, FaceTracker
from recognition import live_recognition as live
from recognition.word_face import FaceContext, face_descriptor, hand_face_position
from recognition.word_face_training import DEFAULT_BASELINE, DEFAULT_OUTPUT, _fit_references
from recognition.word_recognition import PHASE_WORD_PROFILE, WordModel, WordTemplate, word_clips
from tests.test_hand_features import make_hand
from tests.test_word_recognition import take


FACE = FaceAnchors((.43, .22), (.57, .22), (.50, .31), (.5, .37), (.5, .46))


def mesh():
    points = [SimpleNamespace(x=.5, y=.4) for _ in range(468)]
    for i, point in zip((33, 263, 1, 13, 14, 152), (*astuple(FACE)[:3], (.5, .35), (.5, .39), FACE.chin),
                        strict=True):
        points[i] = SimpleNamespace(x=point[0], y=point[1])
    return points


def fitted():
    clips = [word_clips(take(label, shape=shape, two=two).frames, aspect=.75, profile=PHASE_WORD_PROFILE)[0]
             for label, shape, two in (("HELLO", "hold", False), ("THANK YOU", "move", True))]
    templates = tuple(WordTemplate(label, c.hands, c.features, c.end_ms - c.start_ms)
                      for label, c in zip(("HELLO", "THANK YOU"), clips, strict=True))
    model = WordModel(templates, 1., profile=PHASE_WORD_PROFILE)
    model.face_context = FaceContext((np.ones((5, 7)), np.zeros((5, 7))), {"HELLO": 1., "THANK YOU": 1.})
    return model, clips


def test_crop_coordinates_and_safe_sampling():
    tracker = FaceTracker.__new__(FaceTracker)
    tracker._mp = MagicMock()
    tracker._task = MagicMock()
    tracker._sample_ms, tracker._shape, tracker._face = -100, None, None
    tracker.calls = tracker.detected = tracker.errors = 0
    tracker._task.detect_for_video.side_effect = [
        SimpleNamespace(face_landmarks=[mesh()]), SimpleNamespace(face_landmarks=[mesh(), mesh()]),
        RuntimeError("lost"), SimpleNamespace(face_landmarks=[])]
    pixels = np.zeros((100, 200, 3), np.uint8)
    result = tracker.observe(pixels, 0)
    assert result.mouth == pytest.approx(((64 + 72 * .5) / 200, .65 * .37))
    assert tracker.observe(pixels, 99) is result
    assert tracker.observe(pixels, 100) is None
    assert tracker.observe(pixels, 200) is None and tracker.errors == 1
    assert tracker.observe(pixels, 300) is None
    assert tracker.observe(None, 301) is None
    assert (tracker.calls, tracker.detected) == (4, 1)
    assert FaceAnchors.from_mesh([]) is None
    invalid = mesh()
    invalid[152].y = float("nan")
    assert FaceAnchors.from_mesh(invalid) is None


def test_normalized_positions_are_invariant_and_ignore_hand_order():
    hand = make_hand()
    far = make_hand(2, x=.95, y=.85)
    base = hand_face_position((hand,), FACE, .75)
    assert base is not None and np.all(base[4:] >= 0)
    assert np.allclose(hand_face_position((hand, far), FACE, .75), hand_face_position((far, hand), FACE, .75))
    def transform(point):
        xy = np.array(point) * [1, .75]
        return tuple((.7 * (np.array([[.8, -.6], [.6, .8]]) @ xy) + [.2, .03]) / [1, .75])
    marks = tuple(replace(p, **dict(zip(("x", "y"), transform((p.x, p.y)), strict=True)))
                  for p in hand.observation.landmarks)
    moved = replace(hand, observation=replace(hand.observation, landmarks=marks))
    anchors = FaceAnchors(*(transform(p) for p in astuple(FACE)))
    np.testing.assert_allclose(hand_face_position((moved,), anchors, .75), base)
    assert hand_face_position((), FACE, .75) is None
    assert hand_face_position((hand,), None, .75) is None
    assert hand_face_position((hand,), replace(FACE, eye_b=FACE.eye_a), .75) is None


def test_temporal_context_cannot_fill_unobserved_or_future_phases():
    rows = [(i * 40, np.full(7, i, dtype=float)) for i in range(15)]
    full = face_descriptor(rows, 0, 560)
    assert full.shape == (5, 7) and np.all(full[-1] > 0)
    partial = [(t, None if 200 <= t < 400 else value) for t, value in rows]
    assert face_descriptor(partial, 0, 560) is None
    assert face_descriptor([(t, None if t == 200 else v) for t, v in rows], 0, 560) is not None
    np.testing.assert_equal(face_descriptor(rows + [(720, np.full(7, 999))], 0, 560), full)


def test_one_hand_can_reach_two_hand_reference_only_with_context(tmp_path):
    model, (_, observed) = fitted()
    features = observed.features.copy()
    features[1] = 0
    clip = replace(observed, hands=1, features=features)
    assert model.predict(clip).candidate == "HELLO"
    paired = replace(clip, face=np.zeros((5, 7)))
    decision = model.predict(paired)
    assert decision.label == "THANK YOU" and decision.evidence == "hands_and_face"
    (tmp_path / "model.json").write_text(json.dumps(model.document()))
    loaded = WordModel.load(tmp_path)
    assert loaded.predict(paired) == decision and loaded.predict(clip) == model.predict(clip)
    model.face_context.limits = {}
    assert model.predict(paired).label is None  # a competing location can withhold a greeting
    invalid = loaded.document()
    invalid["face_context"]["references"].pop()
    (tmp_path / "model.json").write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="align"):
        WordModel.load(tmp_path)


def test_face_cache_rejects_changed_video_or_clock(tmp_path):
    seq = SimpleNamespace(frames=(SimpleNamespace(timestamp_ms=30),))
    entry = SimpleNamespace(id="clip", video=SimpleNamespace(sha256="abc"))
    path = tmp_path / "clip.json"
    for identity, time, error in (("other", 30, "provenance"), ("abc", 31, "clock")):
        path.write_text(json.dumps({"id": "clip", "sha256": identity, "frames": [[time, None]]}))
        with pytest.raises(ValueError, match=error):
            word_faces.load_faces(tmp_path, entry, seq)
    path.write_text(json.dumps({"id": "clip", "sha256": "abc", "frames": [[30, None]]}))
    assert word_faces.load_faces(tmp_path, entry, seq) == {30: None}


def test_fitting_checks_split_before_reading_reference_features(tmp_path):
    model, _ = fitted()
    ids = [{"take_id": key, "sha256": key} for key in ("a", "b")]
    entries = {r["take_id"]: SimpleNamespace(id=r["take_id"], split="testing") for r in ids}
    with pytest.raises(ValueError, match="Invalid training reference"):
        _fit_references(model, {"template_sources": ids, "control_sources": []}, entries, tmp_path, tmp_path)


@pytest.mark.parametrize("use_face,available", ((True, True), (True, False), (False, False)))
def test_camera_tracker_lifetime_and_optional_asset(tmp_path, monkeypatch, use_face, available):
    model, _ = fitted()
    if not use_face:
        model.face_context = None
    monkeypatch.setattr(live.WordModel, "load", lambda _: model)
    asset = tmp_path / "asset"
    if available:
        asset.write_bytes(b"test face asset")
        monkeypatch.setattr(live, "FACE_MODEL_SHA256", live.file_digest(asset))
    monkeypatch.setattr(live, "FACE_MODEL", asset)
    tracker = MagicMock()
    tracker.__enter__.return_value = tracker
    tracker.observe.return_value = FACE
    factory = Mock(return_value=tracker)
    monkeypatch.setattr(live, "FaceTracker", factory)
    hands, camera = MagicMock(), MagicMock()
    hands.__enter__.return_value = hands
    camera.__enter__.return_value = camera
    camera.read.return_value = np.zeros((120, 160, 3), np.uint8)
    monkeypatch.setattr(live, "Webcam", lambda *args, **kwargs: camera)
    monkeypatch.setattr(live, "HandDetector", lambda *args, **kwargs: hands)
    monkeypatch.setattr(live, "monotonic_ns", lambda ticks=count(step=40_000_000): next(ticks))
    frames = take("HELLO").frames
    hands.detect.side_effect = [f.hands for f in frames]
    stopped, updates = Event(), []
    def publish(update):
        updates.append(update)
        if len(updates) == len(frames):
            stopped.set()
    live.run_live_camera(live.LiveCameraSettings(mode=live.LiveMode.WORD), stopped, publish)
    assert factory.call_count == int(use_face and available)
    assert tracker.observe.call_count == (len(frames) if available else 0)
    assert tracker.__exit__.call_count == int(available)
    assert bool(updates[-1].model_warning) == (use_face and not available)
    assert hands.detect.call_count == len(frames)
    if not available:
        assert [event.label for update in updates for event in update.accepted_events] == ["HELLO"]


def test_published_candidate_live_events_match_frozen_replay_with_and_without_faces():
    dataset, cache = word_faces.DEFAULT_WORD_DATASET, word_faces.DEFAULT_FACE_CACHE
    if not all(p.is_file() for p in (DEFAULT_OUTPUT / "evaluation.json", cache / "summary.json", dataset / "inventory.json")):
        pytest.skip("Public word caches and fitted local candidate are optional.")
    try:
        result = json.loads((DEFAULT_OUTPUT / "evaluation.json").read_text(encoding="utf-8"))
    except OSError as exc:
        pytest.skip(f"Optional local word candidate artifact is unreadable: {exc}")
    assert result["baseline_sha256"] == live.file_digest(DEFAULT_BASELINE / "model.json")
    model = WordModel.load(DEFAULT_OUTPUT)
    entries = {e.id: e for e in load_entries(dataset)}
    frozen = result["testing"]
    for actual, fallback in zip(frozen["v4"]["live_replay"]["trials"], frozen["v3"]["live_replay"]["trials"], strict=True):
        entry = entries[actual["take_id"]]
        assert entry.split == "testing" and actual["take_id"] == fallback["take_id"]
        seq = load_sequence(dataset, entry)
        anchors = word_faces.load_faces(cache, entry, seq)
        for face, expected in ((anchors, actual), ({}, fallback)):
            words = live._LiveWords(model, False)
            events = []
            for frame in seq.frames:
                _, event, _, _ = words.update(frame.timestamp_ms, frame.hands, seq.height / seq.width,
                                              valid=frame.valid, face=face.get(frame.timestamp_ms))
                if event:
                    events.append(event.label)
            assert events == expected["accepted_events"]

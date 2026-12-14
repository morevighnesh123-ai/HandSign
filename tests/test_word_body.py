"""Word Mode's optional geometry must survive missing observations and preserve delivered events."""

import json
from dataclasses import replace
from itertools import count
from math import cos, sin, tau
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import main
from dataset.word_bodies import load_bodies
from hand_tracking.body import BodyReference, BodyTracker
from recognition import live_recognition as live
from recognition.word_body import BodyHand, associated_body_window, body_positions, body_window
from recognition.word_body_audit import _separation
from tests.test_hand_features import make_hand
from tests.test_word_recognition import make_model, take


def mesh():
    points = [SimpleNamespace(x=.5, y=.5, visibility=1., presence=1.) for _ in range(33)]
    for i, x, y in ((11, .35, .35), (12, .65, .35), (23, .35, .75), (24, .65, .75)):
        points[i].x, points[i].y = x, y
    return points


def test_body_positions_invariant_to_translation_scale_roll_and_frame_aspect():
    baseline = BodyReference.from_mesh(mesh(), .75)
    assert baseline.chest == pytest.approx((0., 1/3))
    hand = make_hand()
    def transform(x, y):
        x, y = x - .5, (y - .5) * .75
        return .43 + .7 * (.8*x - .6*y), .47 + .7 * (.6*x + .8*y) / .82
    moved = mesh()
    for p in moved:
        p.x, p.y = transform(p.x, p.y)
    moved[11], moved[12] = moved[12], moved[11]
    body = BodyReference.from_mesh(moved, .82)
    marks = tuple(replace(p, **dict(zip(("x", "y"), transform(p.x, p.y), strict=True)))
                  for p in hand.observation.landmarks)
    other = replace(hand, observation=replace(hand.observation, landmarks=marks))
    left, = body_positions((hand,), baseline, .75)
    right, = body_positions((other,), body, .82)
    np.testing.assert_allclose((right.palm, right.wrist, right.chest), (left.palm, left.wrist, left.chest), atol=1e-10)
    assert body_positions((hand,), None, .75) == body_positions((), body, .82) == ()


def test_shoulders_survive_missing_hips_and_invalid_shoulders_are_withheld():
    pts = mesh()
    assert BodyReference.from_mesh(pts[:13], .75).chest is None
    pts[23].visibility = .2
    assert BodyReference.from_mesh(pts, .75).chest is None
    pts[11].presence = None
    assert BodyReference.from_mesh(pts, .75) is None
    assert BodyReference.from_mesh([], .75) is None
    assert BodyReference.from_mesh(None, .75) is None
    pts = mesh()
    pts[23].x = None
    assert BodyReference.from_mesh(pts, .75).chest is None
    pts[11].x = pts[12].x
    assert BodyReference.from_mesh(pts, .75) is None
    assert BodyReference.from_mesh(mesh(), float("nan")) is None


def test_pose_tracker_expires_references_and_withholds_multiple_people():
    tracker = BodyTracker.__new__(BodyTracker)
    tracker._mp, tracker._task = MagicMock(), MagicMock()
    tracker._sample_ms, tracker._shape, tracker._reference, tracker.calls = -200, None, None, 0
    tracker._task.detect_for_video.side_effect = [
        SimpleNamespace(pose_landmarks=[mesh()]), SimpleNamespace(pose_landmarks=[mesh(), mesh()]),
        RuntimeError("lost"), SimpleNamespace(pose_landmarks=[])]
    pixels = np.zeros((90, 120, 3), np.uint8)
    reference = tracker.observe(pixels, 0)
    assert reference.chest is not None and tracker.observe(pixels, 199) is reference
    assert tracker.observe(pixels, 200) is None and tracker.status == "multiple_people"
    assert tracker.observe(pixels, 350) is None and tracker.calls == 2
    assert tracker.observe(None, 375) is None and tracker.status == "invalid_frame"
    assert tracker.observe(pixels, 400) is None and tracker.status == "inference_error"
    assert tracker.observe(pixels, 600) is None and tracker.status == "no_pose"


def trajectory(*, circle=True, second=False):
    rows = []
    for t in range(0, 1201, 40):
        angle = t / 1200 * tau
        point = (.18*cos(angle), .3 + .18*sin(angle)) if circle else (.55*t/1200, .3)
        hands = [BodyHand(1, point, point, (0., .3), 17)]
        if second:
            hands.append(BodyHand(2, (.6, .5), (.6, .5), (0., .3), 19))
        rows.append((t, tuple(hands)))
    return rows


def test_measure_direction_turns_chest_dwell_and_separate_hand_endpoints():
    circle = body_window(trajectory(second=True), 0, 1200)
    active, still = circle["tracks"]
    assert active["winding"]["near_closed_turn"] and active["chest"]["near_ms"] == 1200
    assert active["chest"]["near_fraction"] == 1 and circle["active_id"] == active["track_id"]
    assert still["winding"] is None and still["chest"]["near_ms"] == 0
    assert circle["final_palm_separation"] > .3
    line, = body_window(trajectory(circle=False), 0, 1200)["tracks"]
    assert line["palm_displacement_xy"][0] > .3 and line["palm_displacement_xy"][1] == pytest.approx(0.)
    assert line["winding"] is None or not line["winding"]["near_closed_turn"]


def test_gaps_do_not_count_as_dwell_or_motion_and_disappearing_hands_have_no_endpoint():
    original = trajectory(second=True)
    rows = [(t, () if t == 600 else hands) for t, hands in original]
    a, _ = body_window(rows, 0, 1200)["tracks"]
    assert a["winding"] is None and a["chest"]["near_ms"] == a["observed_ms"] == 1120
    rows = [(t, tuple(replace(h, chest=None) for h in hands) if t <= 1000 else ()) for t, hands in original]
    result = body_window(rows, 0, 1200)
    assert len(result["tracks"]) == 2 and result["final_palm_separation"] is None
    assert all(h["terminal_palm_xy"] is None and h["chest"] is None for h in result["tracks"])
    assert body_window([(0, ()), (1000, ())], 0, 1000)["status"] == "no_paired_hands"


def test_reassigned_raw_track_uses_v5_slots_without_counting_switch_as_observed_motion():
    frames = [f for f in take("HELLO", shape="move").frames if f.hands]
    start, end = frames[0].timestamp_ms, frames[-1].timestamp_ms
    body = BodyReference.from_mesh(mesh(), .75)
    rows = [(f.timestamp_ms, (replace(f.hands[0], track_id=3 if i < len(frames)//2 else 7),), body)
            for i, f in enumerate(frames)]
    assert not body_window([(t, body_positions(h, b, .75)) for t, h, b in rows], start, end)["tracks"]
    track, = associated_body_window(rows, start, end, .75)["tracks"]
    assert track["detector_ids"] == [3, 7] and track["observed_ms"] == end - start - 40
    assert track["winding"] is None


def test_pose_cache_requires_exact_video_clock_and_identity(tmp_path):
    entry = SimpleNamespace(id="take", video=SimpleNamespace(sha256="source"))
    seq = SimpleNamespace(frames=[SimpleNamespace(timestamp_ms=30)])
    path = tmp_path / "take.json"
    document = {"id": "take", "sha256": "source", "samples": [["no_pose", None]], "clock": [[30, 0]]}
    path.write_text(json.dumps(document))
    assert load_bodies(tmp_path, entry, seq) == {30: ("no_pose", None)}
    for edit in ({"sha256": "other"}, {"clock": [[31, 0]]}, {"clock": [[30, -1]]}):
        path.write_text(json.dumps(document | edit))
        with pytest.raises(ValueError, match="mismatch"):
            load_bodies(tmp_path, entry, seq)


def test_spatial_comparison_preserves_source_split_and_paired_denominator():
    def row(label, height, chin, source="one", split="testing"):
        return dict(label=label, palm_y_p10=height, chin_distance_p10=chin, source=source, split=split)
    data = [row("THANK YOU", -.3, .6), row("THANK YOU", None, .4), row("SORRY", .2, 1.3),
            row("SORRY", -.9, .2, source="another"), row("SORRY", -.7, .1, split="training")]
    scores = _separation(data)
    assert all((s["split"], s["source"]) == ("testing", "one") for s in scores)
    assert {(s["feature"], s["common_support"]): (s["ordered"], s["pairs"]) for s in scores} == {
        ("palm_y_p10", False): (1, 1), ("palm_y_p10", True): (1, 1),
        ("chin_distance_p10", False): (2, 2), ("chin_distance_p10", True): (1, 1)}


@pytest.mark.parametrize("enabled,available", [(False, True), (True, False), (True, True)])
def test_word_camera_keeps_hello_and_logs_each_stage(tmp_path, monkeypatch, caplog, enabled, available):
    model = make_model()
    monkeypatch.setattr(live.WordModel, "load", lambda _: model)
    asset = tmp_path / "pose.task"
    if available:
        asset.write_bytes(b"unit test")
        monkeypatch.setattr(live, "POSE_SHA256", live.file_digest(asset))
    monkeypatch.setattr(live, "POSE_MODEL", asset)
    pose, hand_tracker, camera = MagicMock(), MagicMock(), MagicMock()
    for resource in (pose, hand_tracker, camera):
        resource.__enter__.return_value = resource
    pose.status = "shoulders_only"
    pose.observe.return_value = replace(BodyReference.from_mesh(mesh(), .75), chest=None)
    factory = Mock(return_value=pose)
    monkeypatch.setattr(live, "BodyTracker", factory)
    monkeypatch.setattr(live, "HandDetector", lambda *_, **__: hand_tracker)
    monkeypatch.setattr(live, "Webcam", lambda *_, **__: camera)
    monkeypatch.setattr(live, "monotonic_ns", lambda ticks=count(step=40_000_000): next(ticks))
    camera.read.return_value = np.zeros((120,160,3), np.uint8)
    frames = take("HELLO").frames
    hand_tracker.detect.side_effect = [f.hands for f in frames]
    caplog.set_level("INFO", logger=live.__name__)
    stop, updates = Event(), []
    def publish(update):
        updates.append(update)
        if len(updates) == len(frames):
            stop.set()
    live.run_live_camera(live.LiveCameraSettings(mode=live.LiveMode.WORD, diagnostics=True,
                                                 word_body_diagnostics=enabled), stop, publish)
    expected = enabled and available
    assert factory.call_count == int(expected) and pose.observe.call_count == (len(frames) if expected else 0)
    assert [e.label for u in updates for e in u.accepted_events] == ["HELLO"]
    logs = [json.loads(r.message.removeprefix("live_word_frame ")) for r in caplog.records
            if r.message.startswith("live_word_frame ")]
    assert len(logs) == len(frames)
    event, = [r for r in logs if r["scored"]]
    assert event["mode"] == "word"
    assert event["tracking_status"] is not None
    assert event["stabilization_status"] == event["segment_state"]
    assert event["displayed"] == event["accepted"] == "HELLO" and event["encoding"] == "usable"
    assert event["body_status"] == ("shoulders_only" if expected else "unavailable" if enabled else "off")
    assert (event["body_window"] is not None) == expected
    if expected:
        assert event["body_window"]["tracks"][0]["chest"] is None


def test_body_cli_selects_word_mode_and_enables_logging(monkeypatch):
    from video_processing import desktop
    start = Mock(return_value=0)
    monkeypatch.setattr(desktop, "show_desktop", start)
    assert main.main(["--live-recognition", "--live-mode", "word", "--live-word-body-diagnostics"]) == 0
    settings = start.call_args.kwargs["settings"]
    assert settings.word_body_diagnostics and settings.diagnostics
    with pytest.raises(SystemExit):
        main.main(["--live-recognition", "--live-word-body-diagnostics"])

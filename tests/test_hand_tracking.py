from types import SimpleNamespace
from unittest.mock import Mock

import mediapipe as mp
import numpy as np
import pytest

from config.settings import HAND_MODEL_PATH
from hand_tracking.detector import HandDetector, HandTrackingError
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from hand_tracking.tracking import HandTracker, OneEuroHandSmoother


def make_hand(x=0.3, side="Right"):
    return HandObservation(
        tuple(Landmark(i, x + i * 0.002, 0.4, -i * 0.001) for i in range(21)), side, 0.9,
    )


def result_for(*hands):
    return SimpleNamespace(
        hand_landmarks=[hand.landmarks for hand in hands],
        handedness=[
            [SimpleNamespace(category_name=hand.handedness, score=hand.handedness_confidence)]
            for hand in hands
        ],
    )


@pytest.fixture
def landmarker(monkeypatch, tmp_path):
    model_path = tmp_path / "sample.task"
    model_path.touch()
    backend = Mock()
    create = Mock(return_value=backend)
    monkeypatch.setattr(mp.tasks.vision.HandLandmarker, "create_from_options", create)
    return model_path, backend, create


def test_landmark_coordinates_and_normalized_pose():
    wrist = Landmark(0, 0.2, 0.3, 0.1)
    points = (
        wrist, Landmark(1, 0.3, 0.3, 0.1), Landmark(2, 0.2, 0.5, 0.1),
        Landmark(3, 0.2, 0.3, 0.05),
        *(Landmark(i, 0.2, 0.3, 0.1) for i in range(4, 21)),
    )
    hand = HandObservation(points, "Left", 0.9)
    pose = hand.normalized_pose(frame_width=640, frame_height=320)

    assert hand.landmarks == points
    assert [point.id for point in pose] == list(range(21))
    assert pose[0] == Landmark(0, 0.0, 0.0, 0.0)
    assert pose[1].x == pytest.approx(1.0)
    assert pose[2].y == pytest.approx(1.0)
    assert pose[3].z == pytest.approx(-0.5)


def test_pose_handles_coincident_landmarks():
    points = tuple(Landmark(i, 0.2, 0.3, 0.1) for i in range(21))
    pose = HandObservation(points, "Unknown", None).normalized_pose(
        frame_width=640, frame_height=480,
    )
    assert all((point.x, point.y, point.z) == (0, 0, 0) for point in pose)


def test_hand_rejects_wrong_count_ids_and_nonfinite_coordinates():
    points = make_hand().landmarks
    for invalid in (points[:-1], (points[1], *points[1:]),
                    (Landmark(0, float("nan"), 0.4, 0.0), *points[1:])):
        with pytest.raises(ValueError):
            HandObservation(invalid, "Right", 0.9)


def test_detector_skips_empty_or_invalid_frames(landmarker):
    path, backend, _ = landmarker
    with HandDetector(path) as detector:
        assert detector.detect(None) == ()
        assert detector.detect(np.empty((0, 4, 3), dtype=np.uint8)) == ()
        assert detector.detect(np.zeros((4, 4, 2), dtype=np.uint8)) == ()
    backend.detect_for_video.assert_not_called()
    backend.close.assert_called_once()


def test_detector_handles_no_hand_and_sets_video_options(landmarker):
    path, backend, create = landmarker
    backend.detect_for_video.return_value = result_for()
    with HandDetector(
        path, min_detection_confidence=0.6,
        min_presence_confidence=0.7, min_tracking_confidence=0.8,
    ) as detector:
        assert detector.detect(np.zeros((20, 20, 3), dtype=np.uint8)) == ()
    options = create.call_args.args[0]
    assert options.running_mode == mp.tasks.vision.RunningMode.VIDEO
    assert options.num_hands == 2
    assert options.min_hand_detection_confidence == 0.6
    assert options.min_hand_presence_confidence == 0.7
    assert options.min_tracking_confidence == 0.8


def test_detector_extracts_single_hand_and_increases_duplicate_timestamps(landmarker):
    path, backend, _ = landmarker
    expected = make_hand()
    backend.detect_for_video.return_value = result_for(expected)
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    with HandDetector(path) as detector:
        first = detector.detect(frame, timestamp_ms=100)
        second = detector.detect(frame, timestamp_ms=100)
    assert len(first) == 1
    assert first[0].observation == expected
    assert second == first
    assert [call.args[1] for call in backend.detect_for_video.call_args_list] == [100, 101]


def test_detector_handles_two_hands_and_skips_one_malformed_result(landmarker):
    path, backend, _ = landmarker
    left, right = make_hand(0.2, "Left"), make_hand(0.7, "Right")
    two_hands = result_for(left, right)
    malformed = result_for(left, right)
    malformed.hand_landmarks[0] = malformed.hand_landmarks[0][:-1]
    backend.detect_for_video.side_effect = [two_hands, malformed]
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    with HandDetector(path) as detector:
        first = detector.detect(frame, timestamp_ms=0)
        second = detector.detect(frame, timestamp_ms=33)
    assert [hand.observation for hand in first] == [left, right]
    assert second == (first[1],)


def test_detector_reports_missing_model(tmp_path):
    with pytest.raises(HandTrackingError, match="Hand model not found"):
        HandDetector(tmp_path / "missing.task")


def test_detector_closes_backend_after_inference_error(landmarker):
    path, backend, _ = landmarker
    backend.detect_for_video.side_effect = RuntimeError("backend failure")

    with pytest.raises(HandTrackingError, match="inference failed"), HandDetector(path) as detector:
        detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))

    backend.close.assert_called_once()


def test_tracker_keeps_ids_when_hands_move_and_change_result_order():
    tracker = HandTracker()
    start = tracker.update((make_hand(0.2, "Left"), make_hand(0.7, "Right")), 0)
    moved = tracker.update((make_hand(0.62, "Right"), make_hand(0.26, "Left")), 33)
    assert [hand.track_id for hand in moved] == [start[1].track_id, start[0].track_id]


def test_tracker_recovers_short_loss_and_retires_long_absence():
    tracker = HandTracker()
    start = tracker.update((make_hand(),), 0)[0]
    assert tracker.update((), 100) == ()
    returned = tracker.update((make_hand(0.32),), 300)[0]
    assert returned.track_id == start.track_id
    assert tracker.update((), 701) == ()
    new = tracker.update((make_hand(0.32),), 734)[0]
    assert new.track_id != start.track_id


@pytest.mark.skipif(not HAND_MODEL_PATH.is_file(), reason="official Hand Landmarker model not downloaded")
def test_native_landmarker_returns_no_hands_on_blank_frame():
    with HandDetector(HAND_MODEL_PATH) as detector:
        assert detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == ()


def test_hand_observation_is_complete_and_one_euro_smoother_behavior():
    # Edge-clipped or collapsed palm span hands are rejected cleanly while valid hands pass.
    valid_hand = HandObservation(
        tuple(
            Landmark(
                i,
                0.50 + ((i % 5) - 2) * 0.03,
                0.55 - (i // 5) * 0.05,
                -i * 0.002,
            )
            for i in range(21)
        ),
        "Right",
        0.92,
    )
    assert valid_hand.is_complete() is True

    clipped = HandObservation(
        tuple(Landmark(i, -0.10, 0.50, 0.0) if i == 0 else valid_hand.landmarks[i] for i in range(21)),
        "Right",
        0.92,
    )
    assert clipped.is_complete() is False

    smoother = OneEuroHandSmoother()
    tracker = HandTracker()
    # 1. Steady jitter damping
    raw_xs = [0.40 + (0.004 if i % 2 == 0 else -0.004) for i in range(12)]
    sm_xs = []
    for i, rx in enumerate(raw_xs):
        obs = HandObservation(tuple(Landmark(j, rx + (j % 4) * 0.015, 0.50 - (j // 5) * 0.04, 0.0) for j in range(21)), "Right", 0.9)
        tracked = tracker.update((obs,), i * 33)
        smoothed = smoother.smooth(tracked, i * 33)
        sm_xs.append(smoothed[0].observation.landmarks[8].x)
    assert np.std(sm_xs[4:]) < 0.70 * np.std(raw_xs[4:])

    # 2. Brief "Unknown" handedness retains high-confidence prior identity
    unk = HandObservation(valid_hand.landmarks, "Unknown", None)
    recovered = smoother.smooth((TrackedHand(1, unk),), 12 * 33)
    assert recovered[0].observation.handedness == "Right"

    # 3. Fast motion whip preserves low trajectory lag
    for step in range(1, 8):
        ts = 500 + step * 33
        target_x = 0.25 + step * 0.08
        obs = HandObservation(tuple(Landmark(j, target_x + (j % 4) * 0.01, 0.50 - (j // 5) * 0.04, 0.0) for j in range(21)), "Right", 0.95)
        out = smoother.smooth((TrackedHand(1, obs),), ts)
    assert abs(out[0].observation.landmarks[9].x - target_x) < 0.045

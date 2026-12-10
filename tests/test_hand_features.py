from contextlib import nullcontext
from dataclasses import asdict
from math import cos, hypot, radians, sin, sqrt
from unittest.mock import Mock

import numpy as np
import pytest

import main
from hand_features import FeatureExtractor
from hand_features.geometry import joint_angle, normalize_landmarks
from hand_features.visualization import draw_feature_debug
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand

_WIDTH = 640
_HEIGHT = 480


def make_hand(
    hand_id=1, *, x=0.4, y=0.5, scale=1.0, rotation=0.0, bend="extended", depth=0.0,
):
    points = [(0.0, 0.0, 0.0)]
    points.extend((0.02 * i, -0.012 * i, 0.0) for i in range(1, 5))
    for index, base in enumerate((0.045, 0.0, -0.027, -0.050)):
        finger = [(base, -0.053, 0.0), (base, -0.078, 0.0)]
        if index == 0 and bend == "folded":
            finger += [(base, -0.078, 0.025), (base, -0.053, 0.025)]
        elif index == 0 and bend == "partial":
            shift = 0.025 / sqrt(2)
            finger += [(base, -0.078 - shift, shift), (base, -0.078 - 2 * shift, 2 * shift)]
        else:
            finger += [(base, -0.103, 0.0), (base, -0.128, 0.0)]
        points.extend(finger)
    angle = radians(rotation)
    landmarks = tuple(
        Landmark(
            i,
            x + scale * (px * cos(angle) - py * sin(angle)),
            y + scale * (px * sin(angle) + py * cos(angle)) * _WIDTH / _HEIGHT,
            depth + scale * pz,
        )
        for i, (px, py, pz) in enumerate(points)
    )
    return TrackedHand(hand_id, HandObservation(landmarks, "Right" if hand_id == 1 else "Left", 0.9))


def extract(extractor, *hands, t=0, width=_WIDTH, height=_HEIGHT):
    return extractor.extract(hands, frame_width=width, frame_height=height, timestamp_ms=t)


def test_normalization_preserves_original_and_handles_scale_translation_and_resolution():
    first = make_hand().observation
    second = make_hand(x=0.55, y=0.8, scale=1.5, depth=0.1).observation
    pose_a = normalize_landmarks(first, frame_width=640, frame_height=480)
    pose_b = normalize_landmarks(second, frame_width=1280, frame_height=960)

    assert pose_a[0] == Landmark(0, 0, 0, 0)
    for a, b in zip(pose_a, pose_b, strict=True):
        assert a.id == b.id
        assert (a.x, a.y, a.z) == pytest.approx((b.x, b.y, b.z))
    assert max(hypot(p.x, p.y, p.z) for p in pose_a) == pytest.approx(1)
    assert first.landmarks[0] == Landmark(0, 0.4, 0.5, 0.0)


@pytest.mark.parametrize(("point", "angle"), [((0, 1, 0), 90), ((-1, 0, 0), 180), ((1, 0, 0), 0)])
def test_joint_angles(point, angle):
    assert joint_angle((1, 0, 0), (0, 0, 0), point) == pytest.approx(angle)


@pytest.mark.parametrize(
    ("pose", "state", "angle"),
    [("extended", "extended", 180), ("partial", "partially_bent", 135), ("folded", "folded", 90)],
)
def test_finger_states_and_joint_angles_are_rotation_invariant(pose, state, angle):
    hand = extract(FeatureExtractor(), make_hand(bend=pose, rotation=80)).hands[0]
    assert hand.fingers[1].state == state
    assert hand.fingers[1].angles_deg[0] == pytest.approx(angle)
    assert len(hand.fingers) == 5


def test_single_hand_contains_reusable_distances_and_source_landmarks():
    tracked = make_hand()
    features = extract(FeatureExtractor(), tracked, t=12)
    hand = features.hands[0]
    scale = hypot(0.05, 0.128)
    assert features.relationship is None
    assert hand.source is tracked and hand.handedness == "Right"
    assert hand.hand_id == 1 and hand.timestamp_ms == 12 and hand.motion is None
    assert hand.distances.thumb_to_tips[0] == pytest.approx(hypot(0.08 - 0.045, 0.048 - 0.128) / scale)
    assert hand.distances.adjacent_tips[0] == hand.distances.thumb_to_tips[0]
    assert hand.distances.wrist_to_tips[-1] == pytest.approx(1)
    assert hand.fingers[1].segment_lengths == pytest.approx((0.025 / scale,) * 3)
    assert asdict(features)["hands"][0]["source"]["track_id"] == 1


def test_orientation_axes_roll_and_palm_local_finger_direction():
    upright = extract(FeatureExtractor(), make_hand()).hands[0]
    rotated = extract(FeatureExtractor(), make_hand(rotation=90)).hands[0]
    assert upright.orientation.normal == pytest.approx((0, 0, -1))
    assert upright.orientation.forward == pytest.approx((0, -1, 0))
    assert upright.orientation.roll_deg == pytest.approx(-90)
    assert rotated.orientation.forward == pytest.approx((1, 0, 0))
    assert rotated.orientation.roll_deg == pytest.approx(0)
    assert upright.fingers[1].direction_in_palm == pytest.approx(rotated.fingers[1].direction_in_palm)


def test_two_hands_use_a_shared_image_plane_and_stable_id_order():
    a, b = make_hand(1, x=0.2, y=0.4), make_hand(2, x=0.5, y=0.8, depth=0.2)
    frame = extract(FeatureExtractor(), b, a)
    pair = frame.relationship
    assert pair.hand_ids == (1, 2)
    assert pair.center_delta == pytest.approx((0.3, 0.3))
    assert pair.center_distance == pytest.approx(hypot(0.3, 0.3))
    assert pair.corresponding_tip_distances == pytest.approx((hypot(0.3, 0.3),) * 5)
    assert pair.normal_angle_deg == pytest.approx(0)
    assert pair.movement is None


def test_pair_approach_separation_and_new_id():
    extractor = FeatureExtractor()
    a = make_hand(1, x=0.2)
    extract(extractor, a, make_hand(2, x=0.6), t=0)
    nearer = extract(extractor, a, make_hand(2, x=0.5), t=100).relationship
    farther = extract(extractor, a, make_hand(2, x=0.7), t=300).relationship
    still = extract(extractor, a, make_hand(2, x=0.7), t=350).relationship
    new = extract(extractor, a, make_hand(3, x=0.55), t=360)
    assert nearer.movement == "approaching" and nearer.separation_rate_per_second == pytest.approx(-1)
    assert farther.movement == "moving_apart" and farther.separation_rate_per_second == pytest.approx(1)
    assert still.movement == "stable"
    assert new.relationship.movement is None and new.hands[1].motion is None


def test_pair_recovers_only_during_the_history_window():
    extractor = FeatureExtractor(max_gap_ms=200)
    a = make_hand(1, x=0.2)
    extract(extractor, a, make_hand(2, x=0.6), t=0)
    assert extract(extractor, a, t=80).relationship is None
    recovered = extract(extractor, a, make_hand(2, x=0.5), t=200).relationship
    assert recovered.separation_rate_per_second == pytest.approx(-0.5)
    assert extract(extractor, a, make_hand(2, x=0.4), t=401).relationship.movement is None


def test_temporal_movement_uses_actual_intervals_and_keeps_good_sample_on_old_timestamps():
    extractor = FeatureExtractor()
    extract(extractor, make_hand(x=0.2, y=0.5), t=100)
    motion = extract(extractor, make_hand(x=0.3, y=0.1), t=300).hands[0].motion
    assert motion.elapsed_ms == 200
    assert motion.displacement == pytest.approx((0.1, -0.3))
    assert motion.velocity_per_second == pytest.approx((0.5, -1.5))
    assert hypot(*motion.direction) == pytest.approx(1)
    assert extract(extractor, make_hand(x=0.1), t=300).hands[0].motion is None
    assert extract(extractor, make_hand(x=0.1), t=200).hands[0].motion is None
    recovered = extract(extractor, make_hand(x=0.45, y=0.1), t=350).hands[0].motion
    assert recovered.elapsed_ms == 50
    assert recovered.velocity_per_second == pytest.approx((3, 0))


def test_temporal_finger_and_palm_rotation_changes():
    extractor = FeatureExtractor()
    extract(extractor, make_hand(), t=0)
    changed = extract(extractor, make_hand(bend="folded", rotation=90), t=75).hands[0].motion
    assert changed.angle_changes_deg[1] == pytest.approx((-90, -90))
    assert changed.rotation_change_deg == pytest.approx(90)


def test_empty_missing_and_long_gap_handling():
    extractor = FeatureExtractor(max_gap_ms=200)
    extract(extractor, make_hand(x=0.2), t=100)
    empty = extract(extractor, None, t=150)
    assert empty.hands == () and empty.relationship is None
    recovered = extract(extractor, make_hand(x=0.3), t=260).hands[0].motion
    assert recovered.elapsed_ms == 160
    assert extract(extractor, make_hand(), t=461).hands[0].motion is None
    assert extract(extractor, make_hand(), t=480, width=1280, height=720).hands[0].motion is None


def test_missing_landmarks_are_rejected_and_zero_length_geometry_is_undefined():
    with pytest.raises(ValueError, match="21 landmarks"):
        HandObservation(make_hand().observation.landmarks[:-1], "Right", None)
    landmarks = tuple(Landmark(i, 0.5, 0.5, 0) for i in range(21))
    hand = extract(FeatureExtractor(), TrackedHand(1, HandObservation(landmarks, "Right", None))).hands[0]
    assert hand.orientation is None
    assert all(finger.angles_deg == (None, None) and finger.state == "unknown" for finger in hand.fingers)
    assert hand.distances.wrist_to_tips == (0,) * 5


def test_history_is_bounded_when_tracking_ids_change_frequently():
    extractor = FeatureExtractor()
    for track_id in range(1, 40):
        assert extract(extractor, make_hand(track_id), t=track_id).hands[0].motion is None
    assert extract(extractor, make_hand(1), t=40).hands[0].motion is None


def test_debug_drawing_displays_only_when_hands_are_present():
    extractor = FeatureExtractor()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_feature_debug(blank, extract(extractor, t=0))
    assert not blank.any()
    draw_feature_debug(blank, extract(extractor, make_hand(), make_hand(2), t=33))
    assert blank[30:72].any()
    assert not blank[75:].any()


@pytest.mark.parametrize("debug", [False, True])
def test_preview_enables_feature_extraction_only_with_flag(monkeypatch, debug):
    detector = Mock()
    detector.detect.return_value = (make_hand(),)
    monkeypatch.setattr(main, "HandDetector", lambda *args, **kwargs: nullcontext(detector))
    extractor = Mock(wraps=FeatureExtractor())
    create = Mock(return_value=extractor)
    monkeypatch.setattr(main, "FeatureExtractor", create)
    draw = Mock()
    monkeypatch.setattr(main, "draw_feature_debug", draw)

    def show_preview(camera, *, title, annotate_frame):
        assert annotate_frame(np.zeros((480, 640, 3), dtype=np.uint8)) == 1

    monkeypatch.setattr(main, "show_preview", show_preview)
    assert main.main(["--debug-features"] if debug else []) == 0

    if debug:
        create.assert_called_once()
        extractor.extract.assert_called_once()
        draw.assert_called_once()
        assert extractor.extract.call_args.kwargs["timestamp_ms"] == detector.detect.call_args.kwargs["timestamp_ms"]
    else:
        create.assert_not_called()
        extractor.extract.assert_not_called()
        draw.assert_not_called()

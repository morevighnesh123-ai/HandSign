import pytest

from recognition.sign_events import SignEvent, StabilizationOptions, UncertainInterval, stabilize_predictions
from recognition.video_analysis import FramePrediction


def frame(start, label, end=None, *, score=0.70, hands=None, status=None, raw_label=None):
    if hands is None:
        hands = 2 if label in {"A", "B", "D"} else int(label is not None)
    return FramePrediction(
        frame_index=start, timestamp_ms=start, source_pts=start, time_base=[1, 1000],
        timestamp_source="media_pts", end_timestamp_ms=end, detected_hands=hands,
        status=status or ("predicted" if label else "no_hands"),
        predicted_label=label, raw_model_label=raw_label or label, model_score=score if label else None,
    )


def hold(label, start, end, *, step=50, score=0.70):
    return [frame(t, label, min(t + step, end), score=score) for t in range(start, end, step)]


def boundaries(events):
    return [(event.label, event.start_ms, event.end_ms) for event in events]


def test_continuously_held_sign_is_one_event():
    events, uncertain = stabilize_predictions(hold("1", 0, 3000))
    assert len(events) == 1
    event = events[0]
    assert boundaries(events) == [("1", 0, 3000)]
    assert event.duration_ms == event.support_duration_ms == 3000
    assert event.supporting_frames == 60
    assert event.average_model_score == pytest.approx(0.70)
    assert event.detected_hands == 1
    assert uncertain == ()


def test_brief_wrong_label_is_excluded_from_support_but_does_not_split_hold():
    frames = [frame(t, "2" if t == 1300 else "1") for t in range(1000, 1700, 100)]
    events, uncertain = stabilize_predictions(frames)
    assert boundaries(events) == [("1", 1000, 1600)]
    assert events[0].supporting_frames == 6
    assert events[0].support_duration_ms == 500
    assert uncertain == ()


def test_two_consecutive_signs_keep_their_first_support_and_hand_count():
    events, uncertain = stabilize_predictions(hold("1", 0, 500) + hold("B", 500, 1000))
    assert boundaries(events) == [("1", 0, 500), ("B", 500, 1000)]
    assert [event.detected_hands for event in events] == [1, 2]
    assert uncertain == ()


def test_release_and_repeat_produces_two_events_of_the_same_label():
    frames = hold("1", 0, 400) + hold(None, 400, 650) + hold("1", 650, 1100)
    events, uncertain = stabilize_predictions(frames)
    assert boundaries(events) == [("1", 0, 400), ("1", 650, 1100)]
    assert uncertain == (UncertainInterval(400, 650, ("no_hands",)),)


def test_short_missing_hand_interval_is_bridged_without_counting_it_as_support():
    frames = hold("B", 0, 300) + hold(None, 300, 400) + hold("B", 400, 750)
    events, uncertain = stabilize_predictions(frames)
    assert boundaries(events) == [("B", 0, 750)]
    assert events[0].supporting_frames == 13 and events[0].support_duration_ms == 650
    assert uncertain == ()


def test_no_hand_video_returns_only_unrecognized_interval():
    assert stabilize_predictions(hold(None, 0, 1000)) == ((), (UncertainInterval(0, 1000, ("no_hands",)),))


def test_hand_counts_unsupported_labels_and_low_scores_cannot_support_an_event():
    frames = hold("B", 0, 300, score=0.8)
    frames += [frame(t, "B", t + 50, hands=1) for t in range(300, 600, 50)]
    frames += [frame(t, None, t + 50, hands=1, raw_label="B", status="incompatible_hand_count")
               for t in range(600, 900, 50)]
    frames += hold("3", 900, 1200, score=0.20)
    frames += hold("unsupported", 1200, 1500)
    events, uncertain = stabilize_predictions(frames)
    assert boundaries(events) == [("B", 0, 300)]
    assert uncertain == (UncertainInterval(300, 1500, (
        "incompatible_hand_count", "low_model_score", "unsupported_label",
    )),)


def test_alternating_labels_with_insufficient_time_share_stay_unrecognized():
    frames = [frame(t, "1" if t % 100 == 0 else "2", t + 50) for t in range(0, 1000, 50)]
    events, uncertain = stabilize_predictions(frames)
    assert events == ()
    assert uncertain == (UncertainInterval(0, 1000, ("insufficient_stable_support",)),)


def test_vfr_and_drop_use_presentation_time_and_do_not_fill_the_gap():
    frames = [frame(0, "1"), frame(80, "1"), frame(165, "1"), frame(245, "1", 280),
              frame(600, "1"), frame(735, "1"), frame(810, "1", 910)]
    events, uncertain = stabilize_predictions(frames)
    assert boundaries(events) == [("1", 0, 280), ("1", 600, 910)]
    assert [event.supporting_frames for event in events] == [4, 3]
    assert uncertain == (UncertainInterval(280, 600, ("timestamp_gap",)),)


def test_long_display_duration_on_one_frame_is_not_sustained_evidence():
    events, uncertain = stabilize_predictions([frame(0, "1", 700)])
    assert events == ()
    assert uncertain == (UncertainInterval(0, 700, ("insufficient_stable_support", "timestamp_gap")),)


def test_short_video_abstains_and_empty_input_returns_empty_results():
    assert stabilize_predictions(()) == ((), ())
    events, uncertain = stabilize_predictions(hold("1", 0, 150))
    assert events == ()
    assert uncertain == (UncertainInterval(0, 150, ("insufficient_stable_support",)),)


def test_score_summary_uses_only_available_scores_from_supporting_frames():
    events, _ = stabilize_predictions([
        frame(0, "D", 100, score=None), frame(100, "D", 200, score=0.4),
        frame(200, "D", 300, score=0.6),
    ])
    assert events == (SignEvent("D", 0, 300, 300, 3, 300, 0.5, 2),)
    scoreless, _ = stabilize_predictions(hold("D", 0, 300, score=None))
    assert scoreless[0].average_model_score is None


def test_configuration_can_change_gap_threshold():
    frames = hold("1", 0, 500) + hold(None, 500, 700) + hold("1", 700, 1100)
    events, _ = stabilize_predictions(frames, StabilizationOptions(max_gap_ms=200))
    assert boundaries(events) == [("1", 0, 1100)]


def test_timestamps_must_be_strictly_ordered():
    with pytest.raises(ValueError, match="strictly increasing"):
        stabilize_predictions([frame(40, "1"), frame(40, "1")])

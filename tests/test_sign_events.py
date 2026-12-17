import pytest

from recognition.confidence_state import ConfidenceDecision, RecognitionState
from recognition.sign_events import (
    SignEvent, StabilizationOptions, StaticEventLifecycleState, StaticSignEventStateMachine,
    StaticStateMachineOptions, UncertainInterval, stabilize_predictions,
)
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


def _conf_dec(state: RecognitionState, label: str | None, *, score: float = 0.86, margin: float = 0.52) -> ConfidenceDecision:
    return ConfidenceDecision(
        state=state,
        label=label if state is RecognitionState.CONFIRMED else None,
        candidate=label,
        confidence=score if label is not None else 0.10,
        raw_score=score if label is not None else 0.10,
        runner_up="O" if label is not None else None,
        runner_up_confidence=max(0.0, score - margin) if label is not None else None,
        margin=margin if label is not None else 0.0,
        reason="confirmed" if state is RecognitionState.CONFIRMED else "tentative",
    )


def test_static_state_machine_locks_hold_prevents_duplicates_and_rearms_on_release():
    sm = StaticSignEventStateMachine(
        StaticStateMachineOptions(
            complete_on_lower=False,
            confirm_min_frames=4,
            confirm_min_ms=200,
            unlock_release_ms=220,
            rearm_settle_ms=80,
        ),
        hand_counts={"A": (1,), "B": (1,)},
    )
    sig_a = (0.5, 0.0, 0.0, 0.1, -0.5, 0.12, -0.45, 0.14, -0.40, 0.16, -0.35, 0.18, -0.30)
    emitted: list[str] = []
    states: list[StaticEventLifecycleState] = []
    t = 0
    for _ in range(15):
        t += 70
        dec, ev, st, _ = sm.update(
            t, _conf_dec(RecognitionState.CONFIRMED, "A"), detected_hands=1, pose_signature=sig_a,
        )
        states.append(st)
        if ev is not None:
            emitted.append(ev.label)
    assert emitted == ["A"]
    assert states[0] is StaticEventLifecycleState.CANDIDATE
    assert StaticEventLifecycleState.CONFIRMED in states
    assert states[-1] is StaticEventLifecycleState.LOCKED

    # Brief 120ms tracking dropout stays calmly LOCKED without duplicate event.
    t += 60
    dec_gap, ev_gap, st_gap, _ = sm.update(
        t, _conf_dec(RecognitionState.UNCERTAIN, None), detected_hands=0, pose_signature=None,
    )
    assert ev_gap is None and st_gap is StaticEventLifecycleState.LOCKED and dec_gap.label == "A"

    # Full neutral hand release (> 220ms) unlocks through REARMING -> IDLE for deliberate repeat.
    for _ in range(6):
        t += 70
        _, ev_rel, st_rel, _ = sm.update(
            t, _conf_dec(RecognitionState.UNCERTAIN, None), detected_hands=0, pose_signature=None,
        )
        assert ev_rel is None
    assert st_rel is StaticEventLifecycleState.IDLE

    # Second deliberate A confirms once more.
    emitted_second: list[str] = []
    for _ in range(6):
        t += 70
        _, ev2, _, _ = sm.update(
            t, _conf_dec(RecognitionState.CONFIRMED, "A"), detected_hands=1, pose_signature=sig_a,
        )
        if ev2 is not None:
            emitted_second.append(ev2.label)
    assert emitted_second == ["A"]


def test_static_state_machine_rejects_noise_flicker_and_allows_pose_transition():
    sm = StaticSignEventStateMachine(
        StaticStateMachineOptions(
            complete_on_lower=False,
            confirm_min_frames=4,
            confirm_min_ms=200,
            switch_label_min_ms=180,
            rearm_settle_ms=80,
        ),
        hand_counts={"A": (1,), "B": (1,)},
    )
    sig_a = (0.5, 0.0, 0.0, 0.1, -0.5, 0.12, -0.45, 0.14, -0.40, 0.16, -0.35, 0.18, -0.30)
    sig_b = (0.5, 0.0, 0.0, 0.25, -1.2, 0.05, -1.4, 0.10, -1.35, 0.15, -1.30, 0.20, -1.25)
    t = 0
    for _ in range(5):
        t += 70
        sm.update(t, _conf_dec(RecognitionState.CONFIRMED, "A"), detected_hands=1, pose_signature=sig_a)
    assert sm.state in (StaticEventLifecycleState.CONFIRMED, StaticEventLifecycleState.LOCKED)

    # Single-frame "B" noise glitch must NOT unlock or switch.
    t += 70
    dec_noise, ev_noise, st_noise, _ = sm.update(
        t, _conf_dec(RecognitionState.CONFIRMED, "B"), detected_hands=1, pose_signature=sig_a,
    )
    assert ev_noise is None and dec_noise.label == "A" and st_noise is StaticEventLifecycleState.LOCKED

    # Sustained pose shift + B votes cleanly transitions to confirmed B once.
    emitted_b: list[str] = []
    for _ in range(10):
        t += 70
        _, ev_b, _, _ = sm.update(
            t, _conf_dec(RecognitionState.CONFIRMED, "B"), detected_hands=1, pose_signature=sig_b,
        )
        if ev_b is not None:
            emitted_b.append(ev_b.label)
    assert emitted_b == ["B"]


def test_complete_on_lower_stays_grey_candidate_while_raised_and_confirms_once_when_lowered():
    from types import SimpleNamespace

    from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand

    def _hand_at(palm_y: float, tip_y_offset: float = -0.14):
        pts = tuple(
            Landmark(
                i,
                0.50 + ((i % 5) - 2) * 0.02,
                palm_y + (tip_y_offset if i in (4, 8, 12, 16, 20) else 0.0),
                0.0,
            )
            for i in range(21)
        )
        return (TrackedHand(1, HandObservation(pts, "Right", 0.95)),)

    class _Ref:
        @staticmethod
        def project(pt):
            # Shoulder midpoint sits around y=0.35 (torso_y = 0); chest y=0.55 (+0.5); lap y=0.80 (+1.1)
            return (0.0, (pt[1] / 0.75 - 0.35) / 0.30)

    body = SimpleNamespace(reference=_Ref())
    sm = StaticSignEventStateMachine(
        StaticStateMachineOptions(confirm_min_frames=3, confirm_min_ms=140, neutral_lower_ms=100),
        hand_counts={"C": (1,), "L": (1,)},
    )

    t = 0
    raised = _hand_at(0.40)
    # 1. Holding raised for 12 frames MUST remain GREY CANDIDATE and emit NOTHING yet.
    events: list[str] = []
    states: list[StaticEventLifecycleState] = []
    for _ in range(12):
        t += 50
        dec, ev, st, _ = sm.update(
            t,
            _conf_dec(RecognitionState.CONFIRMED, "C"),
            detected_hands=1,
            hands=raised,
            upper_body=body,
            aspect=0.75,
        )
        states.append(st)
        assert dec.label is None and dec.candidate == "C" and dec.state is RecognitionState.TENTATIVE
        if ev is not None:
            events.append(ev.label)
    assert events == []
    assert all(st is StaticEventLifecycleState.CANDIDATE for st in states[2:])

    # 2. Brief 180ms tracking drop while still high must NOT finalize prematurely!
    for _ in range(3):
        t += 60
        _, ev_gap, _, _ = sm.update(
            t, _conf_dec(RecognitionState.UNCERTAIN, None), detected_hands=0, hands=(), upper_body=body, aspect=0.75,
        )
        assert ev_gap is None

    # 3. Hand resumes raised slightly, then lowers below chest toward rest -> FINALIZES to GREEN ONCE!
    t += 50
    sm.update(t, _conf_dec(RecognitionState.CONFIRMED, "C"), detected_hands=1, hands=raised, upper_body=body, aspect=0.75)

    lowered = _hand_at(0.82)
    confirmed_events: list[SignEvent] = []
    for _ in range(6):
        t += 60
        dec_low, ev_low, st_low, _ = sm.update(
            t,
            _conf_dec(RecognitionState.UNCERTAIN, None),
            detected_hands=1,
            hands=lowered,
            upper_body=body,
            aspect=0.75,
        )
        if ev_low is not None:
            confirmed_events.append(ev_low)
    assert [ev.label for ev in confirmed_events] == ["C"]

    # 4. Continuous transition without lowering (raised C held 400ms -> shifted to L) finalizes C ONCE!
    sig_c = (0.5, 0.0, 0.0, 0.1, -0.5, 0.12, -0.45, 0.14, -0.40, 0.16, -0.35, 0.18, -0.30)
    sig_l = (0.5, 0.0, 0.0, 0.4, -0.9, 0.02, -1.2, 0.05, -0.2, 0.08, -0.2, 0.10, -0.2)
    raised_c = _hand_at(0.42, -0.14)
    raised_l = _hand_at(0.42, -0.22)
    for _ in range(7):
        t += 60
        _, ev_c2, _, _ = sm.update(
            t, _conf_dec(RecognitionState.CONFIRMED, "C"), detected_hands=1,
            pose_signature=sig_c, hands=raised_c, upper_body=body, aspect=0.75,
        )
        assert ev_c2 is None
    emitted_trans: list[str] = []
    for _ in range(5):
        t += 60
        _, ev_t, st_t, _ = sm.update(
            t, _conf_dec(RecognitionState.CONFIRMED, "L"), detected_hands=1,
            pose_signature=sig_l, hands=raised_l, upper_body=body, aspect=0.75,
        )
        if ev_t is not None:
            emitted_trans.append(ev_t.label)
    assert emitted_trans == ["C"]
    assert sm.state is StaticEventLifecycleState.CANDIDATE

    # 5. Uncertain low-confidence completion when lowered must NOT falsely confirm GREEN!
    sm_unc = StaticSignEventStateMachine(
        StaticStateMachineOptions(confirm_min_frames=3, confirm_min_ms=140, neutral_lower_ms=100),
        hand_counts={"C": (1,)},
    )
    for _ in range(6):
        t += 60
        _, ev_u, _, _ = sm_unc.update(
            t, _conf_dec(RecognitionState.UNCERTAIN, "C", score=0.32, margin=0.03),
            detected_hands=1, hands=raised, upper_body=body, aspect=0.75,
        )
        assert ev_u is None
    for _ in range(4):
        t += 60
        dec_u, ev_u2, _, _ = sm_unc.update(
            t, _conf_dec(RecognitionState.UNCERTAIN, None),
            detected_hands=1, hands=lowered, upper_body=body, aspect=0.75,
        )
        assert ev_u2 is None
        assert dec_u.state is not RecognitionState.CONFIRMED


def test_alphabet_tentative_confidence_and_closeup_exit_print_once():
    from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand

    def _hand(palm_y: float):
        pts = tuple(Landmark(i, 0.50 + ((i % 5) - 2) * 0.02, palm_y, 0.0) for i in range(21))
        return (TrackedHand(1, HandObservation(pts, "Right", 0.95)),)

    sm = StaticSignEventStateMachine(
        StaticStateMachineOptions(),
        hand_counts={"E": (1,)},
    )
    t = 0
    # Hold a realistic 48% TENTATIVE prediction with clear margin for 4 frames in tight crop (y=0.50), then drop out at y=0.58.
    for y in (0.50, 0.50, 0.51, 0.58):
        t += 60
        dec, ev, _, _ = sm.update(
            t, _conf_dec(RecognitionState.TENTATIVE, "E", score=0.48, margin=0.22),
            detected_hands=1, hands=_hand(y), aspect=0.75,
        )
        assert ev is None and dec.candidate == "E"
    emitted = []
    for _ in range(4):
        t += 60
        _, ev_exit, _, _ = sm.update(
            t, _conf_dec(RecognitionState.UNKNOWN, None),
            detected_hands=0, hands=(), aspect=0.75,
        )
        if ev_exit is not None:
            emitted.append(ev_exit.label)
    assert emitted == ["E"]

import json
import logging
import sys
from dataclasses import replace
from threading import Event
from time import monotonic_ns

import numpy as np
import pytest

import main
from camera.webcam import CameraError
from recognition.live_models import LiveVocabulary
from recognition.live_recognition import LiveCameraSettings, LiveUpdate
from recognition.sign_events import SignEvent
from tests.test_recorded_video_window import app, wait_until
from tests.test_sign_events import frame
from video_processing import desktop, live_window
from video_processing import live_validation_panel


@pytest.fixture
def window(app):
    window = desktop.HandSignWindow(LiveCameraSettings(), start_live=True)
    window.show()
    yield window
    window.close()
    wait_until(lambda: not window.live.busy)
    window.deleteLater()
    app.processEvents()


def test_start_stop_restart_and_clear_sequence(window, monkeypatch):
    sessions = []

    def run(settings, stop, publish):
        sessions.append(stop)
        image = np.full((48, 64, 3), 70, dtype=np.uint8)
        for index, (label, hands) in enumerate([("1", 1), ("2", 1), ("A", 2), ("B", 2), ("B", 2)]):
            start = index * 500
            event = SignEvent(label, start, start + 250, 250, 7, 250, 0.5, hands)
            publish(LiveUpdate(image, event.end_ms, hands, label, event, "stable", 26.0, 8.0))
        stop.wait(4)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    live = window.live
    assert window.currentWidget() is live
    live.start.click()
    # The first B can reach the UI before the worker publishes the second one.
    wait_until(lambda: live.sequence.toPlainText() == "1 → 2 → A → B → B")
    assert live.current.text() == "B"
    assert "2" in live.metrics.text() and "26.0" in live.metrics.text()
    assert not live.preview.image.isNull()
    assert not live.start.isEnabled()
    live.clear.click()
    assert not live.sequence.toPlainText()
    assert live.current.text() == "B"
    live.stop.click()
    wait_until(lambda: not live.busy)
    assert sessions[0].is_set() and live.connection.text() == "Camera off"
    live.start.click()
    wait_until(lambda: live.current.text() == "B")
    window.setCurrentWidget(window.recorded)
    wait_until(lambda: not live.busy)
    assert len(sessions) == 2 and sessions[1].is_set()


def test_permission_error_is_reported_and_allows_retry(window, monkeypatch):
    def run(*_):
        raise CameraError("Could not open camera. Check Windows camera permissions.")

    monkeypatch.setattr(live_window, "run_live_camera", run)
    window.live.start.click()
    wait_until(lambda: not window.live.busy)
    assert "permissions" in window.live.error.text()
    assert window.live.start.isEnabled()
    assert not window.live.sequence.toPlainText()


def test_closing_desktop_waits_for_active_camera_to_stop(window, monkeypatch):
    stopped = []

    def run(settings, stop, publish):
        if stop.wait(4):
            stopped.append(True)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    window.live.start.click()
    window.close()
    wait_until(lambda: not window.isVisible())
    assert stopped == [True]


def test_main_live_entry_point_carries_configuration(monkeypatch):
    calls = []
    monkeypatch.setattr(desktop, "show_desktop", lambda **kwargs: calls.append(kwargs) or 0)
    assert main.main(["--live-recognition", "--camera-index", "2", "--live-min-support-ms", "300"]) == 0
    assert calls[0]["start_live"]
    settings = calls[0]["settings"]
    assert settings.index == 2 and settings.stabilization.min_support_ms == 300
    assert not settings.diagnostics


def test_live_entry_enables_requested_diagnostics(monkeypatch):
    calls = []
    setup_logging = []
    monkeypatch.setattr(desktop, "show_desktop", lambda **kwargs: calls.append(kwargs) or 0)
    monkeypatch.setattr(main, "configure_logging", lambda **kwargs: setup_logging.append(kwargs))
    assert main.main(["--live-recognition", "--live-diagnostics"]) == 0
    assert calls[0]["settings"].diagnostics
    assert setup_logging == [{"level": logging.INFO, "stream": sys.stdout}]


def test_trial_controls_capture_frames_and_export_report(window, monkeypatch, tmp_path):
    begin_stream = Event()
    published = Event()

    def run(settings, stop, publish):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        publish(LiveUpdate(image, 0, 0, None, None, "no_hands", 25, 8))
        if begin_stream.wait(3):
            for timestamp in range(0, 500, 50):
                publish(LiveUpdate(image, timestamp, 1, "1", None, "stable", 25, 8,
                                   frame(timestamp, "1"), monotonic_ns()))
            published.set()
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    live = window.live
    panel = live.validation
    panel.prompt.setCurrentIndex(panel.prompt.findData("1"))
    assert not panel.start_trial.isEnabled()
    live.start.click()
    wait_until(panel.start_trial.isEnabled)
    panel.start_trial.click()
    assert panel.stop_trial.isEnabled() and not panel.prompt.isEnabled()
    begin_stream.set()
    wait_until(published.is_set)
    panel.stop_trial.click()
    trial = panel.trials[0]
    assert trial.outcome == "correct" and trial.frames_observed == 10
    assert "Correct match" in panel.status.text()
    assert "Correct: 1" in live_validation_panel._report_text(tuple(panel.trials))
    path = tmp_path / "validation.json"
    monkeypatch.setattr(live_validation_panel.QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    feedback = live_validation_panel._label()
    panel._export(None, feedback, tuple(panel.trials), "json")
    assert "Export saved" in feedback.text() and json.loads(path.read_text())["summary"]["correct"] == 1
    panel.start_trial.click()
    live.stop.click()
    wait_until(lambda: not live.busy)
    assert panel.trials[1].outcome == "interrupted" and not panel.start_trial.isEnabled()


def test_live_vocabulary_excludes_motion_letters_and_shows_raw_scores(window, monkeypatch):
    selected = []
    report_no_hands = Event()

    def run(settings, stop, publish):
        selected.append(settings.vocabulary)
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        for label, score in (("N", 0.94), ("K", 0.96)):
            event = SignEvent(label, 0, 250, 250, 7, 250, score, 2)
            publish(LiveUpdate(image, 250, 2, label, event, "stable", 28, 7, current_model_score=score))
        if report_no_hands.wait(3):
            publish(LiveUpdate(image, 500, 0, None, None, "no_hands", 28, 7))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    page = window.live
    page.vocabulary.setCurrentIndex(page.vocabulary.findData(LiveVocabulary.LETTERS.value))
    assert page.validation.prompt.findData("1") == -1
    assert page.validation.prompt.findData("O") >= 0
    assert all(page.validation.prompt.findData(letter) == -1 for letter in ("J", "Z"))
    page.start.click()
    wait_until(lambda: page.current.text() == "K")
    assert selected == [LiveVocabulary.LETTERS] and not page.vocabulary.isEnabled()
    assert page.sequence.toPlainText() == "N → K"
    assert "Letter" in page.gesture_details.text() and "Raw model score 0.960" in page.gesture_details.text()
    report_no_hands.set()
    wait_until(lambda: page.recognition_status.text() == "No hands detected")
    assert page.current.text() == "—" and "Detected hands: 0" in page.metrics.text()
    page.stop.click()
    wait_until(lambda: not page.busy)
    assert page.vocabulary.isEnabled()


def test_live_diagnostics_logs_applied_display_updates(window, monkeypatch, caplog):
    ready_to_show_sign = Event()
    ready_to_show_hold = Event()

    def run(settings, stop, publish):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        publish(LiveUpdate(image, 250, 1, None, None, "number_letter_conflict", 25, 8))
        if ready_to_show_sign.wait(3):
            sign = SignEvent("V", 250, 500, 250, 5, 250, 0.9, 1)
            publish(LiveUpdate(image, 500, 1, "V", sign, "stable", 25, 8, current_model_score=0.9))
        if ready_to_show_hold.wait(3):
            publish(LiveUpdate(image, 550, 0, "V", None, "no_hands", 25, 8, current_model_score=0.9))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    caplog.set_level(logging.INFO, logger=live_window.__name__)
    page = window.live
    page.settings = replace(page.settings, diagnostics=True)
    page.start.click()
    wait_until(lambda: "letter and number both possible" in page.recognition_status.text())
    assert page.current.text() == "—"
    ready_to_show_sign.set()
    wait_until(lambda: page.current.text() == "V")
    ready_to_show_hold.set()
    wait_until(lambda: page.recognition_status.text() == "Holding last stable sign")
    assert page.current.text() == "V" and "Detected hands: 0" in page.metrics.text()
    prefix = "live_display "
    logged = [json.loads(record.message.removeprefix(prefix))
              for record in caplog.records if record.message.startswith(prefix)]
    assert [(row["time_ms"], row["final_displayed_prediction"], row["display_state"]) for row in logged] == [
        (250, None, "blank"), (500, "V", "stable"), (550, "V", "holding"),
    ]
    assert logged[1]["sequence_added"] == ["V"]
    assert logged[1]["sentence_output_event"] == {"action": "appended_letters", "items": ["V"], "sentence_length": 1}
    assert page.diagnostics_summary.isVisible() and "Diag [alphabet]" in page.diagnostics_summary.text()
    assert logged[-1]["status"] == "no_hands" and logged[-1]["sequence_added"] == []


def test_motion_result_uses_the_existing_sequence_and_displays_distance(window, monkeypatch, tmp_path):
    def run(settings, stop, publish):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        event = SignEvent("Z", 100, 800, 700, 15, 700, None, 1)
        publish(LiveUpdate(image, 1_100, 1, "Z", event, "stable", 25, 8, emitted_events=(event,),
                           motion_note="J/Z accepted Z · distance 0.204", motion_distance=0.204))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    page = window.live
    page.settings = replace(page.settings, dynamic_model=tmp_path)
    page.start.click()
    wait_until(lambda: page.current.text() == "Z")
    assert page.sequence.toPlainText() == "Z"
    assert "Motion distance 0.204" in page.gesture_details.text()
    assert "J/Z accepted Z" in page.motion_status.text()


def test_text_accepts_static_and_motion_events_once_and_survives_camera_restart(window, monkeypatch):
    repeat_allowed = Event()
    sessions = []

    def run(settings, stop, publish):
        sessions.append(stop)
        first = SignEvent("L", 0, 260, 260, 8, 260, 0.9, 1)
        publish(LiveUpdate(None, 260, 1, "L", first, "stable", 25, 8))
        if len(sessions) == 1 and repeat_allowed.wait(3):
            replay = replace(first, end_ms=400, duration_ms=400)
            publish(LiveUpdate(None, 400, 1, "L", replay, "stable", 25, 8))
            second = replace(first, start_ms=500, end_ms=760)
            motion = SignEvent("Z", 1_000, 1_600, 600, 18, 600, None, 1)
            digit = SignEvent("1", 2_000, 2_260, 260, 8, 260, 0.9, 1)
            batch = (replay, second, motion, digit)
            publish(LiveUpdate(None, 2_300, 1, "1", digit, "stable", 25, 8, emitted_events=batch))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    page = window.live
    editor = page.text_output.editor
    editor.setPlainText("Draft ")
    page.start.click()
    wait_until(lambda: editor.toPlainText() == "Draft L")
    repeat_allowed.set()
    wait_until(lambda: editor.toPlainText() == "Draft LLZ")
    assert page.sequence.toPlainText() == "L → L → Z → 1"
    page.clear.click()
    assert page.sequence.toPlainText() == "" and editor.toPlainText() == "Draft LLZ"
    page.stop.click()
    wait_until(lambda: not page.busy)
    window.setCurrentWidget(window.recorded)
    window.setCurrentWidget(page)
    assert editor.toPlainText() == "Draft LLZ"
    page.start.click()
    wait_until(lambda: editor.toPlainText() == "Draft LLZL")
    page.text_output.clear.click()
    assert editor.toPlainText() == "" and page.sequence.toPlainText() == "L"


def test_word_mode_keeps_words_whole_and_preserves_editable_draft(window, monkeypatch):
    calls = []

    def run(settings, stop, publish):
        calls.append(settings.mode)
        sign = SignEvent("THANK YOU", 500, 1_400, 900, 20, 900, None, 2)
        update = LiveUpdate(None, 1_810, 0, sign.label, sign, "stable", 25, 8,
                            supported_labels=("HELLO", "THANK YOU"), motion_distance=0.25)
        publish(update)
        publish(replace(update, timestamp_ms=1_850))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    page = window.live
    page.text_output.editor.setPlainText("HELLO")
    page.mode_selector.setCurrentIndex(page.mode_selector.findData("word"))
    assert not page.vocabulary.isVisible() and not page.validation.isVisible()
    page.start.click()
    wait_until(lambda: page.current.text() == "THANK YOU")
    assert calls == [live_window.LiveMode.WORD] and not page.mode_selector.isEnabled()
    assert page.gesture_details.text() == "Gesture type Word  ·  Template distance 0.250"
    assert page.sequence.toPlainText() == "THANK YOU"
    assert page.text_output.editor.toPlainText() == "HELLO THANK YOU"
    page.text_output.backspace.click()
    assert page.text_output.editor.toPlainText() == "HELLO THANK YO"
    page.stop.click()
    wait_until(lambda: not page.busy)
    page.mode_selector.setCurrentIndex(page.mode_selector.findData("alphabet"))
    assert page.vocabulary.isVisible() and page.validation.isVisible()
    assert page.text_output.editor.toPlainText() == "HELLO THANK YO"


def test_model_fallback_warning_and_prompts_follow_available_labels(window, monkeypatch):
    def run(settings, stop, publish):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        publish(LiveUpdate(image, 250, 1, "1", None, "stable", 25, 8, current_model_score=0.8,
                           supported_labels=("1", "2", "3", "4", "5", "A", "B", "D"),
                           model_warning="Alphabet model unavailable. Using the eight-class model."))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    page = window.live
    assert page.validation.prompt.findData("C") >= 0
    page.start.click()
    wait_until(page.model_warning.isVisible)
    assert page.validation.prompt.findData("C") == -1 and page.validation.prompt.findData("D") >= 0
    assert "Number" in page.gesture_details.text() and "Raw model score 0.800" in page.gesture_details.text()
    page.stop.click()
    wait_until(lambda: not page.busy)


def test_sentence_persists_across_alphabet_and_word_mode_switching_without_duplicates_during_speech(
    window, monkeypatch,
):
    from video_processing import text_output as text_output_mod
    from tests.test_text_output import SpeechStub

    speech = SpeechStub()
    monkeypatch.setattr(text_output_mod, "_windows_speech", lambda _: speech)
    session_modes = []
    publish_word = Event()

    def run(settings, stop, publish):
        session_modes.append(settings.mode)
        image = np.full((48, 64, 3), 85, dtype=np.uint8)
        if settings.mode is live_window.LiveMode.ALPHABET:
            for offset, letter in enumerate(("H", "E", "L", "L", "O")):
                ev = SignEvent(letter, offset * 500, offset * 500 + 260, 260, 7, 260, 0.94, 1)
                publish(LiveUpdate(image, ev.end_ms, 1, letter, ev, "stable", 28.0, 9.0, current_model_score=0.94))
                # Duplicate frame update for the exact same stabilized event must not re-append.
                publish(LiveUpdate(image, ev.end_ms + 40, 1, letter, ev, "stable", 28.0, 9.0, current_model_score=0.94))
        else:
            ev1 = SignEvent("GOOD MORNING", 200, 1_100, 900, 18, 900, None, 2)
            publish(LiveUpdate(image, 1_120, 2, ev1.label, ev1, "stable", 29.0, 11.0, confidence=0.88))
            # Continuous duplicate publish of GOOD MORNING must not append twice.
            publish(LiveUpdate(image, 1_160, 0, ev1.label, ev1, "stable", 29.0, 11.0, confidence=0.88))
            if publish_word.wait(3):
                ev2 = SignEvent("THANK YOU", 2_000, 2_950, 950, 19, 950, None, 2)
                publish(LiveUpdate(image, 2_980, 2, ev2.label, ev2, "stable", 29.5, 10.0, confidence=0.91))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    page = window.live

    # 1. Alphabet Mode accumulates H-E-L-L-O with no spaces between letters.
    page.start.click()
    wait_until(lambda: page.text_output.editor.toPlainText() == "HELLO")
    page.stop.click()
    wait_until(lambda: not page.busy)

    # 2. Switch to Word Mode without clearing: previous sentence stays intact and appends words cleanly.
    page.mode_selector.setCurrentIndex(page.mode_selector.findData("word"))
    page.start.click()
    wait_until(lambda: page.text_output.editor.toPlainText() == "HELLO GOOD MORNING")

    # 3. Trigger async TTS while camera stream is active and verify new word still arrives without blocking UI.
    page.text_output.speak_button.click()
    assert not page.text_output.speak_button.isEnabled() and page.text_output.stop_button.isEnabled()
    publish_word.set()
    wait_until(lambda: page.text_output.editor.toPlainText() == "HELLO GOOD MORNING THANK YOU")

    # 4. Stop speech and close cleanly.
    page.text_output.stop_button.click()
    speech.finish()
    assert not page.text_output.stop_button.isEnabled() and page.text_output.speak_button.isEnabled()
    assert session_modes == [live_window.LiveMode.ALPHABET, live_window.LiveMode.WORD]
    assert not page.diagnostics_summary.isVisible()
    page.stop.click()
    wait_until(lambda: not page.busy)
    assert not page.timer.isActive()

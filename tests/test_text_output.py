import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from tests.test_recorded_video_window import app
from video_processing import text_output

QTextToSpeech = text_output.QTextToSpeech


@pytest.fixture
def output(app):
    panel = text_output.TextOutput()
    panel.show()
    yield panel
    panel.close()
    panel.deleteLater()
    app.processEvents()


class SpeechStub(QObject):
    stateChanged = Signal(object)
    errorOccurred = Signal(object, str)

    def __init__(self):
        super().__init__()
        self._state = QTextToSpeech.State.Ready
        self._error = ""
        self.spoken = []
        self.stop_calls = []

    def state(self):
        return self._state

    def say(self, text):
        self.spoken.append(text)
        self._state = QTextToSpeech.State.Speaking
        self.stateChanged.emit(self._state)

    def stop(self, boundary):
        self.stop_calls.append(boundary)

    def finish(self):
        self._state = QTextToSpeech.State.Ready
        self.stateChanged.emit(self._state)

    def fail(self, message):
        self._error = message
        self._state = QTextToSpeech.State.Error
        self.stateChanged.emit(self._state)
        self.errorOccurred.emit(QTextToSpeech.ErrorReason.Playback, message)

    def errorString(self):
        return self._error


def test_buttons_and_keyboard_build_words_from_letters(output):
    output.append_letters(("H", "E", "L", "L", "O", "1", "AB", ""))
    output.space.click()
    output.append_letters(("W", "X"))
    output.backspace.click()
    output.append_letters(("O", "R", "L", "D"))
    QTest.keyClick(output.editor, Qt.Key.Key_Space)
    QTest.keyClicks(output.editor, "X")
    QTest.keyClick(output.editor, Qt.Key.Key_Backspace)
    assert output.editor.toPlainText() == "HELLO WORLD "
    assert output.speak_button.isEnabled()
    output.clear.click()
    assert not output.editor.toPlainText()
    assert not output.clear.isEnabled() and not output.backspace.isEnabled() and not output.speak_button.isEnabled()


def test_manual_sentence_edits_survive_recognition_appends_and_punctuation(output):
    output.editor.setPlainText("First thought. Old")
    cursor = output.editor.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.End)
    cursor.movePosition(QTextCursor.MoveOperation.PreviousWord, QTextCursor.MoveMode.KeepAnchor)
    output.editor.setTextCursor(cursor)
    output.append_letters(("Z",))
    assert output.editor.textCursor().selectedText() == "Old"
    QTest.keyClicks(output.editor, "New")
    assert output.editor.toPlainText() == "First thought. NewZ"

    for title in ("period", "comma", "question mark", "exclamation mark"):
        button = next(item for item in output.findChildren(QPushButton) if item.accessibleName() == f"Insert {title}")
        button.click()
    assert output.editor.toPlainText() == "First thought. NewZ.,?!"


@pytest.mark.skipif(QTextToSpeech is None, reason="Qt speech signals unavailable")
def test_speech_uses_snapshot_and_stops_asynchronously(output, monkeypatch):
    speech = SpeechStub()
    monkeypatch.setattr(text_output, "_windows_speech", lambda _: speech)
    output.editor.setPlainText("Hello there.  ")
    output.speak_button.click()
    assert speech.spoken == ["Hello there."]
    assert not output.speak_button.isEnabled() and output.stop_button.isEnabled()
    output.append_letters(("A",))
    assert output.editor.toPlainText() == "Hello there.  A"
    assert speech.spoken == ["Hello there."]

    output.stop_button.click()
    assert speech.stop_calls == [QTextToSpeech.BoundaryHint.Immediate]
    assert output.status.text() == "Stopping speech…"
    assert not output.stop_button.isEnabled() and not output.speak_button.isEnabled()
    speech.finish()
    assert output.status.text() == "Speech stopped."
    assert output.speak_button.isEnabled() and not output.stop_button.isEnabled()

    output.speak_button.click()
    speech.finish()
    assert speech.spoken[-1] == "Hello there.  A"
    assert output.status.text() == "Speech finished."


@pytest.mark.skipif(QTextToSpeech is None, reason="Qt speech signals unavailable")
def test_engine_error_leaves_editing_and_retry_available(output, monkeypatch):
    speech, replacement = SpeechStub(), SpeechStub()
    engines = iter((speech, replacement))
    monkeypatch.setattr(text_output, "_windows_speech", lambda _: next(engines))
    output.editor.setPlainText("A draft.")
    output.speak_button.click()
    speech.fail("Audio device unavailable.")
    assert output.status.text() == "Speech failed. Audio device unavailable."
    assert output.speak_button.isEnabled() and not output.stop_button.isEnabled()
    assert output.editor.toPlainText() == "A draft."
    output.speak_button.click()
    assert replacement.spoken == ["A draft."]
    replacement.finish()
    assert output.status.text() == "Speech finished."


def test_empty_text_and_unavailable_voice_have_clear_feedback(output, monkeypatch):
    attempts = []

    def unavailable(_):
        attempts.append(True)
        raise RuntimeError("No offline Windows voice is available.")

    monkeypatch.setattr(text_output, "_windows_speech", unavailable)
    output.editor.setPlainText("  \n")
    output.speak()
    assert output.status.text() == "Enter text to speak."
    assert not attempts and not output.speak_button.isEnabled()

    output.editor.setPlainText("Hello.")
    output.speak_button.click()
    assert attempts == [True]
    assert output.status.text() == "Speech failed. No offline Windows voice is available."
    assert output.speak_button.isEnabled() and not output.stop_button.isEnabled()


def test_word_accumulation_punctuation_cursor_controls_and_keyboard_navigation(output):
    output.append_words(("HELLO", "GOOD MORNING", "THANK YOU"))
    assert output.editor.toPlainText() == "HELLO GOOD MORNING THANK YOU"

    # Space button inserts at the current cursor position rather than jumping to the end.
    cursor = output.editor.textCursor()
    cursor.setPosition(5)
    output.editor.setTextCursor(cursor)
    output.space.click()
    assert output.editor.toPlainText() == "HELLO  GOOD MORNING THANK YOU"

    # Backspace button removes the selected slice when text is highlighted.
    cursor = output.editor.textCursor()
    cursor.setPosition(7)
    cursor.setPosition(12, QTextCursor.MoveMode.KeepAnchor)
    output.editor.setTextCursor(cursor)
    output.backspace.click()
    assert output.editor.toPlainText() == "HELLO  MORNING THANK YOU"

    # Backspace button without a selection deletes the single character before the cursor.
    cursor = output.editor.textCursor()
    cursor.setPosition(7)
    output.editor.setTextCursor(cursor)
    output.backspace.click()
    assert output.editor.toPlainText() == "HELLO MORNING THANK YOU"

    # Users can transform recognized words into formatted, punctuated prose manually.
    output.editor.setPlainText("Hello, good morning. Thank you")
    period = next(item for item in output.findChildren(QPushButton) if item.accessibleName() == "Insert period")
    period.click()
    assert output.editor.toPlainText() == "Hello, good morning. Thank you."

    # Tab moves focus to interactive controls and Space activates them via keyboard.
    assert output.editor.tabChangesFocus()
    output.clear.setFocus()
    QTest.keyClick(output.clear, Qt.Key.Key_Space)
    assert output.editor.toPlainText() == ""


def test_append_words_avoids_double_spaces_and_ignores_blanks(output):
    output.append_words((" ", "", "HELLO"))
    assert output.editor.toPlainText() == "HELLO"
    output.space.click()
    output.append_words(("WELCOME",))
    assert output.editor.toPlainText() == "HELLO WELCOME"
    long_words = tuple(f"WORD{i}" for i in range(60))
    output.append_words(long_words)
    assert output.editor.toPlainText().endswith("WORD59")


@pytest.mark.skipif(
    QTextToSpeech is None or not any(e in ("winrt", "sapi") for e in QTextToSpeech.availableEngines()),
    reason="Offline Windows speech engine unavailable",
)
def test_real_windows_offline_tts_speaks_stops_and_leaves_ui_responsive(output, app):
    import time

    output.editor.setPlainText("Hello, good morning. Thank you.")
    output.speak_button.click()
    assert output.status.text() == "Speaking…"
    assert output.stop_button.isEnabled()

    # Manual editing stays active and responsive while offline speech plays asynchronously.
    QTest.keyClicks(output.editor, " Extra")
    assert "Extra" in output.editor.toPlainText()

    output.stop_button.click()
    deadline = time.monotonic() + 3.0
    while output._speaking and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert not output._speaking
    assert output.speak_button.isEnabled() and not output.stop_button.isEnabled()


def test_tts_unexpected_exception_does_not_crash_ui(output, monkeypatch):
    def broken_speak(_text):
        raise OSError("Device lost during playback")

    speech = SpeechStub()
    speech.say = broken_speak
    monkeypatch.setattr(text_output, "_windows_speech", lambda _: speech)
    output.editor.setPlainText("Help please.")
    output.speak_button.click()
    assert "Speech failed." in output.status.text()
    assert not output._speaking
    assert output.editor.toPlainText() == "Help please."

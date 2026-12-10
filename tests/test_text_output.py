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

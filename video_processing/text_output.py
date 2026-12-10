"""An editable draft and local speech controls for Live Recognition."""

from collections.abc import Iterable
from string import ascii_uppercase

from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from video_processing.recorded_video_window import _label

try:
    from PySide6.QtTextToSpeech import QTextToSpeech
except ImportError:
    QTextToSpeech = None


_LETTERS = frozenset(ascii_uppercase)


def _windows_speech(parent: QWidget):
    if QTextToSpeech is not None:
        available = QTextToSpeech.availableEngines()
        for name in ("winrt", "sapi"):
            if name not in available:
                continue
            engine = QTextToSpeech(name, parent)
            if engine.state() == QTextToSpeech.State.Ready and engine.availableVoices():
                return engine
            engine.deleteLater()
    raise RuntimeError("No offline Windows voice is available.")


class TextOutput(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.editor = QPlainTextEdit()
        self.editor.setAccessibleName("Text output")
        self.editor.setPlaceholderText("Accepted letters appear here. You can also type or edit.")
        self.editor.setMinimumHeight(80)
        self.space = QPushButton("Space")
        self.backspace = QPushButton("Backspace")
        self.clear = QPushButton("Clear Text")
        self.speak_button = QPushButton("Speak")
        self.speak_button.setObjectName("speakText")
        self.stop_button = QPushButton("Stop Speech")
        self.status = _label(name="detail")
        self._speech = None
        self._speaking = False
        self._stopping = False

        editing = QHBoxLayout()
        editing.addWidget(self.space)
        editing.addWidget(self.backspace)
        for mark, title in ((".", "period"), (",", "comma"), ("?", "question mark"), ("!", "exclamation mark")):
            button = QPushButton(mark)
            button.setAccessibleName(f"Insert {title}")
            button.setToolTip(f"Add {title} at the end of the text")
            button.clicked.connect(lambda _checked=False, char=mark: self._edit_end(char))
            editing.addWidget(button)
        editing.addStretch()
        actions = QHBoxLayout()
        actions.addWidget(self.speak_button)
        actions.addWidget(self.stop_button)
        actions.addStretch()
        actions.addWidget(self.clear)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(_label("Text output", "sectionTitle"))
        layout.addWidget(self.editor, 1)
        layout.addLayout(editing)
        layout.addLayout(actions)
        layout.addWidget(self.status)

        self.space.clicked.connect(lambda: self._edit_end(" "))
        self.backspace.clicked.connect(lambda: self._edit_end(None))
        self.clear.clicked.connect(self.editor.clear)
        self.speak_button.clicked.connect(self.speak)
        self.stop_button.clicked.connect(self.stop_speech)
        self.editor.textChanged.connect(self._update_controls)
        self._update_controls()

    def append_letters(self, labels: Iterable[str]) -> None:
        letters = "".join(label for label in labels if label in _LETTERS)
        if letters:
            self._edit_end(letters)

    def append_words(self, labels: Iterable[str]) -> None:
        words = " ".join(labels)
        if words:
            draft = self.editor.toPlainText()
            separator = " " if draft and not draft[-1].isspace() else ""
            self._edit_end(separator + words)

    def _edit_end(self, text: str | None) -> None:
        previous = self.editor.textCursor()
        anchor, position = previous.anchor(), previous.position()
        follow = previous.atEnd() and not previous.hasSelection()
        cursor = QTextCursor(self.editor.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if text is None:
            cursor.deletePreviousChar()
        else:
            cursor.insertText(text)
        if not follow:
            end = cursor.position()
            cursor.setPosition(min(anchor, end))
            cursor.setPosition(min(position, end), QTextCursor.MoveMode.KeepAnchor)
        self.editor.setTextCursor(cursor)

    def _update_controls(self) -> None:
        text = self.editor.toPlainText()
        self.backspace.setEnabled(bool(text))
        self.clear.setEnabled(bool(text))
        self.speak_button.setEnabled(bool(text.strip()) and not self._speaking)
        self.stop_button.setEnabled(self._speaking and not self._stopping)

    def speak(self) -> None:
        if self._speaking:
            return
        text = self.editor.toPlainText().strip()
        if not text:
            self.status.setText("Enter text to speak.")
            return
        try:
            if self._speech is not None and self._speech.state() == QTextToSpeech.State.Error:
                self._speech.stateChanged.disconnect(self._speech_state)
                self._speech.errorOccurred.disconnect(self._speech_failed)
                self._speech.deleteLater()
                self._speech = None
            if self._speech is None:
                self._speech = _windows_speech(self)
                self._speech.stateChanged.connect(self._speech_state)
                self._speech.errorOccurred.connect(self._speech_failed)
            self._speaking = True
            self.status.setText("Speaking…")
            self._update_controls()
            self._speech.say(text)
        except RuntimeError as error:
            self._speech_failed(None, str(error))

    def stop_speech(self) -> None:
        if not self._speaking or self._stopping:
            return
        self._stopping = True
        self.status.setText("Stopping speech…")
        self._update_controls()
        try:
            self._speech.stop(QTextToSpeech.BoundaryHint.Immediate)
            self._speech_state(self._speech.state())
        except RuntimeError as error:
            self._speech_failed(None, str(error))

    def _speech_state(self, state) -> None:
        if not self._speaking or self._speech.state() != state:
            return
        if state == QTextToSpeech.State.Error:
            self._speech_failed(None, self._speech.errorString())
        elif state == QTextToSpeech.State.Ready:
            self.status.setText("Speech stopped." if self._stopping else "Speech finished.")
            self._speaking = self._stopping = False
            self._update_controls()

    def _speech_failed(self, _reason, detail: str) -> None:
        self._speaking = self._stopping = False
        self.status.setText(f"Speech failed. {detail}".rstrip())
        self._update_controls()

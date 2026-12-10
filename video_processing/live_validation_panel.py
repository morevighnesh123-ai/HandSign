"""Trial controls and reports for the Live Recognition screen."""

from pathlib import Path

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QComboBox, QDialog, QFileDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from recognition.live_models import PROVISIONAL_LETTERS, LiveVocabulary
from recognition.live_validation import CONTROL_PROMPTS, TrialCapture, TrialResult, export_trials, summarize_trials
from recognition.sign_events import LIVE_EVIDENCE_HAND_COUNTS, StabilizationOptions
from video_processing.recorded_video_window import _label

_OUTCOMES = {
    "correct": "Correct match", "incorrect": "Incorrect prediction", "no_prediction": "No accepted prediction",
    "false_accept": "False acceptance", "no_acceptance": "No acceptance", "observed": "Diagnostic trial",
    "no_frames": "No frames sampled", "interrupted": "Trial interrupted",
}


def gesture_name(label: str) -> str:
    return f"{label} (provisional)" if label in PROVISIONAL_LETTERS else label


def _prompt_name(prompt: str) -> str:
    return CONTROL_PROMPTS.get(prompt, gesture_name(prompt))


def _accuracy(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _report_text(trials: tuple[TrialResult, ...]) -> str:
    report = summarize_trials(trials)
    lines = [
        f"Total trials: {report['total_trials']}   ·   Scored static trials: {report['scored_trials']}",
        f"Correct: {report['correct']}   ·   Incorrect: {report['incorrect']}   ·   No prediction: {report['no_prediction']}",
        f"Overall observed accuracy: {_accuracy(report['observed_accuracy'])}",
        f"Interrupted or empty trials excluded from accuracy: {report['excluded_trials']}",
        "",
        f"{'Gesture':<9}{'Trials':>7}{'Correct':>9}{'Incorrect':>11}{'No pred.':>10}{'Accuracy':>11}",
    ]
    for label, row in report["per_gesture"].items():
        observed = _accuracy(row["observed_accuracy"])
        lines.append(f"{label:<9}{row['scored_trials']:>7}{row['correct']:>9}{row['incorrect']:>11}"
                     f"{row['no_prediction']:>10}{observed:>11}")

    lines += ["", "Control and diagnostic trials"]
    for prompt, counts in report["controls"].items():
        details = ", ".join(f"{_OUTCOMES[kind]}: {number}" for kind, number in sorted(counts.items()))
        lines.append(f"{_prompt_name(prompt)} · {details or 'No trials'}")
    matrix = report["confusion_matrix"]
    if matrix is not None:
        columns = list(next(iter(matrix.values())))
        lines += ["", "Confusion matrix (rows: intended, columns: model output)",
                  f"{'':4}" + "".join(f"{column:>5}" for column in columns[:-2]) + "   Mixed   None"]
        for label, counts in matrix.items():
            lines.append(f"{label:<4}" + "".join(f"{counts[column]:>5}" for column in columns[:-2])
                         + f"{counts['Mixed']:>8}{counts['No prediction']:>7}")
    lines += ["", "Trial log · intended prompt, accepted predictions, outcome"]
    for trial in trials:
        labels = " → ".join(gesture_name(event.label) for event in trial.accepted_events) or "—"
        score = "—" if trial.uncalibrated_model_score is None else f"{trial.uncalibrated_model_score:.3f}"
        mode = f" | {trial.vocabulary}" if trial.vocabulary is not None else ""
        lines.append(f"{_prompt_name(trial.prompt)} | {labels} | {_OUTCOMES[trial.outcome]}{mode}")
        hands = ", ".join(f"{count}: {number}" for count, number in trial.detected_hand_counts.items()) or "—"
        wrong = trial.incorrect_prediction_frames if trial.incorrect_prediction_frames is not None else "—"
        lines.append(f"  {trial.started_at_utc} | {trial.duration_ms / 1000:.2f} s | First event's mean raw score {score}")
        lines.append(f"  Hands (count: frames) {hands} | Eligible {trial.frames_with_predictions}"
                     f" | Incorrect {wrong} | Withheld {trial.withheld_frames}")
    return "\n".join(lines)


class ValidationPanel(QWidget):
    def __init__(self, options: StabilizationOptions, *, diagnostics: bool = False) -> None:
        super().__init__()
        self.capture = TrialCapture(options, hand_counts=LIVE_EVIDENCE_HAND_COUNTS, diagnostics=diagnostics)
        self.trials: list[TrialResult] = []
        self._labels: tuple[str, ...] = ()
        self._vocabulary = LiveVocabulary.ALL.value
        self._camera_ready = False
        self.prompt = QComboBox()
        self.prompt.setAccessibleName("Intended gesture or validation scenario")
        self.prompt.setPlaceholderText("Choose gesture or scenario")
        self.start_trial = QPushButton("Start Trial")
        self.stop_trial = QPushButton("Stop Trial")
        self.report = QPushButton("Results & Export")
        self.status = _label("Start the camera, then choose a validation prompt.", "detail")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(_label("Live validation", "sectionTitle"))
        layout.addWidget(self.prompt)
        buttons = QHBoxLayout()
        for button in (self.start_trial, self.stop_trial, self.report):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        self.start_trial.clicked.connect(self._start)
        self.stop_trial.clicked.connect(lambda: self.finish())
        self.report.clicked.connect(self._show_report)
        self.prompt.currentIndexChanged.connect(self._update_buttons)
        self.set_vocabulary(tuple(LIVE_EVIDENCE_HAND_COUNTS), self._vocabulary)

    def set_vocabulary(self, labels: tuple[str, ...], name: str) -> None:
        self._vocabulary = name
        if self._labels == labels:
            return
        self._labels = labels
        current = self.prompt.currentData()
        self.prompt.clear()
        for label in labels:
            self.prompt.addItem(gesture_name(label), label)
        for key, text in CONTROL_PROMPTS.items():
            self.prompt.addItem(text, key)
        self.prompt.setCurrentIndex(self.prompt.findData(current) if current is not None else -1)
        self._update_buttons()

    def set_camera_ready(self, ready: bool) -> None:
        if ready != self._camera_ready:
            self._camera_ready = ready
            self._update_buttons()

    def _update_buttons(self, *_args) -> None:
        active = self.capture.active
        self.prompt.setEnabled(not active)
        self.start_trial.setEnabled(self._camera_ready and not active and self.prompt.currentData() is not None)
        self.stop_trial.setEnabled(active)
        self.report.setEnabled(bool(self.trials) and not active)

    def _start(self) -> None:
        prompt = self.prompt.currentData()
        if self._camera_ready and prompt is not None and not self.capture.active:
            self.capture.start(prompt, vocabulary=self._vocabulary)
            self.status.setText(f"Recording trial · {_prompt_name(prompt)}. Perform the selected pose or scenario now.")
            self._update_buttons()

    def finish(self, *, interrupted: bool = False) -> None:
        if (trial := self.capture.stop(interrupted=interrupted)) is not None:
            self.trials.append(trial)
            labels = " → ".join(gesture_name(event.label) for event in trial.accepted_events) or "no accepted sign"
            self.status.setText(f"Trial {len(self.trials)} · {_prompt_name(trial.prompt)} · {labels} · {_OUTCOMES[trial.outcome]}")
            self._update_buttons()

    def _show_report(self) -> None:
        trials = tuple(self.trials)
        dialog = QDialog(self)
        dialog.setWindowTitle("HandSign · Live Validation Results")
        dialog.resize(810, 580)
        layout = QVBoxLayout(dialog)
        layout.addWidget(_label("Live validation results", "sectionTitle"))
        layout.addWidget(_label("Accuracy uses completed static trials, including no-prediction trials. "
                                "Control trials are reported separately. Model scores are uncalibrated.", "detail"))
        report = QPlainTextEdit(_report_text(trials))
        report.setReadOnly(True)
        report.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        report.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        layout.addWidget(report, 1)
        feedback = _label(name="detail")
        layout.addWidget(feedback)
        buttons = QHBoxLayout()
        for extension in ("csv", "json"):
            button = QPushButton(f"Export {extension.upper()}")
            button.clicked.connect(lambda _checked=False, ext=extension: self._export(dialog, feedback, trials, ext))
            buttons.addWidget(button)
        buttons.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        dialog.exec()

    @staticmethod
    def _export(parent: QDialog, feedback, trials: tuple[TrialResult, ...], extension: str) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            parent, "Export validation trials", f"handsign-live-validation.{extension}",
            f"{extension.upper()} files (*.{extension})",
        )
        if not filename:
            return
        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(f".{extension}")
        try:
            if path.suffix.lower() != f".{extension}":
                raise ValueError(f"Choose a .{extension} filename.")
            export_trials(path, trials)
        except (OSError, ValueError) as error:
            feedback.setText(f"Export failed · {error}")
        else:
            feedback.setText(f"Export saved · {path}")

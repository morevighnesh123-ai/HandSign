"""HandSign's desktop screen for static analysis of a local recording."""

import logging
from pathlib import Path
from threading import Event

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QProgressBar, QScrollArea, QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from dataset.media import VIDEO_EXTENSIONS
from recognition.video_analysis import AnalysisCancelled, AnalysisProgress, VideoAnalysis, analyze_video
from video_processing.recorded_preview import RecordedPreview, format_time

_FILE_FILTER = "Video files (" + " ".join(f"*{suffix}" for suffix in sorted(VIDEO_EXTENSIONS)) + ")"
DESKTOP_STYLE = """
QWidget#recordedScreen, QWidget#liveScreen, QTabWidget { background: #eef3f2; }
QWidget { color: #182c2c; }
QFrame#panel { background: #ffffff; border: 1px solid #cbdad7; border-radius: 9px; }
QLabel#title { font-size: 28px; font-weight: 650; }
QLabel#sectionTitle { font-size: 17px; font-weight: 650; }
QLabel#sequence { color: #105e55; font-size: 24px; font-weight: 650; }
QLabel#detail { color: #455c59; }
QLabel#error { color: #9b2d25; }
QLabel#videoPlaceholder { background: #172624; color: #e7f0ed; border-radius: 5px; }
QPushButton { background: #f6f9f8; border: 1px solid #b9cfca; border-radius: 5px; padding: 6px 11px; }
QPushButton:hover { background: #e5f1ee; }
QPushButton:disabled { color: #5b706c; background: #e7eeec; }
QPushButton#analyse:enabled, QPushButton#startCamera:enabled, QPushButton#speakText:enabled {
    color: white; background: #12685d; border-color: #12685d; font-weight: 650;
}
QPushButton#analyse:hover:enabled, QPushButton#startCamera:hover:enabled, QPushButton#speakText:hover:enabled {
    background: #0b564c;
}
QProgressBar { border: 1px solid #b9cfca; border-radius: 4px; text-align: center; background: #e7f1ee; }
QProgressBar::chunk { background: #55ab99; }
QPlainTextEdit#sentenceEditor {
    background: #fbfdfc; border: 1px solid #b9cfca; border-radius: 6px; padding: 6px 8px;
    font-size: 15px;
}
QPlainTextEdit#sentenceEditor:focus { border: 1.5px solid #12685d; }
QTableWidget { border: 1px solid #d4e0de; gridline-color: #e4ecea; }
QHeaderView::section { background: #edf4f2; border: 0; padding: 5px; font-weight: 600; }
"""


def validate_video(path: Path) -> tuple[Path, int]:
    """Check the selected local file before opening the asynchronous player."""
    path = path.absolute()
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("Choose an AVI, MKV, MOV, MP4 or WebM video.")
    if not path.is_file():
        raise ValueError("This file is missing or is not a regular video file.")
    with path.open("rb") as stream:
        if not stream.read(1):
            raise ValueError("The selected video is empty.")
    return path, path.stat().st_size


def _label(text: str = "", name: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if name:
        label.setObjectName(name)
    return label


def _table(columns: tuple[str, ...], widths: tuple[int, ...], *, stretch_last: bool = False) -> QTableWidget:
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    table.setMinimumHeight(70)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    header.setStretchLastSection(stretch_last)
    for index, width in enumerate(widths):
        table.setColumnWidth(index, width)
    return table


def _fill_table(table: QTableWidget, rows: list[tuple[str, ...]]) -> None:
    table.setRowCount(len(rows))
    for index, row in enumerate(rows):
        for column, text in enumerate(row):
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            table.setItem(index, column, item)
    rows_shown = min(max(len(rows), 1), 5)
    table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                         + table.verticalHeader().defaultSectionSize() * rows_shown
                         + table.horizontalScrollBar().sizeHint().height() + 4)


class AnalysisWorker(QThread):
    progress = Signal(object)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, path: Path, parent: QWidget) -> None:
        super().__init__(parent)
        self.path = path
        self.stop_requested = Event()

    def run(self) -> None:
        try:
            result = analyze_video(self.path, on_progress=self.progress.emit, cancelled=self.stop_requested.is_set)
        except AnalysisCancelled:
            self.cancelled.emit()
        except Exception as error:
            logging.getLogger(APP_NAME).exception("Recorded-video analysis failed")
            self.failed.emit(str(error) or type(error).__name__)
        else:
            if self.stop_requested.is_set():
                self.cancelled.emit()
            else:
                self.completed.emit(result)


class RecordedVideoWindow(QWidget):
    idle = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("recordedScreen")
        self.setWindowTitle(f"{APP_NAME} · Recorded video analysis")
        self.resize(1100, 680)
        self.setMinimumSize(520, 480)
        self.setStyleSheet(DESKTOP_STYLE)
        self._path: Path | None = None
        self._worker: AnalysisWorker | None = None
        self._closing = False

        self.choose = QPushButton("Choose video…")
        self.remove = QPushButton("Remove")
        self.filename = _label("No video selected", "detail")
        self.file_error = _label(name="error")
        self.file_error.hide()
        self.preview = RecordedPreview(self)
        self.analyse = QPushButton("Analyse Video")
        self.analyse.setObjectName("analyse")
        self.cancel = QPushButton("Cancel analysis")

        file_actions = QHBoxLayout()
        file_actions.addWidget(self.choose)
        file_actions.addWidget(self.remove)
        file_actions.addStretch()
        analysis_actions = QHBoxLayout()
        analysis_actions.addWidget(self.analyse)
        analysis_actions.addWidget(self.cancel)
        analysis_actions.addStretch()
        left_panel = QFrame()
        left_panel.setObjectName("panel")
        left = QVBoxLayout(left_panel)
        left.setContentsMargins(16, 16, 16, 16)
        left.setSpacing(12)
        left.addWidget(_label("Video preview", "sectionTitle"))
        left.addLayout(file_actions)
        left.addWidget(self.filename)
        left.addWidget(self.file_error)
        left.addWidget(self.preview, 1)
        left.addLayout(analysis_actions)

        self.status = _label("Choose and analyse a video to see its results.", "detail")
        self.error = _label(name="error")
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Analysis progress")
        self.sequence = _label(name="sequence")
        self.description = _label()
        self.events = _table(("Sign", "Start", "End", "Duration", "Raw model score"), (48, 78, 78, 70, 116))
        self.events.setAccessibleName("Recognized sign events")
        self.intervals = _table(("Start", "End", "Reasons"), (78, 78, 190), stretch_last=True)
        self.intervals.setAccessibleName("Uncertain intervals")
        self.summary = _label(name="detail")
        self.results = QWidget()
        results_layout = QVBoxLayout(self.results)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(9)
        results_layout.addWidget(_label("Recognized sequence", "sectionTitle"))
        results_layout.addWidget(self.sequence)
        results_layout.addWidget(self.description)
        results_layout.addWidget(_label("Sign events", "sectionTitle"))
        results_layout.addWidget(self.events)
        results_layout.addWidget(_label("Uncertain intervals", "sectionTitle"))
        results_layout.addWidget(self.intervals)
        results_layout.addWidget(_label("Processing summary", "sectionTitle"))
        results_layout.addWidget(self.summary)

        right_panel = QFrame()
        right_panel.setObjectName("panel")
        right = QVBoxLayout(right_panel)
        right.setContentsMargins(16, 16, 16, 16)
        right.setSpacing(10)
        right.addWidget(_label("Analysis results", "sectionTitle"))
        right.addWidget(self.status)
        right.addWidget(self.error)
        right.addWidget(self.progress)
        right.addWidget(self.results)
        right.addStretch()
        scroller = QScrollArea()
        scroller.setFrameShape(QFrame.Shape.NoFrame)
        scroller.setWidgetResizable(True)
        scroller.setWidget(right_panel)

        self.panels = QSplitter(Qt.Orientation.Horizontal)
        self.panels.setChildrenCollapsible(False)
        self.panels.addWidget(left_panel)
        self.panels.addWidget(scroller)
        self.panels.setStretchFactor(0, 6)
        self.panels.setStretchFactor(1, 5)
        self.panels.setSizes([550, 500])
        body = QVBoxLayout(self)
        body.setContentsMargins(22, 18, 22, 18)
        body.setSpacing(14)
        body.addWidget(_label("Recorded video analysis", "title"))
        body.addWidget(self.panels, 1)

        self.choose.clicked.connect(self._choose)
        self.remove.clicked.connect(self._remove)
        self.analyse.clicked.connect(self.start_analysis)
        self.cancel.clicked.connect(self.cancel_analysis)
        self.preview.readiness_changed.connect(self._update_buttons)
        self.preview.failed.connect(self._preview_failed)
        self.progress.hide()
        self.results.hide()
        self.error.hide()
        self._update_buttons()

    def _choose(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Choose a video", str(self._path.parent) if self._path else "", _FILE_FILTER,
        )
        if filename:
            self.select_video(Path(filename))

    def select_video(self, path: Path) -> None:
        if self._worker is not None:
            return
        try:
            path, size = validate_video(path)
        except (OSError, ValueError) as error:
            self._preview_failed(str(error))
            return
        self._path = path
        self.filename.setText(f"{path.name}  ·  {size:,} bytes")
        self.filename.setToolTip(str(path))
        self.file_error.hide()
        self._clear_results("Preview the video, then select Analyse Video.")
        self.preview.set_video(path)
        self._update_buttons()

    def _preview_failed(self, message: str) -> None:
        self.file_error.setText(message)
        self.file_error.show()

    def _remove(self) -> None:
        self._path = None
        self.preview.set_video(None)
        self.filename.setText("No video selected")
        self.filename.setToolTip("")
        self.file_error.hide()
        self._clear_results("Choose and analyse a video to see its results.")
        self._update_buttons()

    def _clear_results(self, status: str) -> None:
        self.status.setText(status)
        self.results.hide()
        self.error.hide()

    def _update_buttons(self, *_args) -> None:
        busy = self._worker is not None
        self.choose.setText("Replace video…" if self._path else "Choose video…")
        self.choose.setEnabled(not busy)
        self.remove.setEnabled(bool(self._path) and not busy)
        self.analyse.setEnabled(bool(self._path) and self.preview.ready and not busy)
        self.cancel.setVisible(busy)
        self.cancel.setEnabled(busy and not self._worker.stop_requested.is_set())

    def start_analysis(self) -> None:
        if self._worker is not None or self._path is None or not self.preview.ready:
            return
        self._clear_results("Opening the video for analysis…")
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.show()
        worker = self._worker = AnalysisWorker(self._path, self)
        worker.progress.connect(self._show_progress)
        worker.completed.connect(self._show_result)
        worker.failed.connect(self._show_error)
        worker.cancelled.connect(self._show_cancelled)
        worker.finished.connect(self._analysis_finished)
        self._update_buttons()
        worker.start()

    def cancel_analysis(self) -> None:
        if self._worker is not None:
            self._worker.stop_requested.set()
            self.status.setText("Cancelling analysis…")
            self._update_buttons()

    def _show_progress(self, progress: AnalysisProgress) -> None:
        if self._worker is None or self._worker.stop_requested.is_set():
            return
        count = f"{progress.processed_frames:,} frames processed"
        total = progress.total_frames
        if total:
            self.progress.setRange(0, 100)
            self.progress.setValue(progress.decoded_frames * 100 // total)
            self.progress.setTextVisible(True)
            self.status.setText(f"{count} · {progress.decoded_frames:,} of {total:,} decoded")
        else:
            self.progress.setRange(0, 0)
            self.progress.setTextVisible(False)
            self.status.setText(f"{count} · {progress.decoded_frames:,} decoded")

    def _show_result(self, result: VideoAnalysis) -> None:
        if self._worker.stop_requested.is_set():
            self._show_cancelled()
            return
        self.status.setText("Analysis complete." if result.complete else "Analysis stopped. Showing partial results.")
        if result.errors:
            first = next((issue for issue in result.errors if issue.fatal), result.errors[0])
            self.error.setText(f"{first.message} ({len(result.errors)} processing issue(s))")
            self.error.show()
        labels = [event.label for event in result.events]
        self.sequence.setText(" → ".join(labels) if labels else "No stable signs detected")
        if len(labels) == 1:
            description = f"One recognized sign, {labels[0]}, appears at {format_time(result.events[0].start_ms, precise=True)}."
        elif labels:
            ordered = ", ".join(labels[:-1]) + " and " + labels[-1]
            description = f"The analysed video contains {len(labels)} recognized signs: {ordered}, in that order."
        else:
            description = "The model did not find enough evidence for a supported sign in the analysed footage."
        self.description.setText(f"{description}\nStatic sign sequence only. Full ISL translation is outside this view.")
        _fill_table(self.events, [
            (event.label, format_time(event.start_ms, precise=True), format_time(event.end_ms, precise=True),
             f"{event.duration_ms / 1000:.3f} s",
             f"{event.average_model_score:.3f}" if event.average_model_score is not None else "—")
            for event in result.events
        ])
        _fill_table(self.intervals, [
            (format_time(interval.start_ms, precise=True), format_time(interval.end_ms, precise=True),
             ", ".join(reason.replace("_", " ") for reason in interval.reasons))
            for interval in result.uncertain_intervals
        ])
        duration = format_time(result.duration_ms, precise=True)
        self.summary.setText(
            f"Video duration: {duration}\n"
            f"Total frames decoded: {result.decoded_frames:,}   ·   Processed: {result.processed_frames:,}\n"
            f"Frames with detected hands: {result.frames_with_detected_hands:,}\n"
            f"Recognized events: {len(labels):,}"
        )
        self.results.show()

    def _show_error(self, message: str) -> None:
        self.status.setText("Analysis failed.")
        self.error.setText(message)
        self.error.show()

    def _show_cancelled(self) -> None:
        self.status.setText("Analysis cancelled. You can analyse the video again.")

    def _analysis_finished(self) -> None:
        worker, self._worker = self._worker, None
        worker.deleteLater()
        self.progress.hide()
        self._update_buttons()
        self.idle.emit()
        if self._closing:
            self.close()

    def resizeEvent(self, event) -> None:
        orientation = Qt.Orientation.Horizontal if event.size().width() >= 880 else Qt.Orientation.Vertical
        self.panels.setOrientation(orientation)
        super().resizeEvent(event)

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            self._closing = True
            self.cancel_analysis()
            event.ignore()
        else:
            self.preview.set_video(None)
            event.accept()

    @property
    def busy(self) -> bool:
        return self._worker is not None

    def stop_for_close(self) -> None:
        self.preview.set_video(None)
        self.cancel_analysis()


def show_recorded_video() -> int:
    from video_processing.desktop import show_desktop

    return show_desktop(start_live=False)

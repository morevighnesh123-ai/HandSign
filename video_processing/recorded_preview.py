"""Playback controls for a video selected in HandSign."""

import os
import sys
from pathlib import Path

import PySide6
from PySide6.QtCore import QPoint, QRect, QSignalBlocker, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QStackedWidget, QVBoxLayout, QWidget

# The multimedia plugin loads its bundled codec DLLs lazily on Windows.
if sys.platform == "win32":
    _qt_dll_directory = os.add_dll_directory(str(Path(PySide6.__file__).parent))


def format_time(milliseconds: int | None, *, precise: bool = False) -> str:
    if milliseconds is None:
        return "—"
    seconds, fraction = divmod(max(milliseconds, 0), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    clock = f"{minutes:02d}:{seconds:02d}"
    if hours:
        clock = f"{hours}:{clock}"
    return f"{clock}.{fraction:03d}" if precise else clock


class VideoSurface(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 180)
        self.sink = QVideoSink(self)
        self.image = QImage()
        self.sink.videoFrameChanged.connect(self._display_frame)

    def clear(self) -> None:
        self.show_image(QImage())

    def show_image(self, image: QImage) -> None:
        self.image = image
        self.update()

    def _display_frame(self, frame) -> None:
        if frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.show_image(image)

    def paintEvent(self, _event) -> None:
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor("#172624"))
            if not self.image.isNull():
                size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
                origin = QPoint((self.width() - size.width()) // 2, (self.height() - size.height()) // 2)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                painter.drawImage(QRect(origin, size), self.image)


class RecordedPreview(QWidget):
    readiness_changed = Signal(bool)
    failed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path: Path | None = None
        self.ready = False

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.video = VideoSurface(self)
        self.player.setVideoSink(self.video.sink)

        self.placeholder = QLabel("Choose a local video to preview.", alignment=Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setObjectName("videoPlaceholder")
        self.placeholder.setWordWrap(True)
        self.viewport = QStackedWidget()
        self.viewport.addWidget(self.placeholder)
        self.viewport.addWidget(self.video)

        self.play_pause = QPushButton("Play")
        self.replay = QPushButton("Replay")
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setAccessibleName("Video position")
        self.seek.setRange(0, 0)
        self.time = QLabel("00:00 / —")
        controls = QHBoxLayout()
        controls.addWidget(self.play_pause)
        controls.addWidget(self.replay)
        controls.addWidget(self.seek, 1)
        controls.addWidget(self.time)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.viewport, 1)
        layout.addLayout(controls)

        self.play_pause.clicked.connect(self._toggle_playback)
        self.replay.clicked.connect(self._replay)
        self.seek.valueChanged.connect(self._seek_changed)
        self.seek.sliderReleased.connect(lambda: self.player.setPosition(self.seek.value()))
        self.seek.sliderMoved.connect(self._show_time)
        self.player.durationChanged.connect(self._duration_changed)
        self.player.positionChanged.connect(self._position_changed)
        self.player.seekableChanged.connect(self._update_controls)
        self.player.playbackStateChanged.connect(self._update_controls)
        self.player.mediaStatusChanged.connect(self._media_changed)
        self.player.hasVideoChanged.connect(self._media_changed)
        self.player.errorOccurred.connect(self._playback_error)
        self._update_controls()

    def set_video(self, path: Path | None) -> None:
        self._path = None
        self.player.stop()
        self.player.setSource(QUrl())
        self.video.clear()
        self._set_ready(False)
        self._path = path
        self.placeholder.setText("Opening video…" if path else "Choose a local video to preview.")
        if path is not None:
            self.player.setSource(QUrl.fromLocalFile(str(path)))

    def _set_ready(self, ready: bool) -> None:
        changed = ready != self.ready
        self.ready = ready
        self.viewport.setCurrentWidget(self.video if ready else self.placeholder)
        self._update_controls()
        if changed:
            self.readiness_changed.emit(ready)

    def _media_changed(self, *_args) -> None:
        if self._path is None:
            return
        status = self.player.mediaStatus()
        if status == QMediaPlayer.MediaStatus.InvalidMedia:
            self._playback_error(None, self.player.errorString())
        elif status in {QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.EndOfMedia}:
            if not self.player.hasVideo():
                self._playback_error(None, "The file has no playable video stream.")
            else:
                self._set_ready(True)
        elif self.player.hasVideo() and status in {
            QMediaPlayer.MediaStatus.BufferingMedia, QMediaPlayer.MediaStatus.BufferedMedia,
        }:
            self._set_ready(True)

    def _playback_error(self, _error, detail: str) -> None:
        if self._path is not None:
            self.placeholder.setText("Preview unavailable")
            self._set_ready(False)
            self.failed.emit(detail or "The file could not be opened for playback.")

    def _update_controls(self, *_args) -> None:
        playing = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self.play_pause.setText("Pause" if playing else "Play")
        self.play_pause.setEnabled(self.ready)
        seekable = self.ready and self.player.isSeekable()
        self.seek.setEnabled(seekable and self.seek.maximum() > 0)
        self.replay.setEnabled(seekable)

    def _toggle_playback(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _replay(self) -> None:
        self.player.setPosition(0)
        self.player.play()

    def _duration_changed(self, duration: int) -> None:
        with QSignalBlocker(self.seek):
            self.seek.setMaximum(min(duration, 2_147_483_647))
        self._show_time(self.player.position())
        self._update_controls()

    def _position_changed(self, position: int) -> None:
        if not self.seek.isSliderDown():
            with QSignalBlocker(self.seek):
                self.seek.setValue(min(position, self.seek.maximum()))
            self._show_time(position)

    def _seek_changed(self, position: int) -> None:
        if self.seek.isEnabled() and not self.seek.isSliderDown():
            self.player.setPosition(position)

    def _show_time(self, position: int) -> None:
        self.time.setText(f"{format_time(position)} / {format_time(self.player.duration() or None)}")

"""Navigate the recorded and live sections in one HandSign desktop window."""

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QTabWidget

from config.settings import APP_NAME
from recognition.live_recognition import LiveCameraSettings
from video_processing.live_window import LiveRecognitionWindow
from video_processing.recorded_video_window import DESKTOP_STYLE, RecordedVideoWindow


class HandSignWindow(QTabWidget):
    def __init__(self, settings: LiveCameraSettings, *, start_live: bool) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setStyleSheet(DESKTOP_STYLE)
        self.resize(1100, 715)
        self._closing = False
        self.live = LiveRecognitionWindow(settings)
        self.recorded = RecordedVideoWindow()
        self.addTab(self.live, "Live Recognition")
        self.addTab(self.recorded, "Recorded Video Analysis")
        self.setCurrentWidget(self.live if start_live else self.recorded)
        self.currentChanged.connect(self._section_changed)
        self.live.idle.connect(self._close_when_idle)
        self.recorded.idle.connect(self._close_when_idle)

    def _section_changed(self, _index: int) -> None:
        if self.currentWidget() is self.live:
            self.recorded.preview.player.pause()
        else:
            self.live.stop_camera()

    def _close_when_idle(self) -> None:
        if self._closing and not (self.live.busy or self.recorded.busy):
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event) -> None:
        self._closing = True
        self.live.text_output.stop_speech()
        self.live.stop_camera()
        self.recorded.stop_for_close()
        if self.live.busy or self.recorded.busy:
            event.ignore()
        else:
            event.accept()


def show_desktop(*, start_live: bool, settings: LiveCameraSettings = LiveCameraSettings()) -> int:
    app = QApplication([])
    app.setApplicationName(APP_NAME)
    window = HandSignWindow(settings, start_live=start_live)
    window.show()
    return app.exec()

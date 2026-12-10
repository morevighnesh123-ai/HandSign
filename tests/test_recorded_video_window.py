import os
from threading import Event
from time import monotonic, sleep

import av
import numpy as np
import pytest
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import main
from dataset.media import frame_stream
from recognition.sign_events import SignEvent, UncertainInterval
from recognition.video_analysis import AnalysisCancelled, AnalysisError, AnalysisProgress, VideoAnalysis
from video_processing import recorded_video_window as ui


def wait_until(condition, timeout=5000):
    end = monotonic() + timeout / 1000
    while not condition() and monotonic() < end:
        QTest.qWait(20)
    assert condition()


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    window = ui.RecordedVideoWindow()
    window.show()
    yield window
    window.close()
    wait_until(lambda: window._worker is None)
    window.deleteLater()
    app.processEvents()


def write_video(path):
    with av.open(str(path), "w") as container:
        codec = "libvpx-vp9" if path.suffix == ".webm" else "mpeg4"
        stream = container.add_stream(codec, rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(20):
            pixels = np.full((48, 64, 3), index * 10, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24")))
        container.mux(stream.encode())
    return path


@pytest.fixture
def video(tmp_path):
    return write_video(tmp_path / "rehearsal.mp4")


def select(window, path):
    window.select_video(path)
    wait_until(lambda: window.analyse.isEnabled())


def result(path, *events, errors=()):
    return VideoAnalysis(
        video_path=str(path), complete=not errors, duration_ms=1120 if not errors else None,
        duration_source="last_frame_end" if not errors else None, decoded_through_ms=1120,
        decoded_frames=28, processed_frames=28, frames_with_detected_hands=20,
        frames_without_detected_hands=8, predicted_frames=16, frames=(), errors=errors,
        events=events, uncertain_intervals=(UncertainInterval(820, 1120, ("no_hands",)),),
    )


@pytest.mark.parametrize("extension", [".avi", ".mkv", ".mov", ".mp4", ".webm"])
def test_supported_container_can_preview_and_decode(window, tmp_path, extension):
    path = write_video(tmp_path / f"test{extension}")
    assert sum(1 for _ in frame_stream(path)) == 20
    select(window, path)
    assert path.name in window.filename.text() and "bytes" in window.filename.text()
    wait_until(lambda: window.preview.player.duration() > 0)
    frames = []
    window.preview.video.sink.videoFrameChanged.connect(lambda frame: frames.append(frame.isValid()))
    window.preview.play_pause.click()
    wait_until(lambda: any(frames) and not window.preview.video.image.isNull())


def test_choose_preview_pause_seek_replay_replace_and_remove(window, video, tmp_path, monkeypatch):
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *_: (str(video), ""))
    window.choose.click()
    wait_until(lambda: window.preview.seek.isEnabled())
    assert window.choose.text() == "Replace video…"
    assert " / " in window.preview.time.text()
    preview = window.preview
    preview.play_pause.click()
    wait_until(lambda: preview.player.position() > 0)
    preview.play_pause.click()
    assert preview.player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    preview.seek.setValue(500)
    wait_until(lambda: preview.player.position() >= 500)
    preview.replay.click()
    wait_until(lambda: preview.player.position() < 500)
    replacement = tmp_path / "replacement.mp4"
    replacement.write_bytes(video.read_bytes())
    select(window, replacement)
    assert "replacement.mp4" in window.filename.text()
    window.remove.click()
    assert not window.analyse.isEnabled()
    assert window.filename.text() == "No video selected"


@pytest.mark.parametrize(("name", "data", "message"), [
    ("wrong.txt", b"invalid", "Choose an AVI"),
    ("empty.mp4", b"", "empty"),
    ("missing.mp4", None, "missing"),
    ("corrupt.mp4", b"invalid", ""),
])
def test_invalid_file_shows_error_and_blocks_analysis(window, tmp_path, name, data, message):
    path = tmp_path / name
    if data is not None:
        path.write_bytes(data)
    window.select_video(path)
    wait_until(window.file_error.isVisible)
    assert window.file_error.text() and message in window.file_error.text()
    assert not window.analyse.isEnabled()


def test_worker_displays_multiple_events_and_raw_scores(window, video, monkeypatch):
    first = SignEvent("1", 40, 400, 360, 9, 360, 0.71, 1)
    second = SignEvent("B", 420, 820, 400, 10, 400, None, 2)
    requests = []

    def analyze(path, *, on_progress, cancelled):
        requests.append(path)
        on_progress(AnalysisProgress(28, 28, 28))
        assert not cancelled()
        return result(path, first, second)

    monkeypatch.setattr(ui, "analyze_video", analyze)
    select(window, video)
    window.analyse.click()
    wait_until(lambda: window._worker is None)
    assert requests == [video]
    assert window.sequence.text() == "1 → B"
    assert "1 and B, in that order" in window.description.text()
    assert "Static sign sequence only" in window.description.text()
    assert window.events.rowCount() == 2
    assert window.events.item(0, 1).text() == "00:00.040"
    assert window.events.item(0, 4).text() == "0.710"
    assert window.events.item(1, 4).text() == "—"
    assert window.intervals.item(0, 2).text() == "no hands"
    assert "Recognized events: 2" in window.summary.text()


def test_empty_result_is_a_success_state(window, video, monkeypatch):
    monkeypatch.setattr(ui, "analyze_video", lambda path, **_: result(path))
    select(window, video)
    window.analyse.click()
    wait_until(lambda: window._worker is None)
    assert window.results.isVisible()
    assert window.sequence.text() == "No stable signs detected"
    assert window.events.rowCount() == 0
    assert not window.error.isVisible()


@pytest.mark.parametrize("partial", [True, False])
def test_backend_error_reenables_analysis(window, video, monkeypatch, partial):
    def analyze(path, **_):
        if partial:
            return result(path, errors=(AnalysisError("corrupt_video", "Decoding stopped.", fatal=True),))
        raise OSError("Model could not be read.")

    monkeypatch.setattr(ui, "analyze_video", analyze)
    select(window, video)
    window.analyse.click()
    wait_until(lambda: window._worker is None)
    assert window.error.isVisible()
    assert window.results.isVisible() is partial
    assert window.analyse.isEnabled()


def test_long_running_job_reports_real_progress_and_can_be_cancelled(window, video, monkeypatch):
    reached = Event()
    release = Event()
    calls = []

    def analyze(path, *, on_progress, cancelled):
        calls.append(path)
        on_progress(AnalysisProgress(12, 10, None))
        assert release.wait(3)
        on_progress(AnalysisProgress(30, 29, 60))
        reached.set()
        while not cancelled():
            sleep(0.01)
        raise AnalysisCancelled()

    monkeypatch.setattr(ui, "analyze_video", analyze)
    select(window, video)
    window.analyse.click()
    try:
        wait_until(lambda: "10 frames processed" in window.status.text())
        assert window.progress.maximum() == 0
        assert not window.analyse.isEnabled()
        window.start_analysis()
        assert calls == [video]
        release.set()
        wait_until(lambda: reached.is_set() and window.progress.value() == 50)
        assert "30 of 60 decoded" in window.status.text()
    finally:
        release.set()
        window.cancel_analysis()
    wait_until(lambda: window._worker is None)
    assert "cancelled" in window.status.text().lower()
    assert window.analyse.isEnabled() and not window.progress.isVisible()


def test_existing_entry_point_can_open_recorded_video_mode(monkeypatch):
    monkeypatch.setattr(ui, "show_recorded_video", lambda: 0)
    assert main.main(["--recorded-video"]) == 0

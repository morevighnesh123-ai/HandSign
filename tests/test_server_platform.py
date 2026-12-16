"""Tests for headless server profile, cross-platform TTS, dynamic ports, and lazy PyAV."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
import time
import urllib.request

import cv2
import numpy as np
import pytest

from api.server import prepare_web_server, serve_web_app
from api.tts_bridge import HostTTSManager, detect_host_tts_engine
from config import paths as config_paths
from dataset import media


def test_cross_platform_tts_detection() -> None:
    assert detect_host_tts_engine(platform_name="win32", which_fn={"powershell": "ps.exe"}.get) == (
        "windows_sapi",
        "ps.exe",
    )
    assert detect_host_tts_engine(platform_name="darwin", which_fn={"say": "/usr/bin/say"}.get) == (
        "macos_say",
        "/usr/bin/say",
    )
    assert detect_host_tts_engine(
        platform_name="linux",
        which_fn={"espeak-ng": "/usr/bin/espeak-ng", "spd-say": "/usr/bin/spd-say"}.get,
    ) == ("espeak-ng", "/usr/bin/espeak-ng")
    assert detect_host_tts_engine(platform_name="linux", which_fn={"spd-say": "/usr/bin/spd-say"}.get) == (
        "spd-say",
        "/usr/bin/spd-say",
    )
    assert detect_host_tts_engine(platform_name="linux", which_fn=lambda _name: None) == (None, None)


def test_host_tts_speak_stop_and_missing_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = HostTTSManager(platform_name="linux", which_fn=lambda _n: None)
    assert missing.supported is False
    res_missing = missing.speak("Hello HandSign")
    assert res_missing["ok"] is False
    assert res_missing["status"] == "unsupported"
    assert missing.list_voices() == []

    empty_mgr = HostTTSManager(platform_name="darwin", which_fn={"say": "/usr/bin/say"}.get)
    res_empty = empty_mgr.speak("   ")
    assert res_empty["ok"] is False
    assert res_empty["status"] == "empty"

    class _FakeProc:
        def __init__(self, cmd, **_kwargs) -> None:
            self.cmd = cmd
            self.stdin = io.StringIO()
            self.running = True
            self.terminated = False

        def poll(self):
            return None if self.running else 0

        def terminate(self) -> None:
            self.terminated = True
            self.running = False

        def wait(self, timeout: float = 1.0) -> int:
            return 0

    spawned: list[_FakeProc] = []

    def _fake_popen(cmd, **kwargs):
        proc = _FakeProc(cmd, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    mac_mgr = HostTTSManager(platform_name="darwin", which_fn={"say": "/usr/bin/say"}.get)
    speak_res = mac_mgr.speak("Hello -n $(whoami)", rate=1.2, voice_name="Samantha")
    assert speak_res["ok"] is True
    assert speak_res["engine"] == "macos_say"
    assert spawned[0].cmd == ["/usr/bin/say", "-r", "210", "-v", "Samantha", "-f", "-"]
    assert mac_mgr.is_speaking() is True

    stop_res = mac_mgr.stop()
    assert stop_res["ok"] is True
    assert stop_res["stopped"] is True
    assert spawned[0].terminated is True
    assert mac_mgr.is_speaking() is False


def test_dynamic_port_binding_and_readiness_output(tmp_path: Path) -> None:
    prepared = prepare_web_server(host="127.0.0.1", port=0, log_level="warning")
    try:
        assert prepared.port > 0
        payload = prepared.readiness_payload()
        assert payload["port"] == prepared.port
        assert payload["url"] == f"http://127.0.0.1:{prepared.port}"
        assert payload["ws_url"] == f"ws://127.0.0.1:{prepared.port}/ws/live"
    finally:
        prepared.socket.close()

    # Full ephemeral server boot & shutdown emitting HANDSIGN_SERVER_READY.
    stream = io.StringIO()
    holder: dict[str, object] = {}

    def _on_ready(srv) -> None:
        holder["srv"] = srv

    thread = Thread(
        target=lambda: serve_web_app(host="127.0.0.1", port=0, stream=stream, on_ready=_on_ready),
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 10.0
    while "srv" not in holder and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "srv" in holder
    srv = holder["srv"]
    try:
        # Poll health on bound ephemeral port
        deadline_http = time.monotonic() + 10.0
        while time.monotonic() < deadline_http:
            try:
                with urllib.request.urlopen(f"{srv.base_url}/api/health", timeout=1.0) as resp:
                    assert resp.status == 200
                    break
            except OSError:
                time.sleep(0.05)
        output = stream.getvalue()
        ready_line = next(line for line in output.splitlines() if line.startswith("HANDSIGN_SERVER_READY "))
        ready_json = json.loads(ready_line.split(" ", 1)[1])
        assert ready_json["port"] == srv.port
        assert ready_json["url"] == srv.base_url
    finally:
        srv.server.should_exit = True
        thread.join(timeout=5.0)


def test_lazy_pyav_allows_image_without_av_and_reports_video_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "sample.jpg"
    blank = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    img_path.write_bytes(enc.tobytes())

    vid_path = tmp_path / "sample.mp4"
    vid_path.write_bytes(b"not-needed-when-av-missing")

    # Simulate an ultra-slim runtime where PyAV is omitted.
    monkeypatch.setitem(sys.modules, "av", None)

    frames = list(media.frame_stream(img_path))
    assert len(frames) == 1
    assert frames[0].bgr is not None

    with pytest.raises(media.MediaError) as exc_info:
        list(media.frame_stream(vid_path))
    assert exc_info.value.reason == "missing_dependency"
    assert "PyAV" in str(exc_info.value)


def test_headless_server_modules_do_not_require_heavy_dev_dependencies() -> None:
    forbidden = {"PySide6", "streamlit", "sklearn", "joblib", "scipy", "pandas", "pyarrow", "pytest"}
    # Run in a clean subprocess check so preloaded pytest imports do not pollute sys.modules.
    code = (
        "import sys; "
        "from api.app import create_app; "
        "from api.capabilities import collect_capabilities; "
        "create_app(); "
        "collect_capabilities(); "
        "loaded = {m.split('.')[0] for m in sys.modules}; "
        f"overlap = sorted(loaded & {repr(forbidden)}); "
        "assert not overlap, f'Unexpected heavy imports: {overlap}'; "
        "print('HEADLESS_IMPORTS_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "HEADLESS_IMPORTS_OK" in proc.stdout


def test_resource_path_resolves_source_and_frozen_meipass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HANDSIGN_ROOT", raising=False)
    monkeypatch.delenv("HANDSIGN_MODELS_DIR", raising=False)
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)

    repo_hand_task = config_paths.model_path("assets", "hand_landmarker.task")
    assert repo_hand_task.is_file()

    fake_bundle = tmp_path / "meipass_bundle"
    (fake_bundle / "model" / "assets").mkdir(parents=True)
    frozen_task = fake_bundle / "model" / "assets" / "hand_landmarker.task"
    frozen_task.write_bytes(b"task")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_bundle), raising=False)
    assert config_paths.get_app_root() == fake_bundle.resolve()
    assert config_paths.model_path("assets", "hand_landmarker.task") == frozen_task.resolve()

    override_root = tmp_path / "custom_root"
    override_root.mkdir()
    monkeypatch.setenv("HANDSIGN_ROOT", str(override_root))
    assert config_paths.get_app_root() == override_root.resolve()

"""Non-blocking cross-platform offline host speech synthesis bridge."""

from __future__ import annotations

import base64
from collections.abc import Callable
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock
from typing import Any


def _encode_ps(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode("ascii")


def _win_creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def detect_host_tts_engine(
    *,
    platform_name: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> tuple[str | None, str | None]:
    """Detect an installed OS-native offline speech engine without shell assumptions."""
    plat = (platform_name or sys.platform).lower()
    if plat == "win32":
        ps = which_fn("powershell") or which_fn("powershell.exe")
        if ps:
            return "windows_sapi", ps
        if which_fn is shutil.which:
            sys_root = Path(os.environ.get("SystemRoot", os.environ.get("SYSTEMROOT", r"C:\Windows")))
            fallback_ps = sys_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
            if fallback_ps.is_file():
                return "windows_sapi", str(fallback_ps)
        return None, None
    if plat == "darwin":
        say_bin = which_fn("say")
        if say_bin:
            return "macos_say", say_bin
        return None, None
    for candidate in ("espeak-ng", "espeak", "spd-say"):
        path = which_fn(candidate)
        if path:
            return candidate, path
    return None, None


class HostTTSManager:
    """Manage asynchronous OS-native offline TTS cleanly across Windows, macOS, and Linux."""

    def __init__(
        self,
        *,
        platform_name: str | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
    ) -> None:
        self._lock = Lock()
        self._platform = (platform_name or sys.platform).lower()
        self._which = which_fn
        self._engine, self._executable = detect_host_tts_engine(platform_name=self._platform, which_fn=which_fn)
        self._process: subprocess.Popen[str] | None = None
        self._last_text = ""

    @property
    def engine(self) -> str | None:
        return self._engine

    @property
    def supported(self) -> bool:
        return self._engine is not None and self._executable is not None

    def is_speaking(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def list_voices(self) -> list[dict[str, str]]:
        """List available offline host voices safely, returning empty when unsupported."""
        if not self.supported or not self._executable:
            return []
        if self._engine == "windows_sapi":
            return self._list_windows_voices()
        if self._engine == "macos_say":
            return self._list_macos_voices()
        if self._engine in ("espeak-ng", "espeak"):
            return self._list_espeak_voices()
        if self._engine == "spd-say":
            return self._list_spd_voices()
        return []

    def _list_windows_voices(self) -> list[dict[str, str]]:
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "try { "
            "  $s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { "
            "    [Console]::Out.WriteLine($_.VoiceInfo.Name + '|' + $_.VoiceInfo.Culture.Name) "
            "  } "
            "} finally { $s.Dispose() }"
        )
        try:
            proc = subprocess.run(
                [self._executable or "powershell", "-NoProfile", "-EncodedCommand", _encode_ps(script)],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
                creationflags=_win_creation_flags(),
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        voices: list[dict[str, str]] = []
        for raw in proc.stdout.splitlines():
            line = raw.strip()
            if "|" not in line:
                continue
            name, culture = line.split("|", 1)
            voices.append({"name": name, "lang": culture})
        return voices

    def _list_macos_voices(self) -> list[dict[str, str]]:
        try:
            proc = subprocess.run(
                [self._executable or "say", "-v", "?"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        voices: list[dict[str, str]] = []
        for raw in proc.stdout.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.rsplit(None, 1)
            if len(parts) == 2:
                voices.append({"name": parts[0].strip(), "lang": parts[1].strip()})
        return voices

    def _list_espeak_voices(self) -> list[dict[str, str]]:
        try:
            proc = subprocess.run(
                [self._executable or "espeak-ng", "--voices"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        voices: list[dict[str, str]] = []
        for raw in proc.stdout.splitlines()[1:]:
            cols = raw.split()
            if len(cols) >= 4:
                voices.append({"name": cols[3], "lang": cols[1]})
        return voices

    def _list_spd_voices(self) -> list[dict[str, str]]:
        try:
            proc = subprocess.run(
                [self._executable or "spd-say", "-L"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        voices: list[dict[str, str]] = []
        for raw in proc.stdout.splitlines()[1:]:
            cols = raw.split()
            if len(cols) >= 2:
                voices.append({"name": cols[0], "lang": cols[1]})
        return voices

    def _build_command(self, *, rate: float, voice_name: str | None) -> tuple[list[str], int]:
        clamped_rate = max(0.5, min(2.0, float(rate)))
        if self._engine == "windows_sapi":
            sapi_rate = max(-10, min(10, round((clamped_rate - 1.0) * 5.0)))
            voice_clause = ""
            if voice_name:
                safe_voice = voice_name.replace("'", "''")
                voice_clause = f"try {{ $s.SelectVoice('{safe_voice}') }} catch {{}}; "
            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$text = [Console]::In.ReadToEnd(); "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {sapi_rate}; "
                + voice_clause
                + "try { $s.Speak($text) } finally { $s.Dispose() }"
            )
            return [self._executable or "powershell", "-NoProfile", "-EncodedCommand", _encode_ps(script)], sapi_rate

        wpm = max(90, min(340, round(175 * clamped_rate)))
        if self._engine == "macos_say":
            args = [self._executable or "say", "-r", str(wpm)]
            if voice_name:
                args.extend(["-v", voice_name])
            args.extend(["-f", "-"])
            return args, wpm

        if self._engine in ("espeak-ng", "espeak"):
            args = [self._executable or self._engine, "-s", str(wpm), "--stdin"]
            if voice_name:
                args.extend(["-v", voice_name])
            return args, wpm

        # spd-say rate is -100..+100 around 0
        spd_rate = max(-100, min(100, round((clamped_rate - 1.0) * 50.0)))
        args = [self._executable or "spd-say", "-e", "-r", str(spd_rate)]
        if voice_name:
            args.extend(["-y", voice_name])
        return args, spd_rate

    def speak(self, text: str, *, rate: float = 1.0, voice_name: str | None = None) -> dict[str, Any]:
        """Speak text offline in a subprocess without blocking the ASGI event loop."""
        cleaned = " ".join(text.split())
        if not cleaned:
            return {"ok": False, "status": "empty", "error": "Enter or recognize some text before speaking."}
        if not self.supported or not self._executable:
            return {
                "ok": False,
                "status": "unsupported",
                "engine": None,
                "error": (
                    "No host speech engine is available on this system "
                    "(install espeak-ng or speech-dispatcher on Linux, or use Browser SpeechSynthesis)."
                ),
            }

        cmd, applied_rate = self._build_command(rate=rate, voice_name=voice_name)
        self.stop()
        with self._lock:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    creationflags=_win_creation_flags(),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return {"ok": False, "status": "error", "engine": self._engine, "error": f"Could not start speech: {exc}"}
            if proc.stdin is not None:
                try:
                    proc.stdin.write(cleaned)
                    proc.stdin.close()
                except OSError:
                    pass
            self._process = proc
            self._last_text = cleaned
        return {
            "ok": True,
            "status": "speaking",
            "engine": self._engine,
            "text": cleaned,
            "rate": applied_rate,
        }

    def stop(self) -> dict[str, Any]:
        """Terminate any active offline speech process cleanly."""
        with self._lock:
            proc, self._process = self._process, None
        stopped = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
                stopped = True
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    stopped = True
                except OSError:
                    pass
        if self._engine == "spd-say" and self._executable:
            try:
                subprocess.run([self._executable, "-C"], capture_output=True, timeout=2, check=False)
                stopped = True
            except (OSError, subprocess.SubprocessError):
                pass
        return {"ok": True, "stopped": stopped, "engine": self._engine}


# Backward-compatible export alias.
WindowsTTSManager = HostTTSManager

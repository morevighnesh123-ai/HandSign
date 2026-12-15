"""Non-blocking offline Windows SAPI speech bridge for desktop/host playback."""

from __future__ import annotations

import base64
import subprocess
import sys
from threading import Lock
from typing import Any


def _encode_ps(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode("ascii")


class WindowsTTSManager:
    """Manage asynchronous offline Windows System.Speech synthesis safely."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._process: subprocess.Popen[str] | None = None
        self._last_text = ""

    @property
    def supported(self) -> bool:
        return sys.platform == "win32"

    def is_speaking(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def list_voices(self) -> list[dict[str, str]]:
        """List installed offline Windows SAPI voices, or empty when unavailable."""
        if not self.supported:
            return []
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
                ["powershell", "-NoProfile", "-EncodedCommand", _encode_ps(script)],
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
            line = raw.strip()
            if "|" not in line:
                continue
            name, culture = line.split("|", 1)
            voices.append({"name": name, "lang": culture})
        return voices

    def speak(self, text: str, *, rate: float = 1.0, voice_name: str | None = None) -> dict[str, Any]:
        """Speak text offline in a subprocess without blocking the ASGI event loop."""
        cleaned = " ".join(text.split())
        if not cleaned:
            return {"ok": False, "status": "empty", "error": "Enter or recognize some text before speaking."}
        if not self.supported:
            return {
                "ok": False,
                "status": "unsupported",
                "error": "Host offline Windows speech is unavailable on this OS; use browser SpeechSynthesis.",
            }
        # System.Speech Rate ranges from -10 to +10 around 0.
        sapi_rate = max(-10, min(10, round((rate - 1.0) * 5.0)))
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

        self.stop()
        with self._lock:
            try:
                proc = subprocess.Popen(
                    ["powershell", "-NoProfile", "-EncodedCommand", _encode_ps(script)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return {"ok": False, "status": "error", "error": f"Could not start offline speech: {exc}"}
            if proc.stdin is not None:
                try:
                    proc.stdin.write(cleaned)
                    proc.stdin.close()
                except OSError:
                    pass
            self._process = proc
            self._last_text = cleaned
        return {"ok": True, "status": "speaking", "text": cleaned, "rate": sapi_rate}

    def stop(self) -> dict[str, Any]:
        """Terminate any active offline Windows speech subprocess immediately."""
        with self._lock:
            proc, self._process = self._process, None
        if proc is None:
            return {"ok": True, "stopped": False}
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
        return {"ok": True, "stopped": True}

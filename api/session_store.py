"""Persistent storage for real user translation sessions."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import Lock
import uuid
from typing import Any


def default_session_store_path() -> Path:
    """Return a clean user-local directory path outside the Git repository."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "HandSign" / "web_sessions.json"
    return Path.home() / ".handsign" / "web_sessions.json"


class SessionStore:
    """Thread-safe JSON persistence for saved HandSign translation sessions."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or default_session_store_path()
        self._lock = Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _read_all(self) -> list[dict[str, Any]]:
        if not self._path.is_file():
            return []
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return [item for item in payload if isinstance(item, dict)] if isinstance(payload, list) else []

    def _write_all(self, entries: list[dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._read_all())

    def add_session(
        self,
        *,
        mode: str,
        text: str,
        events: list[dict[str, Any]] | None = None,
        avg_confidence: float | None = None,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot save an empty translation session.")
        record = {
            "id": str(uuid.uuid4())[:12],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "text": cleaned,
            "words_count": len(cleaned.split()),
            "chars_count": len(cleaned),
            "avg_confidence": avg_confidence,
            "duration_sec": duration_sec,
            "events": list(events or [])[:50],
        }
        with self._lock:
            entries = self._read_all()
            entries.insert(0, record)
            entries = entries[:200]
            self._write_all(entries)
        return record

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            entries = self._read_all()
            filtered = [entry for entry in entries if entry.get("id") != session_id]
            if len(filtered) == len(entries):
                return False
            self._write_all(filtered)
        return True

    def clear_sessions(self) -> int:
        with self._lock:
            entries = self._read_all()
            count = len(entries)
            if count:
                self._write_all([])
            return count

    def summary_stats(self) -> dict[str, Any]:
        entries = self.list_sessions()
        return {
            "total_sessions": len(entries),
            "total_words": sum(int(item.get("words_count") or 0) for item in entries),
            "total_events": sum(len(item.get("events") or []) for item in entries),
        }

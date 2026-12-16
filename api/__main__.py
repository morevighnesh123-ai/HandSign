"""Standalone headless entrypoint for the packaged HandSign Python backend sidecar."""

from __future__ import annotations

import argparse
import io
import multiprocessing
import os
from pathlib import Path
import sys

# Force headless Matplotlib backend (required transitively by mediapipe.tasks.python.vision.drawing_utils)
os.environ.setdefault("MPLBACKEND", "Agg")

from config.settings import LOG_LEVEL
from utils.logger import configure_logging


def _ensure_utf8_streams() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
        elif isinstance(stream, io.TextIOWrapper):
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run HandSign headless API & WebSocket server.")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback or LAN bind host (default: %(default)s).")
    parser.add_argument("--port", type=int, default=8000, help="TCP port (0 for OS-assigned free port).")
    parser.add_argument("--ssl-certfile", type=Path, help="Optional TLS certificate path.")
    parser.add_argument("--ssl-keyfile", type=Path, help="Optional TLS private key path.")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level (default: %(default)s).")
    args = parser.parse_args(argv)

    from api.server import serve_web_app

    _ensure_utf8_streams()
    configure_logging(level=LOG_LEVEL, stream=sys.stdout)
    try:
        return serve_web_app(
            host=args.host,
            port=args.port,
            ssl_certfile=args.ssl_certfile,
            ssl_keyfile=args.ssl_keyfile,
        )
    except ValueError as error:
        parser.error(str(error))
    return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())

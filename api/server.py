"""Uvicorn launcher helpers supporting fixed or OS-assigned (--port 0) sockets."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import socket
import sys
from typing import Any, Callable, IO

import uvicorn

from api.app import create_app
from api.capabilities import discover_lan_ipv4_addresses


@dataclass(slots=True)
class PreparedWebServer:
    """Configured Uvicorn server plus its pre-bound OS socket and actual port."""

    server: uvicorn.Server
    socket: socket.socket
    host: str
    port: int
    scheme: str

    @property
    def base_url(self) -> str:
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"{self.scheme}://{connect_host}:{self.port}"

    @property
    def ws_url(self) -> str:
        ws_scheme = "wss" if self.scheme == "https" else "ws"
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"{ws_scheme}://{connect_host}:{self.port}/ws/live"

    def readiness_payload(self) -> dict[str, Any]:
        return {
            "url": self.base_url,
            "ws_url": self.ws_url,
            "host": self.host,
            "port": self.port,
            "scheme": self.scheme,
        }


def prepare_web_server(
    *,
    app: Any | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    ssl_certfile: Path | None = None,
    ssl_keyfile: Path | None = None,
    log_level: str = "info",
) -> PreparedWebServer:
    """Bind the ASGI listening socket first so `--port 0` reveals its real port safely."""
    if not 0 <= int(port) <= 65535:
        raise ValueError("Port must be between 0 and 65535.")
    if (ssl_certfile is None) != (ssl_keyfile is None):
        raise ValueError("Both --ssl-certfile and --ssl-keyfile must be provided together.")

    asgi_app = app if app is not None else create_app()
    config = uvicorn.Config(
        asgi_app,
        host=host,
        port=int(port),
        ssl_certfile=str(ssl_certfile) if ssl_certfile else None,
        ssl_keyfile=str(ssl_keyfile) if ssl_keyfile else None,
        log_level=log_level,
    )
    bound_socket = config.bind_socket()
    actual_port = int(bound_socket.getsockname()[1])
    server = uvicorn.Server(config)
    scheme = "https" if (ssl_certfile and ssl_keyfile) else "http"
    return PreparedWebServer(
        server=server,
        socket=bound_socket,
        host=host,
        port=actual_port,
        scheme=scheme,
    )


def serve_web_app(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    ssl_certfile: Path | None = None,
    ssl_keyfile: Path | None = None,
    stream: IO[str] | None = None,
    on_ready: Callable[[PreparedWebServer], None] | None = None,
) -> int:
    """Start the HandSign web server, print structured readiness info, and serve until stopped."""
    prepared = prepare_web_server(
        host=host,
        port=port,
        ssl_certfile=ssl_certfile,
        ssl_keyfile=ssl_keyfile,
    )
    out = stream if stream is not None else sys.stdout
    lan_ips = discover_lan_ipv4_addresses() if host == "0.0.0.0" else []
    print(f"HandSign Studio Web Server listening on {prepared.scheme}://{host}:{prepared.port}", file=out, flush=True)
    for ip in lan_ips:
        print(f"  LAN / Mobile URL: {prepared.scheme}://{ip}:{prepared.port}", file=out, flush=True)
    # Machine-readable readiness line for future Tauri 2 desktop sidecar orchestration.
    print(f"HANDSIGN_SERVER_READY {json.dumps(prepared.readiness_payload(), separators=(',', ':'))}", file=out, flush=True)
    if on_ready is not None:
        on_ready(prepared)
    try:
        prepared.server.run(sockets=[prepared.socket])
    finally:
        try:
            prepared.socket.close()
        except OSError:
            pass
    return 0

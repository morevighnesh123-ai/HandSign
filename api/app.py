"""Starlette ASGI application serving HandSign Web APIs, WebSockets, and built React SPA."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import struct
from threading import RLock
import time
from typing import Any

import cv2
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from api.capabilities import collect_capabilities, probe_host_cameras
from api.live_engine import LiveRecognitionSession, LoadedModelsCache, decode_jpeg_or_image_bytes
from api.media_jobs import VideoJobManager, analyze_uploaded_image_bytes
from api.session_store import SessionStore
from api.tts_bridge import HostTTSManager
from camera.webcam import CameraError, Webcam
from config.paths import resource_path


def _decode_base64_frame(payload: str) -> bytes:
    cleaned = payload.split(",", 1)[1] if "," in payload else payload
    return base64.b64decode(cleaned)


def _parse_binary_frame(raw_bytes: bytes) -> tuple[bytes, int | None, float | None]:
    """Extract optional 16-byte HSF2 header (seq uint32 + client_sent_ms float64) + JPEG payload."""
    if len(raw_bytes) > 16 and raw_bytes[:4] == b"HSF2":
        frame_seq, client_sent_ms = struct.unpack("<Id", raw_bytes[4:16])
        return raw_bytes[16:], int(frame_seq), float(client_sent_ms)
    return raw_bytes, None, None


def create_app(
    *,
    session_store_path: Path | None = None,
    static_dist_dir: Path | None = None,
) -> Starlette:
    """Create the configured HandSign ASGI application."""
    models_cache = LoadedModelsCache()
    sessions = SessionStore(session_store_path)
    video_jobs = VideoJobManager()
    tts = HostTTSManager()
    dist_dir = static_dist_dir or resource_path("frontend", "dist")

    async def health(_request: Request) -> JSONResponse:
        caps = await asyncio.to_thread(collect_capabilities)
        return JSONResponse(
            {
                "status": "ok",
                "engine": caps["engine"],
                "models": caps["models"],
                "trackers": caps["trackers"],
                "lan_ips": caps["lan_ips"],
                "sessions_summary": sessions.summary_stats(),
            }
        )

    async def capabilities(_request: Request) -> JSONResponse:
        caps = await asyncio.to_thread(collect_capabilities)
        return JSONResponse(caps)

    async def list_cameras(_request: Request) -> JSONResponse:
        cameras = await asyncio.to_thread(probe_host_cameras)
        return JSONResponse({"cameras": cameras})

    async def analyze_image_endpoint(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        route = str(form.get("route") or "alphabet")
        render_overlay = str(form.get("overlay") or "true").lower() != "false"
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"ok": False, "error": "Image file field 'file' is required."}, status_code=400)
        data = await upload.read()
        if not data:
            return JSONResponse({"ok": False, "error": "Uploaded image file is empty."}, status_code=400)
        filename = getattr(upload, "filename", "image.jpg") or "image.jpg"
        result = await asyncio.to_thread(
            analyze_uploaded_image_bytes,
            data,
            filename,
            route=route,
            render_overlay=render_overlay,
        )
        status = 200 if result.get("ok") else 422
        return JSONResponse(result, status_code=status)

    async def start_video_endpoint(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        route = str(form.get("route") or "alphabet")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"ok": False, "error": "Video file field 'file' is required."}, status_code=400)
        data = await upload.read()
        if not data:
            return JSONResponse({"ok": False, "error": "Uploaded video file is empty."}, status_code=400)
        filename = getattr(upload, "filename", "clip.mp4") or "clip.mp4"
        job = video_jobs.start_job(data, filename, route=route)
        return JSONResponse(job, status_code=202)

    async def get_video_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        job = video_jobs.get_job(job_id)
        if job is None:
            return JSONResponse({"error": "Video analysis job not found."}, status_code=404)
        return JSONResponse(job)

    async def cancel_video_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        job = video_jobs.cancel_job(job_id)
        if job is None:
            return JSONResponse({"error": "Video analysis job not found."}, status_code=404)
        return JSONResponse(job)

    async def get_sessions(_request: Request) -> JSONResponse:
        return JSONResponse({"sessions": sessions.list_sessions(), "stats": sessions.summary_stats()})

    async def create_session(request: Request) -> JSONResponse:
        body = await request.json()
        try:
            created = sessions.add_session(
                mode=str(body.get("mode") or "alphabet"),
                text=str(body.get("text") or ""),
                events=body.get("events") if isinstance(body.get("events"), list) else [],
                avg_confidence=body.get("avg_confidence"),
                duration_sec=body.get("duration_sec"),
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"session": created, "stats": sessions.summary_stats()}, status_code=201)

    async def remove_session(request: Request) -> JSONResponse:
        session_id = request.path_params["session_id"]
        deleted = sessions.delete_session(session_id)
        if not deleted:
            return JSONResponse({"error": "Session not found."}, status_code=404)
        return JSONResponse({"deleted": True, "stats": sessions.summary_stats()})

    async def clear_all_sessions(_request: Request) -> JSONResponse:
        removed = sessions.clear_sessions()
        return JSONResponse({"cleared": removed, "stats": sessions.summary_stats()})

    async def tts_voices(_request: Request) -> JSONResponse:
        voices = await asyncio.to_thread(tts.list_voices)
        return JSONResponse(
            {"supported": tts.supported, "engine": tts.engine, "voices": voices, "speaking": tts.is_speaking()}
        )

    async def tts_speak(request: Request) -> JSONResponse:
        body = await request.json()
        text = str(body.get("text") or "")
        rate = float(body.get("rate") or 1.0)
        voice = body.get("voice")
        res = tts.speak(text, rate=rate, voice_name=str(voice) if voice else None)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    async def tts_stop(_request: Request) -> JSONResponse:
        return JSONResponse(tts.stop())

    async def live_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        params = websocket.query_params
        initial_mode = params.get("mode", "alphabet")
        show_landmarks = params.get("landmarks", "true").lower() != "false"
        hybrid_tracking = params.get("hybrid", "false").lower() == "true"

        session = await asyncio.to_thread(
            lambda: LiveRecognitionSession(
                models_cache,
                mode=initial_mode,
                show_landmarks=show_landmarks,
                enable_hybrid_tracking=hybrid_tracking,
            ).open()
        )
        host_cam_task: asyncio.Task[None] | None = None
        host_cam_stop = asyncio.Event()
        ws_closed = False
        send_lock = asyncio.Lock()
        session_lock = RLock()
        pending_frame: tuple[str, Any, int | None, float | None] | None = None
        pending_event = asyncio.Event()
        server_dropped_frames = 0

        async def _send_safe(payload: dict[str, Any]) -> None:
            if ws_closed:
                return
            async with send_lock:
                if not ws_closed:
                    await websocket.send_json(payload)

        def _process_encoded_frame(kind: str, payload: Any) -> dict[str, Any] | None:
            t_dec = time.perf_counter()
            if kind == "bin":
                raw_bytes = payload
            else:
                try:
                    raw_bytes = _decode_base64_frame(payload)
                except (ValueError, TypeError):
                    return None
            bgr = decode_jpeg_or_image_bytes(raw_bytes)
            dec_ms = (time.perf_counter() - t_dec) * 1000.0
            if bgr is None:
                return None
            with session_lock:
                return session.process_bgr_frame(bgr, decode_ms=dec_ms)

        def _configure_locked(*, mode=None, show_landmarks=None, enable_hybrid_tracking=None) -> str:
            with session_lock:
                session.set_config(
                    mode=mode,
                    show_landmarks=show_landmarks,
                    enable_hybrid_tracking=enable_hybrid_tracking,
                )
                return session._mode

        def _reset_locked() -> None:
            with session_lock:
                session.reset_buffers()

        async def _stop_host_stream() -> None:
            nonlocal host_cam_task
            host_cam_stop.set()
            if host_cam_task is not None:
                try:
                    await host_cam_task
                except asyncio.CancelledError:
                    pass
                host_cam_task = None
            host_cam_stop.clear()

        async def _run_host_camera(camera_index: int, target_fps: int) -> None:
            webcam = Webcam(index=camera_index, width=640, height=480)
            try:
                await asyncio.to_thread(webcam.start)
            except (CameraError, ValueError) as exc:
                await _send_safe({"type": "error", "error": str(exc)})
                return
            interval = 1.0 / max(5, min(30, target_fps))
            seq = 0
            try:
                while not host_cam_stop.is_set() and not ws_closed:
                    t0 = time.perf_counter()
                    frame = await asyncio.to_thread(webcam.read)
                    if frame is None:
                        await asyncio.sleep(0.03)
                        continue
                    seq += 1
                    telemetry = await asyncio.to_thread(lambda f=frame: _process_host_frame(f))
                    ok, enc = await asyncio.to_thread(
                        cv2.imencode, ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                    )
                    preview_b64 = ("data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")) if ok else None
                    await _send_safe({"type": "prediction", "preview": preview_b64, "frame_seq": seq, **telemetry})
                    elapsed = time.perf_counter() - t0
                    await asyncio.sleep(max(0.0, interval - elapsed))
            except (WebSocketDisconnect, RuntimeError):
                pass
            finally:
                await asyncio.to_thread(webcam.stop)

        def _process_host_frame(frame: Any) -> dict[str, Any]:
            with session_lock:
                return session.process_bgr_frame(frame)

        async def _process_latest_loop() -> None:
            nonlocal pending_frame
            try:
                while not ws_closed:
                    await pending_event.wait()
                    pending_event.clear()
                    while not ws_closed:
                        item = pending_frame
                        pending_frame = None
                        if item is None:
                            break
                        kind, payload, frame_seq, client_sent_ms = item
                        dropped_snapshot = server_dropped_frames
                        telemetry = await asyncio.to_thread(_process_encoded_frame, kind, payload)
                        if ws_closed:
                            break
                        if telemetry is None:
                            await _send_safe({"type": "error", "error": "Could not decode uploaded video frame."})
                            continue
                        if frame_seq is not None:
                            telemetry["frame_seq"] = frame_seq
                        if client_sent_ms is not None:
                            telemetry["client_sent_ms"] = client_sent_ms
                        telemetry["server_dropped_frames"] = dropped_snapshot
                        await _send_safe({"type": "prediction", **telemetry})
            except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
                pass

        processor_task = asyncio.create_task(_process_latest_loop())

        try:
            await _send_safe(
                {
                    "type": "ready",
                    "mode": initial_mode,
                    "warnings": models_cache.warnings,
                    "models": {
                        "alphabet_loaded": models_cache.alphabet is not None,
                        "dynamic_jz_loaded": models_cache.dynamic_model is not None,
                        "numbers_loaded": models_cache.numbers_v1 is not None,
                        "word_loaded": models_cache.word_model is not None,
                    },
                }
            )
            while True:
                raw_msg = await websocket.receive()
                if raw_msg.get("type") == "websocket.disconnect":
                    break

                bin_data = raw_msg.get("bytes")
                if bin_data is not None:
                    jpg_bytes, frame_seq, client_sent_ms = _parse_binary_frame(bin_data)
                    if pending_frame is not None:
                        server_dropped_frames += 1
                    pending_frame = ("bin", jpg_bytes, frame_seq, client_sent_ms)
                    pending_event.set()
                    continue

                text_data = raw_msg.get("text")
                if not text_data:
                    continue
                try:
                    msg = json.loads(text_data)
                except ValueError:
                    continue

                kind = msg.get("type")
                if kind == "ping":
                    await _send_safe({"type": "pong", "ts": msg.get("ts")})
                elif kind == "reset":
                    pending_frame = None
                    await asyncio.to_thread(_reset_locked)
                    await _send_safe({"type": "reset_ack"})
                elif kind == "config":
                    pending_frame = None
                    active_mode = await asyncio.to_thread(
                        _configure_locked,
                        mode=msg.get("mode"),
                        show_landmarks=msg.get("show_landmarks"),
                        enable_hybrid_tracking=msg.get("enable_hybrid_tracking"),
                    )
                    source = msg.get("source")
                    if source == "host":
                        await _stop_host_stream()
                        cam_idx = int(msg.get("camera_index") or 0)
                        fps = int(msg.get("target_fps") or 24)
                        host_cam_task = asyncio.create_task(_run_host_camera(cam_idx, fps))
                    elif source == "browser":
                        await _stop_host_stream()
                    await _send_safe({"type": "config_ack", "mode": active_mode})
                elif kind == "stop_host_camera":
                    await _stop_host_stream()
                elif kind == "frame":
                    raw_img = msg.get("image")
                    if not isinstance(raw_img, str):
                        continue
                    if pending_frame is not None:
                        server_dropped_frames += 1
                    pending_frame = ("b64", raw_img, msg.get("frame_seq"), msg.get("client_sent_ms"))
                    pending_event.set()
        except WebSocketDisconnect:
            pass
        finally:
            ws_closed = True
            pending_event.set()
            processor_task.cancel()
            try:
                await processor_task
            except asyncio.CancelledError:
                pass
            await _stop_host_stream()
            await asyncio.to_thread(session.close)

    routes: list[Any] = [
        Route("/api/health", health, methods=["GET"]),
        Route("/api/capabilities", capabilities, methods=["GET"]),
        Route("/api/cameras", list_cameras, methods=["GET"]),
        Route("/api/analyze/image", analyze_image_endpoint, methods=["POST"]),
        Route("/api/analyze/video", start_video_endpoint, methods=["POST"]),
        Route("/api/analyze/video/{job_id}", get_video_job, methods=["GET"]),
        Route("/api/analyze/video/{job_id}/cancel", cancel_video_job, methods=["POST"]),
        Route("/api/sessions", get_sessions, methods=["GET"]),
        Route("/api/sessions", create_session, methods=["POST"]),
        Route("/api/sessions", clear_all_sessions, methods=["DELETE"]),
        Route("/api/sessions/{session_id}", remove_session, methods=["DELETE"]),
        Route("/api/tts/voices", tts_voices, methods=["GET"]),
        Route("/api/tts/speak", tts_speak, methods=["POST"]),
        Route("/api/tts/stop", tts_stop, methods=["POST"]),
        WebSocketRoute("/ws/live", live_websocket),
    ]

    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            routes.append(Mount("/assets", app=StaticFiles(directory=str(assets_dir)), name="assets"))

        async def spa_fallback(request: Request) -> Response:
            req_path = request.path_params.get("path", "")
            candidate = (dist_dir / req_path).resolve()
            if req_path and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

        routes.append(Route("/", spa_fallback, methods=["GET"]))
        routes.append(Route("/{path:path}", spa_fallback, methods=["GET"]))

    app = Starlette(routes=routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app

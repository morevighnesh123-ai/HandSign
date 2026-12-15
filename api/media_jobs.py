"""Uploaded image & asynchronous video analysis job handlers."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from threading import Event, Lock, Thread
import uuid
from typing import Any

import cv2

from hand_tracking.holistic import HolisticTracker
from recognition.hybrid_video_analysis import (
    AnalysisProgress,
    HybridVideoAnalysis,
    VideoAnalysisRoute,
    analyze_hybrid_video,
)
from recognition.image_analysis import ImageAnalysisResult, ImageAnalysisRoute, analyze_image


def _normalize_image_route(route: str) -> ImageAnalysisRoute:
    clean = route.strip().lower()
    if clean in ("number", "numbers"):
        return ImageAnalysisRoute.NUMBERS
    if clean in ("legacy", "legacy_static"):
        return ImageAnalysisRoute.LEGACY_STATIC
    return ImageAnalysisRoute.ALPHABET


def _normalize_video_route(route: str) -> VideoAnalysisRoute:
    clean = route.strip().lower()
    if clean in ("number", "numbers"):
        return VideoAnalysisRoute.NUMBERS
    if clean in ("word", "words", "gesture", "gestures"):
        return VideoAnalysisRoute.WORD
    return VideoAnalysisRoute.ALPHABET


def analyze_uploaded_image_bytes(
    image_bytes: bytes,
    filename: str,
    *,
    route: str = "alphabet",
    render_overlay: bool = True,
) -> dict[str, Any]:
    """Run real HandSign image analysis on uploaded bytes."""
    clean_route = route.strip().lower()
    if clean_route in ("word", "words", "gesture", "gestures"):
        return {
            "ok": False,
            "error": (
                "Single-image analysis supports static signs (Alphabet or Numbers). "
                "Word Mode signs require motion and upper-body temporal context; use Video Analysis or Live Webcam."
            ),
        }

    suffix = Path(filename or "upload.jpg").suffix or ".jpg"
    with tempfile.TemporaryDirectory(prefix="handsign_img_") as tmpdir:
        tmp_path = Path(tmpdir) / f"image{suffix}"
        tmp_path.write_bytes(image_bytes)
        with HolisticTracker(static_images=True) as tracker:
            result: ImageAnalysisResult = analyze_image(
                tmp_path,
                route=_normalize_image_route(clean_route),
                render_overlay=render_overlay,
                tracker=tracker,
            )

    summary = result.to_summary_dict()
    decision = {
        "state": summary["state"],
        "label": summary["label"],
        "candidate": summary["candidate"],
        "display_label": summary["display_label"],
        "confidence": summary["confidence"],
        "raw_score": summary["raw_score"],
        "runner_up": summary["runner_up"],
        "margin": summary["margin"],
        "reason": summary["reason"],
    }
    overlay_data_url = None
    if result.annotated_bgr is not None:
        ok, encoded = cv2.imencode(".jpg", result.annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            overlay_data_url = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")

    return {
        "ok": True,
        "filename": filename,
        "route": result.route,
        "width": result.width,
        "height": result.height,
        "detected_hands": result.detected_hands,
        "face_detected": result.face_detected,
        "body_detected": result.body_detected,
        "chest_source": result.chest_source,
        "modalities_used": list(result.modalities_used),
        "missing_modalities": list(result.missing_modalities),
        "decision": decision,
        "dynamic_gesture_notice": result.dynamic_gesture_notice,
        "context_limitations": list(result.context_limitations),
        "timing_ms": summary["timing_ms"],
        "overlay_image": overlay_data_url,
    }


@dataclass(slots=True)
class VideoAnalysisJob:
    """In-memory background job state for uploaded video processing."""

    job_id: str
    filename: str
    route: str
    temp_dir: tempfile.TemporaryDirectory[str]
    video_path: Path
    cancel_event: Event = field(default_factory=Event)
    status: str = "queued"
    progress_pct: float = 0.0
    decoded_frames: int = 0
    processed_frames: int = 0
    total_frames: int | None = None
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "route": self.route,
            "status": self.status,
            "progress_pct": round(float(self.progress_pct), 1),
            "decoded_frames": self.decoded_frames,
            "processed_frames": self.processed_frames,
            "total_frames": self.total_frames,
            "result": self.result,
            "error": self.error,
        }


class VideoJobManager:
    """Execute uploaded video analysis jobs safely off the HTTP thread."""

    def __init__(self, *, max_retained: int = 24) -> None:
        self._lock = Lock()
        self._jobs: dict[str, VideoAnalysisJob] = {}
        self._order: list[str] = []
        self._max_retained = max_retained

    def start_job(self, video_bytes: bytes, filename: str, *, route: str = "alphabet") -> dict[str, Any]:
        suffix = Path(filename or "clip.mp4").suffix or ".mp4"
        tmpdir = tempfile.TemporaryDirectory(prefix="handsign_vid_")
        video_path = Path(tmpdir.name) / f"upload{suffix}"
        video_path.write_bytes(video_bytes)

        job_id = uuid.uuid4().hex[:12]
        job = VideoAnalysisJob(
            job_id=job_id,
            filename=filename or "upload.mp4",
            route=_normalize_video_route(route).value,
            temp_dir=tmpdir,
            video_path=video_path,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            while len(self._order) > self._max_retained:
                oldest = self._order.pop(0)
                old_job = self._jobs.pop(oldest, None)
                if old_job is not None:
                    old_job.cancel_event.set()
                    old_job.temp_dir.cleanup()

        thread = Thread(target=self._run_job, args=(job,), daemon=True, name=f"video-job-{job_id}")
        thread.start()
        return job.to_dict()

    def _run_job(self, job: VideoAnalysisJob) -> None:
        with self._lock:
            job.status = "running"

        def _on_progress(progress: AnalysisProgress) -> None:
            with self._lock:
                job.decoded_frames = progress.decoded_frames
                job.processed_frames = progress.processed_frames
                job.total_frames = progress.total_frames
                if progress.total_frames and progress.total_frames > 0:
                    job.progress_pct = min(99.0, (progress.processed_frames / progress.total_frames) * 100.0)

        try:
            with HolisticTracker(static_images=False) as tracker:
                analysis: HybridVideoAnalysis = analyze_hybrid_video(
                    job.video_path,
                    route=_normalize_video_route(job.route),
                    on_progress=_on_progress,
                    cancelled=job.cancel_event.is_set,
                    tracker=tracker,
                )
            with self._lock:
                job.progress_pct = 100.0 if analysis.complete else job.progress_pct
                job.status = "cancelled" if (not analysis.complete and job.cancel_event.is_set()) else "completed"
                job.result = self._serialize_video_analysis(analysis)
        except Exception as exc:  # pragma: no cover - defensive runtime boundary
            with self._lock:
                job.status = "error"
                job.error = str(exc)
        finally:
            try:
                job.temp_dir.cleanup()
            except OSError:
                pass

    @staticmethod
    def _serialize_video_analysis(analysis: HybridVideoAnalysis) -> dict[str, Any]:
        return {
            "video_path": Path(analysis.video_path).name,
            "route": analysis.route,
            "complete": analysis.complete,
            "duration_ms": analysis.duration_ms,
            "decoded_frames": analysis.decoded_frames,
            "processed_frames": analysis.processed_frames,
            "frames_with_hands": analysis.frames_with_hands,
            "frames_with_body": analysis.frames_with_body,
            "frames_with_face": analysis.frames_with_face,
            "avg_frame_ms": round(float(analysis.avg_frame_ms), 2),
            "confirmed_sequence": list(analysis.confirmed_sequence),
            "events": [
                {
                    "label": ev.label,
                    "candidate": ev.candidate,
                    "state": ev.state.value,
                    "confidence": round(float(ev.confidence), 4) if ev.confidence is not None else None,
                    "start_ms": int(ev.start_ms),
                    "end_ms": int(ev.end_ms),
                    "duration_ms": int(ev.duration_ms),
                    "modalities_used": list(ev.modalities_used),
                    "reason": ev.reason,
                    "source_kind": ev.source_kind,
                }
                for ev in analysis.events
            ],
            "errors": [{"message": err.message, "fatal": err.fatal} for err in analysis.errors],
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job is not None else None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.cancel_event.set()
            if job.status in ("queued", "running"):
                job.status = "cancelling"
            return job.to_dict()

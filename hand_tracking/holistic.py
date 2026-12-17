"""Synchronized hand, face, and upper-body landmark tracking with brief-gap recovery."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from config.settings import (
    HAND_MODEL_PATH, MIN_HAND_DETECTION_CONFIDENCE, MIN_HAND_PRESENCE_CONFIDENCE, MIN_HAND_TRACKING_CONFIDENCE,
)
from dataset.manifest import file_digest
from hand_tracking.body import POSE_MODEL, POSE_SHA256, UpperBodyLandmarks, UpperBodyTracker
from hand_tracking.detector import HandDetector
from hand_tracking.face import FACE_MODEL, FACE_MODEL_SHA256, FaceLandmarks, FaceTracker
from hand_tracking.landmarks import TrackedHand
from video_processing.frames import is_valid_frame

MAX_ANCHOR_HOLD_MS = 350


@dataclass(frozen=True, slots=True)
class HolisticFrame:
    """Synchronized observations and diagnostics for one frame timestamp."""

    timestamp_ms: int
    hands: tuple[TrackedHand, ...]
    face: FaceLandmarks | None
    upper_body: UpperBodyLandmarks | None
    face_status: str
    pose_status: str
    face_held: bool
    pose_held: bool
    hand_ms: float
    face_ms: float
    pose_ms: float

    @property
    def anchor_availability(self) -> dict[str, object]:
        face = self.face
        body = self.upper_body
        return {
            "hands": len(self.hands),
            "nose": face is not None,
            "chin": face is not None,
            "mouth": face is not None,
            "shoulders": body is not None,
            "shoulder_midpoint": body is not None,
            "elbows": body.elbows_available if body is not None else False,
            "chest": body is not None,
            "chest_source": body.chest_source if body is not None else "unavailable",
        }


class AnchorStabilizer:
    """Recover briefly occluded face/body anchors without fabricating long absences."""

    def __init__(self, *, max_hold_ms: int = MAX_ANCHOR_HOLD_MS) -> None:
        if max_hold_ms < 0:
            raise ValueError("max_hold_ms must be nonnegative.")
        self._max_hold_ms = max_hold_ms
        self._shape: tuple[int, ...] | None = None
        self._face: FaceLandmarks | None = None
        self._face_ms = -1
        self._body: UpperBodyLandmarks | None = None
        self._body_ms = -1

    def reset(self) -> None:
        self._shape = None
        self._face = None
        self._face_ms = -1
        self._body = None
        self._body_ms = -1

    def stabilize_face(
        self,
        observed: FaceLandmarks | None,
        status: str,
        timestamp_ms: int,
        frame_shape: tuple[int, ...] | None,
        *,
        valid: bool,
    ) -> tuple[FaceLandmarks | None, str, bool]:
        if not valid or frame_shape is None:
            self._face = None
            return None, status, False
        if self._shape != frame_shape:
            self._shape = frame_shape
            self._face = None
            self._body = None
        if observed is not None:
            self._face = observed
            self._face_ms = timestamp_ms
            return observed, status, False
        # Do not hold across an explicit multi-person ambiguity.
        if status == "multiple_faces":
            self._face = None
            return None, status, False
        if self._face is not None and 0 <= timestamp_ms - self._face_ms <= self._max_hold_ms:
            return self._face, "held_brief_gap", True
        self._face = None
        return None, status, False

    def stabilize_body(
        self,
        observed: UpperBodyLandmarks | None,
        status: str,
        timestamp_ms: int,
        frame_shape: tuple[int, ...] | None,
        *,
        valid: bool,
    ) -> tuple[UpperBodyLandmarks | None, str, bool]:
        if not valid or frame_shape is None:
            self._body = None
            return None, status, False
        if self._shape != frame_shape:
            self._shape = frame_shape
            self._face = None
            self._body = None
        if observed is not None:
            self._body = observed
            self._body_ms = timestamp_ms
            return observed, status, False
        if status == "multiple_people":
            self._body = None
            return None, status, False
        if self._body is not None and 0 <= timestamp_ms - self._body_ms <= self._max_hold_ms:
            return self._body, "held_brief_gap", True
        self._body = None
        return None, status, False


class HolisticTracker:
    """Run hand, face, and upper-body tracking simultaneously on a shared clock."""

    def __init__(
        self,
        *,
        hand_model: Path = HAND_MODEL_PATH,
        face_model: Path = FACE_MODEL,
        pose_model: Path = POSE_MODEL,
        min_detection_confidence: float = MIN_HAND_DETECTION_CONFIDENCE,
        min_presence_confidence: float = MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MIN_HAND_TRACKING_CONFIDENCE,
        face_interval_ms: int = 100,
        pose_interval_ms: int = 120,
        full_frame_face_fallback: bool = True,
        verify_hashes: bool = True,
        stagger_pose: bool = True,
        static_images: bool = False,
        concurrent: bool = True,
    ) -> None:
        self._stack = ExitStack()
        self._static_images = static_images
        self._concurrent = bool(concurrent and not static_images)
        self._pool: ThreadPoolExecutor | None = None
        self.hand_detector = self._stack.enter_context(HandDetector(
            hand_model,
            min_detection_confidence=min_detection_confidence,
            min_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            static_images=static_images,
        ))
        self.face_tracker: FaceTracker | None = None
        self.body_tracker: UpperBodyTracker | None = None
        self.face_available = False
        self.body_available = False
        self.warnings: list[str] = []

        if face_model.is_file() and (not verify_hashes or file_digest(face_model) == FACE_MODEL_SHA256):
            self.face_tracker = self._stack.enter_context(FaceTracker(
                face_model, interval_ms=0 if static_images else face_interval_ms,
                full_frame_fallback=full_frame_face_fallback, static_images=static_images,
            ))
            self.face_available = True
        else:
            self.warnings.append(f"Face model unavailable or digest mismatch at {face_model}.")

        if pose_model.is_file() and (not verify_hashes or file_digest(pose_model) == POSE_SHA256):
            self.body_tracker = self._stack.enter_context(UpperBodyTracker(
                pose_model, interval_ms=0 if static_images else pose_interval_ms,
                static_images=static_images,
            ))
            self.body_available = True
        else:
            self.warnings.append(f"Pose model unavailable or digest mismatch at {pose_model}.")

        if self._concurrent and (self.face_tracker is not None or self.body_tracker is not None):
            self._pool = self._stack.enter_context(
                ThreadPoolExecutor(max_workers=2, thread_name_prefix="hs-holistic"),
            )

        self._stabilizer = AnchorStabilizer(max_hold_ms=0 if static_images else MAX_ANCHOR_HOLD_MS)
        self._pose_offset_ms = (pose_interval_ms // 2) if stagger_pose else 0
        self._first_ts: int | None = None

    def observe(self, frame, timestamp_ms: int) -> HolisticFrame:
        valid = is_valid_frame(frame)
        shape = frame.shape if valid else None
        if self._first_ts is None and valid:
            self._first_ts = timestamp_ms

        face_tracker = self.face_tracker
        body_tracker = self.body_tracker
        face_due = bool(
            valid and face_tracker is not None and (
                getattr(face_tracker, "_static_images", False)
                or frame.shape != getattr(face_tracker, "_shape", None)
                or not (0 <= timestamp_ms - getattr(face_tracker, "_sample_ms", -1000) < getattr(face_tracker, "_interval_ms", 100))
            )
        )
        pose_due = bool(
            valid and body_tracker is not None and (
                getattr(body_tracker, "_static_images", False)
                or frame.shape != getattr(body_tracker, "_shape", None)
                or not (0 <= timestamp_ms - getattr(body_tracker, "_sample_ms", -1000) < getattr(body_tracker, "_interval_ms", 120))
            )
        )
        stagger_skip = bool(
            pose_due and body_tracker is not None and body_tracker.calls == 0
            and (face_due or (face_tracker is not None and face_tracker._sample_ms == timestamp_ms))
            and self._first_ts is not None and timestamp_ms - self._first_ts < self._pose_offset_ms
        )

        def _run_face() -> tuple[FaceLandmarks | None, str, float]:
            t_start = perf_counter()
            if face_tracker is None:
                return None, "unavailable", 0.0
            if not valid:
                return None, "invalid_frame", (perf_counter() - t_start) * 1000
            obs = face_tracker.observe_landmarks(frame, timestamp_ms)
            return obs, face_tracker.status, (perf_counter() - t_start) * 1000

        def _run_pose() -> tuple[UpperBodyLandmarks | None, str, float]:
            t_start = perf_counter()
            if body_tracker is None:
                return None, "unavailable", 0.0
            if not valid:
                return None, "invalid_frame", (perf_counter() - t_start) * 1000
            if stagger_skip:
                return None, body_tracker.status, (perf_counter() - t_start) * 1000
            obs = body_tracker.observe(frame, timestamp_ms)
            return obs, body_tracker.status, (perf_counter() - t_start) * 1000

        face_fut = self._pool.submit(_run_face) if (self._pool is not None and face_due) else None
        pose_fut = self._pool.submit(_run_pose) if (self._pool is not None and pose_due and not stagger_skip) else None

        try:
            t0 = perf_counter()
            hands = self.hand_detector.detect(frame, timestamp_ms=timestamp_ms) if valid else ()
            hand_ms = (perf_counter() - t0) * 1000
        finally:
            if face_fut is not None:
                raw_face, raw_face_status, face_ms = face_fut.result()
            else:
                raw_face, raw_face_status, face_ms = _run_face()
            if pose_fut is not None:
                raw_body, raw_body_status, pose_ms = pose_fut.result()
            else:
                raw_body, raw_body_status, pose_ms = _run_pose()

        face, face_status, face_held = self._stabilizer.stabilize_face(
            raw_face, raw_face_status, timestamp_ms, shape, valid=valid,
        )
        body, pose_status, pose_held = self._stabilizer.stabilize_body(
            raw_body, raw_body_status, timestamp_ms, shape, valid=valid,
        )
        return HolisticFrame(
            timestamp_ms=timestamp_ms,
            hands=hands,
            face=face,
            upper_body=body,
            face_status=face_status,
            pose_status=pose_status,
            face_held=face_held,
            pose_held=pose_held,
            hand_ms=hand_ms,
            face_ms=face_ms,
            pose_ms=pose_ms,
        )

    def reset_state(self) -> None:
        """Clear cached anchors and stabilizers between disconnected clips or mode resets."""
        self._stabilizer = AnchorStabilizer()
        self._first_ts = None
        if self.face_tracker is not None:
            self.face_tracker._shape = None
            self.face_tracker._face = None
            self.face_tracker.latest_landmarks = None
        if self.body_tracker is not None:
            self.body_tracker._shape = None
            self.body_tracker._latest = None

    def close(self) -> None:
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._stack.__exit__(*args)
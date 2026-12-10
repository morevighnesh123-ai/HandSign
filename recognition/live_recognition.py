"""Run the shared static recognizer on an active webcam session."""

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from threading import Event
from time import monotonic_ns, perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from camera.webcam import CameraError, Webcam
from config.settings import (
    CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH, HAND_MODEL_PATH, MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE, MIN_HAND_TRACKING_CONFIDENCE,
)
from dataset.media import OfflineFrame
from hand_features import FeatureExtractor
from hand_tracking.detector import HandDetector, HandTrackingError
from hand_tracking.landmarks import TrackedHand
from hand_tracking.visualization import draw_hands
from recognition.live_models import LiveVocabulary, classify_live_pose, load_alphabet_model, vocabulary_hand_counts
from recognition.pose_rejection import MIN_VOTE_MARGIN
from recognition.prediction import LiveFrameTrace, PoseDecision
from recognition.sign_events import (
    DEFAULT_STABILIZATION, LiveSignStabilizer, SignEvent, StabilizationOptions, frame_evidence_rejection,
)
from recognition.video_analysis import (
    MODEL_PATH, AnalysisError, FramePrediction, load_static_sign_model, observe_classified_frame,
)
from video_processing.frames import is_valid_frame
from video_processing.processor import FrameRate

ALPHABET_MODEL_PATH = MODEL_PATH.with_name("static_alphabet_v1")
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LiveCameraSettings:
    index: int = CAMERA_INDEX
    width: int = FRAME_WIDTH
    height: int = FRAME_HEIGHT
    hand_model: Path = HAND_MODEL_PATH
    min_detection: float = MIN_HAND_DETECTION_CONFIDENCE
    min_presence: float = MIN_HAND_PRESENCE_CONFIDENCE
    min_tracking: float = MIN_HAND_TRACKING_CONFIDENCE
    stabilization: StabilizationOptions = DEFAULT_STABILIZATION
    vocabulary: LiveVocabulary = LiveVocabulary.ALL
    diagnostics: bool = False


@dataclass(frozen=True, slots=True)
class LiveUpdate:
    image: NDArray[np.uint8] | None
    timestamp_ms: int
    detected_hands: int | None
    current_label: str | None
    accepted: SignEvent | None
    status: str
    fps: float
    processing_ms: float | None
    prediction: FramePrediction | None = None
    captured_at_ns: int | None = None
    current_model_score: float | None = None
    supported_labels: tuple[str, ...] | None = None
    model_warning: str | None = None

    @property
    def display_state(self) -> str:
        if self.current_label is None:
            return "blank"
        return "stable" if self.status == "stable" else "holding"


def _preview_image(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if frame.ndim == 2 or frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def _vote_fields(decision: PoseDecision | None) -> dict | None:
    if decision is None:
        return None
    label, scores = decision.vote.label, decision.vote.probabilities
    runner_up = max((candidate for candidate in scores if candidate != label), key=scores.__getitem__, default=None)
    return {"raw_label": label, "score": decision.score, "margin": decision.margin,
            "runner_up_label": runner_up, "runner_up_score": scores.get(runner_up), "rejection": decision.rejection}


def _log_frame(
    row: FramePrediction, trace: LiveFrameTrace, hands: tuple[TrackedHand, ...], *,
    gap_ms: int | None, error: AnalysisError | None,
    evidence_rejection: str | None, update: LiveUpdate | None = None,
    support: tuple[int, int, int] | None = None,
) -> None:
    detected = "unknown" if row.detected_hands is None else "yes" if row.detected_hands else "no"
    display_candidate = update.current_label if update is not None else None
    accepted = update.accepted if update is not None else None
    waiting = evidence_rejection is None and row.predicted_label != display_candidate
    _LOG.info("live_frame %s", json.dumps({
        "frame": row.frame_index,
        "time_ms": row.timestamp_ms,
        "frame_gap_ms": gap_ms,
        "hand_detected": detected,
        "detected_hands": row.detected_hands,
        "tracked_hands": [
            {"track_id": hand.track_id, "handedness": hand.observation.handedness,
             "handedness_confidence": hand.observation.handedness_confidence,
             "landmark_count": len(hand.observation.landmarks)}
            for hand in hands
        ],
        "feature_extraction": ("success" if trace.features_extracted else
                               "failure" if trace.stage == "feature_extraction" else "skipped"),
        "feature_vector": ("success" if trace.feature_count is not None else
                           "failure" if trace.stage == "feature_vector" else "skipped"),
        "feature_count": trace.feature_count,
        "feature_slot_track_ids": trace.feature_slot_track_ids,
        "failure_stage": (trace.stage or error.code) if error is not None else None,
        "error": error.message if error is not None else None,
        "legacy_vote": _vote_fields(trace.legacy),
        "alphabet_status": trace.alphabet_status,
        "alphabet_vote": _vote_fields(trace.alphabet),
        "alphabet_score_floor": trace.alphabet_score_floor,
        "routing_status": row.status,
        "routed_label": row.predicted_label,
        "routed_model": trace.routed_model,
        "rejection_reason": evidence_rejection or ("insufficient_stable_support" if waiting else None),
        "support": dict(zip(("frames", "ms", "span_ms"), support, strict=True)) if support is not None else None,
        "display_candidate": display_candidate,
        "display_state": update.display_state if update is not None else None,
        "accepted_event": asdict(accepted) if accepted is not None else None,
    }, separators=(",", ":")))


def run_live_camera(
    settings: LiveCameraSettings, stop: Event, publish: Callable[[LiveUpdate], None],
) -> None:
    """Process frames sequentially and hand each update to the caller."""
    if stop.is_set():
        return
    try:
        legacy = load_static_sign_model(MODEL_PATH)
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not load the eight-class model at {MODEL_PATH}. {error}") from error
    alphabet = warning = None
    if settings.vocabulary is not LiveVocabulary.NUMBERS:
        try:
            alphabet = load_alphabet_model(ALPHABET_MODEL_PATH)
        except (OSError, ValueError) as error:
            warning = f"Alphabet model unavailable at {ALPHABET_MODEL_PATH}. Using the eight-class model. {error}"

    if settings.diagnostics:
        _LOG.info("live_session %s", json.dumps({
            "camera_index": settings.index, "vocabulary": settings.vocabulary.value,
            "detector_mode": "VIDEO", "input_mirrored_by_app": False,
            "alphabet_loaded": alphabet is not None, "model_warning": warning,
            "minimum_vote_margin": MIN_VOTE_MARGIN, "stabilization": asdict(settings.stabilization),
        }, separators=(",", ":")))

    counts = vocabulary_hand_counts(settings.vocabulary, alphabet_ready=alphabet is not None)
    supported_labels = tuple(counts)
    classify = partial(classify_live_pose, legacy=legacy, alphabet=alphabet, vocabulary=settings.vocabulary,
                       minimum_score=settings.stabilization.min_model_score)
    camera = Webcam(settings.index, width=settings.width, height=settings.height)
    stabilizer = LiveSignStabilizer(settings.stabilization, hand_counts=counts)
    fps = FrameRate()
    origin_ms = monotonic_ns() // 1_000_000
    timestamp_ms = -1
    frame_index = failures = 0
    if stop.is_set():
        return
    with camera, HandDetector(
        settings.hand_model, min_detection_confidence=settings.min_detection,
        min_presence_confidence=settings.min_presence, min_tracking_confidence=settings.min_tracking,
    ) as detector:
        extractor = FeatureExtractor()
        while not stop.is_set():
            image = camera.read()
            if stop.is_set():
                break
            started = perf_counter()
            captured_at_ns = monotonic_ns()
            previous_ms = timestamp_ms
            timestamp_ms = max(timestamp_ms + 1, captured_at_ns // 1_000_000 - origin_ms)
            valid = is_valid_frame(image)
            failures = 0 if valid else failures + 1
            if failures >= 20:
                raise CameraError("The camera stopped providing frames. Check its connection and try Start Camera again.")
            trace = LiveFrameTrace() if settings.diagnostics else None
            prediction, hands, error = observe_classified_frame(
                OfflineFrame(image, frame_index, timestamp_ms, None, None, "monotonic"),
                detector, extractor, partial(classify, trace=trace) if trace is not None else classify, trace=trace,
            )
            gap_ms = timestamp_ms - previous_ms if previous_ms >= 0 else None
            if error is not None and error.fatal:
                if trace is not None:
                    _log_frame(prediction, trace, hands, gap_ms=gap_ms, error=error,
                               evidence_rejection=prediction.status)
                raise HandTrackingError(error.message)
            accepted = stabilizer.update(prediction)
            current = accepted or stabilizer.current_event
            label = current.label if current is not None else None
            status = prediction.status
            if status == "predicted" and prediction.predicted_label == label:
                status = "stable"
            rendered = _preview_image(image) if valid else None
            if rendered is not None:
                draw_hands(rendered, hands)
            finished = perf_counter()
            update = LiveUpdate(
                rendered, timestamp_ms, prediction.detected_hands, label, accepted,
                status, fps.update(finished) if valid else 0.0, (finished - started) * 1000 if valid else None,
                prediction, captured_at_ns, current.average_model_score if current is not None else None,
                supported_labels, warning,
            )
            publish(update)
            if trace is not None:
                rejection = frame_evidence_rejection(prediction, settings.stabilization, hand_counts=counts)
                support = (stabilizer.support_counts(prediction.predicted_label)
                           if rejection is None and prediction.predicted_label is not None else None)
                _log_frame(prediction, trace, hands, gap_ms=gap_ms, error=error, evidence_rejection=rejection,
                           update=update, support=support)
            frame_index += 1
            if failures:
                stop.wait(0.05)

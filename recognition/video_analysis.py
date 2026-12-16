"""Run the saved static recognizer over a local video's ordered frames."""

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import cv2

from config.paths import model_path
from config.settings import HAND_MODEL_PATH
from dataset.media import VIDEO_EXTENSIONS, MediaError, OfflineFrame, frame_stream
from hand_features import FeatureExtractor, FrameFeatures
from hand_tracking.detector import HandDetector, HandTrackingError
from hand_tracking.landmarks import TrackedHand
from recognition.classifier import StaticClassifier
from recognition.pose_rejection import rejection_reason
from recognition.prediction import LiveFrameTrace, PoseDecision
from recognition.sign_events import (
    DEFAULT_STABILIZATION, STATIC_SIGN_HAND_COUNTS, SignEvent, StabilizationOptions,
    UncertainInterval, stabilize_predictions,
)
from video_processing.frames import is_valid_frame

MODEL_PATH = model_path("trained", "static_signs")
_PROCESSED = {"predicted", "incompatible_hand_count", "no_hands", "unsupported_pose", "ambiguous_model_vote"}


class AnalysisCancelled(Exception):
    """Analysis stopped at the caller's request."""


@dataclass(frozen=True, slots=True)
class AnalysisProgress:
    decoded_frames: int
    processed_frames: int
    total_frames: int | None


@dataclass(frozen=True, slots=True)
class FramePrediction:
    frame_index: int
    timestamp_ms: int
    source_pts: int | None
    time_base: list[int] | None
    timestamp_source: str
    end_timestamp_ms: int | None
    detected_hands: int | None
    status: str
    predicted_label: str | None = None
    raw_model_label: str | None = None
    model_score: float | None = None
    model_margin: float | None = None


@dataclass(frozen=True, slots=True)
class AnalysisError:
    code: str
    message: str
    frame_index: int | None = None
    fatal: bool = False


@dataclass(frozen=True, slots=True)
class VideoAnalysis:
    video_path: str
    complete: bool
    duration_ms: int | None
    duration_source: str | None
    decoded_through_ms: int | None
    decoded_frames: int
    processed_frames: int
    frames_with_detected_hands: int
    frames_without_detected_hands: int
    predicted_frames: int
    frames: tuple[FramePrediction, ...]
    errors: tuple[AnalysisError, ...]
    events: tuple[SignEvent, ...] = ()
    recognized_sequence: tuple[str, ...] = ()
    uncertain_intervals: tuple[UncertainInterval, ...] = ()
    stabilization: StabilizationOptions = DEFAULT_STABILIZATION


def load_static_sign_model(path: Path) -> StaticClassifier:
    model = StaticClassifier.load(path)
    if set(model.classes) != STATIC_SIGN_HAND_COUNTS.keys() or model.hand_counts != (1, 2):
        raise ValueError("Saved model labels or supported hand counts disagree with the analysis policy.")
    return model


def observe_frame(
    frame: OfflineFrame, detector: HandDetector, extractor: FeatureExtractor, model: StaticClassifier,
) -> tuple[FramePrediction, tuple[TrackedHand, ...], AnalysisError | None]:
    """Apply the eight-class policy used for recorded video."""
    def classify(features: FrameFeatures) -> PoseDecision:
        vote = model.predict_frame(features)
        rejection, margin = rejection_reason(features, vote)
        return PoseDecision(vote, rejection, margin)

    return observe_classified_frame(frame, detector, extractor, classify)


def observe_classified_frame(
    frame: OfflineFrame, detector: HandDetector, extractor: FeatureExtractor,
    classify: Callable[[FrameFeatures], PoseDecision], *, trace: LiveFrameTrace | None = None,
) -> tuple[FramePrediction, tuple[TrackedHand, ...], AnalysisError | None]:
    """Extract features once, apply the caller's pose policy, and retain tracks."""
    timing = frame.timestamp_metadata() | {"end_timestamp_ms": frame.end_timestamp_ms}
    if not is_valid_frame(frame.bgr):
        return (
            FramePrediction(**timing, detected_hands=None, status="invalid_frame"),
            (),
            AnalysisError("invalid_frame", "Decoded frame has no usable image.", frame.index),
        )
    try:
        hands = detector.detect(frame.bgr, timestamp_ms=frame.timestamp_ms)
    except (HandTrackingError, cv2.error) as error:
        return (
            FramePrediction(**timing, detected_hands=None, status="detector_error"),
            (),
            AnalysisError("detector_error", str(error), frame.index, fatal=True),
        )
    count = len(hands)
    height, width = frame.bgr.shape[:2]
    if count == 0:
        return FramePrediction(**timing, detected_hands=0, status="no_hands"), (), None
    try:
        if trace is not None:
            trace.stage = "feature_extraction"
        features = extractor.extract(
            hands, frame_width=width, frame_height=height, timestamp_ms=frame.timestamp_ms,
        )
        if trace is not None:
            trace.features_extracted = True
        decision = classify(features)
    except ValueError as error:
        return (
            FramePrediction(**timing, detected_hands=count, status="unusable_features"),
            hands,
            AnalysisError("unusable_features", str(error), frame.index),
        )
    label = decision.vote.label
    return FramePrediction(
        **timing,
        detected_hands=count,
        status=decision.rejection or "predicted",
        predicted_label=label if decision.rejection is None else None,
        raw_model_label=label,
        model_score=decision.score,
        model_margin=decision.margin,
    ), hands, None


def analyze_video(
    path: str | Path, *,
    stabilization: StabilizationOptions = DEFAULT_STABILIZATION,
    on_progress: Callable[[AnalysisProgress], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> VideoAnalysis:
    """Retain predictions and group stable events while discarding decoded images."""
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found or is not a file: {source}.")
    if source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension: {source.suffix or '(none)'}.")

    records: list[FramePrediction] = []
    errors: list[AnalysisError] = []
    total_frames = None
    processed_frames = 0
    last_update = float("-inf")

    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise AnalysisCancelled()

    def publish_progress() -> None:
        if on_progress is not None:
            known_total = total_frames if total_frames is not None and len(records) <= total_frames else None
            on_progress(AnalysisProgress(len(records), processed_frames, known_total))

    def set_total(count: int | None) -> None:
        nonlocal total_frames
        total_frames = count
        publish_progress()

    check_cancelled()
    try:
        model = load_static_sign_model(MODEL_PATH)
    except (OSError, ValueError) as error:
        errors.append(AnalysisError("model_load_error", str(error), fatal=True))
    else:
        try:
            check_cancelled()
            extractor = FeatureExtractor()
            stream = frame_stream(source, on_frame_count=set_total) if on_progress is not None else frame_stream(source)
            with closing(stream) as frames, HandDetector(HAND_MODEL_PATH) as detector:
                for frame in frames:
                    check_cancelled()
                    prediction, _, error = observe_frame(frame, detector, extractor, model)
                    records.append(prediction)
                    processed_frames += prediction.status in _PROCESSED
                    if on_progress is not None and (now := monotonic()) - last_update >= 0.1:
                        publish_progress()
                        last_update = now
                    if error is not None:
                        errors.append(error)
                        if error.fatal:
                            break
                if not records:
                    raise MediaError("corrupt_video", "Video has no decodable frames.")
        except MediaError as error:
            errors.append(AnalysisError(error.reason, str(error), fatal=True))
        except HandTrackingError as error:
            errors.append(AnalysisError("detector_error", str(error), fatal=True))

    check_cancelled()
    publish_progress()
    complete = not any(error.fatal for error in errors)
    last = records[-1] if records else None
    decoded_through = (last.end_timestamp_ms or last.timestamp_ms) if last else None
    duration_source = None
    if complete and last is not None:
        duration_source = "last_frame_end" if last.end_timestamp_ms is not None else "last_frame_start_lower_bound"
    events, uncertain_intervals = stabilize_predictions(records, stabilization)
    check_cancelled()
    return VideoAnalysis(
        video_path=str(source),
        complete=complete,
        duration_ms=decoded_through if complete else None,
        duration_source=duration_source,
        decoded_through_ms=decoded_through,
        decoded_frames=len(records),
        processed_frames=processed_frames,
        frames_with_detected_hands=sum(bool(row.detected_hands) for row in records),
        frames_without_detected_hands=sum(row.detected_hands == 0 for row in records),
        predicted_frames=sum(row.predicted_label is not None for row in records),
        frames=tuple(records),
        errors=tuple(errors),
        events=events,
        recognized_sequence=tuple(event.label for event in events),
        uncertain_intervals=uncertain_intervals,
        stabilization=stabilization,
    )

"""Select one frame per local recording and validate it with the saved static model."""

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2

from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from dataset.media import VIDEO_EXTENSIONS, OfflineFrame
from hand_features import FeatureExtractor
from hand_tracking.detector import HandDetector, HandTrackingError
from recognition.classifier import StaticClassifier
from recognition.pose_rejection import rejection_reason
from recognition.sign_events import DEFAULT_STABILIZATION
from video_processing.frames import is_valid_frame

PROJECT = Path(__file__).resolve().parents[1]
MODEL = PROJECT / "model/trained/static_signs"
DEFAULT_INPUT = PROJECT.parent / "HandSign-Rehearsal/media"
DEFAULT_OUTPUT = PROJECT / "data/results/webcam_validation"
NEUTRAL = "neutral"
_RECORDING_NAME = re.compile(r"(P[1-9][0-9]*)_(.+)_([0-9]+)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Recording:
    path: Path
    participant_id: str | None = None
    label: str | None = None
    take_number: int | None = None
    metadata_source: str | None = None
    issue: str | None = None
    recorded_sha256: str | None = None


def load_legacy_map(path: Path) -> dict:
    """Read explicit owner labels keyed by the original media checksum."""
    entries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, dict):
        raise ValueError("The legacy map must be an object keyed by media SHA-256.")
    for digest, entry in entries.items():
        if (not re.fullmatch(r"[a-f0-9]{64}", digest) or not isinstance(entry, dict)
                or not isinstance(entry.get("participant_id"), str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", entry["participant_id"])
                or not isinstance(entry.get("label"), str) or not entry["label"].strip()):
            raise ValueError(f"Invalid legacy mapping entry for {digest}.")
    return entries


def discover_recordings(folder: Path, classes: tuple[str, ...], legacy: dict | None = None) -> list[Recording]:
    valid_labels = {label.casefold(): label for label in (*classes, NEUTRAL)}
    recordings = []
    for path in sorted(folder.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        match = _RECORDING_NAME.fullmatch(path.stem)
        digest = None
        if match:
            participant, raw_label, take = match.groups()
            participant, take, source = participant.upper(), int(take), "filename"
        elif legacy and (digest := file_digest(path)) in legacy:
            entry = legacy[digest]
            participant, raw_label, take = entry["participant_id"], entry["label"], None
            source = "legacy_map"
        else:
            recordings.append(Recording(path, issue="Filename must look like P1_digit1_01.mp4."))
            continue

        digit = re.fullmatch(r"digit([0-9])", raw_label.casefold())
        label = valid_labels.get(digit[1] if digit else raw_label.casefold())
        issue = None
        if label is None:
            issue = f"{raw_label} is outside the saved static vocabulary."
        elif take == 0:
            issue = "Take number must be positive."
        recordings.append(Recording(path, participant, label or raw_label, take, source, issue, digest))
    return recordings


@dataclass(frozen=True, slots=True)
class FrameResult:
    frame: dict
    outcome: str
    detected_hands: int | None = None
    usable_hands: int | None = None
    predicted_label: str | None = None
    probabilities: dict[str, float] | None = None
    match: bool | None = None
    false_positive: bool | None = None
    detail: str | None = None
    raw_model_label: str | None = None


def check_frame(frame: OfflineFrame, label: str, model: StaticClassifier) -> FrameResult:
    """Classify the original selected image independently of browse order."""
    timestamp = frame.timestamp_metadata()
    if not is_valid_frame(frame.bgr):
        return FrameResult(timestamp, "invalid_frame", detail="The selected frame has no decodable image.")
    try:
        with HandDetector(HAND_MODEL_PATH) as detector:
            hands = detector.detect(frame.bgr, timestamp_ms=frame.timestamp_ms)
    except HandTrackingError as error:
        return FrameResult(timestamp, "detector_error", detail=str(error))
    if not hands:
        return FrameResult(
            timestamp, "neutral_no_prediction" if label == NEUTRAL else "no_hand",
            detected_hands=0, usable_hands=0, match=False if label != NEUTRAL else None,
            false_positive=False if label == NEUTRAL else None,
        )
    height, width = frame.bgr.shape[:2]
    features = FeatureExtractor().extract(
        hands, frame_width=width, frame_height=height, timestamp_ms=frame.timestamp_ms,
    )
    usable = sum(hand.orientation is not None for hand in features.hands)
    try:
        prediction = model.predict_frame(features)
    except ValueError as error:
        return FrameResult(timestamp, "unusable_features", len(hands), usable, detail=str(error))
    rejection, _ = rejection_reason(features, prediction)
    if rejection is None and prediction.probabilities[prediction.label] < DEFAULT_STABILIZATION.min_model_score:
        rejection = "low_model_score"
    if rejection is not None:
        return FrameResult(
            timestamp, "neutral_no_prediction" if label == NEUTRAL else "no_prediction", len(hands), usable,
            probabilities=prediction.probabilities, match=False if label != NEUTRAL else None,
            false_positive=False if label == NEUTRAL else None, detail=rejection.replace("_", " "),
            raw_model_label=prediction.label,
        )
    if label == NEUTRAL:
        return FrameResult(timestamp, "false_positive", len(hands), usable, prediction.label,
                           prediction.probabilities, false_positive=True, raw_model_label=prediction.label)
    matches = prediction.label == label
    return FrameResult(timestamp, "match" if matches else "mismatch", len(hands), usable, prediction.label,
                       prediction.probabilities, match=matches, raw_model_label=prediction.label)


class ValidationRun:
    """Checkpoint one user-selected frame per recording in a separate run."""

    def __init__(self, output: Path, recordings: list[Recording], model_sha256: str) -> None:
        self.recordings = recordings
        self.model_sha256 = model_sha256
        self.results: dict[Path, tuple[str, FrameResult]] = {}
        self.errors: dict[Path, str] = {}
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        folder = output / f"{stamp}-{uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        self.path = folder / "validation.json"
        self._write()

    def select(self, recording: Recording, frame: OfflineFrame, model: StaticClassifier,
               opened_sha256: str) -> FrameResult:
        if recording.path in self.results or recording.issue is not None or recording.label is None:
            raise ValueError("This recording is ineligible or already has a selected frame.")
        digest = file_digest(recording.path)
        if digest != opened_sha256 or (recording.recorded_sha256 and digest != recording.recorded_sha256):
            raise ValueError("Video changed since it was opened or no longer matches the legacy map.")
        if any(previous == digest for previous, _ in self.results.values()):
            raise ValueError("These video bytes already have a selected frame in this run.")
        result = check_frame(frame, recording.label, model)
        if file_digest(recording.path) != digest:
            raise ValueError("Video changed during frame validation.")
        self.results[recording.path] = digest, result
        self.errors.pop(recording.path, None)
        self._write()
        return result

    def video_error(self, recording: Recording, detail: str) -> None:
        self.errors[recording.path] = detail
        self._write()

    def _write(self) -> None:
        groups: dict[str, Counter] = {}
        rows = []
        for recording in self.recordings:
            digest, result = self.results.get(recording.path, (None, None))
            error = self.errors.get(recording.path)
            if result is not None:
                status = result.outcome
            elif error is not None:
                status = "video_error"
            else:
                status = "preview_only" if recording.issue else "pending"
            if recording.participant_id is not None:
                groups.setdefault(recording.participant_id, Counter())[status] += 1
            rows.append({
                "file": recording.path.name, "participant_id": recording.participant_id,
                "actual_label": recording.label, "take_number": recording.take_number,
                "metadata_source": recording.metadata_source, "preview_only_reason": recording.issue,
                "media_sha256": digest, "status": status, "video_error": error,
                "selection": asdict(result) if result is not None else None,
            })
        report = {
            "schema_version": 1, "model_sha256": self.model_sha256,
            "recording_count": len(rows), "selected_count": len(self.results),
            "outcomes": dict(Counter(row["status"] for row in rows)),
            "by_participant": groups, "recordings": rows,
        }
        temporary = self.path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Folder containing the videos.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Root folder for new validation runs.")
    parser.add_argument("--legacy-map", type=Path, help="Optional checksum-keyed mapping for older filenames.")
    parser.add_argument("--list", action="store_true", help="List recordings and their eligibility without opening a window.")
    args = parser.parse_args(argv)
    try:
        model = StaticClassifier.load(MODEL)
        legacy = load_legacy_map(args.legacy_map) if args.legacy_map else None
        source, output = args.input.resolve(), args.output.resolve()
        recordings = discover_recordings(source, model.classes, legacy)
        if not recordings:
            raise ValueError(f"No supported video files were found in {source}.")
        if args.list:
            for recording in recordings:
                info = recording.issue or f"{recording.participant_id} / {recording.label}"
                if recording.take_number is not None and recording.issue is None:
                    info += f" / take {recording.take_number:02d}"
                print(f"{recording.path.name}: {info}")
            print(f"{len(recordings)} videos, {sum(recording.issue is None for recording in recordings)} eligible.")
            return 0
        if output.is_relative_to(source) or output.is_relative_to(MODEL.resolve()):
            raise ValueError("Choose an output folder outside the source videos and saved model.")
        from recognition.validation_preview import review_videos

        run = ValidationRun(output, recordings, file_digest(MODEL / "model.json"))
        print(f"Results: {run.path}", flush=True)
        review_videos(recordings, model, run)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Process licensed local media without using the webcam preview."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np

from dataset.exports import FeatureSlots, export_schema, feature_row, finite_values, save_sequence, static_writer
from dataset.manifest import Sample, file_digest
from dataset.media import MediaError, OfflineFrame, VIDEO_EXTENSIONS, frame_stream, sampled_frames
from dataset.splitting import Fingerprint, split_samples
from hand_features import FeatureExtractor, FrameFeatures
from hand_tracking.detector import HandDetector, HandTrackingError
from utils.artifacts import staged_output


@dataclass(slots=True)
class Quality:
    decoded_frames: int = 0
    sampled_frames: int = 0
    empty_frames: int = 0
    no_hand_frames: int = 0
    hand_count_mismatches: int = 0
    invalid_feature_frames: int = 0
    usable_frames: int = 0
    duration_ms: int = 0

    @property
    def hand_coverage(self) -> float:
        return self.usable_frames / self.sampled_frames if self.sampled_frames else 0.0

    @property
    def any_hand_coverage(self) -> float:
        return 1.0 - self.no_hand_frames / self.sampled_frames if self.sampled_frames else 0.0


def _json_line(stream: TextIO, data: dict) -> None:
    stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _hash_image(image: np.ndarray) -> int:
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    coefficients = cv2.dct(gray)[:8, :8].ravel()
    selected = coefficients > np.median(coefficients[1:])
    selected[0] = False
    return int.from_bytes(np.packbits(selected).tobytes(), "big")


def _landmarks(frame: OfflineFrame, features: FrameFeatures, slots: tuple, usable: bool) -> dict:
    return frame.timestamp_metadata() | {
        "frame_size": features.frame_size,
        "has_image": frame.bgr is not None,
        "usable": usable,
        "slots": [
            None if hand is None else {
                "track_id": hand.hand_id,
                "handedness": hand.handedness,
                "handedness_confidence": hand.source.observation.handedness_confidence,
                "landmarks": [[point.id, point.x, point.y, point.z]
                              for point in hand.source.observation.landmarks],
            }
            for hand in slots
        ],
    }


def _observe(
    source: Path, sample: Sample, quality: Quality, model_path: Path, detector_factory, sample_ms: int,
    landmarks: TextIO, dynamic: bool,
) -> tuple[list[list], list[int], list[tuple[bool, bool]], list[bool], list[tuple[int, int]], dict | None]:
    features = FeatureExtractor()
    tracker_slots = FeatureSlots()
    rows, timestamps, hand_present, usable_frames, hashes = [], [], [], [], []
    static_frames = []
    dimensions = (0, 0)
    with detector_factory(model_path) as detector:
        for frame in sampled_frames(frame_stream(source), sample_ms):
            quality.decoded_frames = frame.index + 1
            quality.sampled_frames += 1
            quality.duration_ms = frame.timestamp_ms
            if frame.bgr is None:
                quality.empty_frames += 1
            else:
                height, width = frame.bgr.shape[:2]
                dimensions = (width, height)
            hands = detector.detect(frame.bgr, timestamp_ms=frame.timestamp_ms)
            if not hands:
                quality.no_hand_frames += 1
            if sample.expected_hands is not None and len(hands) != sample.expected_hands:
                quality.hand_count_mismatches += 1
            if all(dimensions):
                result = features.extract(
                    hands, frame_width=dimensions[0], frame_height=dimensions[1],
                    timestamp_ms=frame.timestamp_ms,
                )
            else:
                result = FrameFeatures(frame.timestamp_ms, dimensions, (), None)
            slots = tracker_slots.assign(result)
            row = feature_row(slots, result.relationship, dynamic=dynamic)
            if not finite_values(row):
                quality.invalid_feature_frames += 1
                raise MediaError("invalid_features", "A feature is nonfinite or exceeds float32 bounds.")
            usable = (
                bool(result.hands)
                and (sample.expected_hands is None or len(result.hands) == sample.expected_hands)
                and all(hand.orientation is not None for hand in result.hands)
            )
            if usable:
                quality.usable_frames += 1
            if dynamic:
                _json_line(landmarks, _landmarks(frame, result, slots, usable))
                rows.append(row)
                timestamps.append(frame.timestamp_ms)
                hand_present.append(tuple(hand is not None for hand in slots))
                usable_frames.append(usable)
                if frame.bgr is not None:
                    hashes.append((frame.timestamp_ms, _hash_image(frame.bgr)))
            elif usable:
                static_frames.append((
                    frame.timestamp_ms, row, _landmarks(frame, result, slots, usable), _hash_image(frame.bgr),
                ))
    selected = None
    if static_frames:
        selected_time, row, selected, image_hash = min(
            static_frames, key=lambda record: abs(2 * record[0] - quality.duration_ms),
        )
        _json_line(landmarks, selected)
        rows.append(row)
        timestamps.append(selected_time)
        hashes.append((selected_time, image_hash))
    return rows, timestamps, hand_present, usable_frames, hashes, selected


def _fingerprint(hashes: list[tuple[int, int]], duration_ms: int, dynamic: bool) -> Fingerprint | None:
    if not dynamic and hashes:
        return Fingerprint((hashes[0][1],), 0)
    if len(hashes) < 5:
        return None
    observed = tuple(
        min(hashes, key=lambda row: abs(4 * row[0] - step * duration_ms))[1]
        for step in range(5)
    )
    return Fingerprint(observed, duration_ms)


def _preprocess_sample(
    sample: Sample, raw: Path, output: Path, model_path: Path, detector_factory, writer,
    sample_ms: int, min_coverage: float, duplicate_of: str | None, conflicting: bool,
) -> tuple[dict, Fingerprint | None]:
    dynamic = sample.kind == "dynamic"
    quality = Quality()
    landmark_path = output / "landmarks" / f"{sample.sample_id}.jsonl"
    result = asdict(sample) | {
        "status": "rejected", "processing_reason": None, "sequence_length": 0,
        "timestamp_source": None, "selected_timestamp": None, "decoded_file": False,
        "duplicate_of": duplicate_of,
    }
    fingerprint = None
    try:
        source = sample.resolve_media(raw)
        if not source.is_file() or file_digest(source) != sample.sha256:
            raise MediaError("raw_integrity", "Media is missing or its SHA-256 has changed.")
        if sample.label is None:
            raise MediaError("missing_label", "The source has no verified label field.")
        if conflicting:
            raise MediaError("conflicting_label", "The same media bytes have conflicting labels.")
        if duplicate_of is not None:
            raise MediaError("exact_duplicate", f"Duplicate of {duplicate_of}.")
        if dynamic and source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise MediaError("unsupported_media", "Dynamic samples require video.")
        result["decoded_file"] = True
        with landmark_path.open("w", encoding="utf-8") as landmarks:
            rows, times, presence, usable, hashes, selected = _observe(
                source, sample, quality, model_path, detector_factory, sample_ms, landmarks, dynamic,
            )
        result["sequence_length"] = len(rows)
        result["timestamp_source"] = "media_pts" if source.suffix.lower() in VIDEO_EXTENSIONS else "still_image"
        fingerprint = _fingerprint(hashes, quality.duration_ms, dynamic)
        if not quality.usable_frames:
            raise MediaError("missing_or_unreliable_hands", "No frame met the hand quality criteria.")
        if dynamic and (len(rows) < 2 or quality.usable_frames < 2 or quality.hand_coverage < min_coverage):
            raise MediaError("low_hand_coverage", "Dynamic clip did not meet the minimum coverage or frame count.")
        if dynamic:
            save_sequence(output / "dynamic" / f"{sample.sample_id}.npz", rows, times, presence, usable)
        else:
            writer.writerow((sample.sample_id, times[0], *rows[0]))
            result["selected_timestamp"] = {
                key: selected[key] for key in ("frame_index", "timestamp_ms", "source_pts", "time_base")
            }
        result["status"] = "accepted"
        result["landmarks"] = landmark_path.relative_to(output).as_posix()
        if fingerprint is not None:
            result["fingerprint"] = {
                "hashes": [f"{value:016x}" for value in fingerprint.hashes],
                "duration_ms": fingerprint.duration_ms,
            }
    except MediaError as error:
        result["processing_reason"] = error.reason
        result["detail"] = str(error)
        landmark_path.unlink(missing_ok=True)
    result["quality"] = asdict(quality) | {
        "hand_coverage": quality.hand_coverage, "any_hand_coverage": quality.any_hand_coverage,
    }
    return result, fingerprint


def _validation(rows: list[dict], split: dict) -> dict:
    accepted = [row for row in rows if row["status"] == "accepted"]
    reasons = Counter(row["processing_reason"] for row in rows if row["status"] == "rejected")
    frame_counts = {}
    for kind in ("static", "dynamic"):
        quality = [row["quality"] for row in rows if row["kind"] == kind]
        frame_counts[kind] = {
            metric: sum(row[metric] for row in quality)
            for metric in ("decoded_frames", "sampled_frames", "empty_frames", "no_hand_frames",
                           "hand_count_mismatches", "invalid_feature_frames", "usable_frames")
        }
    return {
        "total_samples": len(rows),
        "files_processed": sum(row["decoded_file"] for row in rows),
        "accepted": len(accepted),
        "rejected": len(rows) - len(accepted),
        "classes": sorted({row["label"] for row in accepted}),
        "samples_per_class": dict(sorted(Counter(row["label"] for row in accepted).items())),
        "available_by_source_kind_and_label": dict(sorted(Counter(
            f"{row['dataset']}/{row['kind']}/{row['label']}" for row in rows if row["label"] is not None
        ).items())),
        "accepted_by_source_kind_and_label": dict(sorted(Counter(
            f"{row['dataset']}/{row['kind']}/{row['label']}" for row in accepted
        ).items())),
        "samples_per_signer": dict(sorted(Counter(row["signer_id"] or "unknown" for row in rows).items())),
        "verified_signer_samples": sum(row["signer_id"] is not None for row in rows),
        "missing_labels": sum(row["label"] is None for row in rows),
        "missing_signer_ids": sum(row["signer_id"] is None for row in rows),
        "rejection_reasons": dict(sorted(reasons.items())),
        "corrupt_videos": reasons["corrupt_video"],
        "corrupt_images": reasons["corrupt_image"],
        "unusable_timestamp_files": reasons["unusable_timestamps"],
        "exact_duplicate_samples": sum(row["duplicate_of"] is not None for row in rows),
        "near_duplicate_pairs": split["near_duplicate_pairs"],
        "empty_frames": sum(row["quality"]["empty_frames"] for row in rows),
        "no_hand_frames": sum(row["quality"]["no_hand_frames"] for row in rows),
        "invalid_feature_frames": sum(row["quality"]["invalid_feature_frames"] for row in rows),
        "frame_counts_by_kind": frame_counts,
        "dynamic_sequence_lengths": {
            row["sample_id"]: row["sequence_length"] for row in accepted if row["kind"] == "dynamic"
        },
        "hand_detection_coverage": {
            row["sample_id"]: row["quality"]["any_hand_coverage"] for row in rows if row["decoded_file"]
        },
        "usable_hand_coverage": {
            row["sample_id"]: row["quality"]["hand_coverage"] for row in rows if row["decoded_file"]
        },
        "split_status": split["status"],
        "split_counts": {name: len(ids) for name, ids in split["partitions"].items()},
        "unassigned_accepted": len(split["unassigned"]),
    }


def _json_file(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def preprocess(
    samples: list[Sample], raw: Path, output: Path, model_path: Path, *,
    sample_ms: int = 0, min_coverage: float = 0.25, seed: int = 52,
    detector_factory=HandDetector, assign_splits: bool = True,
) -> dict:
    if not samples or len({sample.sample_id for sample in samples}) != len(samples):
        raise ValueError("Provide a nonempty manifest with unique sample IDs.")
    if sample_ms < 0 or not 0 <= min_coverage <= 1:
        raise ValueError("Sampling interval must be nonnegative and coverage must be between 0 and 1.")
    if output.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Processed output must be outside the raw dataset directory.")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    if not model_path.is_file():
        raise HandTrackingError(f"Hand model not found: {model_path}.")
    claims: dict[str, set[str]] = {}
    for sample in samples:
        if sample.label is not None:
            claims.setdefault(sample.sha256, set()).add(sample.label)
    with staged_output(output) as run:
        for name in ("landmarks", "static", "dynamic", "manifests", "reports"):
            (run / name).mkdir(parents=True)
        rows, fingerprints, canonical = [], {}, {}
        with (run / "static" / "features.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = static_writer(stream)
            for sample in sorted(samples, key=lambda entry: entry.sample_id):
                key = (sample.kind, sample.sha256)
                result, fingerprint = _preprocess_sample(
                    sample, raw, run, model_path, detector_factory, writer, sample_ms, min_coverage,
                    canonical.get(key), len(claims.get(sample.sha256, ())) > 1,
                )
                rows.append(result)
                if result["status"] == "accepted":
                    canonical[key] = sample.sample_id
                if fingerprint is not None:
                    fingerprints[sample.sample_id] = fingerprint
        split = split_samples(samples, set(canonical.values()), fingerprints, seed=seed, assign=assign_splits)
        assignments = {sample_id: name for name, ids in split["partitions"].items() for sample_id in ids}
        for row in rows:
            row["split"] = assignments.get(row["sample_id"])
            row["split_reason"] = split["unassigned"].get(row["sample_id"])
        with (run / "manifests" / "samples.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                _json_line(stream, row)
        _json_file(run / "manifests" / "splits.json", split)
        _json_file(run / "manifests" / "schema.json", export_schema() | {
            "model_sha256": file_digest(model_path), "mediapipe_version": version("mediapipe"),
            "pyav_version": version("av"), "sample_interval_ms": sample_ms, "min_coverage": min_coverage,
        })
        report = _validation(rows, split)
        _json_file(run / "reports" / "validation.json", report)
    return report

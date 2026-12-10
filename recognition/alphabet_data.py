"""Read pinned RealSign partitions and cache still-image landmarks and static features."""

import csv
import hashlib
import io
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from string import ascii_uppercase
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from dataset.manifest import file_digest
from dataset.media import MediaError, decode_image
from dataset.realsign_manifest import DEFAULT_INVESTIGATION
from hand_features import FeatureExtractor
from hand_tracking.detector import HandDetector
from recognition.static_features import TWO_HAND_COLUMNS, frame_features
from utils.artifacts import staged_output

CLASSES = tuple(ascii_uppercase)
HAND_COUNTS = (1, 2)
PARTITIONS = ("training", "validation", "testing")
DEFAULT_DATASET = Path("dataset/processed/realsign_alphabet_v1")
DEFAULT_ARCHIVE = Path("dataset/raw/online/other/realsign/Dataset.zip")
DEFAULT_CACHE = Path("dataset/processed/realsign_alphabet_v1_features")
_MEMBER = re.compile(r"(Training|Validation|Testing)/([A-Z])/[^/\\:\x00-\x1f]+\.jpg")
_SHA256 = re.compile("[a-f0-9]{64}")
_CACHE_VERSION = 1


@dataclass(frozen=True, slots=True)
class ArchiveSample:
    archive_member: str
    label: str
    publisher_split: str
    sha256: str
    size_bytes: int
    manual_review_status: str


@dataclass(frozen=True, slots=True)
class RealSignData:
    version: str
    partitions: dict[str, tuple[ArchiveSample, ...]]
    input_sha256: dict[str, str]
    archive: Path
    archive_sha256: str
    publisher: dict


@dataclass(frozen=True, slots=True)
class ImageFeatures:
    status: str
    hand_count: int = 0
    geometry: tuple[float, ...] = ()
    landmarks: tuple[tuple[tuple[float, float, float], ...], ...] = ()


@dataclass(frozen=True, slots=True)
class FeaturePartition:
    samples: tuple[ArchiveSample, ...]
    geometry: np.ndarray
    hands: np.ndarray
    statuses: np.ndarray

    @property
    def usable(self) -> np.ndarray:
        return self.statuses == "ok"

    @property
    def labels(self) -> np.ndarray:
        return np.array([sample.label for sample in self.samples])

    def coverage(self) -> dict:
        by_class = {label: Counter() for label in CLASSES}
        for sample, status, count in zip(self.samples, self.statuses, self.hands, strict=True):
            row = by_class[sample.label]
            row["input"] += 1
            row[str(status)] += 1
            if status == "ok":
                row["one_hand" if count == 1 else "two_hands"] += 1
        return {
            "input_images": len(self.samples),
            "usable_images": int(self.usable.sum()),
            "status_counts": dict(sorted(Counter(self.statuses.tolist()).items())),
            "usable_hand_counts": {str(n): int(np.count_nonzero(self.usable & (self.hands == n))) for n in HAND_COUNTS},
            "per_class": {label: dict(counts) for label, counts in by_class.items()},
        }


def load_realsign(directory: Path, archive: Path, investigation: Path = DEFAULT_INVESTIGATION) -> RealSignData:
    """Validate fixed partition manifests without decoding any image."""
    summary_bytes = (directory / "split_summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    input_hashes = {"split_summary.json": hashlib.sha256(summary_bytes).hexdigest()}
    hashes, paths = set(), set()
    partitions = {}
    class_counts = {label: {} for label in CLASSES}
    split_counts = {}
    for partition in PARTITIONS:
        filename = f"{partition}.csv"
        payload = (directory / filename).read_bytes()
        input_hashes[filename] = hashlib.sha256(payload).hexdigest()
        samples = []
        with io.StringIO(payload.decode("utf-8-sig"), newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            required = {"archive_member", "label", "publisher_split", "sha256", "bytes", "manual_review_status"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing provenance columns in {filename}.")
            for row in reader:
                path, label, split, digest, size, review = (
                    row[key] for key in ("archive_member", "label", "publisher_split", "sha256", "bytes",
                                         "manual_review_status")
                )
                match = _MEMBER.fullmatch(path or "")
                if (match is None or match.groups() != (split, label) or split != partition.title()
                        or not _SHA256.fullmatch(digest or "") or not (size or "").isascii()
                        or not size.isdecimal() or int(size) <= 0 or review not in {"Correct", "NotReviewed"}):
                    raise ValueError(f"Invalid RealSign provenance in {filename} at line {reader.line_num}.")
                if digest in hashes or path.casefold() in paths:
                    raise ValueError(f"Duplicate hash or archive member across partitions: {path}.")
                hashes.add(digest)
                paths.add(path.casefold())
                samples.append(ArchiveSample(path, label, split, digest, int(size), review))
        counts = Counter(sample.label for sample in samples)
        if set(counts) != set(CLASSES):
            raise ValueError(f"{filename} must include all 26 letters.")
        for label in CLASSES:
            class_counts[label][partition.title()] = counts[label]
        split_counts[partition.title()] = len(samples)
        partitions[partition] = tuple(samples)
    if (summary["class_counts"] != class_counts or summary["split_counts"] != split_counts
            or summary["total_candidates"] != len(hashes) or summary["unique_hashes"] != len(hashes)
            or summary["cross_split_hash_overlap"] != 0 or summary["signer_independent"] is not False):
        raise ValueError("The pinned partitions disagree with split_summary.json.")
    audit_bytes = investigation.read_bytes()
    audit = json.loads(audit_bytes)
    input_hashes["archive_investigation"] = hashlib.sha256(audit_bytes).hexdigest()
    archive_sha256 = file_digest(archive)
    if archive_sha256 != audit["archive"]["sha256"]:
        raise ValueError("The ZIP checksum differs from the RealSign archive investigation.")
    publisher = {key: audit["provenance"][key] for key in ("dataset", "publisher_url", "license")}
    return RealSignData(directory.name, partitions, input_hashes, archive, archive_sha256, publisher)


def read_sample(archive: ZipFile, sample: ArchiveSample) -> bytes:
    payload = archive.read(sample.archive_member)
    if len(payload) != sample.size_bytes or hashlib.sha256(payload).hexdigest() != sample.sha256:
        raise ValueError(f"Archive member does not match its manifest: {sample.archive_member}.")
    return payload


def extract_image(payload: bytes, detector: HandDetector) -> ImageFeatures:
    """Use the production landmarker and mixed-hand geometry without tracking between images."""
    try:
        image = decode_image(payload)
    except MediaError:
        return ImageFeatures("corrupt_image")
    hands = detector.detect(image)
    if not hands:
        return ImageFeatures("no_hand")
    landmarks = tuple(tuple((point.x, point.y, point.z) for point in hand.observation.landmarks) for hand in hands)
    height, width = image.shape[:2]
    frame = FeatureExtractor().extract(hands, frame_width=width, frame_height=height, timestamp_ms=0)
    try:
        geometry = frame_features(frame, HAND_COUNTS)
    except ValueError:
        return ImageFeatures("incomplete_geometry", len(hands), landmarks=landmarks)
    return ImageFeatures("ok", len(hands), geometry, landmarks)


def _extract_shard(archive_path: Path, detector_model: Path, samples: tuple[ArchiveSample, ...]):
    with ZipFile(archive_path) as archive, HandDetector(detector_model, static_images=True) as detector:
        for sample in samples:
            try:
                payload = read_sample(archive, sample)
            except KeyError:
                yield ImageFeatures("missing_member")
            except BadZipFile:
                yield ImageFeatures("corrupt_member")
            else:
                yield extract_image(payload, detector)


def extractor_identity(model: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    sources = (
        "recognition/alphabet_data.py", "recognition/static_features.py", "hand_tracking/detector.py",
        "hand_tracking/landmarks.py", "hand_features/extractor.py", "hand_features/geometry.py",
        "dataset/media.py", "dataset/exports.py",
    )
    return {
        "version": _CACHE_VERSION, "model_sha256": file_digest(model), "mode": "IMAGE",
        "mediapipe": version("mediapipe"), "opencv": cv2.__version__, "numpy": np.__version__,
        "schema": list(TWO_HAND_COLUMNS), "source_sha256": {name: file_digest(root / name) for name in sources},
    }


def load_features(data: RealSignData, partition: str, cache: Path, detector_model: Path, workers: int) -> FeaturePartition:
    samples = data.partitions[partition]
    if workers < 1:
        raise ValueError("The feature worker count must be positive.")
    source = {
        "partition_sha256": data.input_sha256[f"{partition}.csv"],
        "archive_sha256": data.archive_sha256, "extractor": extractor_identity(detector_model),
    }
    output = cache / partition
    arrays = output / "features.npz"
    if output.exists():
        metadata = json.loads((output / "cache.json").read_text(encoding="utf-8"))
        if metadata["source"] != source or metadata["features_sha256"] != file_digest(arrays):
            raise ValueError(f"Feature cache does not match the inputs: {output}. Choose a new --cache path.")
        with np.load(arrays, allow_pickle=False) as stored:
            geometry, hands, statuses = (stored[field] for field in ("geometry", "hands", "statuses"))
        if (geometry.shape != (len(samples), len(TWO_HAND_COLUMNS))
                or hands.shape != (len(samples),) or statuses.shape != (len(samples),)):
            raise ValueError(f"Invalid feature cache shape: {output}.")
        print(f"Reusing {partition} features ({len(samples):,} images).", flush=True)
        return FeaturePartition(samples, geometry, hands, statuses)

    geometry = np.zeros((len(samples), len(TWO_HAND_COLUMNS)), dtype=np.float32)
    hands = np.zeros(len(samples), dtype=np.uint8)
    landmarks = np.zeros((len(samples), 2, 21, 3), dtype=np.float32)
    statuses = np.empty(len(samples), dtype="<U24")
    worker_count = min(workers, len(samples))
    cv2.setNumThreads(1)
    print(f"Extracting {partition} landmarks from {len(samples):,} images.", flush=True)

    def fill_shard(start: int) -> None:
        for index, result in zip(range(start, len(samples), worker_count),
                                 _extract_shard(data.archive, detector_model, samples[start::worker_count]), strict=True):
            hands[index] = result.hand_count
            statuses[index] = result.status
            if result.landmarks:
                landmarks[index, :result.hand_count] = result.landmarks
            if result.geometry:
                geometry[index] = result.geometry

    with ThreadPoolExecutor(worker_count) as executor:
        list(executor.map(fill_shard, range(worker_count)))
    result = FeaturePartition(samples, geometry, hands, statuses)
    with staged_output(output) as staged:
        array_file = staged / arrays.name
        np.savez_compressed(array_file, geometry=geometry, hands=hands, statuses=statuses, landmarks=landmarks)
        columns = (*ArchiveSample.__dataclass_fields__, "status", "detected_hands")
        with (staged / "unusable.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for sample, status, count in zip(samples, statuses, hands, strict=True):
                if status != "ok":
                    writer.writerow(asdict(sample) | {"status": status, "detected_hands": count})
        metadata = {"source": source, "features_sha256": file_digest(array_file), "coverage": result.coverage()}
        (staged / "cache.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return result

"""Replay pinned RealSign landmarks through the saved alphabet forest."""

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix

from dataset.manifest import file_digest
from hand_features import FeatureExtractor
from hand_features.geometry import hand_position
from hand_tracking.landmarks import LANDMARK_COUNT, HandObservation, Landmark, TrackedHand
from recognition.alphabet_data import CLASSES, DEFAULT_CACHE, DEFAULT_DATASET, HAND_COUNTS
from recognition.classifier import StaticClassifier
from recognition.live_models import load_alphabet_model
from recognition.static_features import TWO_HAND_COLUMNS, frame_features

DEFAULT_MODEL = Path("model/trained/static_alphabet_v1")
# x points right and y points down. Positive quarter turns match np.rot90.
_TRANSFORMS = {
    "reflected_x": ((-1, 0), (0, 1)),
    "rotated_90_ccw": ((0, 1), (-1, 0)),
    "rotated_180": ((-1, 0), (0, -1)),
    "rotated_90_cw": ((0, -1), (1, 0)),
}
_ORIENTATIONS = ("original", *_TRANSFORMS)


@dataclass(frozen=True, slots=True)
class _Partition:
    labels: NDArray[np.str_]
    geometry: NDArray[np.float32]
    hands: NDArray[np.uint8]
    statuses: NDArray[np.str_]
    landmarks: NDArray[np.float32]


def _read_partition(manifest: Path, cache: Path, source: dict, cache_sha256: str) -> _Partition:
    arrays_path = cache / "features.npz"
    cache_info = json.loads((cache / "cache.json").read_text(encoding="utf-8"))
    if file_digest(manifest) != source["partition_sha256"]:
        raise ValueError(f"Partition manifest does not match the saved model: {manifest}.")
    if (cache_info["source"] != source or cache_info["features_sha256"] != cache_sha256
            or file_digest(arrays_path) != cache_sha256):
        raise ValueError(f"Feature cache does not match the saved model or evaluation: {cache}.")

    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        labels = np.asarray([row["label"] for row in csv.DictReader(stream)], dtype=str)
    with np.load(arrays_path, allow_pickle=False) as stored:
        geometry, hands, statuses, landmarks = (stored[key] for key in ("geometry", "hands", "statuses", "landmarks"))
    size = len(labels)
    if (geometry.shape != (size, len(TWO_HAND_COLUMNS)) or hands.shape != (size,)
            or statuses.shape != (size,) or landmarks.shape != (size, 2, LANDMARK_COUNT, 3)):
        raise ValueError(f"Feature cache arrays do not match the manifest and schema: {cache}.")
    usable = statuses == "ok"
    if (not usable.any() or not np.isin(labels, CLASSES).all() or not np.isin(hands[usable], HAND_COUNTS).all()
            or not np.array_equal(hands[usable] - 1, geometry[usable, -1])):
        raise ValueError(f"Feature cache has inconsistent labels or usable hand counts: {cache}.")
    return _Partition(labels, geometry, hands, statuses, landmarks)


def _observations(points: NDArray[np.float64]) -> tuple[TrackedHand, ...]:
    # The cache has coordinates in detector order and no handedness metadata.
    return tuple(TrackedHand(slot, HandObservation(tuple(
        Landmark(i, float(x), float(y), float(z)) for i, (x, y, z) in enumerate(hand)
    ), "Unknown", None)) for slot, hand in enumerate(points, 1))


def _first_slot(hands: tuple[TrackedHand, ...]) -> int:
    centers = tuple(hand_position(hand.observation) for hand in hands)
    if len(centers) == 2 and centers[0] == centers[1]:
        raise ValueError("Cannot pair cached landmarks with a source slot at tied palm centers.")
    return min(range(len(centers)), key=centers.__getitem__)


def _frame_size(points: NDArray[np.float64], geometry: NDArray[np.float32]) -> tuple[int, int]:
    """Recover the source height/width ratio from the first slot's normalized landmarks."""
    raw = points - points[0]
    pose = geometry[:3 * LANDMARK_COUNT].reshape(LANDMARK_COUNT, 3).astype(np.float64)
    # Wrist centering applies height/width to y alone. The unknown pose scale
    # cancels when comparing y and x/z norms between the two representations.
    denominator = np.linalg.norm(raw[:, 1]) * np.linalg.norm(pose[:, (0, 2)])
    if denominator == 0:
        raise ValueError("Cannot recover the frame aspect ratio from degenerate cached landmarks.")
    aspect = float(np.linalg.norm(pose[:, 1]) * np.linalg.norm(raw[:, (0, 2)]) / denominator)
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("Invalid reconstructed frame aspect ratio.")
    height, width = aspect.as_integer_ratio()
    return width, height


def _orient(
    points: NDArray[np.float64], size: tuple[int, int], name: str,
) -> tuple[NDArray[np.float64], tuple[int, int]]:
    axes = np.asarray(_TRANSFORMS[name])
    transformed = points.copy()
    transformed[..., :2] = (points[..., :2] - 0.5) @ axes.T + 0.5
    width, height = size
    if axes[0, 0] == 0:
        # MediaPipe depth is measured on the x scale. Keep its width units
        # consistent with the old geometry when the frame axes exchange.
        transformed[..., 2] *= width / height
        size = height, width
    return transformed, size


def _encode(hands: tuple[TrackedHand, ...], size: tuple[int, int]) -> NDArray[np.float32]:
    features = FeatureExtractor().extract(hands, frame_width=size[0], frame_height=size[1], timestamp_ms=0)
    return np.asarray(frame_features(features, HAND_COUNTS), dtype=np.float32)


def _variant_metrics(
    labels: NDArray[np.str_], truth: NDArray[np.str_], original: NDArray[np.str_],
    predicted: NDArray[np.str_], *, swaps: int,
) -> dict:
    changed = original != predicted
    correct = truth == predicted
    originally_correct = truth == original
    lost, gained = originally_correct & ~correct, ~originally_correct & correct

    def counts(rows: NDArray[np.bool_]) -> dict:
        return {
            "usable_rows": int(rows.sum()),
            "correct": int(correct[rows].sum()),
            "top_label_changes": int(changed[rows].sum()),
            "correct_to_wrong": int(lost[rows].sum()),
            "wrong_to_correct": int(gained[rows].sum()),
        }

    def accuracy(correct_count: int, total: int) -> float | None:
        return correct_count / total if total else None

    per_letter = {}
    for letter in CLASSES:
        summary = counts(truth == letter)
        total = int((labels == letter).sum())
        per_letter[letter] = summary | {
            "input_rows": total,
            "accuracy_usable": accuracy(summary["correct"], summary["usable_rows"]),
            "accuracy_all_rows": accuracy(summary["correct"], total),
        }
    return counts(np.ones(len(truth), dtype=bool)) | {
        "accuracy_usable": float(correct.mean()),
        "accuracy_all_rows": int(correct.sum()) / len(labels),
        "two_hand_slot_swaps": swaps,
        "confusion_matrix": confusion_matrix(truth, predicted, labels=CLASSES).tolist(),
        "prediction_transition_matrix": confusion_matrix(original, predicted, labels=CLASSES).tolist(),
        "per_letter": per_letter,
    }


def _replay(partition: _Partition, model: StaticClassifier) -> dict:
    predictions = {name: [] for name in _ORIENTATIONS}
    swaps = dict.fromkeys(_ORIENTATIONS, 0)
    max_error = 0.0
    usable = partition.statuses == "ok"
    for index in np.flatnonzero(usable):
        points = partition.landmarks[index, :partition.hands[index]].astype(np.float64)
        source_hands = _observations(points)
        source_slot = _first_slot(source_hands)
        cached = partition.geometry[index]
        size = _frame_size(points[source_slot], cached)
        rebuilt = _encode(source_hands, size)
        if not np.allclose(rebuilt, cached, rtol=1e-5, atol=2e-5):
            raise ValueError(f"Original geometry reconstruction differs at manifest row {index + 1}.")
        max_error = max(max_error, float(np.max(np.abs(rebuilt - cached))))
        original = model.predict(model.columns, cached).label
        if model.predict(model.columns, rebuilt).label != original:
            raise ValueError(f"Reconstructed original changes the top vote at manifest row {index + 1}.")
        predictions["original"].append(original)

        for name in _TRANSFORMS:
            transformed, dimensions = _orient(points, size, name)
            hands = _observations(transformed)
            swaps[name] += _first_slot(hands) != source_slot
            predictions[name].append(model.predict(model.columns, _encode(hands, dimensions)).label)

    truth = partition.labels[usable]
    original = np.asarray(predictions["original"])
    return {
        "input_rows": len(partition.labels),
        "status_counts": dict(sorted(Counter(partition.statuses.tolist()).items())),
        "usable_hand_counts": {str(n): int(np.count_nonzero(usable & (partition.hands == n))) for n in HAND_COUNTS},
        "max_absolute_reconstruction_error": max_error,
        "orientations": {
            name: _variant_metrics(partition.labels, truth, original, np.asarray(votes), swaps=swaps[name])
            for name, votes in predictions.items()
        },
    }


def audit_orientation(*, dataset: Path = DEFAULT_DATASET, cache: Path = DEFAULT_CACHE,
                      model_path: Path = DEFAULT_MODEL) -> dict:
    """Measure fixed post-detector transforms without opening archive members."""
    model = load_alphabet_model(model_path)
    metadata = json.loads((model_path / "metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((model_path / "evaluation.json").read_text(encoding="utf-8"))
    cache_hashes = {
        "validation": metadata["fit_and_selection_cache_sha256"]["validation"],
        "testing": evaluation["testing_cache_sha256"],
    }
    reports = {}
    for name, cache_hash in cache_hashes.items():
        source = {
            "partition_sha256": metadata["input_sha256"][f"{name}.csv"],
            "archive_sha256": metadata["source_provenance"]["archive_sha256"],
            "extractor": metadata["feature_extractor"],
        }
        report = _replay(_read_partition(dataset / f"{name}.csv", cache / name, source, cache_hash), model)
        if report["orientations"]["original"]["confusion_matrix"] != evaluation[name]["confusion_matrix"]:
            raise ValueError(f"Original {name} confusion matrix differs from the saved evaluation.")
        reports[name] = report | {"manifest_sha256": source["partition_sha256"], "feature_sha256": cache_hash}
    return {
        "dataset_version": metadata["dataset_version"],
        "model_sha256": metadata["model_sha256"],
        "classes": CLASSES,
        "provisional_static_classes": metadata["provisional_static_classes"],
        "scope": "Cached landmark replay and raw top votes. Webcam orientation and detector response are unmeasured.",
        "partitions": reports,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Pinned RealSign partition directory.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Existing RealSign landmark caches.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Saved alphabet model directory.")
    args = parser.parse_args(argv)
    try:
        report = audit_orientation(dataset=args.dataset, cache=args.cache, model_path=args.model)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Orientation audit failed. {error}\n")
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

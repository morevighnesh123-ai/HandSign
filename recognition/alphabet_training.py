"""Fit an offline RealSign A-Z forest on the pinned numerical partitions."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from recognition.alphabet_data import (
    CLASSES, DEFAULT_ARCHIVE, DEFAULT_CACHE, DEFAULT_DATASET, HAND_COUNTS,
    FeaturePartition, extractor_identity, load_features, load_realsign,
)
from recognition.static_features import FEATURE_COLUMNS
from recognition.training import DEFAULT_SEED, write_static_model
from utils.artifacts import staged_output

DEFAULT_MODEL = Path("model/trained/static_alphabet_v1")
CANDIDATE_DEPTHS = (12, 20, None)
PROVISIONAL_CLASSES = ("J", "Z")
LIMITATIONS = (
    "Scores measure agreement with RealSign publisher labels. Most images lack manual ISL form verification.",
    "Exact hashes are disjoint. Signer identity and cross-partition near-duplicate overlap are unverified.",
    "J and Z are provisional still-image classes. The model has no motion input.",
    "The classifier is closed-set and its scores are uncalibrated. Unknown-pose handling is separate.",
)


def _usable_rows(batch: FeaturePartition, name: str) -> tuple[np.ndarray, np.ndarray]:
    usable = batch.usable
    features, labels = batch.geometry[usable], batch.labels[usable]
    hands = batch.hands[usable]
    if not len(labels):
        raise ValueError(f"No usable RealSign features in {name}.")
    if (not np.isfinite(features).all() or not np.isin(hands, HAND_COUNTS).all()
            or not np.array_equal(features[:, -1], hands - 1)
            or features[hands == 1, len(FEATURE_COLUMNS):-1].any()):
        raise ValueError(f"Invalid geometry or detected hand counts in the {name} cache.")
    return features, labels


def _metrics(batch: FeaturePartition, labels: np.ndarray, predicted: np.ndarray) -> dict:
    coverage = batch.coverage()
    correct = int(np.count_nonzero(labels == predicted))
    return {
        "accuracy": correct / len(labels),
        "accuracy_all_images": correct / coverage["input_images"],
        "correct": correct,
        "coverage": coverage,
        "classification_report": classification_report(
            labels, predicted, labels=CLASSES, output_dict=True, zero_division=0,
        ),
        "confusion_labels": list(CLASSES),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=CLASSES).tolist(),
    }


def _select_forest(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
                   seed: int, workers: int) -> tuple[RandomForestClassifier, np.ndarray, dict]:
    classes = np.asarray(CLASSES)
    encoded = np.searchsorted(classes, train_y)
    candidates = []
    best_score = -1.0
    for depth in CANDIDATE_DEPTHS:
        print(f"Fitting Random Forest with max_depth={depth}.", flush=True)
        forest = RandomForestClassifier(
            n_estimators=96, max_depth=depth, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=workers,
        ).fit(train_x, encoded)
        scores = forest.predict_proba(val_x)
        predicted = classes[scores.argmax(axis=1)]
        macro_f1 = float(f1_score(val_y, predicted, labels=CLASSES, average="macro", zero_division=0))
        candidates.append({"max_depth": depth, "macro_f1": macro_f1, "accuracy": float((val_y == predicted).mean())})
        if macro_f1 > best_score:
            best_score = macro_f1
            selected, selected_scores = forest, scores
    selection = {
        "criterion": "validation macro F1",
        "tie_break": "prefer the first listed depth",
        "candidates": candidates,
        "selected_max_depth": selected.max_depth,
    }
    return selected, selected_scores, selection


def _score_cutoffs(scores: np.ndarray, correct: np.ndarray) -> list[dict]:
    """Measure validation retention for raw scores on known-label inputs."""
    best = scores.max(axis=1)
    diagnostics = []
    for cutoff in (0.60, 0.75, 0.90):
        keep = best >= cutoff
        retained = int(keep.sum())
        diagnostics.append({
            "min_model_score": cutoff,
            "retained": retained,
            "retained_fraction": retained / len(best),
            "accuracy_among_retained": int(correct[keep].sum()) / retained if retained else None,
        })
    return diagnostics


def train_alphabet(*, dataset: Path = DEFAULT_DATASET, archive: Path = DEFAULT_ARCHIVE,
                   cache: Path = DEFAULT_CACHE, output: Path = DEFAULT_MODEL,
                   seed: int = DEFAULT_SEED, workers: int = 6, detector_model: Path = HAND_MODEL_PATH) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new model directory: {output}.")
    if not 0 <= seed < 2**32 or workers < 1:
        raise ValueError("Use a seed between 0 and 4294967295 and a positive worker count.")
    data = load_realsign(dataset, archive)
    training = load_features(data, "training", cache, detector_model, workers)
    validation = load_features(data, "validation", cache, detector_model, workers)
    train_x, train_y = _usable_rows(training, "training")
    val_x, val_y = _usable_rows(validation, "validation")
    counts = Counter(train_y.tolist())
    missing = [label for label in CLASSES if not counts[label]]
    if missing:
        raise ValueError(f"Training has no usable features for {', '.join(missing)}.")

    model, scores, selection = _select_forest(train_x, train_y, val_x, val_y, seed, workers)
    val_predicted = np.asarray(CLASSES)[scores.argmax(axis=1)]
    validation_report = _metrics(validation, val_y, val_predicted)
    validation_report["raw_score_diagnostics"] = _score_cutoffs(scores, val_y == val_predicted)
    metadata = {
        "dataset_version": data.version,
        "source_provenance": data.publisher | {"archive_path": data.archive.as_posix(), "archive_sha256": data.archive_sha256},
        "input_sha256": data.input_sha256,
        "fit_and_selection_cache_sha256": {
            split: file_digest(cache / split / "features.npz") for split in ("training", "validation")
        },
        "feature_extractor": extractor_identity(detector_model),
        "samples_per_class": {label: counts[label] for label in CLASSES},
        "parameters": model.get_params(),
        "signer_independent": False,
        "provisional_static_classes": list(PROVISIONAL_CLASSES),
        "known_limitations": list(LIMITATIONS),
    }
    with staged_output(output) as staged:
        _, verification_indices = np.unique(val_y, return_index=True)
        loaded = write_static_model(staged, model, CLASSES, HAND_COUNTS, metadata,
                                    val_x[verification_indices], compact=True)
        print(f"Validation selected max_depth={model.max_depth}. Evaluating the held-out partition.", flush=True)
        testing = load_features(data, "testing", cache, detector_model, workers)
        test_x, test_y = _usable_rows(testing, "testing")
        test_predicted = np.asarray([loaded.predict(loaded.columns, row).label for row in test_x])
        report = {
            "dataset_version": data.version,
            "signer_independent": False,
            "known_limitations": list(LIMITATIONS),
            "model_selection": selection,
            "training": training.coverage(),
            "validation": validation_report,
            "testing": _metrics(testing, test_y, test_predicted),
            "testing_cache_sha256": file_digest(cache / "testing" / "features.npz"),
            "manual_review_status_counts": {
                split: dict(Counter(sample.manual_review_status for sample in samples))
                for split, samples in data.partitions.items()
            },
        }
        (staged / "evaluation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report

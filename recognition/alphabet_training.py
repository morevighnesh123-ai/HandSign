"""Fit an offline RealSign A-Z forest on the pinned numerical partitions."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from config.paths import model_path
from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from recognition.alphabet_data import (
    CLASSES, DEFAULT_ARCHIVE, DEFAULT_CACHE, DEFAULT_DATASET, HAND_COUNTS,
    FeaturePartition, extractor_identity, load_features, load_realsign,
)
from recognition.static_features import FEATURE_COLUMNS, TWO_HAND_COLUMNS, read_feature_rows
from recognition.training import DEFAULT_SEED, write_static_model
from utils.artifacts import staged_output

DEFAULT_MODEL = model_path("trained", "static_alphabet_v1")
DEFAULT_V2_MODEL = model_path("trained", "static_alphabet_v2")
DEFAULT_EXTRA_STATIC = Path("dataset/processed/alphabet_static")
_EXTRA_STATIC_SOURCES = ("multimodal", "islan")
CANDIDATE_DEPTHS = (12, 20, None)
PROVISIONAL_CLASSES = ("J", "Z")
_PURE_1H_MAX_2H_FRACTION = 0.05
_MIRROR_FLIP_INDICES = tuple(
    index for index, column in enumerate(FEATURE_COLUMNS)
    if (".normalized_landmarks." in column and column.endswith(".x"))
    or column in (
        "hand0.orientation.across.0",
        "hand0.orientation.forward.0",
        "hand0.orientation.normal.1",
        "hand0.orientation.normal.2",
    )
    or column.endswith(".direction_in_palm.2")
)
_MIRROR_FX_INDEX = FEATURE_COLUMNS.index("hand0.orientation.forward.0")
_MIRROR_FY_INDEX = FEATURE_COLUMNS.index("hand0.orientation.forward.1")
_MIRROR_ROLL_INDEX = FEATURE_COLUMNS.index("hand0.orientation.roll_deg")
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
    macro_f1 = float(f1_score(labels, predicted, labels=CLASSES, average="macro", zero_division=0))
    return {
        "accuracy": correct / len(labels),
        "accuracy_all_images": correct / coverage["input_images"],
        "macro_f1": macro_f1,
        "correct": correct,
        "coverage": coverage,
        "classification_report": classification_report(
            labels, predicted, labels=CLASSES, output_dict=True, zero_division=0,
        ),
        "confusion_labels": list(CLASSES),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=CLASSES).tolist(),
    }


def _mirror_single_hand_features(features: np.ndarray) -> np.ndarray:
    """Horizontally mirror already-normalized single-hand static geometry."""
    if not len(features):
        return features.copy()
    mirrored = features.copy()
    mirrored[:, _MIRROR_FLIP_INDICES] = -mirrored[:, _MIRROR_FLIP_INDICES]
    fx = mirrored[:, _MIRROR_FX_INDEX]
    fy = mirrored[:, _MIRROR_FY_INDEX]
    valid_roll = np.hypot(fx, fy) > 1e-9
    mirrored[valid_roll, _MIRROR_ROLL_INDEX] = np.degrees(np.arctan2(fy[valid_roll], fx[valid_roll]))
    return mirrored


def _load_extra_static_samples(
    extra_static: Path | None, non_train_hashes: frozenset[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Load accepted non-RealSign CC-BY-4.0 static alphabet rows if present locally."""
    if extra_static is None:
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}
    manifest = extra_static / "samples.jsonl"
    features_csv = extra_static / "technical" / "static" / "features.csv"
    if not manifest.is_file() or not features_csv.is_file():
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}

    class_set = set(CLASSES)
    accepted: dict[str, dict] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            row.get("dataset") in _EXTRA_STATIC_SOURCES
            and row.get("status") == "accepted"
            and row.get("label") in class_set
            and row.get("sha256") not in non_train_hashes
        ):
            accepted[row["sample_id"]] = row
    if not accepted:
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}

    csv_rows = read_feature_rows(features_csv, HAND_COUNTS)
    rows_x = []
    rows_y = []
    source_counts: Counter[str] = Counter()
    for sample_id, row in accepted.items():
        if sample_id not in csv_rows:
            continue
        rows_x.append(csv_rows[sample_id][1])
        rows_y.append(row["label"])
        source_counts[f"{row['dataset']}:{row.get('license', 'unknown')}"] += 1
    if not rows_x:
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}
    return np.asarray(rows_x, dtype=np.float32), np.asarray(rows_y), dict(sorted(source_counts.items()))


class _BlendedExtraTrees:
    """Uniform tree ensemble combining diverse ExtraTrees training views."""

    def __init__(self, forests: tuple[ExtraTreesClassifier, ...]) -> None:
        self.forests = forests
        self.classes_ = forests[0].classes_
        self.estimators_ = [tree for forest in forests for tree in forest.estimators_]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        total_trees = len(self.estimators_)
        weighted = sum(
            forest.predict_proba(features) * (len(forest.estimators_) / total_trees)
            for forest in self.forests
        )
        return np.asarray(weighted, dtype=np.float64)

    def get_params(self) -> dict:
        return {
            "estimator": "ExtraTreesEnsemble",
            "total_trees": len(self.estimators_),
            "subforests": [
                {
                    "n_estimators": len(forest.estimators_),
                    "max_depth": forest.max_depth,
                    "max_features": forest.max_features,
                    "min_samples_leaf": forest.min_samples_leaf,
                    "class_weight": forest.class_weight,
                    "random_state": forest.random_state,
                }
                for forest in self.forests
            ],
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


def _baseline_comparison(compare_model: Path | None, v2_testing: dict, testing_cache_sha256: str) -> dict | None:
    """Compare v2 testing metrics against an existing static baseline on the identical testing cache."""
    if compare_model is None:
        return None
    eval_path = compare_model / "evaluation.json"
    if not eval_path.is_file():
        return None
    baseline = json.loads(eval_path.read_text(encoding="utf-8"))
    if baseline.get("testing_cache_sha256") != testing_cache_sha256:
        return None
    base_testing = baseline["testing"]
    per_letter_delta = {}
    for letter in CLASSES:
        base_r = float(base_testing["classification_report"][letter]["recall"])
        v2_r = float(v2_testing["classification_report"][letter]["recall"])
        base_f1 = float(base_testing["classification_report"][letter]["f1-score"])
        v2_f1 = float(v2_testing["classification_report"][letter]["f1-score"])
        per_letter_delta[letter] = {
            "v1_recall": base_r,
            "v2_recall": v2_r,
            "recall_delta": v2_r - base_r,
            "v1_f1": base_f1,
            "v2_f1": v2_f1,
            "f1_delta": v2_f1 - base_f1,
        }
    return {
        "baseline_model": str(compare_model),
        "v1_accuracy": float(base_testing["accuracy"]),
        "v2_accuracy": float(v2_testing["accuracy"]),
        "accuracy_delta": float(v2_testing["accuracy"]) - float(base_testing["accuracy"]),
        "per_letter": per_letter_delta,
    }


def train_alphabet_v2(
    *,
    dataset: Path = DEFAULT_DATASET,
    archive: Path = DEFAULT_ARCHIVE,
    cache: Path = DEFAULT_CACHE,
    extra_static: Path | None = DEFAULT_EXTRA_STATIC,
    output: Path = DEFAULT_V2_MODEL,
    compare_v1: Path | None = DEFAULT_MODEL,
    seed: int = DEFAULT_SEED,
    workers: int = 6,
    detector_model: Path = HAND_MODEL_PATH,
) -> dict:
    """Fit the upgraded A-Z static ensemble with pure-1h mirroring and optional CC-BY-4.0 training data."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new model directory: {output}.")
    if not 0 <= seed < 2**32 or workers < 1:
        raise ValueError("Use a seed between 0 and 4294967295 and a positive worker count.")
    data = load_realsign(dataset, archive)
    training = load_features(data, "training", cache, detector_model, workers)
    validation = load_features(data, "validation", cache, detector_model, workers)
    train_x, train_y = _usable_rows(training, "training")
    val_x, val_y = _usable_rows(validation, "validation")
    train_hands = training.hands[training.usable]

    counts = Counter(train_y.tolist())
    missing = [label for label in CLASSES if not counts[label]]
    if missing:
        raise ValueError(f"Training has no usable features for {', '.join(missing)}.")

    pure_1h_classes = sorted(
        label for label in CLASSES if float((train_hands[train_y == label] == 2).mean()) < _PURE_1H_MAX_2H_FRACTION
    )
    pure_1h_mask = (train_hands == 1) & np.isin(train_y, pure_1h_classes)
    all_1h_mask = train_hands == 1

    non_train_hashes = frozenset(
        sample.sha256 for split in ("validation", "testing") for sample in data.partitions[split]
    )
    ext_x, ext_y, ext_sources = _load_extra_static_samples(extra_static, non_train_hashes)

    mirror_pure_x = _mirror_single_hand_features(train_x[pure_1h_mask])
    mirror_pure_y = train_y[pure_1h_mask]
    mirror_all_x = _mirror_single_hand_features(train_x[all_1h_mask])
    mirror_all_y = train_y[all_1h_mask]

    view1_x = np.vstack([train_x, mirror_pure_x, ext_x])
    view1_y = np.concatenate([train_y, mirror_pure_y, ext_y])
    view2_x = np.vstack([train_x, mirror_all_x, ext_x])
    view2_y = np.concatenate([train_y, mirror_all_y, ext_y])

    classes = np.asarray(CLASSES)
    forests = (
        ExtraTreesClassifier(
            n_estimators=160, max_depth=None, min_samples_leaf=1, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=workers,
        ).fit(view1_x, np.searchsorted(classes, view1_y)),
        ExtraTreesClassifier(
            n_estimators=96, max_depth=None, min_samples_leaf=1, max_features=0.25,
            class_weight="balanced", random_state=seed + 1, n_jobs=workers,
        ).fit(view2_x, np.searchsorted(classes, view2_y)),
        ExtraTreesClassifier(
            n_estimators=96, max_depth=None, min_samples_leaf=1, max_features=0.35,
            class_weight="balanced", random_state=seed + 2, n_jobs=workers,
        ).fit(train_x, np.searchsorted(classes, train_y)),
    )
    ensemble = _BlendedExtraTrees(forests)
    val_scores = ensemble.predict_proba(val_x)
    val_predicted = classes[val_scores.argmax(axis=1)]
    validation_report = _metrics(validation, val_y, val_predicted)
    validation_report["raw_score_diagnostics"] = _score_cutoffs(val_scores, val_y == val_predicted)

    augmented_counts = Counter(view1_y.tolist())
    metadata = {
        "dataset_version": f"{data.version}+v2",
        "source_provenance": data.publisher | {"archive_path": data.archive.as_posix(), "archive_sha256": data.archive_sha256},
        "extra_static_sources": ext_sources,
        "input_sha256": data.input_sha256,
        "fit_and_selection_cache_sha256": {
            split: file_digest(cache / split / "features.npz") for split in ("training", "validation")
        },
        "feature_extractor": extractor_identity(detector_model),
        "samples_per_class": {label: counts[label] for label in CLASSES},
        "augmented_view1_samples_per_class": {label: augmented_counts[label] for label in CLASSES},
        "pure_1h_mirrored_classes": pure_1h_classes,
        "parameters": ensemble.get_params(),
        "signer_independent": False,
        "provisional_static_classes": list(PROVISIONAL_CLASSES),
        "known_limitations": list(LIMITATIONS),
    }
    with staged_output(output) as staged:
        _, verification_indices = np.unique(val_y, return_index=True)
        loaded = write_static_model(
            staged, ensemble, CLASSES, HAND_COUNTS, metadata, val_x[verification_indices], compact=True,
        )
        print("Evaluating static_alphabet_v2 on the held-out testing partition.", flush=True)
        testing = load_features(data, "testing", cache, detector_model, workers)
        test_x, test_y = _usable_rows(testing, "testing")
        test_predicted = np.asarray([loaded.predict(loaded.columns, row).label for row in test_x])
        testing_report = _metrics(testing, test_y, test_predicted)
        testing_cache_sha256 = file_digest(cache / "testing" / "features.npz")
        report = {
            "dataset_version": f"{data.version}+v2",
            "model_version": "static_alphabet_v2",
            "signer_independent": False,
            "pure_1h_mirrored_classes": pure_1h_classes,
            "extra_static_sources": ext_sources,
            "known_limitations": list(LIMITATIONS),
            "training": training.coverage(),
            "validation": validation_report,
            "testing": testing_report,
            "testing_cache_sha256": testing_cache_sha256,
            "comparison_vs_v1": _baseline_comparison(compare_v1, testing_report, testing_cache_sha256),
            "manual_review_status_counts": {
                split: dict(Counter(sample.manual_review_status for sample in samples))
                for split, samples in data.partitions.items()
            },
        }
        (staged / "evaluation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report

"""Train and evaluate a static Random Forest from HandSign dataset exports."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from dataset.manifest import file_digest
from dataset.splitting import Fingerprint
from recognition.classifier import DIGITS, MODEL_VERSION, StaticClassifier
from recognition.static_features import feature_columns, read_feature_rows
from utils.artifacts import staged_output

DEFAULT_SEED = 52
DEFAULT_MIN_SAMPLES = 3
PARAMETERS = {"n_estimators": 64, "max_depth": 4, "min_samples_leaf": 2, "class_weight": "balanced", "n_jobs": 1}


@dataclass(frozen=True, slots=True)
class StaticDataset:
    ids: tuple[str, ...]
    features: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    near_pairs: int
    unknown_signers: int
    input_hashes: dict[str, str]
    classes: tuple[str, ...]
    hand_counts: tuple[int, ...]
    min_samples_per_class: int


def _near_pairs(records: dict[str, dict], reported: list) -> set[tuple[str, str]]:
    fingerprints = {
        key: Fingerprint(tuple(int(value, 16) for value in record["fingerprint"]["hashes"]),
                         record["fingerprint"]["duration_ms"])
        for key, record in records.items() if record.get("fingerprint") is not None
    }
    if any(row["status"] == "accepted" and key not in fingerprints for key, row in records.items()):
        raise ValueError("An accepted sample is missing its near-duplicate fingerprint.")
    reported_pairs = set()
    for pair in reported:
        if (not isinstance(pair, list) or len(pair) != 2 or any(key not in records for key in pair)
                or pair[0] == pair[1]):
            raise ValueError("Invalid near-duplicate sample references.")
        reported_pairs.add(tuple(sorted(pair)))
    pairs = {(a, b) for a, b in combinations(sorted(fingerprints), 2)
             if fingerprints[a].resembles(fingerprints[b])}
    comparable = {(a, b) for a, b in reported_pairs if a in fingerprints and b in fingerprints}
    if pairs != comparable:
        raise ValueError("The reported near-duplicate pairs disagree with the sample fingerprints.")
    # Older exports can report links through rejected rows whose fingerprints were omitted.
    return reported_pairs


def _groups(records: dict[str, dict], near_pairs: set[tuple[str, str]]) -> dict[str, str]:
    parents = {key: key for key in records}

    def root(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def join(first: str, second: str) -> None:
        a, b = root(first), root(second)
        parents[max(a, b)] = min(a, b)

    seen = {}
    for sample_id, row in records.items():
        keys = [(field, row[field]) for field in ("sha256", "signer_id", "recording_group", "duplicate_group")
                if row.get(field) is not None]
        if row.get("sequence_id") is not None:
            keys.append(("sequence", row["dataset"], row["release"], row["sequence_id"]))
        for key in keys:
            join(sample_id, seen.setdefault(key, sample_id))
    for first, second in near_pairs:
        join(first, second)
    return {key: root(key) for key in records}


def _load_dataset(directory: Path, requested_classes: tuple[str, ...], min_samples_per_class: int,
                  *, digits_only: bool = False) -> StaticDataset:
    if min_samples_per_class < 2:
        raise ValueError("Minimum samples per class must be at least two.")
    if len(set(requested_classes)) != len(requested_classes):
        raise ValueError("Requested classes must be unique.")
    feature_path = directory / "static/features.csv"
    provenance_path = directory / "manifests/samples.jsonl"
    splits_path = directory / "manifests/splits.json"
    records = {}
    with provenance_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            record = json.loads(line)
            sample_id = record["sample_id"]
            if not isinstance(sample_id, str) or not sample_id or sample_id in records:
                raise ValueError("Missing or duplicate sample ID in the provenance manifest.")
            signer, evidence = record.get("signer_id"), record.get("signer_evidence")
            if signer is not None and (
                not isinstance(signer, str) or not signer or signer != signer.strip()
                or signer.casefold() in {"unknown", "unverified", "n/a", "none"}
                or not isinstance(evidence, str) or not evidence.strip()
            ):
                raise ValueError(f"Sample {sample_id} requires a signer ID backed by an evidence reference.")
            records[sample_id] = record
    accepted = {key: row for key, row in records.items() if row["status"] == "accepted"
                and (digits_only or row["kind"] == "static")}
    hashes = {}
    for key, row in accepted.items():
        label, digest, count = row["label"], row["sha256"], row["expected_hands"]
        if digits_only and (label not in DIGITS or row["kind"] != "static" or count != 1):
            raise ValueError(f"Sample {key} must be a static one-hand digit 1 or 2.")
        if not isinstance(label, str) or not label or label != label.strip():
            raise ValueError(f"Sample {key} is missing a valid static label.")
        if type(count) is not int or count not in (1, 2):
            raise ValueError(f"Sample {key} requires an expected hand count of one or two.")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Sample {key} is missing a valid source checksum.")
        if hashes.setdefault(digest, label) != label:
            raise ValueError("The same source bytes have conflicting static labels.")

    counts = Counter(row["label"] for row in accepted.values())
    classes = tuple(sorted(requested_classes or counts))
    if digits_only and not set(DIGITS) <= counts.keys():
        raise ValueError("Training requires both digits 1 and 2.")
    if len(classes) < 2:
        raise ValueError("Training requires at least two static classes.")
    insufficient = [f"{label} ({counts[label]})" for label in classes if counts[label] < min_samples_per_class]
    if insufficient:
        raise ValueError(f"Insufficient usable samples (minimum {min_samples_per_class} per class): "
                         f"{', '.join(insufficient)}.")

    ids = tuple(sorted(key for key, row in accepted.items() if row["label"] in classes))
    hand_counts = tuple(sorted({accepted[key]["expected_hands"] for key in ids}))
    export_counts = tuple(sorted({row["expected_hands"] for row in accepted.values()}))
    features = read_feature_rows(feature_path, export_counts)
    if features.keys() != accepted.keys():
        raise ValueError("Feature CSV sample IDs must match the accepted static manifest samples.")
    for key, row in accepted.items():
        if features[key][0] != row["selected_timestamp"]["timestamp_ms"]:
            raise ValueError(f"Feature timestamp disagrees with provenance for sample {key}.")
        if 2 in export_counts and features[key][1][-1] + 1 != row["expected_hands"]:
            raise ValueError(f"Feature hand count disagrees with provenance for sample {key}.")
    columns = feature_columns(hand_counts)
    matrix = np.asarray([features[key][1][:len(columns)] for key in ids], dtype=np.float32)
    if len({tuple(row) for row in matrix}) != len(matrix):
        raise ValueError("Duplicate model feature rows found. Review the duplicate takes before training.")
    split = json.loads(splits_path.read_text(encoding="utf-8"))
    near_pairs = _near_pairs(records, split["near_duplicate_pairs"])
    groups = _groups(records, near_pairs)
    inputs = {path.relative_to(directory).as_posix(): file_digest(path)
              for path in (feature_path, provenance_path, splits_path)}
    return StaticDataset(
        ids, matrix, np.asarray([accepted[key]["label"] for key in ids]), np.asarray([groups[key] for key in ids]),
        len(near_pairs), sum(accepted[key].get("signer_id") is None for key in ids), inputs,
        classes, hand_counts, min_samples_per_class,
    )


def load_static_dataset(directory: Path, classes: tuple[str, ...] = (),
                        min_samples_per_class: int = DEFAULT_MIN_SAMPLES) -> StaticDataset:
    """Discover or select static labels while retaining all duplicate links."""
    return _load_dataset(directory, classes, min_samples_per_class)


def load_dataset(directory: Path) -> StaticDataset:
    """Compatibility loader for the original two-digit corpus."""
    return _load_dataset(directory, DIGITS, 2, digits_only=True)


def _forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=seed, **PARAMETERS)


def _folds(data: StaticDataset, seed: int, group_counts: dict[str, int]) -> tuple[list, int | None]:
    classes = set(data.classes)
    for count in range(min(3, min(group_counts.values())), 1, -1):
        # Select the first split with class coverage, before fitting or scoring.
        for offset in range(24):
            split_seed = (seed + offset) % 2**32
            cv = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=split_seed)
            folds = list(cv.split(data.features, data.labels, data.groups))
            if all(set(data.labels[train]) == set(data.labels[test]) == classes for train, test in folds):
                return folds, split_seed
    return [], None


def evaluate(data: StaticDataset, seed: int = DEFAULT_SEED) -> dict:
    if not 0 <= seed < 2**32:
        raise ValueError("The seed must be between 0 and 4294967295.")
    counts = dict(Counter(data.labels.tolist()))
    group_counts = {label: len(set(data.groups[data.labels == label])) for label in data.classes}
    report = {
        "method": "grouped_exploratory_cross_validation",
        "signer_independent": False,
        "seed": seed,
        "class_counts": counts,
        "min_samples_per_class": data.min_samples_per_class,
        "class_imbalance_ratio": max(counts.values()) / min(counts.values()),
        "groups_per_class": group_counts,
        "near_duplicate_pairs": data.near_pairs,
        "group_count": len(set(data.groups)),
        "missing_signer_ids": data.unknown_signers,
        "input_sha256": data.input_hashes,
    }
    folds, split_seed = _folds(data, seed, group_counts)
    if not folds:
        return report | {"status": "unavailable", "reason": "No grouped folds with all classes on both sides."}
    classes = np.asarray(data.classes)
    encoded = np.searchsorted(classes, data.labels)
    predicted = np.empty_like(data.labels)
    seen = np.zeros(len(data.ids), dtype=bool)
    details = []
    for train, test in folds:
        if set(data.groups[train]) & set(data.groups[test]) or seen[test].any():
            raise ValueError("Group overlap or repeated held-out predictions in evaluation.")
        model = _forest(seed).fit(data.features[train], encoded[train])
        predicted[test] = classes[model.predict(data.features[test])]
        seen[test] = True
        details.append({
            "train_samples": len(train), "test_samples": len(test),
            "test_ids": [data.ids[index] for index in test],
            "test_groups": sorted(set(data.groups[test].tolist())),
            "accuracy": float(accuracy_score(data.labels[test], predicted[test])),
        })
    if not seen.all():
        raise ValueError("Evaluation did not generate one held-out prediction per sample.")
    metrics = classification_report(encoded, np.searchsorted(classes, predicted),
                                    labels=list(range(len(classes))), output_dict=True, zero_division=0)
    per_class = {label: metrics.pop(str(index)) for index, label in enumerate(data.classes)}
    return report | {
        "status": "evaluated", "signer_independent": data.unknown_signers == 0, "split_seed": split_seed,
        "folds": details, "accuracy": float(accuracy_score(data.labels, predicted)),
        "per_class": per_class, "metrics": per_class | metrics,
        "confusion_matrix": confusion_matrix(data.labels, predicted, labels=list(data.classes)).tolist(),
        "confusion_labels": list(data.classes),
    }


def _trees(model: RandomForestClassifier) -> list:
    forest = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        nodes = []
        for index in range(tree.node_count):
            left, right = int(tree.children_left[index]), int(tree.children_right[index])
            if left < 0:
                weights = tree.value[index, 0]
                nodes.append(["leaf", *(weights / weights.sum()).tolist()])
            else:
                nodes.append(["branch", int(tree.feature[index]), float(tree.threshold[index]), left, right])
        forest.append(nodes)
    return forest


def _json(data: dict) -> str:
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_static_model(directory: Path, model: RandomForestClassifier, classes: tuple[str, ...],
                       hand_counts: tuple[int, ...], metadata: dict, verification_features: np.ndarray,
                       *, compact: bool = False) -> StaticClassifier:
    """Write a fitted forest into a staging directory and verify its predictions."""
    if tuple(model.classes_) != tuple(range(len(classes))):
        raise ValueError("Unexpected model class order.")
    schema = {"version": MODEL_VERSION, "classes": classes, "hand_counts": hand_counts}
    columns = feature_columns(hand_counts)
    forest = schema | {"trees": _trees(model)}
    serialized = (json.dumps(forest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                  if compact else _json(forest))
    payload = serialized.encode("utf-8")
    fields = metadata | schema | {
        "feature_columns": columns, "estimator": "RandomForestClassifier",
        "model_sha256": hashlib.sha256(payload).hexdigest(), "sklearn_version": sklearn.__version__,
    }
    (directory / "model.json").write_bytes(payload)
    (directory / "metadata.json").write_text(_json(fields), encoding="utf-8")
    loaded = StaticClassifier.load(directory)
    restored = [[result.probabilities[label] for label in classes]
                for result in (loaded.predict(columns, row) for row in verification_features)]
    if not np.allclose(restored, model.predict_proba(verification_features), rtol=0, atol=1e-12):
        raise ValueError("Serialized forest predictions disagree with the fitted model.")
    return loaded


def train(data: StaticDataset, output: Path, seed: int = DEFAULT_SEED) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new model directory: {output}.")
    report = evaluate(data, seed)
    if report["status"] != "evaluated":
        raise ValueError(f'{report["reason"]} Groups per class: {report["groups_per_class"]}.')
    model = _forest(seed).fit(data.features, np.searchsorted(data.classes, data.labels))
    metadata = {
        "parameters": PARAMETERS | {"random_state": seed}, "input_sha256": data.input_hashes,
        "samples_per_class": report["class_counts"], "min_samples_per_class": data.min_samples_per_class,
    }
    with staged_output(output) as staged:
        write_static_model(staged, model, data.classes, data.hand_counts, metadata, data.features)
        (staged / "evaluation.json").write_text(_json(report), encoding="utf-8")
    return report

"""Fit J/Z templates on complete takes and measure session-held-out results."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from dataset.dynamic_webcam import DEFAULT_RAW, PARTITIONS, confirmed_takes, segments
from dataset.manifest import file_digest
from recognition.dynamic_jz import DEFAULT_MODEL, LETTERS, MAX_TEMPLATE_DISTANCE, DynamicModel, MotionDecision, Template
from utils.artifacts import staged_output

_COLUMNS = (*LETTERS, "OTHER", "MULTIPLE")


def _predict_trial(decisions: tuple[MotionDecision, ...], cutoff: float) -> tuple[str, list[str]]:
    events = [item.label for item in decisions if item.label is not None and item.distance <= cutoff]
    prediction = "OTHER" if not events else events[0] if len(events) == 1 else "MULTIPLE"
    return prediction, events


def _trials(model, records):
    return [(take_id, take.label, tuple(model.predict(motion) for motion in segments(take)))
            for _, take_id, take in records]


def _choose_limit(trials) -> float:
    distances = sorted({0.0, MAX_TEMPLATE_DISTANCE, *(vote.distance for _, _, decisions in trials
                                                     for vote in decisions if vote.label is not None)})
    totals = Counter(label for _, label, _ in trials)
    candidates = [0.0, MAX_TEMPLATE_DISTANCE, *((a + b) / 2 for a, b in zip(distances, distances[1:]))]
    eligible = []
    for cutoff in candidates:
        outcomes = [(label, _predict_trial(decisions, cutoff)[0]) for _, label, decisions in trials]
        if any(label == "OTHER" and predicted != "OTHER" for label, predicted in outcomes):
            continue
        correct = Counter(label for label, predicted in outcomes if label == predicted)
        recall = [correct[label] / totals[label] for label in LETTERS]
        if min(recall) > 0:
            eligible.append((min(recall), sum(recall), -cutoff))
    if not eligible:
        raise ValueError("No validation distance limit recognizes both J and Z while withholding the OTHER clips. "
                         "Collect varied complete training takes and check the validation recordings.")
    return -max(eligible)[2]


def _metrics(trials, cutoff: float) -> dict:
    truth = [label for _, label, _ in trials]
    rows = []
    for take_id, label, decisions in trials:
        prediction, events = _predict_trial(decisions, cutoff)
        rows.append({"take_id": take_id, "label": label, "outcome": prediction, "accepted_events": events,
                     "motion_candidates": [asdict(vote) for vote in decisions]})
    predictions = [row["outcome"] for row in rows]
    correct = sum(left == right for left, right in zip(truth, predictions, strict=True))
    return {
        "recordings": len(rows),
        "accuracy": correct / len(rows),
        "gesture_accuracy": sum(a == b for a, b in zip(truth, predictions, strict=True) if a in LETTERS)
                            / sum(label in LETTERS for label in truth),
        "false_accepts_other": sum(a == "OTHER" and b != "OTHER" for a, b in zip(truth, predictions, strict=True)),
        "confusion_labels": _COLUMNS,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=_COLUMNS).tolist(),
        "classification_report": classification_report(truth, predictions, labels=(*LETTERS, "OTHER"), output_dict=True,
                                                       zero_division=0),
        "trials": rows,
    }


def train_dynamic(root: Path = DEFAULT_RAW, output: Path = DEFAULT_MODEL) -> dict:
    """Create a new template model only after fitting and evaluating real session splits."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    partitions = {name: [] for name in PARTITIONS}
    ids = set()
    for session, take_id, take in confirmed_takes(root):
        if take_id in ids:
            raise ValueError(f"Duplicate take ID in the webcam collection: {take_id}.")
        ids.add(take_id)
        partitions[session.split].append((session, take_id, take))

    for split, records in partitions.items():
        present = {take.label for _, _, take in records}
        required = set(LETTERS) if split == "training" else {*LETTERS, "OTHER"}
        if missing := required - present:
            raise ValueError(f"Record {', '.join(sorted(missing))} in a {split} session using capture-dynamic.")
    templates = []
    sources = []
    unusable = []
    for session, take_id, take in partitions["training"]:
        if take.label not in LETTERS:
            continue
        candidates = segments(take)
        if len(candidates) != 1:
            unusable.append({"take_id": take_id, "label": take.label, "completed_segments": len(candidates)})
            continue
        motion = candidates[0]
        templates.append(Template(take.label, motion.hand_count, motion.trajectory))
        sources.append({"take_id": take_id, "label": take.label, "signer": session.signer, "session": session.session,
                        "sha256": file_digest(session.path / take_id / "take.json")})
    counts = Counter(item.label for item in templates)
    if any(counts[label] < 3 for label in LETTERS):
        raise ValueError(f"Need three complete training takes of each letter. Usable: J {counts['J']}, Z {counts['Z']}. "
                         "Record once per clip and hold the final pose until tracking settles.")
    candidate = DynamicModel(tuple(templates), MAX_TEMPLATE_DISTANCE)
    cutoff = _choose_limit(_trials(candidate, partitions["validation"]))
    model = DynamicModel(candidate.templates, cutoff)
    validation = _trials(model, partitions["validation"])
    testing = _trials(model, partitions["testing"])
    sessions = {split: sorted({(session.signer, session.session) for session, _, _ in records})
                for split, records in partitions.items()}
    signer_sets = [{signer for signer, _ in entries} for entries in sessions.values()]
    report = {
        "method": "nearest motion template after timestamp resampling",
        "distance_limit": cutoff,
        "distance_notes": "Lower is a closer match. This distance is not a calibrated probability.",
        "training_templates": dict(counts),
        "discarded_training_takes": unusable,
        "template_sources": sources,
        "sessions": sessions,
        "signer_disjoint_splits": sum(len(group) for group in signer_sets) == len(set.union(*signer_sets)),
        "validation": _metrics(validation, cutoff),
        "testing": _metrics(testing, cutoff),
    }
    with staged_output(output) as stage:
        (stage / "model.json").write_text(json.dumps(model.document(), separators=(",", ":"), allow_nan=False) + "\n",
                                          encoding="utf-8")
        (stage / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report

"""Fit J/Z templates on complete takes and measure session-held-out results."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from dataset.dynamic_webcam import DEFAULT_RAW, partition_takes, segments
from dataset.manifest import file_digest
from dataset.word_import import DEFAULT_WORD_DATASET, load_sequence
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from recognition.dynamic_jz import DEFAULT_MODEL, DEFAULT_V2_MODEL, LETTERS, MAX_TEMPLATE_DISTANCE, REST_MS, DynamicModel, Motion, MotionDecision, MotionSegmenter, Template
from utils.artifacts import staged_output

DEFAULT_WORD_EXPANDED = Path("dataset/processed/words_online_expanded_v1")
DEFAULT_ISLAN_DYNAMIC = Path("dataset/processed/alphabet_dynamic")
_PUBLIC_SPLITS = {
    "training": frozenset({"islan-v1-Signer_1", "islan-v1-Signer_2", "islan-v1-Signer_6"}),
    "validation": frozenset({"islan-v1-Signer_3"}),
    "testing": frozenset({"islan-v1-Signer_4", "islan-v1-Signer_5"}),
}
# Sideways portrait phone recordings in ISLAN Multi-Signers J where the torso is horizontal in frame_stream.
_UPRIGHT_ROTATE_90_CW_J = frozenset({"islan-v1-Signer_1", "islan-v1-Signer_3", "islan-v1-Signer_4"})

def _predict_trial(decisions: tuple[MotionDecision, ...], cutoff: float) -> tuple[str, list[str]]:
    events = [item.label for item in decisions if item.label is not None and item.distance <= cutoff]
    prediction = "OTHER" if not events else events[0] if len(events) == 1 else "MULTIPLE"
    return prediction, events


def _trials(model, records):
    return [(take_id, take.label, tuple(model.predict(motion) for motion in segments(take)))
            for _, take_id, take in records]


def _choose_limit(trials, labels=LETTERS, upper: float = MAX_TEMPLATE_DISTANCE) -> float:
    distances = sorted({0.0, upper, *(vote.distance for _, _, decisions in trials
                                     for vote in decisions if vote.label is not None)})
    totals = Counter(label for _, label, _ in trials)
    candidates = [0.0, upper, *((a + b) / 2 for a, b in zip(distances, distances[1:]))]
    eligible = []
    for cutoff in candidates:
        outcomes = [(label, _predict_trial(decisions, cutoff)[0]) for _, label, decisions in trials]
        if any(label == "OTHER" and predicted != "OTHER" for label, predicted in outcomes):
            continue
        correct = Counter(label for label, predicted in outcomes if label == predicted)
        recall = [correct[label] / totals[label] for label in labels]
        if min(recall) > 0:
            eligible.append((min(recall), sum(recall), -cutoff))
    if not eligible:
        raise ValueError("No validation distance limit recognizes every selected label while withholding the OTHER clips. "
                         "Collect varied complete training takes and check the validation recordings.")
    return -max(eligible)[2]


def _extract_islan_segments(
    sample: dict,
    landmarks_path: Path,
    *,
    mirror: bool = False,
    fraction: float = 1.0,
    rest_ms: int = REST_MS,
) -> tuple[Motion, ...]:
    rows = [json.loads(line) for line in landmarks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:max(2, int(len(rows) * fraction))]
    width, height = rows[0]["frame_size"]
    rotate_cw = sample["label"] == "J" and sample["signer_id"] in _UPRIGHT_ROTATE_90_CW_J
    aspect = (width / height) if rotate_cw else (height / width)
    segmenter = MotionSegmenter(rest_ms=rest_ms)
    found: list[Motion] = []
    last_ts = -1
    for row in rows:
        ts = int(row["timestamp_ms"])
        if ts <= last_ts:
            continue
        last_ts = ts
        hands = []
        for slot in row["slots"]:
            if slot is None:
                continue
            pts = []
            for p in slot["landmarks"]:
                x, y, z = float(p[1]), float(p[2]), float(p[3])
                if rotate_cw:
                    # 270° CCW == 90° CW in normalized image coordinates.
                    x, y = 1.0 - y, x
                if mirror:
                    x = 1.0 - x
                pts.append(Landmark(int(p[0]), x, y, z))
            hands.append(TrackedHand(
                slot["track_id"],
                HandObservation(tuple(pts), slot["handedness"], float(slot["handedness_confidence"])),
            ))
        motion = segmenter.update(ts, tuple(hands), aspect=aspect)
        if motion is not None:
            found.append(motion)
    return tuple(found)


def _segment_word_sequence(entry, dataset: Path, *, rest_ms: int = REST_MS) -> tuple[Motion, ...]:
    seq = load_sequence(dataset, entry)
    if seq.error or seq.width <= 0:
        return ()
    segmenter = MotionSegmenter(rest_ms=rest_ms)
    found: list[Motion] = []
    last_ts = -1
    aspect = seq.height / seq.width
    for frame in seq.frames:
        ts = int(frame.timestamp_ms)
        if ts <= last_ts:
            continue
        last_ts = ts
        motion = segmenter.update(ts, frame.hands, aspect=aspect)
        if motion is not None:
            found.append(motion)
    return tuple(found)


def train_public_dynamic(
    *,
    islan_dir: Path = DEFAULT_ISLAN_DYNAMIC,
    word_dataset: Path = DEFAULT_WORD_EXPANDED,
    word_parent: Path = DEFAULT_WORD_DATASET,
    output: Path = DEFAULT_V2_MODEL,
    validation_only: bool = False,
    dual_hand_counts: bool = True,
    rest_ms: int = 220,
    max_cutoff: float | None = 0.56,
) -> dict:
    """Fit signer-disjoint ISLAN J/Z templates with non-alphabet ISL negative motion controls."""
    if not validation_only and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Choose a new output directory: {output}.")
    from recognition.word_expanded_training import _partitions

    samples = [
        json.loads(line)
        for line in (islan_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    word_parts, *_ = _partitions(word_dataset, word_parent, True)

    templates: list[Template] = []
    other_templates: list[Template] = []
    sources: list[dict] = []
    discarded: list[dict] = []
    for s in samples:
        if s["signer_id"] not in _PUBLIC_SPLITS["training"] or not s.get("landmarks"):
            continue
        lm_path = islan_dir / "technical" / s["landmarks"]
        segs = _extract_islan_segments(s, lm_path, mirror=False, rest_ms=rest_ms)
        if not segs:
            discarded.append({"sample_id": s["sample_id"], "label": s["label"], "signer_id": s["signer_id"]})
            continue
        best = max(segs, key=lambda m: m.frames)
        templates.append(Template(s["label"], best.hand_count, best.trajectory))
        if dual_hand_counts:
            templates.append(Template(s["label"], 1 if best.hand_count == 2 else 2, best.trajectory))
        sources.append({
            "sample_id": s["sample_id"], "label": s["label"], "signer_id": s["signer_id"],
            "license": s.get("license", "CC-BY-4.0"), "sha256": s["sha256"],
        })
        mirrored = _extract_islan_segments(s, lm_path, mirror=True, rest_ms=rest_ms)
        if mirrored:
            best_m = max(mirrored, key=lambda m: m.frames)
            templates.append(Template(s["label"], best_m.hand_count, best_m.trajectory))
            if dual_hand_counts:
                templates.append(Template(s["label"], 1 if best_m.hand_count == 2 else 2, best_m.trajectory))

    for entry, _ in word_parts["training"]:
        segs = _segment_word_sequence(entry, word_dataset, rest_ms=rest_ms)
        if segs:
            best_o = max(segs, key=lambda m: m.frames)
            other_templates.append(Template("OTHER", best_o.hand_count, best_o.trajectory))
            if dual_hand_counts:
                other_templates.append(Template("OTHER", 1 if best_o.hand_count == 2 else 2, best_o.trajectory))

    counts = Counter(t.label for t in templates)
    if any(counts[lbl] < 3 for lbl in LETTERS):
        raise ValueError(f"Insufficient dynamic J/Z templates in {islan_dir}: {dict(counts)}.")

    other_margin = 0.06
    upper = min(MAX_TEMPLATE_DISTANCE, float(max_cutoff)) if max_cutoff is not None else MAX_TEMPLATE_DISTANCE
    candidate = DynamicModel(
        tuple(templates), upper,
        other_templates=tuple(other_templates), other_margin=other_margin,
    )

    def build_eval_records(split: str):
        recs = []
        split_signers = _PUBLIC_SPLITS[split]
        for s in samples:
            if s["signer_id"] not in split_signers or not s.get("landmarks"):
                continue
            lm_path = islan_dir / "technical" / s["landmarks"]
            segs = _extract_islan_segments(s, lm_path, mirror=False, rest_ms=rest_ms)
            recs.append((s["sample_id"], s["label"], segs))
            partial = _extract_islan_segments(s, lm_path, mirror=False, fraction=0.55, rest_ms=rest_ms)
            recs.append((f"{s['sample_id']}_prefix55", "OTHER", partial))
        for entry, _ in word_parts[split]:
            segs = _segment_word_sequence(entry, word_dataset, rest_ms=rest_ms)
            if segs:
                recs.append((entry.id, "OTHER", (max(segs, key=lambda m: m.frames),)))
        return recs

    val_recs = build_eval_records("validation")
    val_trials = [(tid, lbl, tuple(candidate.predict(m) for m in segs)) for tid, lbl, segs in val_recs]
    cutoff = _choose_limit(val_trials, upper=upper)
    model = DynamicModel(
        candidate.templates, cutoff,
        other_templates=candidate.other_templates, other_margin=other_margin,
    )
    val_metrics = _metrics([(tid, lbl, tuple(model.predict(m) for m in segs)) for tid, lbl, segs in val_recs], cutoff)
    if validation_only:
        return {"validation": val_metrics, "distance_limit": cutoff, "other_margin": other_margin, "training_templates": dict(counts)}

    test_recs = build_eval_records("testing")
    test_trials = [(tid, lbl, tuple(model.predict(m) for m in segs)) for tid, lbl, segs in test_recs]
    test_metrics = _metrics(test_trials, cutoff)
    all_islan_eval = []
    for s in samples:
        if not s.get("landmarks"):
            continue
        segs = _extract_islan_segments(s, islan_dir / "technical" / s["landmarks"], rest_ms=rest_ms)
        decs = tuple(model.predict(m) for m in segs)
        pred, evs = _predict_trial(decs, cutoff)
        all_islan_eval.append({
            "sample_id": s["sample_id"], "signer_id": s["signer_id"], "label": s["label"],
            "outcome": pred, "accepted_events": evs, "segments": len(segs),
            "split": next(sp for sp, grp in _PUBLIC_SPLITS.items() if s["signer_id"] in grp),
        })

    report = {
        "method": "nearest motion template with upright alignment, dual 1H/2H tracing, and ISL OTHER control veto",
        "sources": {
            "targets": "ISLAN v1 (CC-BY-4.0, Elakkiya & Rajalakshmi, DOI 10.17632/rc349j45m5.1)",
            "other_controls": "INCLUDE (CC-BY-4.0), Amrita SLR (CC-BY-4.0), Emergency ISL (CC-BY-4.0), PES (MIT)",
        },
        "distance_limit": cutoff,
        "other_margin": other_margin,
        "rest_ms": rest_ms,
        "dual_hand_counts": dual_hand_counts,
        "training_templates": dict(counts),
        "other_control_templates": len(other_templates),
        "discarded_training_takes": discarded,
        "template_sources": sources,
        "splits": {k: sorted(v) for k, v in _PUBLIC_SPLITS.items()},
        "signer_disjoint_splits": True,
        "validation": val_metrics,
        "testing": test_metrics,
        "all_islan_clips": all_islan_eval,
        "known_limitations": [
            "Training uses 3 ISLAN signers (mirrored for handedness), validation uses 1 signer (Signer_3), and testing uses 2 held-out signers (Signer_4 J, Signer_5 J & Z).",
            "ISLAN Signer_4 z4 was excluded upstream for missing/static hands.",
            "Dual-hand-count mapping enables both 2-hand ISLAN J and 1-hand air-traced J/Z while preserving non-alphabet OTHER motion controls.",
        ],
    }
    with staged_output(output) as stage:
        (stage / "model.json").write_text(json.dumps(model.document(), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        (stage / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _metrics(trials, cutoff: float, labels=LETTERS) -> dict:
    truth = [label for _, label, _ in trials]
    rows = []
    for take_id, label, decisions in trials:
        prediction, events = _predict_trial(decisions, cutoff)
        rows.append({"take_id": take_id, "label": label, "outcome": prediction, "accepted_events": events,
                     "motion_candidates": [asdict(vote) for vote in decisions]})
    predictions = [row["outcome"] for row in rows]
    correct = sum(left == right for left, right in zip(truth, predictions, strict=True))
    columns = (*labels, "OTHER", "MULTIPLE")
    return {
        "recordings": len(rows),
        "accuracy": correct / len(rows),
        "gesture_accuracy": sum(a == b for a, b in zip(truth, predictions, strict=True) if a in labels)
                            / sum(label in labels for label in truth),
        "false_accepts_other": sum(a == "OTHER" and b != "OTHER" for a, b in zip(truth, predictions, strict=True)),
        "confusion_labels": columns,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=columns).tolist(),
        "classification_report": classification_report(truth, predictions, labels=(*labels, "OTHER"), output_dict=True,
                                                       zero_division=0),
        "trials": rows,
    }


def train_dynamic(root: Path = DEFAULT_RAW, output: Path = DEFAULT_MODEL) -> dict:
    """Create a new template model only after fitting and evaluating real session splits."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    partitions = partition_takes(root)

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

"""Fit a separate word template model from reviewed webcam sessions."""

import json
from collections import Counter
from pathlib import Path

from dataset.dynamic_webcam import DEFAULT_WORD_RAW, Session, Take, partition_takes
from dataset.manifest import file_digest
from recognition.dynamic_training import _choose_limit, _metrics
from recognition.word_recognition import (
    DEFAULT_WORD_MODEL, MAX_WORD_DISTANCE, WORD_CONTROLS, WORDS, WordModel, WordTemplate, word_clips,
)
from utils.artifacts import staged_output

type Record = tuple[Session, str, Take]


def _clips(take: Take):
    return word_clips(take.frames, aspect=take.height / take.width)


def _trials(model: WordModel, records: list[Record]):
    return [(take_id, "OTHER" if take.label in WORD_CONTROLS else take.label,
             tuple(model.predict(clip) for clip in _clips(take)))
            for _, take_id, take in records]


def _evaluate(model: WordModel, records: list[Record]) -> dict:
    report = _metrics(_trials(model, records), model.distance_limit, model.labels)
    prompts = {take_id: take.label for _, take_id, take in records}
    for row in report["trials"]:
        row["intended_prompt"] = prompts[row["take_id"]]
        row["word_candidates"] = row.pop("motion_candidates")
    report["controls"] = {}
    for label in WORD_CONTROLS:
        rows = [row for row in report["trials"] if row["intended_prompt"] == label]
        report["controls"][label] = {"recordings": len(rows), "false_accepts": sum(bool(row["accepted_events"]) for row in rows)}
    return report


def train_words(root: Path = DEFAULT_WORD_RAW, output: Path = DEFAULT_WORD_MODEL,
                labels: tuple[str, ...] = WORDS) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    if len(set(labels)) != len(labels) or len(labels) < 2 or not set(labels) <= set(WORDS):
        raise ValueError("Choose at least two distinct words from the collection vocabulary.")
    partitions = partition_takes(root)
    for split, records in partitions.items():
        required = set(labels if split == "training" else (*labels, *WORD_CONTROLS))
        present = {take.label for _, _, take in records}
        if missing := required - present:
            raise ValueError(f"Record {', '.join(sorted(missing))} in a {split} session using capture-words.")
        partitions[split] = [(session, take_id, take) for session, take_id, take in records if take.label in required]

    templates, sources, unusable = [], [], []
    for session, take_id, take in partitions["training"]:
        clips = _clips(take)
        if len(clips) != 1:
            unusable.append({"take_id": take_id, "label": take.label, "complete_segments": len(clips)})
            continue
        clip = clips[0]
        templates.append(WordTemplate(take.label, clip.hands, clip.features))
        sources.append({"take_id": take_id, "label": take.label, "signer": session.signer, "session": session.session,
                        "sha256": file_digest(session.path / take_id / "take.json")})
    counts = Counter(item.label for item in templates)
    if any(counts[label] < 3 for label in labels):
        detail = ", ".join(f"{label} {counts[label]}" for label in labels)
        raise ValueError(f"Need at least three training takes per word with one complete segment each. Usable: {detail}.")
    candidate = WordModel(tuple(templates), MAX_WORD_DISTANCE)
    cutoff = _choose_limit(_trials(candidate, partitions["validation"]), candidate.labels, MAX_WORD_DISTANCE)
    model = WordModel(candidate.templates, cutoff)
    sessions = {split: sorted({(session.signer, session.session) for session, _, _ in records})
                for split, records in partitions.items()}
    signer_sets = [{signer for signer, _ in entries} for entries in sessions.values()]
    report = {
        "task": "isl_words",
        "labels": model.labels,
        "method": "nearest whole-sign trajectory template",
        "distance_limit": cutoff,
        "training_templates": dict(counts),
        "discarded_training_takes": unusable,
        "template_sources": sources,
        "sessions": sessions,
        "signer_disjoint_splits": sum(len(group) for group in signer_sets) == len(set.union(*signer_sets)),
        "validation": _evaluate(model, partitions["validation"]),
        "testing": _evaluate(model, partitions["testing"]),
    }
    with staged_output(output) as stage:
        (stage / "model.json").write_text(json.dumps(model.document(), separators=(",", ":"), allow_nan=False) + "\n",
                                          encoding="utf-8")
        (stage / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report

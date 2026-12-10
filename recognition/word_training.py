"""Fit Word Mode templates from reviewed webcam takes or isolated public clips."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from dataset.dynamic_webcam import DEFAULT_WORD_RAW, PARTITIONS, Session, Take, partition_takes
from dataset.manifest import file_digest
from recognition.dynamic_training import _choose_limit, _metrics, _predict_trial
from recognition.word_recognition import (
    DEFAULT_WORD_MODEL, MAX_WORD_DISTANCE, WORD_CONTROLS, WORDS, WordClip, WordModel, WordTemplate, word_clips,
)
from utils.artifacts import staged_output

type Record = tuple[Session, str, Take]


@dataclass(frozen=True, slots=True)
class Trial:
    sample_id: str
    label: str
    clips: tuple[WordClip, ...]
    provenance: dict
    live_clips: tuple[WordClip, ...] = ()


def _clips(take: Take):
    return word_clips(take.frames, aspect=take.height / take.width)


def _webcam_trials(records: list[Record], *, include_hash: bool = False) -> list[Trial]:
    return [Trial(take_id, take.label, _clips(take), {
        "signer": session.signer, "session": session.session,
        **({"sha256": file_digest(session.path / take_id / "take.json")} if include_hash else {}),
    }) for session, take_id, take in records]


def _trials(model: WordModel, records: list[Trial], *, stream: bool = False):
    return [(record.sample_id, "OTHER" if record.label in WORD_CONTROLS else record.label,
             tuple(model.predict(clip) for clip in (record.live_clips if stream else record.clips)))
            for record in records]


def _evaluate(model: WordModel, records: list[Trial], *, stream: bool = False) -> dict:
    report = _metrics(_trials(model, records, stream=stream), model.distance_limit, model.labels)
    prompts = {record.sample_id: record for record in records}
    for row in report["trials"]:
        record = prompts[row["take_id"]]
        row["intended_prompt"] = record.label
        row["word_candidates"] = row.pop("motion_candidates")
        if "source" in record.provenance:
            row["source"] = record.provenance["source"]
            row["original_video_id"] = record.provenance["original_video_id"]
    report["controls"] = {}
    report["per_word"] = {}
    for label in model.labels:
        rows = [row for row in report["trials"] if row["intended_prompt"] == label]
        correct = sum(row["outcome"] == label for row in rows)
        report["per_word"][label] = {"videos": len(rows), "correct": correct,
                                     "accuracy": correct / len(rows) if rows else None}
    for label in WORD_CONTROLS:
        rows = [row for row in report["trials"] if row["intended_prompt"] == label]
        report["controls"][label] = {"recordings": len(rows), "false_accepts": sum(bool(row["accepted_events"]) for row in rows)}
    return report


def _check_fit(output: Path, labels: tuple[str, ...]) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    if len(set(labels)) != len(labels) or len(labels) < 2 or not set(labels) <= set(WORDS):
        raise ValueError("Choose at least two distinct words from the collection vocabulary.")


def _templates(records: list[Trial], labels: tuple[str, ...]) -> tuple[WordModel, dict]:
    templates, sources, unusable = [], [], []
    for record in records:
        identity = {"take_id": record.sample_id, "label": record.label}
        if len(record.clips) != 1:
            unusable.append(identity | {"complete_segments": len(record.clips)})
            continue
        clip = record.clips[0]
        templates.append(WordTemplate(record.label, clip.hands, clip.features))
        sources.append(identity | record.provenance)
    counts = Counter(item.label for item in templates)
    if any(counts[label] < 3 for label in labels):
        detail = ", ".join(f"{label} {counts[label]}" for label in labels)
        raise ValueError(f"Need at least three training clips per word with one usable segment each. Usable: {detail}.")
    return WordModel(tuple(templates), MAX_WORD_DISTANCE), {
        "task": "isl_words", "method": "nearest whole-sign trajectory template", "training_templates": dict(counts),
        "discarded_training_takes": unusable, "template_sources": sources,
    }


def _publish(model: WordModel, report: dict, output: Path) -> dict:
    report |= {"labels": model.labels, "distance_limit": model.distance_limit}
    with staged_output(output) as stage:
        (stage / "model.json").write_text(json.dumps(model.document(), separators=(",", ":"), allow_nan=False) + "\n",
                                          encoding="utf-8")
        (stage / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def train_words(root: Path = DEFAULT_WORD_RAW, output: Path = DEFAULT_WORD_MODEL,
                labels: tuple[str, ...] = WORDS) -> dict:
    _check_fit(output, labels)
    partitions = partition_takes(root)
    for split, records in partitions.items():
        required = set(labels if split == "training" else (*labels, *WORD_CONTROLS))
        present = {take.label for _, _, take in records}
        if missing := required - present:
            raise ValueError(f"Record {', '.join(sorted(missing))} in a {split} session using capture-words.")
        partitions[split] = [(session, take_id, take) for session, take_id, take in records if take.label in required]

    candidate, report = _templates(_webcam_trials(partitions["training"], include_hash=True), labels)
    validation = _webcam_trials(partitions["validation"])
    cutoff = _choose_limit(_trials(candidate, validation), candidate.labels, MAX_WORD_DISTANCE)
    model = WordModel(candidate.templates, cutoff)
    sessions = {split: sorted({(session.signer, session.session) for session, _, _ in records})
                for split, records in partitions.items()}
    signer_sets = [{signer for signer, _ in entries} for entries in sessions.values()]
    report |= {
        "sessions": sessions,
        "signer_disjoint_splits": sum(len(group) for group in signer_sets) == len(set.union(*signer_sets)),
        "validation": _evaluate(model, validation),
        "testing": _evaluate(model, _webcam_trials(partitions["testing"])),
    }
    return _publish(model, report, output)


def _online_limit(trials, labels: tuple[str, ...]) -> tuple[float, str]:
    try:
        limit = _choose_limit(trials, labels, MAX_WORD_DISTANCE)
    except ValueError:
        # When zero false accepts is incompatible with coverage, compare the
        # mean known-word recall with unknown rejection on validation only.
        limits = {0.0, MAX_WORD_DISTANCE, *(vote.distance for _, _, decisions in trials
                                            for vote in decisions if vote.label is not None)}
        totals = Counter(label for _, label, _ in trials)

        def score(cutoff: float) -> tuple[float, float, float]:
            correct = Counter(label for _, label, decisions in trials if _predict_trial(decisions, cutoff)[0] == label)
            specificity = correct["OTHER"] / totals["OTHER"]
            recall = sum(correct[label] / totals[label] for label in labels) / len(labels)
            return (recall + specificity) / 2, specificity, -cutoff

        return max(limits, key=score), "balanced_mean_word_recall_and_unknown_rejection"
    return limit, "zero_validation_false_accepts_with_word_coverage"


def _calibrate_online(candidate: WordModel, validation: list[Trial]) -> tuple[WordModel, str]:
    trials = _trials(candidate, validation)
    limit, policy = _online_limit(trials, candidate.labels)
    totals = Counter(label for _, label, _ in trials)
    # An isolated publisher window produces at most one candidate. Compare
    # limits on the same validation trials, weighted by word recall and rejection.
    limits = {}
    gain = 0.0
    for label in candidate.labels:
        votes = [(truth, vote.distance) for _, truth, decisions in trials
                 for vote in decisions if vote.label == label]

        def score(cutoff: float) -> tuple[float, int, int, float]:
            accepted = Counter(truth for truth, distance in votes if distance <= cutoff)
            wrong_words = sum(accepted[word] for word in candidate.labels if word != label)
            balance = (accepted[label] / (totals[label] * len(candidate.labels))
                       - accepted["OTHER"] / totals["OTHER"])
            return balance, -accepted["OTHER"], -wrong_words, -cutoff

        limits[label] = max({0.0, *(distance for _, distance in votes)}, key=score)
        gain += score(limits[label])[0] - score(limit)[0]
    if gain > 1e-12:
        return WordModel(candidate.templates, MAX_WORD_DISTANCE, label_limits=limits), "per_word_validation_limits"
    return WordModel(candidate.templates, limit), policy


def train_online_words(dataset: Path, output: Path = DEFAULT_WORD_MODEL, labels: tuple[str, ...] | None = None,
                       *, publisher_baseline: bool = False) -> dict:
    from dataset.word_import import load_entries, load_review, load_sequence
    from dataset.word_sources import STARTER_WORDS

    labels = STARTER_WORDS if labels is None else labels
    _check_fit(output, labels)
    entries = [entry for entry in load_entries(dataset) if not entry.excluded and entry.split in PARTITIONS]
    if len({entry.video.sha256 for entry in entries}) != len(entries):
        raise ValueError("The imported inventory contains repeated video hashes. Prepare it again.")
    partitions = {split: [] for split in PARTITIONS}
    statuses = Counter()
    for entry in entries:
        review = load_review(dataset, entry)
        status = review["decision"] if review else "pending"
        statuses[status] += 1
        wanted = labels if entry.split == "training" else (*labels, *WORD_CONTROLS)
        if entry.label in wanted and (status == "accepted" or status == "pending" and publisher_baseline):
            partitions[entry.split].append((entry, review))

    for split, records in partitions.items():
        present = {entry.label for entry, _ in records}
        missing = set(labels) - present
        if split != "training" and not set(WORD_CONTROLS).intersection(present):
            missing.add("OTHER or INCOMPLETE")
        if missing:
            hint = "Import more publisher clips." if publisher_baseline else "Review clips with review-online-words."
            raise ValueError(f"Missing {split} word trials: {', '.join(sorted(missing))}. {hint}")

    def selected(split: str) -> list[Trial]:
        trials = []
        for entry, review in partitions[split]:
            sequence = load_sequence(dataset, entry)
            window = tuple(review["window_ms"]) if review else sequence.suggested_window()
            clip = sequence.clip(window)
            live = (word_clips(sequence.frames, aspect=sequence.height / sequence.width)
                    if split != "training" and not sequence.error and sequence.width > 0 else ())
            video = entry.video
            annotation = video.annotation
            trials.append(Trial(entry.id, entry.label, (clip,) if clip else (), {
                "source": video.source, "release": video.release, "source_url": video.source_url, "license": video.license,
                "original_video_id": annotation.video_id, "sha256": video.sha256, "publisher_label": annotation.publisher_label,
                "publisher_split": annotation.official_split, "signer_id": annotation.signer_id,
                "recording_group": annotation.recording_group, "split_basis": entry.split_basis,
                "review_status": review["decision"] if review else "pending", "window_ms": window,
            }, live))
        return trials

    training = selected("training")
    candidate, report = _templates(training, labels)
    validation = selected("validation")
    model, policy = _calibrate_online(candidate, validation)
    testing = selected("testing")
    trial_sets = {"training": training, "validation": validation, "testing": testing}
    signer_lists = [{(record.provenance["source"], record.provenance["signer_id"]) for record in records}
                    for records in trial_sets.values()]
    report |= {
        "input": "public_isolated_clips", "dataset": str(dataset), "publisher_baseline": publisher_baseline,
        "evaluation_unit": "one original video",
        "review_status_counts": dict(statuses),
        "cutoff_selection": policy, "label_distance_limits": model.label_limits, "signer_disjoint_splits": (
            not any(signer is None for group in signer_lists for _, signer in group)
            and sum(map(len, signer_lists)) == len(set.union(*signer_lists))
        ),
        "clip_coverage": {split: {
            "label_counts": dict(Counter(record.label for record in records)),
            "usable_sequence_counts": dict(Counter(record.label for record in records if record.clips)),
        } for split, records in trial_sets.items()},
        "validation": _evaluate(model, validation),
        "testing": _evaluate(model, testing),
        "live_boundary_replay": {"validation": _evaluate(model, validation, stream=True),
                                 "testing": _evaluate(model, testing, stream=True)},
    }
    return _publish(model, report, output)

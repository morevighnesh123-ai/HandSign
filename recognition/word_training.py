"""Fit Word Mode templates from reviewed webcam takes or isolated public clips."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from dataset.dynamic_webcam import DEFAULT_WORD_RAW, PARTITIONS, Session, Take, partition_takes
from dataset.manifest import file_digest
from recognition.dynamic_training import _choose_limit, _metrics, _predict_trial
from recognition.word_recognition import (
    DEFAULT_WORD_MODEL, LEGACY_WORD_PROFILE, MAX_WORD_DISTANCE, PHASE_WORD_PROFILE, TEMPORAL_WORD_PROFILE, WORD_CONTROLS,
    WORD_PROFILES, WORDS, WordClip, WordModel, WordTemplate, word_clips,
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
        clips = record.live_clips if stream else record.clips
        row["word_candidates"] = [
            vote | {"start_ms": clip.start_ms, "end_ms": clip.end_ms, "hands": clip.hands}
            for vote, clip in zip(row.pop("motion_candidates"), clips, strict=True)
        ]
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
    positives = [row for row in report["trials"] if row["intended_prompt"] in model.labels]
    unknown_count = sum(control["recordings"] for control in report["controls"].values())
    withheld = sum(row["outcome"] == "OTHER" for row in positives)
    report["false_rejections"] = withheld
    report["false_rejection_rate"] = withheld / len(positives)
    report["false_acceptance_rate"] = report["false_accepts_other"] / unknown_count if unknown_count else None
    return report


def _check_fit(output: Path, labels: tuple[str, ...]) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    if len(set(labels)) != len(labels) or len(labels) < 2 or not set(labels) <= set(WORDS):
        raise ValueError("Choose at least two distinct words from the collection vocabulary.")


def _templates(records: list[Trial], labels: tuple[str, ...], *,
               profile: str = LEGACY_WORD_PROFILE) -> tuple[WordModel, dict]:
    templates, sources, unusable = [], [], []
    controls, control_sources = [], []
    for record in records:
        identity = {"take_id": record.sample_id, "label": record.label}
        if len(record.clips) != 1:
            unusable.append(identity | {"complete_segments": len(record.clips)})
            continue
        clip = record.clips[0]
        source = identity | record.provenance
        if profile == PHASE_WORD_PROFILE:
            # Select at most one reference per video. Keep explicit review bounds.
            if (record.label in labels and source["review_status"] == "pending"
                    and len(record.live_clips) == 1):
                bounded = record.live_clips[0]
                if (bounded.start_ms == clip.start_ms and bounded.end_ms < clip.end_ms
                        and bounded.end_ms - bounded.start_ms >= 0.7 * (clip.end_ms - clip.start_ms)):
                    clip = bounded
            source["template_window_ms"] = [clip.start_ms, clip.end_ms]
        duration = clip.end_ms - clip.start_ms if profile == PHASE_WORD_PROFILE else None
        template = WordTemplate(record.label, clip.hands, clip.features, duration)
        if record.label in WORD_CONTROLS:
            controls.append(template)
            control_sources.append(source)
        else:
            templates.append(template)
            sources.append(source)
    counts = Counter(item.label for item in templates)
    if any(counts[label] < 3 for label in labels):
        detail = ", ".join(f"{label} {counts[label]}" for label in labels)
        raise ValueError(f"Need at least three training clips per word with one usable segment each. Usable: {detail}.")
    report = {
        "task": "isl_words", "method": "nearest whole-sign trajectory template", "training_templates": dict(counts),
        "discarded_training_takes": unusable, "template_sources": sources,
    }
    if profile == PHASE_WORD_PROFILE:
        report.update(method="ordered hand-shape and wrist-travel summaries with control rejection",
                      control_sources=control_sources)
    return WordModel(tuple(templates), MAX_WORD_DISTANCE, profile=profile, controls=tuple(controls)), report


def _publish(model: WordModel, report: dict, output: Path) -> dict:
    report |= {"labels": model.labels, "distance_limit": model.distance_limit, "word_profile": model.profile}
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


def _calibrate_temporal(candidate: WordModel, validation: list[Trial]) -> WordModel:
    """Use complete validation words for calibration and guard both replay protocols."""
    isolated = _trials(candidate, validation)
    replay = _trials(candidate, validation, stream=True)
    limits, disabled = {}, []
    for label in candidate.labels:
        ceiling = min((vote.distance for _, truth, decisions in (*isolated, *replay)
                       if truth == "OTHER" for vote in decisions if vote.label == label), default=float("inf"))
        best = max((vote.distance for _, truth, decisions in isolated if truth == label
                    for vote in decisions if vote.label == label and vote.distance < ceiling), default=None)
        limits[label] = 0.0 if best is None else best
        if best is None:
            disabled.append(label)
    return WordModel(candidate.templates, MAX_WORD_DISTANCE, label_limits=limits, profile=candidate.profile,
                     disabled_labels=disabled)


def phase_limits(labels, validation: list[Trial], prefixes: list[Trial], predict) -> dict[str, float]:
    """Give a whole validation video one vote in each protocol and its prefix two penalty votes."""
    whole = {label: [] for label in labels}
    partial = {label: [] for label in labels}
    ceiling = dict.fromkeys(labels, float("inf"))
    for record in validation:
        for clips in (record.clips, record.live_clips):
            for clip in clips:
                vote = predict(clip)
                if vote is None or vote.label not in whole:
                    continue
                if vote.label != record.label:
                    ceiling[vote.label] = min(ceiling[vote.label], vote.distance)
                elif len(clips) == 1 and record.provenance["window_ms"] is not None:
                    start, end = record.provenance["window_ms"]
                    overlap = min(end, clip.end_ms) - max(start, clip.start_ms)
                    if overlap >= 0.8 * (end - start):
                        whole[vote.label].append(vote.distance)
    for record in prefixes:
        for clip in record.clips:
            vote = predict(clip)
            if vote is not None and vote.label in partial:
                partial[vote.label].append(vote.distance)

    limits = {}
    for label in labels:
        def benefit(limit: float) -> tuple[int, int, float]:
            hits = sum(score <= limit for score in whole[label])
            cuts = sum(score <= limit for score in partial[label])
            return hits - 2 * cuts, -cuts, -limit

        valid = {score for score in whole[label] if score < ceiling[label]}
        chosen = max({-1.0, *valid}, key=benefit)
        if chosen >= 0:
            limits[label] = chosen
    return limits


def _calibrate_phases(candidate: WordModel, validation: list[Trial], prefixes: list[Trial]) -> WordModel:
    enabled = phase_limits(candidate.labels, validation, prefixes, candidate.predict)
    limits = {label: enabled.get(label, 0.0) for label in candidate.labels}
    disabled = set(candidate.labels) - enabled.keys()
    return WordModel(candidate.templates, MAX_WORD_DISTANCE, profile=candidate.profile, label_limits=limits,
                     disabled_labels=disabled, controls=candidate.controls)


def _online_trials(records, dataset: Path, profile: str, *, include_replay: bool = True) -> list[Trial]:
    from dataset.word_import import load_sequence

    trials = []
    for entry, review in records:
        sequence = load_sequence(dataset, entry)
        window = tuple(review["window_ms"]) if review else sequence.suggested_window()
        result = sequence.assess(window, profile=profile)
        clip = result.clip
        live = (word_clips(sequence.frames, aspect=sequence.height / sequence.width, profile=profile)
                if include_replay and not sequence.error and sequence.width > 0 else ())
        video = entry.video
        annotation = video.annotation
        trials.append(Trial(entry.id, entry.label, (clip,) if clip else (), {
            "source": video.source, "release": video.release, "source_url": video.source_url, "license": video.license,
            "original_video_id": annotation.video_id, "sha256": video.sha256, "publisher_label": annotation.publisher_label,
            "publisher_split": annotation.official_split, "signer_id": annotation.signer_id,
            "recording_group": annotation.recording_group, "split_basis": entry.split_basis,
            "review_status": review["decision"] if review else "pending", "window_ms": window,
            "sequence_status": result.reason,
        }, live))
    return trials


def _prefix_trials(records, dataset: Path, profile: str, labels: tuple[str, ...], *, percent: int = 60) -> list[Trial]:
    """Truncate the end of a real window for a diagnostic probe."""
    from dataset.word_import import load_sequence

    trials = []
    for entry, review in records:
        if entry.label not in labels:
            continue
        sequence = load_sequence(dataset, entry)
        window = tuple(review["window_ms"]) if review else sequence.suggested_window()
        clip = None
        if window is not None:
            start, end = window
            clip = sequence.clip((start, start + (end - start) * percent // 100), profile=profile)
        trials.append(Trial(entry.id, entry.label, (clip,) if clip else (), {}))
    return trials


def _prefix_diagnostic(model: WordModel, records, dataset: Path, *, percent: int = 60) -> dict:
    trials = _prefix_trials(records, dataset, model.profile, model.labels, percent=percent)
    checked = Counter(t.label for t in trials)
    encodable = Counter(t.label for t in trials if t.clips)
    accepted = Counter(t.label for t in trials if t.clips and model.predict(t.clips[0]).label is not None)
    return {"fraction": percent / 100, "by_word": {label: {"checked": checked[label], "encodable": encodable[label],
                                                 "accepted_as_word": accepted[label]} for label in model.labels}}


def train_online_words(dataset: Path, output: Path = DEFAULT_WORD_MODEL, labels: tuple[str, ...] | None = None,
                       *, publisher_baseline: bool = False, profile: str = LEGACY_WORD_PROFILE,
                       compare_model: Path | None = None) -> dict:
    from dataset.word_import import load_entries, load_review
    from dataset.word_sources import STARTER_WORDS

    labels = STARTER_WORDS if labels is None else labels
    _check_fit(output, labels)
    if profile not in WORD_PROFILES:
        raise ValueError("Unknown word recognition profile.")
    baseline = WordModel.load(compare_model) if compare_model is not None else None
    if baseline is not None and set(baseline.labels) != set(labels):
        raise ValueError("The comparison model must use the same word labels.")
    entries = [entry for entry in load_entries(dataset) if not entry.excluded and entry.split in PARTITIONS]
    if len({entry.video.sha256 for entry in entries}) != len(entries):
        raise ValueError("The imported inventory contains repeated video hashes. Prepare it again.")
    if profile == PHASE_WORD_PROFILE:
        _check_word_groups(entries)
    partitions = {split: [] for split in PARTITIONS}
    statuses = Counter()
    for entry in entries:
        review = load_review(dataset, entry)
        status = review["decision"] if review else "pending"
        statuses[status] += 1
        wanted = labels if entry.split == "training" and profile != PHASE_WORD_PROFILE else (*labels, *WORD_CONTROLS)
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

    training = _online_trials(partitions["training"], dataset, profile, include_replay=profile == PHASE_WORD_PROFILE)
    candidate, report = _templates(training, labels, profile=profile)
    validation = _online_trials(partitions["validation"], dataset, profile)
    if profile == PHASE_WORD_PROFILE:
        prefixes = _prefix_trials(partitions["validation"], dataset, profile, labels)
        model = _calibrate_phases(candidate, validation, prefixes)
        policy = "validation_whole_windows_and_prefixes_below_competing_signs_and_controls"
    elif profile == TEMPORAL_WORD_PROFILE:
        model = _calibrate_temporal(candidate, validation)
        policy = "complete_validation_matches_below_unknown_scores_in_both_protocols"
    else:
        model, policy = _calibrate_online(candidate, validation)
    testing = _online_trials(partitions["testing"], dataset, profile)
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
    if profile != LEGACY_WORD_PROFILE or baseline is not None:
        report["prefix_diagnostic"] = _prefix_diagnostic(model, partitions["testing"], dataset)
    if baseline is not None:
        matched = _online_trials(partitions["testing"], dataset, baseline.profile)
        report["paired_baseline"] = {
            "model": str(compare_model), "model_sha256": file_digest(compare_model / "model.json"),
            "word_profile": baseline.profile,
            "shared_testing_videos": [{"sample_id": row.sample_id, "sha256": row.provenance["sha256"]} for row in testing],
            "testing": _evaluate(baseline, matched), "live_boundary_replay": _evaluate(baseline, matched, stream=True),
            "prefix_diagnostic": _prefix_diagnostic(baseline, partitions["testing"], dataset),
        }
    return _publish(model, report, output)


def _check_word_groups(entries) -> None:
    seen = {}
    for entry in entries:
        annotation = entry.video.annotation
        if annotation.official_split and annotation.official_split != entry.split:
            raise ValueError(f"Publisher split mismatch for {entry.id}.")
        for kind, value in (("recording group", annotation.recording_group), ("signer", annotation.signer_id)):
            if value and seen.setdefault((entry.video.source, kind, value), entry.split) != entry.split:
                raise ValueError(f"A known {kind} crosses word dataset partitions at {entry.id}.")

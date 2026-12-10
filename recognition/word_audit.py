"""Replay frozen Word Mode artifacts on the same publisher clips, without refitting."""

import json
from collections import Counter
from pathlib import Path

from dataset.manifest import file_digest
from dataset.word_import import load_entries, load_review, load_sequence
from recognition.word_recognition import TEMPORAL_WORD_PROFILE, WordModel
from recognition.word_training import _check_word_groups, _evaluate, _online_trials, _prefix_diagnostic


def _training_ranks(model, saved, entries, dataset):
    refs = {}
    sources = [*saved["template_sources"], *saved.get("control_sources", [])]
    included = set()
    for template, source in zip((*model.templates, *model.controls), sources, strict=True):
        key = source["take_id"]
        entry = entries[key]
        if (key in included or entry.split != "training" or entry.label != template.label
                or entry.video.sha256 != source["sha256"]):
            raise ValueError(f"Training reference disagrees with the inventory at {key}.")
        included.add(key)
        refs[id(template)] = entry

    own_removed = Counter(dict.fromkeys(model.labels, 0))
    group_removed = own_removed.copy()
    for template, source in zip(model.templates, saved["template_sources"], strict=True):
        entry = refs[id(template)]
        sequence = load_sequence(dataset, entry)
        clip = sequence.clip(tuple(source["window_ms"]), profile=model.profile)
        if clip is None:
            raise ValueError(f"Cannot reproduce training window at {entry.id}.")
        neighbours = sorted((score, other.label, refs[id(other)].id)
                            for other, score in model.template_distances(clip)
                            if other.label in model.labels and refs[id(other)].id != entry.id)
        own_removed[entry.label] += bool(neighbours and neighbours[0][1] == entry.label)
        for _, label, other_id in neighbours:
            other = entries[other_id]
            group = entry.video.annotation.recording_group
            other_group = other.video.annotation.recording_group
            if entry.video.source != other.video.source or (group and other_group and other_group != group):
                group_removed[entry.label] += label == entry.label
                break
    return {"encodable_by_word": dict(Counter(t.label for t in model.templates)),
            "own_video_removed_correct": dict(own_removed), "whole_group_removed_correct": dict(group_removed)}


def _counts(rows, labels):
    targets = [row for row in rows if row["label"] in labels]
    controls = [row for row in rows if row["label"] == "OTHER"]
    return {"target_clips": len(targets), "correct": sum(row["outcome"] == row["label"] for row in targets),
            "withheld": sum(row["outcome"] == "OTHER" for row in targets),
            "with_segment": sum(bool(row["word_candidates"]) for row in targets),
            "multiple_segments": sum(len(row["word_candidates"]) > 1 for row in targets),
            "control_clips": len(controls), "false_accepts": sum(bool(row["accepted_events"]) for row in controls)}


def _verify_replay(actual, expected):
    stored = {row["take_id"]: row for row in expected["trials"]}
    if len(stored) != len(actual["trials"]) or actual["confusion_matrix"] != expected["confusion_matrix"]:
        raise ValueError("Saved and replayed trials or confusion matrices differ.")
    for trial in actual["trials"]:
        old = stored[trial["take_id"]]
        if any(old[k] != trial[k] for k in ("label", "outcome", "accepted_events", "original_video_id")):
            raise ValueError(f"Changed prediction or clip identity at {trial['take_id']}.")
        # Early reports predate the extra candidate timestamps and hand-count fields.
        for before, after in zip(old["word_candidates"], trial["word_candidates"], strict=True):
            if any(after[key] != value for key, value in before.items()):
                raise ValueError(f"Changed candidate at {trial['take_id']}.")


def _saved_test(report, stream=False):
    if "face_tracking" in report:
        return report["testing"]["v4"]["live_replay" if stream else "isolated"]
    return (report["live_boundary_replay"] if stream else report)["testing"]


def compare_word_models(dataset: Path, paths: list[Path], *, face_cache: Path | None = None) -> dict:
    if len(paths) < 2 or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Choose at least two distinct word model directories.")
    eligible = [e for e in load_entries(dataset) if not e.excluded]
    entries = {e.id: e for e in eligible}
    if len({e.video.sha256 for e in eligible}) != len(eligible) or len(entries) != len(eligible):
        raise ValueError("Repeated video identities or hashes in the word inventory.")
    _check_word_groups(entries.values())
    reports = [json.loads((path / "evaluation.json").read_text(encoding="utf-8")) for path in paths]
    cohort = sorted(row["take_id"] for row in _saved_test(reports[0])["trials"])
    labels = tuple(reports[0]["labels"])
    if (not cohort or len(set(cohort)) != len(cohort)
            or any(key not in entries or entries[key].split != "testing" for key in cohort)):
        raise ValueError("Expected distinct test clips present in the word inventory.")
    hashes = {key: entries[key].video.sha256 for key in cohort}
    records = [(entries[key], load_review(dataset, entries[key])) for key in cohort]
    if any(review and review["decision"] != "accepted" for _, review in records):
        raise ValueError("A pinned test clip has since been rejected during review.")
    # Fix strata once, including misses from models with more restrictive encoders.
    reference = _online_trials(records, dataset, TEMPORAL_WORD_PROFILE, include_replay=False)
    hands = {r.sample_id: str(r.clips[0].hands) if r.clips else "unavailable" for r in reference}
    results = []
    for path, saved in zip(paths, reports, strict=True):
        model = WordModel.load(path)
        ids = sorted(row["take_id"] for row in _saved_test(saved)["trials"])
        if ids != cohort or model.labels != labels:
            raise ValueError("Comparison requires the identical held-out videos and target vocabulary.")
        paired = saved.get("paired_baseline")
        if paired and {r["sample_id"]: r["sha256"] for r in paired["shared_testing_videos"]} != hashes:
            raise ValueError("Pinned comparison hashes differ from the inventory.")
        pins = saved.get("testing_videos")
        if pins is not None and {r["id"]: r["sha256"] for r in pins} != hashes:
            raise ValueError("Pinned expanded-video hashes differ from the inventory.")
        report = {"model": str(path), "model_sha256": file_digest(path / "model.json")}
        if model.face_context is not None:
            from dataset.word_faces import DEFAULT_FACE_CACHE, check_cache
            from recognition.word_face_training import face_trials, probe_outcomes

            if pins is None and {r["id"]: r["sha256"] for r in saved["testing"]["videos"]} != hashes:
                raise ValueError("Pinned face comparison hashes differ from the inventory.")
            cache = face_cache or DEFAULT_FACE_CACHE
            check_cache(dataset, cache)
            trials, prefixes, single_hand = face_trials(records, dataset, cache, model)
            report["active_hand_only"] = probe_outcomes(model, single_hand)
            report["first_60_percent_outcomes"] = probe_outcomes(model, prefixes)
        else:
            trials = _online_trials(records, dataset, model.profile)
            report.update(training_raw_ranks=_training_ranks(model, saved, entries, dataset),
                          first_60_percent=_prefix_diagnostic(model, records, dataset),
                          first_80_percent=_prefix_diagnostic(model, records, dataset, percent=80))
        for name, stream in (("isolated", False), ("live_replay", True)):
            replay = _evaluate(model, trials, stream=stream)
            _verify_replay(replay, _saved_test(saved, stream))
            rows = replay["trials"]
            report[name] = {**_counts(rows, labels), "per_word": replay["per_word"],
                            "confusion_labels": replay["confusion_labels"], "confusion_matrix": replay["confusion_matrix"],
                            "known_held_out_groups": _counts(
                                [r for r in rows if entries[r["take_id"]].video.annotation.recording_group], labels),
                            "by_detected_hands": {n: _counts([r for r in rows if hands[r["take_id"]] == n], labels)
                                                  for n in sorted(set(hands.values()))}}
        results.append(report)
    return {"held_out_video_sha256": hashes, "models": results}

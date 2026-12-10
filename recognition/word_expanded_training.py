"""Train a separate Word Mode candidate on an extended, pinned public-video inventory."""

import argparse
import json
from collections import Counter
from copy import copy
from pathlib import Path

from dataset.dynamic_webcam import PARTITIONS
from dataset.manifest import file_digest
from dataset.word_faces import check_cache
from dataset.word_import import DEFAULT_WORD_DATASET, load_entries, load_review
from dataset.word_sources import STARTER_WORDS
from recognition.word_audit import _counts
from recognition.word_face_training import _fit_limits, _fit_references, face_trials, probe_outcomes
from recognition.word_recognition import PHASE_WORD_PROFILE, TEMPORAL_WORD_PROFILE, WORD_CONTROLS, WordModel
from recognition.word_training import (
    _calibrate_phases, _calibrate_temporal, _check_fit, _check_word_groups, _evaluate, _online_trials,
    _prefix_trials, _publish, _templates,
)


DATASET = Path("dataset/processed/words_online_expanded_v1")
FACE_CACHE = Path("dataset/processed/words_online_faces_expanded_v1")
BASELINE = Path("model/trained/word_signs_online_v4")
OUTPUT = Path("model/trained/word_signs_online_v5")


def _partitions(dataset, parent, use_pending):
    manifest = json.loads((dataset / "inventory.json").read_text(encoding="utf-8"))
    if manifest.get("parent_inventory_sha256") != file_digest(parent / "inventory.json"):
        raise ValueError("Choose the exact parent inventory used during word expansion.")
    inventory = load_entries(dataset)
    entries = [e for e in inventory if not e.excluded]
    if len({e.id for e in inventory}) != len(inventory) or len({e.video.sha256 for e in entries}) != len(entries):
        raise ValueError("Repeated video identity or content in the active expanded dataset.")
    _check_word_groups(entries)
    old_all = {e.id: e for e in load_entries(parent)}
    if set(old_all) - {e.id for e in inventory}:
        raise ValueError("The expanded inventory omits previously catalogued recordings.")
    old = {key: e for key, e in old_all.items() if not e.excluded}
    by_id = {e.id: e for e in entries}
    for entry in entries:
        prior = old_all.get(entry.id)
        if (entry.split not in PARTITIONS or prior and (
                prior.excluded or prior.split != entry.split or prior.video.sha256 != entry.video.sha256
                or prior.video.annotation != entry.video.annotation)):
            raise ValueError(f"A parent recording changed content, annotation or split at {entry.id}.")
        if (prior is None and entry.video.source in manifest.get("holdout_sources", ())
                and entry.video.annotation.official_split is None and entry.split != "testing"):
            raise ValueError(f"A source-holdout video was assigned to development at {entry.id}.")
    for pair in manifest["near_duplicate_pairs"]:
        one, two = (by_id.get(key) for key in pair)
        if one and two and one.split != two.split:
            raise ValueError("A possible near-duplicate crosses expanded partitions.")
    if not any(e.id not in old and e.label in STARTER_WORDS for e in entries):
        raise ValueError("The expanded inventory contains no new target videos.")
    partitions = {split: [] for split in PARTITIONS}
    statuses = Counter()
    for entry in entries:
        if entry.label not in (*STARTER_WORDS, *WORD_CONTROLS):
            continue
        review = load_review(dataset, entry)
        status = review["decision"] if review is not None else "pending"
        statuses[status] += 1
        if status == "accepted" or status == "pending" and use_pending:
            partitions[entry.split].append((entry, review))
    for split, records in partitions.items():
        prompts = {entry.label for entry, _ in records}
        if not set(STARTER_WORDS) <= prompts or not prompts.intersection(WORD_CONTROLS):
            raise ValueError(f"{split} needs all four words and controls with a usable review status.")
    return partitions, old, manifest, statuses


def _protocols(model, trials, hands):
    results = {}
    provenance = {t.sample_id: t.provenance for t in trials}
    for name, live in (("isolated", False), ("live_replay", True)):
        report = _evaluate(model, trials, stream=live)
        rows = report["trials"]
        report["coverage"] = _counts(rows, model.labels)
        report["by_detected_hands"] = {count: _counts(
            [r for r in rows if hands[r["take_id"]] == count], model.labels) for count in ("1", "2", "unavailable")}
        report["by_source"] = {source: _counts([r for r in rows if r["source"] == source], model.labels)
                               for source in sorted({r["source"] for r in rows})}
        for field in ("recording_group", "signer_id"):
            subset = [r for r in rows if provenance[r["take_id"]][field]]
            report[f"with_known_{field}"] = _counts(subset, model.labels) | {"groups": len({
                (r["source"], provenance[r["take_id"]][field]) for r in subset})}
        clips = [c for t in trials for c in (t.live_clips if live else t.clips)]
        report["available_face_descriptors"] = sum(c.face is not None for c in clips)
        results[name] = report
    return results


def _evaluate_variant(model, trials, prefixes, hands):
    outcomes = probe_outcomes(model, prefixes)
    return _protocols(model, trials, hands) | {
        "first_60_percent": outcomes, "prefixes_with_segment": sum(bool(row.clips) for row in prefixes),
        "prefixes_accepted": sum(n for votes in outcomes.values() for label, n in votes.items() if label != "WITHHELD"),
    }


def _selection_key(report):
    isolated, live = report["isolated"], report["live_replay"]
    false_accepts = isolated["false_accepts_other"] + live["false_accepts_other"]
    # Put unknown rejection first. Give macro live recall twice the weight of
    # macro isolated recall, with a cost for accepting a truncated prefix.
    # classification_report includes OTHER. Use target-word macro recall only.
    def recall(result):
        metrics = result["per_word"]
        return sum(v["accuracy"] for v in metrics.values()) / len(metrics)
    prefix_rate = report["prefixes_accepted"] / sum(v["videos"] for v in isolated["per_word"].values())
    return -false_accepts, 2 * recall(live) + recall(isolated) - 2 * prefix_rate, -prefix_rate


def _hand_strata(trials):
    return {t.sample_id: str(t.clips[0].hands) if t.clips else "unavailable" for t in trials}


def _subset_protocols(model, trials, ids, hands):
    selected = [t for t in trials if t.sample_id in ids]
    return _protocols(model, selected, hands) if any(t.label in model.labels for t in selected) else None


def train_expanded_words(dataset=DATASET, parent=DEFAULT_WORD_DATASET, cache=FACE_CACHE, baseline=BASELINE,
                         output=OUTPUT, *, publisher_baseline=False, validation_only=False):
    if not validation_only:
        _check_fit(output, STARTER_WORDS)
    face_stats = check_cache(dataset, cache)
    partitions, old, manifest, statuses = _partitions(dataset, parent, publisher_baseline)
    train, valid = (partitions[k] for k in ("training", "validation"))
    templates, sources = _templates(_online_trials(train, dataset, PHASE_WORD_PROFILE), STARTER_WORDS,
                                     profile=PHASE_WORD_PROFILE)
    val, prefixes, _ = face_trials(valid, dataset, cache, templates)
    phases = _calibrate_phases(templates, val, prefixes)
    context, _ = _fit_references(phases, sources, {e.id: e for e, _ in train}, dataset, cache)
    context.limits = _fit_limits(context, phases._phases, val, prefixes)
    with_face = copy(phases)
    with_face.face_context = context

    alternate, alternate_sources = _templates(
        _online_trials([(e, r) for e, r in train if e.label in STARTER_WORDS], dataset, TEMPORAL_WORD_PROFILE,
                       include_replay=False), STARTER_WORDS, profile=TEMPORAL_WORD_PROFILE)
    trajectory_val = _online_trials(valid, dataset, TEMPORAL_WORD_PROFILE)
    trajectory_prefix = _prefix_trials(valid, dataset, TEMPORAL_WORD_PROFILE, alternate.labels)
    temporal = _calibrate_temporal(alternate, trajectory_val)
    models = {"hand_phases": phases, "face_phases": with_face, "hand_temporal": temporal}
    # In a tie prefer the simpler phase model with no additional detector.
    dev_hands = _hand_strata(val)
    dev_sets = {name: (trajectory_val, trajectory_prefix) if model is temporal else (val, prefixes)
                for name, model in models.items()}
    validation = {name: _evaluate_variant(model, *dev_sets[name], dev_hands) for name, model in models.items()}
    winner = max(models, key=lambda n: _selection_key(validation[n]))
    chosen = models[winner]
    report = {"dataset": str(dataset), "inventory_sha256": file_digest(dataset / "inventory.json"),
              "parent_inventory_sha256": manifest["parent_inventory_sha256"], "publisher_baseline": publisher_baseline,
              "review_status_counts": dict(statuses), "model_selected_on_validation": winner,
              "selection_policy": "minimize unknown acceptances, then 2*live macro recall + isolated macro recall - 2*prefix acceptance rate",
              "face_cache_summary": face_stats, "validation_experiments": validation,
              "validation": validation[winner]["isolated"],
              "training": {"phase_templates": sources["training_templates"],
                           "temporal_templates": alternate_sources["training_templates"],
                           "face_descriptors": sum(r is not None for r in context.references),
                           "control_phase_templates": len(phases.controls),
                           "accuracy": None, "reason": "Training templates would be their own nearest neighbors."}}
    if validation_only:
        return report

    # Development features and selection are finished before reading test sequences.
    testing = partitions["testing"]
    phase_test, phase_prefix, phase_one = face_trials(testing, dataset, cache, phases)
    trajectory_test = _online_trials(testing, dataset, TEMPORAL_WORD_PROFILE)
    trajectory_test_prefix = _prefix_trials(testing, dataset, TEMPORAL_WORD_PROFILE, temporal.labels)
    hands = _hand_strata(phase_test)
    test_sets = {name: (trajectory_test, trajectory_test_prefix) if model is temporal else (phase_test, phase_prefix)
                 for name, model in models.items()}
    tests = {name: _evaluate_variant(model, *test_sets[name], hands) for name, model in models.items()}
    for name in ("hand_phases", "face_phases"):
        tests[name]["active_hand_only"] = probe_outcomes(models[name], phase_one)

    older = WordModel.load(baseline)
    if set(older.labels) != set(STARTER_WORDS) or older.profile != PHASE_WORD_PROFILE or older.face_context is None:
        raise ValueError("Choose the four-word v4 phase model.")
    frozen = json.loads((baseline / "evaluation.json").read_text(encoding="utf-8"))
    pins = {r["id"]: r["sha256"] for r in frozen["testing"]["videos"]}
    if any(key not in old or old[key].split != "testing" or old[key].video.sha256 != digest for key, digest in pins.items()):
        raise ValueError("The v4 held-out hashes do not match the parent inventory.")
    v4_development = {key for key, entry in old.items() if entry.split != "testing"}
    # A pinned related-recording conflict in the expansion could be development
    # data for v4. Do not count those videos as held out for both versions.
    contaminated = {key for conflict in manifest["split_conflicts"]
                    if v4_development.intersection(conflict["sample_ids"]) for key in conflict["sample_ids"]}
    comparable = {entry.id for entry, _ in testing} - contaminated
    original = comparable & pins.keys()
    added = comparable - old.keys()
    chosen_trials, _ = test_sets[winner]
    paired = {}
    historical = {entry.id for entry, _ in testing} & pins.keys()
    for name, ids in (("historical_original_v4", historical), ("original_v4", original),
                      ("new", added), ("all_comparable", comparable)):
        paired[name] = {"v4": _subset_protocols(older, phase_test, ids, hands),
                        "v5": _subset_protocols(chosen, chosen_trials, ids, hands)}
        for version, model, rows in (("v4", older, phase_prefix), ("v5", chosen, test_sets[winner][1])):
            if evaluation := paired[name][version]:
                evaluation["first_60_percent"] = probe_outcomes(model, [row for row in rows if row.sample_id in ids])
    report.update(
        sources if chosen is not temporal else alternate_sources,
        testing_experiments=tests, testing=tests[winner]["isolated"],
        live_boundary_replay={"validation": validation[winner]["live_replay"], "testing": tests[winner]["live_replay"]},
        paired_with_v4=paired, baseline_sha256=file_digest(baseline / "model.json"),
        withheld_from_paired_comparison=sorted(contaminated.intersection(t.sample_id for t in phase_test)),
        testing_videos=[{"id": t.sample_id, "sha256": t.provenance["sha256"]} for t in phase_test],
        label_distance_limits=chosen.label_limits,
    )
    return _publish(chosen, report, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name, default in (("dataset", DATASET), ("parent", DEFAULT_WORD_DATASET), ("cache", FACE_CACHE),
                          ("baseline", BASELINE), ("output", OUTPUT)):
        cli.add_argument(f"--{name}", type=Path, default=default)
    cli.add_argument("--publisher-baseline", action="store_true", help="Allow clearly marked unreviewed publisher labels.")
    cli.add_argument("--validation-only", action="store_true", help="Compare features using development data and save no model.")
    try:
        result = train_expanded_words(**vars(cli.parse_args()))
    except (OSError, ValueError, KeyError) as error:
        cli.exit(1, f"{error}\n")
    print("Selected on development data:", result["model_selected_on_validation"])
    for split in ("validation_experiments", "testing_experiments"):
        for name, row in result.get(split, {}).items():
            print(split, name, "isolated", row["isolated"]["coverage"], "live", row["live_replay"]["coverage"],
                  "prefixes accepted", row["prefixes_accepted"])

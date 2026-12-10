"""Fit an optional greeting context from the exact public-video windows in a frozen v3 model."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from dataset.manifest import file_digest
from dataset.word_faces import DEFAULT_FACE_CACHE, check_cache, load_faces
from dataset.word_import import DEFAULT_WORD_DATASET, load_entries, load_review, load_sequence
from recognition.word_audit import _counts, _verify_replay
from recognition.word_face import GREETINGS, FaceContext, face_descriptor, hand_face_position
from recognition.word_recognition import MAX_WORD_DISTANCE, PHASE_WORD_PROFILE, WordModel, rank_word
from recognition.word_temporal import associate_hands
from recognition.word_training import _check_word_groups, _evaluate, _online_trials, _prefix_trials, phase_limits
from utils.artifacts import staged_output


DEFAULT_BASELINE = Path("model/trained/word_signs_online_v3")
DEFAULT_OUTPUT = Path("model/trained/word_signs_online_v4")


def _positions(sequence, faces):
    if not sequence.width or not sequence.height:
        return [(f.timestamp_ms, None) for f in sequence.frames]
    aspect = sequence.height / sequence.width
    return [(f.timestamp_ms, hand_face_position(f.hands, faces[f.timestamp_ms], aspect) if f.valid else None)
            for f in sequence.frames]


def _attach(clips, rows):
    return tuple(replace(clip, face=face_descriptor(rows, clip.start_ms, clip.end_ms)) for clip in clips)


def _one_hand(sequence):
    """Diagnostic only. Retain the track with the greatest robust wrist excursion."""
    aspect = sequence.height / sequence.width
    mapping = dict(associate_hands([(f.timestamp_ms, f.hands) for f in sequence.frames if f.valid and f.hands], aspect))
    wrists = defaultdict(list)
    for hands in mapping.values():
        for hand in hands:
            wrist = hand.observation.landmarks[0]
            wrists[hand.track_id].append((wrist.x, aspect * wrist.y))
    if len(wrists) != 2:
        return None
    active = max(sorted(wrists), key=lambda k: np.linalg.norm(
        np.quantile(wrists[k], 0.9, axis=0) - np.quantile(wrists[k], 0.1, axis=0)))
    return replace(sequence, frames=tuple(replace(f, hands=tuple(
        h for h in mapping.get(f.timestamp_ms, ()) if h.track_id == active)) for f in sequence.frames))


def face_trials(records, dataset, cache, model):
    complete = _online_trials(records, dataset, model.profile)
    partial = {t.sample_id: t for t in _prefix_trials(records, dataset, model.profile, model.labels)}
    normal, prefixes, one_hand = [], [], []
    for (entry, _), trial in zip(records, complete, strict=True):
        seq = load_sequence(dataset, entry)
        faces = load_faces(cache, entry, seq)
        rows = _positions(seq, faces)
        normal.append(replace(trial, clips=_attach(trial.clips, rows), live_clips=_attach(trial.live_clips, rows)))
        if prefix := partial.get(entry.id):
            prefixes.append(replace(prefix, clips=_attach(prefix.clips, rows)))
        if trial.clips and trial.clips[0].hands == 2:
            observed = _one_hand(seq)
            clip = observed.clip(trial.provenance["window_ms"], profile=model.profile) if observed else None
            clips = _attach((clip,), _positions(observed, faces)) if clip else ()
            one_hand.append(replace(trial, clips=clips, live_clips=()))
    return normal, prefixes, one_hand


def _fit_references(model, saved, entries, dataset, cache):
    refs, ids, locations = [], set(), defaultdict(list)
    for template, source in zip((*model.templates, *model.controls),
                                saved["template_sources"] + saved["control_sources"], strict=True):
        entry = entries[source["take_id"]]
        if (entry.id in ids or entry.split != "training" or entry.label != template.label
                or entry.video.sha256 != source["sha256"]):
            raise ValueError(f"Invalid training reference at {entry.id}.")
        ids.add(entry.id)
        review = load_review(dataset, entry)
        window = tuple(source["template_window_ms"])
        if review and (review["decision"] != "accepted" or tuple(review["window_ms"]) != window):
            raise ValueError(f"The review for {entry.id} has changed since v3 was fitted.")
        seq = load_sequence(dataset, entry)
        clip = seq.clip(window, profile=model.profile)
        if clip is None or clip.hands != template.hands or not np.allclose(
                clip.features, template.features, rtol=0, atol=1e-12):
            raise ValueError(f"Could not reproduce the hand reference window at {entry.id}.")
        rows = _positions(seq, load_faces(cache, entry, seq))
        descriptor = face_descriptor(rows, *window)
        refs.append(descriptor)
        if descriptor is not None:
            values = [v for ts, v in rows if window[0] <= ts <= window[1] and v is not None]
            locations[entry.video.source, entry.label].append(np.quantile(values, .1, axis=0))
    summary = [{"source": source, "label": label, "training_clips": len(items),
                "median_of_clip_p10": np.median(items, axis=0).tolist()}
               for (source, label), items in sorted(locations.items())]
    return FaceContext(tuple(refs), {}), summary


def _fit_limits(context, phases, records, prefixes, *, with_location=True):
    def candidate(clip):
        if clip.face is None:
            return None
        joint, spatial = context.scores(phases, clip, with_location=with_location)
        vote = rank_word(joint, {}, MAX_WORD_DISTANCE)
        if vote.label in GREETINGS and (not with_location or rank_word(spatial, {}, float("inf")).label == vote.label):
            return vote
        return None

    return phase_limits(GREETINGS, records, prefixes, candidate)


def probe_outcomes(model, trials):
    outcomes = defaultdict(Counter)
    for row in trials:
        label = model.predict(row.clips[0]).label if row.clips else None
        outcomes[row.label][label or "WITHHELD"] += 1
    return dict(outcomes)


def _protocols(model, trials):
    result = {}
    known_groups = {t.sample_id for t in trials if t.provenance["recording_group"]}
    for name, live in (("isolated", False), ("live_replay", True)):
        outcome = _evaluate(model, trials, stream=live)
        outcome["held_out_recording_groups"] = _counts(
            [r for r in outcome["trials"] if r["take_id"] in known_groups], model.labels)
        outcome["descriptor_windows"] = sum(c.face is not None for t in trials for c in (t.live_clips if live else t.clips))
        result[name] = outcome
    return result


def prepare_face_words(dataset=DEFAULT_WORD_DATASET, cache=DEFAULT_FACE_CACHE, baseline=DEFAULT_BASELINE,
                       output=DEFAULT_OUTPUT, *, validation_only=False):
    if not validation_only and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Choose a new candidate directory: {output}")
    tracking = check_cache(dataset, cache)
    entries = [e for e in load_entries(dataset) if not e.excluded]
    if len({e.video.sha256 for e in entries}) != len(entries) or len({e.id for e in entries}) != len(entries):
        raise ValueError("Repeated word video identity or SHA-256.")
    _check_word_groups(entries)
    index = {e.id: e for e in entries}
    base = WordModel.load(baseline)
    if base.profile != PHASE_WORD_PROFILE or base.face_context is not None:
        raise ValueError("Choose the hand-only v3 phase baseline.")
    saved = json.loads((baseline / "evaluation.json").read_text(encoding="utf-8"))
    if not set(GREETINGS) <= set(base.labels):
        raise ValueError("The hand baseline must include both greetings.")
    ctx, sign_locations = _fit_references(base, saved, index, dataset, cache)

    def cohort(split):
        stored = saved[split]["trials"]
        records = []
        for row in stored:
            e = index[row["take_id"]]
            review = load_review(dataset, e)
            if (e.split != split or e.label != row["intended_prompt"] or e.video.annotation.video_id != row["original_video_id"]
                    or review and review["decision"] != "accepted"):
                raise ValueError(f"Pinned {split} video changed at {e.id}.")
            records.append((e, review))
        if len({e.id for e, _ in records}) != len(records):
            raise ValueError(f"Repeated video in pinned {split} cohort.")
        return records

    val, val_prefix, val_one = face_trials(cohort("validation"), dataset, cache, base)
    ctx.limits = _fit_limits(ctx, base._phases, val, val_prefix)
    candidate = WordModel.load(baseline)
    candidate.face_context = ctx

    # Same cross-hand correspondence and validation protocol, without face distances
    # or a face vote. This distinguishes the added geometry from relaxing hand count.
    relaxed = FaceContext(ctx.references, _fit_limits(ctx, base._phases, val, val_prefix, with_location=False))
    class HandCorrespondenceAblation:
        def resolve(self, phases, clip, hand):
            return relaxed.resolve(phases, clip, hand, with_location=False)
    ablation = WordModel.load(baseline)
    ablation.face_context = HandCorrespondenceAblation()
    report = {"baseline_sha256": file_digest(baseline / "model.json"), "face_tracking": tracking,
              "labels": base.labels, "training_locations": sign_locations, "limits": ctx.limits,
              "hand_correspondence_only_limits": relaxed.limits, "publisher_baseline": saved["publisher_baseline"],
              "training_references": [{"id": s["take_id"], "sha256": s["sha256"], "window_ms": s["template_window_ms"],
                                       "descriptor_available": r is not None} for s, r in zip(
                  saved["template_sources"] + saved["control_sources"], ctx.references, strict=True)]}

    def evaluate_split(split, normal, prefixes, one):
        variants = {}
        for name, model in (("v3", base), ("v4", candidate), ("hand_correspondence_only", ablation)):
            protocols = _protocols(model, normal)
            if name == "v3":
                for mode, stored in (("isolated", saved), ("live_replay", saved["live_boundary_replay"])):
                    _verify_replay(protocols[mode], stored[split])
            variants[name] = {**protocols, "active_hand_only": probe_outcomes(model, one),
                              "first_60_percent": probe_outcomes(model, prefixes)}
        absent = [replace(t, clips=tuple(replace(c, face=None) for c in t.clips),
                          live_clips=tuple(replace(c, face=None) for c in t.live_clips)) for t in normal]
        for mode, out in _protocols(candidate, absent).items():
            _verify_replay(out, variants["v3"][mode])
        variants["absent_faces_matched_v3_in_both_protocols"] = len(absent)
        variants["videos"] = [{"id": t.sample_id, "sha256": t.provenance["sha256"], "source": t.provenance["source"],
                               "group": t.provenance["recording_group"]} for t in normal]
        return variants

    report["validation"] = evaluate_split("validation", val, val_prefix, val_one)
    if validation_only:
        return report
    # All context references, match rules and cutoffs are frozen before loading test windows.
    test = cohort("testing")
    pinned = {r["sample_id"]: r["sha256"] for r in saved["paired_baseline"]["shared_testing_videos"]}
    if {e.id: e.video.sha256 for e, _ in test} != pinned:
        raise ValueError("Testing videos disagree with the frozen comparison hashes.")
    report["testing"] = evaluate_split("testing", *face_trials(test, dataset, cache, base))
    with staged_output(output) as stage:
        (stage / "model.json").write_text(json.dumps(candidate.document(), separators=(",", ":"), allow_nan=False),
                                          encoding="utf-8")
        (stage / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name, default in (("dataset", DEFAULT_WORD_DATASET), ("cache", DEFAULT_FACE_CACHE),
                          ("baseline", DEFAULT_BASELINE), ("output", DEFAULT_OUTPUT)):
        cli.add_argument(f"--{name}", type=Path, default=default)
    cli.add_argument("--validation-only", action="store_true", help="Run development comparisons without reading test windows or publishing.")
    result = prepare_face_words(**vars(cli.parse_args()))
    for split in ("validation", "testing"):
        if split in result:
            for name in ("v3", "hand_correspondence_only", "v4"):
                row = result[split][name]
                print(split, name, "isolated", row["isolated"]["per_word"], "live replay", row["live_replay"]["per_word"],
                      "one-hand probe", row["active_hand_only"], "prefixes", row["first_60_percent"])

"""Replay the frozen expanded Word Mode benchmark through the camera's decision path."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from dataset.media import frame_stream
from dataset.word_faces import check_cache, load_faces
from dataset.word_import import load_entries, load_review, load_sequence
from hand_tracking.body import POSE_MODEL, POSE_SHA256, BodyTracker
from hand_tracking.detector import HandDetector
from hand_tracking.face import FACE_MODEL, FACE_MODEL_SHA256, FaceTracker
from recognition.live_recognition import _LiveWords
from recognition.word_audit import _verify_replay
from recognition.word_body import LiveBodyTrace
from recognition.word_expanded_training import BASELINE, DATASET, FACE_CACHE, OUTPUT, _hand_strata, _protocols
from recognition.word_face_training import face_trials, probe_outcomes
from recognition.word_phases import describe_phases, phase_distance
from recognition.word_recognition import WordModel


def _timing(nanoseconds):
    ms = np.asarray(nanoseconds) / 1e6
    return {"frames": len(ms), "mean_ms": float(ms.mean()), "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)), "processing_fps": float(1_000 / ms.mean())}


def _media_check(records, models, *, body_stream=None):
    """Decode the originals once. Both boundary modes see the very same fresh observations."""
    inventory = json.loads((DATASET / "inventory.json").read_text(encoding="utf-8"))
    if file_digest(HAND_MODEL_PATH) != inventory["hand_model_sha256"] or file_digest(FACE_MODEL) != FACE_MODEL_SHA256:
        raise ValueError("The installed detectors differ from the pinned extractors.")
    if body_stream is not None and (
        body_stream not in models or "corrected" not in models or file_digest(POSE_MODEL) != POSE_SHA256
    ):
        raise ValueError("The body comparison requires the pinned pose detector and a named comparison stream.")
    counts, timings, events = Counter(), defaultdict(list), {}
    for entry, _ in records:
        if file_digest(entry.video.path) != entry.video.sha256:
            raise ValueError(f"Changed source video at {entry.id}.")
        seq = load_sequence(DATASET, entry)
        anchors = load_faces(FACE_CACHE, entry, seq)
        clock = json.loads((DATASET / "sequences" / f"{entry.id}.json").read_text(encoding="utf-8"))["presentation_clock"]
        dec = frame_stream(entry.video.path)
        streams = {k: _LiveWords(m, False, end_hold=(k == "corrected" or k == body_stream)) for k, m in models.items()}
        events[entry.id] = {k: [] for k in streams}
        trace = LiveBodyTrace() if body_stream is not None else None
        with (HandDetector(HAND_MODEL_PATH) as tracker, FaceTracker() as face,
              BodyTracker() if body_stream is not None else nullcontext() as pose):
            try:
                for cached, pts in zip(seq.frames, clock, strict=True):
                    begin = perf_counter_ns()
                    frame = next(dec)
                    if (frame.timestamp_ms != cached.timestamp_ms or frame.bgr is None
                            or frame.bgr.shape[:2] != (seq.height, seq.width)
                            or [frame.source_pts, [frame.time_base.numerator, frame.time_base.denominator]] != pts):
                        raise ValueError(f"Decoded dimensions or presentation clock changed at {entry.id}.")
                    hands = tracker.detect(frame.bgr, timestamp_ms=frame.timestamp_ms)
                    anchor = face.observe(frame.bgr, frame.timestamp_ms)
                    shared_ns = perf_counter_ns() - begin
                    counts["frames"] += 1
                    counts["hand_count_mismatches"] += len(hands) != len(cached.hands)
                    counts["track_id_mismatches"] += tuple(h.track_id for h in hands) != tuple(h.track_id for h in cached.hands)
                    counts["hand_observation_mismatches"] += hands != cached.hands or not cached.valid
                    counts["face_observation_mismatches"] += anchor != anchors[frame.timestamp_ms]
                    results = {}
                    for name, words in streams.items():
                        begin = perf_counter_ns()
                        result = words.update(frame.timestamp_ms, hands, seq.height / seq.width, valid=True, face=anchor)
                        if name == body_stream:
                            body = pose.observe(frame.bgr, frame.timestamp_ms)
                            trace.update(frame.timestamp_ms, hands, body, seq.height / seq.width, words.scored_clip)
                        timings[name].append(shared_ns + perf_counter_ns() - begin)
                        results[name] = result
                        event = result[1]
                        if event:
                            events[entry.id][name].append(event.label)
                    if body_stream is not None:
                        counts["body_decision_mismatches"] += results["corrected"] != results[body_stream]
                if next(dec, None) is not None:
                    raise ValueError(f"The video gained frames at {entry.id}.")
            finally:
                dec.close()
    return {"verified_videos": len(records), **counts,
            "decode_detectors_and_word_update": {k: _timing(v) for k, v in timings.items()}, "events": events}


def _replay(model, seq, anchors, trial, *, end_hold):
    words = _LiveWords(model, False, end_hold=end_hold)
    clips, endpoints, events, latency = [], [], [], []
    if model.face_context is None:
        trial = replace(trial, clips=tuple(replace(c, face=None) for c in trial.clips))
    isolated = trial.clips[0] if trial.clips else None
    reference = describe_phases(isolated.features[:isolated.hands]) if isolated is not None else None
    for frame in seq.frames:
        tick = frame.timestamp_ms
        begin = perf_counter_ns()
        _, event, _, _ = words.update(tick, frame.hands, seq.height / seq.width,
                                      valid=frame.valid, face=anchors[tick])
        latency.append(perf_counter_ns() - begin)
        if event is not None:
            events.append((tick, event.label))
        clip = words.scored_clip
        if clip is not None:
            clips.append(clip)
            endpoints.append({"observed_ms": tick, "boundary": words._segmenter.boundary,
                              "start_ms": clip.start_ms, "end_ms": clip.end_ms,
                              "matched_isolated_hand_features": isolated is not None
                              and np.array_equal(clip.features, isolated.features),
                              "phase_distance_to_isolated": phase_distance(
                                  describe_phases(clip.features[:clip.hands]), reference,
                                  clip.end_ms - clip.start_ms, isolated.end_ms - isolated.start_ms)
                              if isolated is not None and clip.hands == isolated.hands else None,
                              "face_mean_abs_delta": float(np.abs(clip.face - isolated.face).mean())
                              if clip.face is not None and isolated is not None and isolated.face is not None else None,
                              "face_descriptor": clip.face is not None})
    trace = {"boundaries": endpoints, "events": events, "final_status": words._segmenter.status}
    return replace(trial, live_clips=tuple(clips)), trace, latency


def compare(split="testing", *, verify_media=False):
    saved = json.loads((OUTPUT / "evaluation.json").read_text(encoding="utf-8"))
    if (saved["inventory_sha256"] != file_digest(DATASET / "inventory.json")
            or saved["baseline_sha256"] != file_digest(BASELINE / "model.json")):
        raise ValueError("The expanded inventory or the v4 baseline has changed.")
    check_cache(DATASET, FACE_CACHE)
    records = [(e, load_review(DATASET, e)) for e in load_entries(DATASET) if e.split == split and not e.excluded]
    pins = {e.id: e.video.sha256 for e, _ in records}
    if any(r and r["decision"] != "accepted" for _, r in records):
        raise ValueError(f"A {split} clip has been withheld in human review.")
    expected = saved["paired_with_v4"]["all_comparable"]
    shared = {r["take_id"] for r in expected["v4"]["isolated"]["trials"]}
    if split == "testing" and (pins != {r["id"]: r["sha256"] for r in saved["testing_videos"]}
                               or shared != pins.keys() - set(saved["withheld_from_paired_comparison"])):
        raise ValueError("Test videos or the protected shared cohort differ from the saved benchmark.")

    v5 = WordModel.load(OUTPUT)
    hand_only = copy(v5)
    hand_only.face_context = None
    models = {"v5": v5, "corrected": v5, "corrected_hand_only": hand_only}
    if split == "testing":
        models["v4"] = WordModel.load(BASELINE)
    trials, prefixes, _ = face_trials(records, DATASET, FACE_CACHE, v5)
    hands = _hand_strata(trials)
    traces, outcomes, timings = {}, defaultdict(list), defaultdict(list)
    for (entry, _), trial in zip(records, trials, strict=True):
        seq = load_sequence(DATASET, entry)
        anchors = load_faces(FACE_CACHE, entry, seq)
        seen = [f.timestamp_ms for f in seq.frames if f.valid and f.hands]
        trace = {"source": entry.video.source, "label": entry.label, "frames": len(seq.frames),
                 "track_ids": sorted({h.track_id for f in seq.frames for h in f.hands}),
                 "hand_counts": dict(Counter(len(f.hands) for f in seq.frames)),
                 "max_hand_gap_ms": max((b - a for a, b in zip(seen, seen[1:])), default=None),
                 "last_frame_ms": seq.frames[-1].timestamp_ms if seq.frames else None,
                 "face_frames": sum(a is not None for a in anchors.values()),
                 "isolated_window_ms": trial.provenance["window_ms"], "streams": {}}
        traces[entry.id] = trace
        for name, model in models.items():
            if name == "v4" and entry.id not in shared:
                continue
            replay, stream, ns = _replay(model, seq, anchors, trial, end_hold=name.startswith("corrected"))
            outcomes[name].append(replay)
            timings[name].extend(ns)
            trace["streams"][name] = stream

    def score(name, cohort):
        model = models[name]
        subset = [t for t in outcomes[name] if t.sample_id in cohort]
        report = _protocols(model, subset, hands)
        report["first_60_percent"] = probe_outcomes(model, [p for p in prefixes if p.sample_id in cohort])
        early = 0
        for row in report["live_replay"]["trials"]:
            trace = traces[row["take_id"]]
            events = trace["streams"][name]["events"]
            if [label for _, label in events] != row["accepted_events"]:
                raise ValueError(f"Replay decisions differ from delivered live events at {row['take_id']}.")
            if trace["label"] in model.labels and trace["isolated_window_ms"] is not None:
                lo, hi = trace["isolated_window_ms"]
                # A causal replay cut at this frame has exactly these earlier events.
                early += any(t <= lo + (hi - lo) * 60 // 100 for t, _ in events)
        report["live_first_60_percent_accepted"] = early
        return report

    full = {name: score(name, pins) for name in models if name != "v4"}
    _verify_replay(full["v5"]["isolated"], saved[split])
    _verify_replay(full["v5"]["live_replay"], saved["live_boundary_replay"][split])
    if full["v5"]["first_60_percent"] != saved[f"{split}_experiments"]["face_phases"]["first_60_percent"]:
        raise ValueError("The isolated first-60% benchmark changed.")
    report = {"split": split, "pins": pins, "full": full, "traces": traces,
              "inventory_sha256": saved["inventory_sha256"], "v4_model_sha256": saved["baseline_sha256"],
              "v5_and_corrected_model_sha256": file_digest(OUTPUT / "model.json"),
              "word_update_only": {k: _timing(v) for k, v in timings.items()}}
    if split == "testing":
        paired = {name: score(name, shared) for name in ("v4", "v5", "corrected")}
        for name in ("v4", "v5"):
            for protocol in ("isolated", "live_replay"):
                _verify_replay(paired[name][protocol], expected[name][protocol])
            if paired[name]["first_60_percent"] != expected[name]["first_60_percent"]:
                raise ValueError(f"The shared {name} prefix benchmark changed.")
        report["shared"] = paired
    if verify_media:
        media = _media_check(records, {k: m for k, m in models.items() if k != "corrected_hand_only"})
        media["cached_event_mismatches"] = {
            name: sum(labels[name] != [label for _, label in traces[key]["streams"][name]["events"]]
                      for key, labels in media["events"].items() if name in traces[key]["streams"])
            for name in media["decode_detectors_and_word_update"]}
        report["media"] = media
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "testing"), default="testing")
    parser.add_argument("--verify-media", action="store_true", help="Re-decode and time both detectors on the originals.")
    parser.add_argument("--output", type=Path, required=True, help="New local JSON report path.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new report path: {args.output}")
    report = compare(args.split, verify_media=args.verify_media)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    for cohort in ("full", "shared"):
        for name, result in report.get(cohort, {}).items():
            print(cohort, name, result["live_replay"]["coverage"])

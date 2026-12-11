"""Extract sparse torso references against the pinned public word video clocks."""

import argparse
import json
from collections import Counter
from contextlib import closing
from dataclasses import astuple
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from dataset.manifest import file_digest
from dataset.media import frame_stream
from dataset.word_import import load_entries, load_sequence
from hand_tracking.body import POSE_INTERVAL_MS, POSE_MODEL, POSE_SHA256, BodyReference, BodyTracker
from utils.artifacts import staged_output


BODY_CACHE = Path("dataset/processed/words_online_body_lite_v1")
EXPANDED_WORDS = Path("dataset/processed/words_online_expanded_v1")


def extract_bodies(dataset=EXPANDED_WORDS, output=BODY_CACHE):
    if not POSE_MODEL.is_file() or file_digest(POSE_MODEL) != POSE_SHA256:
        raise ValueError("Install the pinned pose bundle from model/assets/README.md.")
    entries = [e for e in load_entries(dataset) if not e.excluded]
    if not entries:
        raise ValueError("The public word inventory has no active clips.")
    totals, latency = Counter(), []
    with staged_output(output) as stage:
        for e in entries:
            if file_digest(e.video.path) != e.video.sha256:
                raise ValueError(f"Changed source media at {e.id}.")
            seq = load_sequence(dataset, e)
            samples, clock = [], []
            with BodyTracker() as tracker, closing(frame_stream(e.video.path)) as video:
                for f, raw in zip(seq.frames, video, strict=True):
                    if (f.timestamp_ms != raw.timestamp_ms or raw.bgr is not None
                            and raw.bgr.shape[:2] != (seq.height, seq.width)):
                        raise ValueError(f"Pose and hand source clocks or dimensions differ at {e.id}.")
                    previous = tracker.calls
                    begin = perf_counter_ns()
                    body = tracker.observe(raw.bgr, f.timestamp_ms)
                    elapsed = (perf_counter_ns() - begin) / 1e6
                    if tracker.calls != previous or tracker.status == "invalid_frame":
                        samples.append([tracker.status, astuple(body) if body else None])
                        if tracker.calls != previous:
                            latency.append(elapsed)
                    clock.append([f.timestamp_ms, len(samples) - 1])
                    totals[tracker.status] += 1
            doc = {"id": e.id, "sha256": e.video.sha256, "samples": samples, "clock": clock}
            (stage / f"{e.id}.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        summary = {"schema": 1, "inventory_sha256": file_digest(dataset / "inventory.json"),
                   "model_sha256": POSE_SHA256, "interval_ms": POSE_INTERVAL_MS,
                   "videos": len(entries), "frames": sum(totals.values()), "status_frames": totals,
                   "pose_calls": len(latency), "call_ms_median": float(np.median(latency)) if latency else None,
                   "call_ms_p95": float(np.percentile(latency, 95)) if latency else None,
                   "pose_ms_per_source_frame": sum(latency) / sum(totals.values()) if totals else None}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_bodies(cache, entry, seq):
    doc = json.loads((cache / f"{entry.id}.json").read_bytes())
    if doc["id"] != entry.id or doc["sha256"] != entry.video.sha256:
        raise ValueError(f"Pose cache video mismatch at {entry.id}.")
    samples = [(status, BodyReference(*row) if row else None) for status, row in doc["samples"]]
    result = {}
    for f, (ts, index) in zip(seq.frames, doc["clock"], strict=True):
        if ts != f.timestamp_ms or not 0 <= index < len(samples):
            raise ValueError(f"Pose cache clock mismatch at {entry.id}.")
        result[ts] = samples[index]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=EXPANDED_WORDS)
    cli.add_argument("--output", type=Path, default=BODY_CACHE)
    print(json.dumps(extract_bodies(**vars(cli.parse_args())), indent=2))

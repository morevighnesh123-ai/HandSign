"""Extract face anchors from the original word videos against their cached hand clock."""

import argparse
import json
from collections import Counter
from contextlib import closing
from dataclasses import astuple
from pathlib import Path
from time import perf_counter

import numpy as np

from dataset.manifest import file_digest
from dataset.media import frame_stream
from dataset.word_import import DEFAULT_WORD_DATASET, load_entries, load_sequence
from hand_tracking.face import FACE_INTERVAL_MS, FACE_MODEL, FACE_MODEL_SHA256, FaceAnchors, FaceTracker
from utils.artifacts import staged_output


DEFAULT_FACE_CACHE = Path("dataset/processed/words_online_faces_center_v1")


def extract_faces(dataset: Path, output: Path, model: Path = FACE_MODEL, *, tracker_factory=FaceTracker) -> dict:
    entries = [e for e in load_entries(dataset) if not e.excluded]
    totals = Counter()
    latency = []
    inventory_hash = file_digest(dataset / "inventory.json")
    with staged_output(output) as stage:
        for entry in entries:
            seq = load_sequence(dataset, entry)
            if seq.error or file_digest(entry.video.path) != entry.video.sha256:
                raise ValueError(f"Source video or hand cache unavailable at {entry.id}.")
            rows = []
            stats = Counter()
            with tracker_factory(model) as tracker, closing(frame_stream(entry.video.path)) as video:
                for hand_frame, frame in zip(seq.frames, video, strict=True):
                    if (frame.timestamp_ms != hand_frame.timestamp_ms or frame.bgr is not None
                            and frame.bgr.shape[:2] != (seq.height, seq.width)):
                        raise ValueError(f"Face and hand clocks or dimensions disagree at {entry.id}.")
                    previous = tracker.calls
                    started = perf_counter()
                    face = tracker.observe(frame.bgr, frame.timestamp_ms)
                    if tracker.calls != previous:
                        latency.append(1000 * (perf_counter() - started))
                    rows.append([frame.timestamp_ms, astuple(face) if face else None])
                    stats["frames"] += 1
                    stats["frames_with_anchor"] += face is not None
                    stats["hand_frames"] += bool(hand_frame.hands)
                    stats["paired_frames"] += bool(hand_frame.hands) and face is not None
                stats.update(attempts=tracker.calls, detections=tracker.detected, inference_errors=tracker.errors)
            totals.update(stats)
            payload = {"id": entry.id, "sha256": entry.video.sha256, "stats": stats, "frames": rows}
            (stage / f"{entry.id}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        summary = {"schema": 1, "region": "upper_center_0.72h_by_0.65h", "inventory_sha256": inventory_hash,
                   "model_sha256": file_digest(model),
                   "sample_interval_ms": FACE_INTERVAL_MS, "clips": len(entries), **totals,
                   "inference_ms_median": float(np.median(latency)) if latency else None,
                   "inference_ms_p95": float(np.percentile(latency, 95)) if latency else None,
                   "face_ms_per_video_frame": sum(latency) / totals["frames"] if totals["frames"] else None}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_faces(cache, entry, sequence) -> dict[int, FaceAnchors | None]:
    doc = json.loads((cache / f"{entry.id}.json").read_text(encoding="utf-8"))
    if doc["id"] != entry.id or doc["sha256"] != entry.video.sha256:
        raise ValueError(f"Face cache provenance mismatch at {entry.id}.")
    faces = {}
    for f, (ts, points) in zip(sequence.frames, doc["frames"], strict=True):
        if f.timestamp_ms != ts:
            raise ValueError(f"Face cache clock mismatch at {entry.id}.")
        faces[ts] = FaceAnchors(*map(tuple, points)) if points is not None else None
    return faces


def check_cache(dataset: Path, cache: Path) -> dict:
    summary = json.loads((cache / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("schema") != 1 or summary.get("region") != "upper_center_0.72h_by_0.65h"
            or summary.get("sample_interval_ms") != FACE_INTERVAL_MS
            or summary.get("inventory_sha256") != file_digest(dataset / "inventory.json")
            or summary.get("model_sha256") != FACE_MODEL_SHA256):
        raise ValueError("Face cache does not match the pinned detector, sampling geometry or hand inventory.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_WORD_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_FACE_CACHE)
    args = parser.parse_args()
    if not FACE_MODEL.is_file() or file_digest(FACE_MODEL) != FACE_MODEL_SHA256:
        parser.error("Install the pinned Face Landmarker bundle from model/assets/README.md.")
    print(json.dumps(extract_faces(args.dataset, args.output), indent=2))

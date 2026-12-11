"""Measure torso geometry on the frozen public-word windows without fitting or changing v5."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from dataset.manifest import file_digest
from dataset.word_bodies import BODY_CACHE, load_bodies
from dataset.word_faces import check_cache, load_faces
from dataset.word_import import load_entries, load_review, load_sequence
from hand_tracking.body import POSE_INTERVAL_MS, POSE_SHA256
from recognition.word_body import associated_body_window
from recognition.word_boundary_audit import _media_check
from recognition.word_expanded_training import DATASET, FACE_CACHE, OUTPUT
from recognition.word_face import face_descriptor
from recognition.word_face_training import _positions
from recognition.word_recognition import WordModel
from recognition.word_training import _check_word_groups


def _measure(entry, model, cache):
    seq = load_sequence(DATASET, entry)
    faces = load_faces(FACE_CACHE, entry, seq)
    bodies = load_bodies(cache, entry, seq)
    review = load_review(DATASET, entry)
    if review and review["decision"] != "accepted":
        raise ValueError(f"Review withheld {entry.id}. The frozen cohort has changed.")
    window = tuple(review["window_ms"]) if review else seq.suggested_window()
    assessed = seq.assess(window, profile=model.profile)
    clip = assessed.clip
    if clip is not None:
        window = (clip.start_ms, clip.end_ms)
    positions = _positions(seq, faces)
    face = face_descriptor(positions, *window) if window else None
    aspect = seq.height / seq.width if seq.width else 1.
    rows, counts = [], Counter()
    for f in seq.frames:
        time = f.timestamp_ms
        body = bodies[time][1]
        hands = f.hands if f.valid else ()
        paired = len(hands) if body is not None else 0
        rows.append((time, hands, body))
        counts.update({"frames": 1, "hand_frames": int(f.valid and bool(f.hands)), "face_frames": int(faces[time] is not None),
                       "shoulder_frames": int(body is not None), "chest_frames": int(body is not None and body.chest is not None),
                       "hand_and_shoulder_frames": int(bool(paired)), "two_paired_hands_frames": int(paired == 2)})
    geometry = associated_body_window(rows, *(window or (0, 0)), aspect)
    active = next((t for t in geometry["tracks"] if t["track_id"] == geometry["active_id"]), None)
    # v5 stores arcsinh-compressed face values. Undo that compression for reporting in eye spans.
    return {"id": entry.id, "sha256": entry.video.sha256, "source": entry.video.source, "split": entry.split,
            "signer": entry.video.annotation.signer_id, "group": entry.video.annotation.recording_group,
            "label": entry.label, "review": review["decision"] if review else "pending", "window_ms": window,
            "frames": counts, "hand_encoding": assessed.reason, "hands": clip.hands if clip else None,
            "chin_distance_p10": float(np.sinh(face[3, 6])) if face is not None else None,
            "chin_distance_thirds": np.sinh(face[:3, 6]).tolist() if face is not None else None,
            "body": geometry, "palm_y_p10": active["palm_y_p10"] if active else None,
            "isolated_label": model.predict(replace(clip, face=face)).label if clip and entry.split == "testing" else None}


def _summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["source"], row["label"]].append(row)
    summary = []
    for (split, source, label), subset in sorted(groups.items()):
        tracks = [t for r in subset for t in r["body"]["tracks"] if t["track_id"] == r["body"]["active_id"]]
        chest = [t["chest"]["near_fraction"] for t in tracks if t["chest"]]
        winding = [t["winding"] for t in tracks if t["winding"]]
        summary.append({"split": split, "source": source, "label": label, "videos": len(subset),
                        "hand_windows": sum(r["hands"] is not None for r in subset),
                        "face_windows": sum(r["chin_distance_p10"] is not None for r in subset),
                        "body_windows": len(tracks), "two_body_tracks": sum(len(r["body"]["tracks"]) == 2 for r in subset),
                        "observed_endpoints": sum(t["terminal_palm_xy"] is not None for t in tracks),
                        "two_hand_endpoints": sum(r["body"]["final_palm_separation"] is not None for r in subset),
                        "palm_y_p10_median": float(np.median([t["palm_y_p10"] for t in tracks])) if tracks else None,
                        "chest_windows": len(chest), "near_chest_fraction_median": float(np.median(chest)) if chest else None,
                        "winding_windows": len(winding), "near_closed_turns": sum(w["near_closed_turn"] for w in winding)})
    return summary


def _separation(rows):
    """Count within-source pairs in the hypothesized order. No class cutoff is selected."""
    reports = []
    for split, source in sorted({(r["split"], r["source"]) for r in rows}):
        subset = [r for r in rows if (r["split"], r["source"]) == (split, source)]
        if not {"THANK YOU", "SORRY"} <= {r["label"] for r in subset}:
            continue
        for feature, paired in (("palm_y_p10", False), ("chin_distance_p10", False),
                                ("palm_y_p10", True), ("chin_distance_p10", True)):
            available = [r for r in subset if r[feature] is not None and
                         (not paired or (r["palm_y_p10"] is not None and r["chin_distance_p10"] is not None))]
            thanks, sorry = ([r[feature] for r in available if r["label"] == word] for word in ("THANK YOU", "SORRY"))
            comparisons = [a - b for a in thanks for b in sorry]
            reports.append({"split": split, "source": source, "feature": feature, "common_support": paired,
                            "thanks": len(thanks), "sorry": len(sorry), "pairs": len(comparisons),
                            "ordered": sum(d < 0 for d in comparisons), "tied": sum(d == 0 for d in comparisons)})
    return reports


def audit(cache=BODY_CACHE, *, time_replay=False):
    model = WordModel.load(OUTPUT)
    inventory_hash = file_digest(DATASET / "inventory.json")
    saved = json.loads((OUTPUT / "evaluation.json").read_bytes())
    pose = json.loads((cache / "summary.json").read_bytes())
    if (saved["inventory_sha256"] != inventory_hash or pose["inventory_sha256"] != inventory_hash
            or pose["schema"] != 1 or pose["model_sha256"] != POSE_SHA256 or pose["interval_ms"] != POSE_INTERVAL_MS):
        raise ValueError("The v5 evaluation, hand inventory and pose cache must use the pinned versions.")
    check_cache(DATASET, FACE_CACHE)
    entries = [e for e in load_entries(DATASET) if not e.excluded]
    _check_word_groups(entries)
    testing = [e for e in entries if e.split == "testing"]
    if {e.id: e.video.sha256 for e in testing} != {r["id"]: r["sha256"] for r in saved["testing_videos"]}:
        raise ValueError("The held-out cohort differs from the frozen v5 evaluation.")
    rows = [_measure(e, model, cache) for e in entries]
    expected = {t["take_id"]: t["accepted_events"] for t in saved["testing"]["trials"]}
    for r in rows:
        if r["split"] == "testing" and ([r["isolated_label"]] if r["isolated_label"] else []) != expected[r["id"]]:
            raise ValueError(f"The isolated v5 decision changed at {r['id']}. Check the cache and review status.")
    report = {"v5_sha256": file_digest(OUTPUT / "model.json"), "pose_cache": pose, "summary": _summarize(rows),
              "same_source_separation": _separation(rows), "clips": rows}
    if time_replay:
        report["paired_media_replay"] = _media_check([(e, None) for e in testing],
                                                    {"corrected": model, "shoulders": model}, body_stream="shoulders")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=BODY_CACHE)
    parser.add_argument("--output", type=Path, required=True, help="New local JSON report.")
    parser.add_argument("--time-replay", action="store_true", help="Also time both paths on the original test videos.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path.")
    result = audit(args.cache, time_replay=args.time_replay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(f"Measured {len(result['clips'])} videos. Wrote {args.output}.")

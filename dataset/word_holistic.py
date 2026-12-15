"""Extract synchronized face and upper-body landmarks against pinned public word video clocks."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np

from dataset.manifest import file_digest
from dataset.media import MediaError, frame_stream
from dataset.word_import import load_entries, load_sequence
from hand_tracking.body import (
    POSE_MODEL, POSE_SHA256, BodyReference, UpperBodyLandmarks, UpperBodyTracker,
)
from hand_tracking.face import FACE_MODEL, FACE_MODEL_SHA256, FaceAnchors, FaceLandmarks, FaceTracker
from utils.artifacts import staged_output

HOLISTIC_CACHE = Path("dataset/processed/words_online_holistic_v1")
EXPANDED_WORDS = Path("dataset/processed/words_online_expanded_v1")
DEFAULT_FACE_INTERVAL_MS = 100
DEFAULT_POSE_INTERVAL_MS = 120


def _encode_face(face: FaceLandmarks | None):
    if face is None:
        return None
    return [
        [list(face.eye_a), list(face.eye_b), list(face.nose), list(face.mouth), list(face.chin)],
        list(face.mouth_left), list(face.mouth_right), list(face.forehead),
        list(face.left_cheek), list(face.right_cheek),
    ]


def _decode_face(row) -> FaceLandmarks | None:
    if row is None:
        return None
    anchors_raw, mouth_left, mouth_right, forehead, left_cheek, right_cheek = row
    anchors = FaceAnchors(*(tuple(p) for p in anchors_raw))
    return FaceLandmarks(
        anchors=anchors,
        mouth_left=tuple(mouth_left),
        mouth_right=tuple(mouth_right),
        forehead=tuple(forehead),
        left_cheek=tuple(left_cheek),
        right_cheek=tuple(right_cheek),
        contour=(),
    )


def _encode_body(body: UpperBodyLandmarks | None):
    if body is None:
        return None
    return [
        list(body.left_shoulder),
        list(body.right_shoulder),
        list(body.left_elbow) if body.left_elbow else None,
        list(body.right_elbow) if body.right_elbow else None,
        list(body.left_wrist) if body.left_wrist else None,
        list(body.right_wrist) if body.right_wrist else None,
        list(body.left_hip) if body.left_hip else None,
        list(body.right_hip) if body.right_hip else None,
        list(body.chest),
        body.chest_source,
        [list(body.reference.origin), list(body.reference.across), body.reference.span,
         list(body.reference.chest) if body.reference.chest is not None else None],
        body.shoulder_confidence,
    ]


def _decode_body(row) -> UpperBodyLandmarks | None:
    if row is None:
        return None
    l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hp, r_hp, chest, source, ref_raw, conf = row
    sh_mid = ((l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2)
    hip_mid = ((l_hp[0] + r_hp[0]) / 2, (l_hp[1] + r_hp[1]) / 2) if l_hp and r_hp else None
    ref = BodyReference(
        tuple(ref_raw[0]), tuple(ref_raw[1]), float(ref_raw[2]),
        tuple(ref_raw[3]) if ref_raw[3] is not None else None,
    )
    return UpperBodyLandmarks(
        left_shoulder=tuple(l_sh),
        right_shoulder=tuple(r_sh),
        shoulder_midpoint=sh_mid,
        left_elbow=tuple(l_el) if l_el else None,
        right_elbow=tuple(r_el) if r_el else None,
        left_wrist=tuple(l_wr) if l_wr else None,
        right_wrist=tuple(r_wr) if r_wr else None,
        left_hip=tuple(l_hp) if l_hp else None,
        right_hip=tuple(r_hp) if r_hp else None,
        hip_midpoint=hip_mid,
        chest=tuple(chest),
        chest_source=source,
        reference=ref,
        shoulder_confidence=float(conf),
        elbows_available=(l_el is not None or r_el is not None),
    )


def _extract_clip(args):
    dataset, entry, face_interval_ms, pose_interval_ms, reuse_dir = args
    if file_digest(entry.video.path) != entry.video.sha256:
        raise ValueError(f"Changed source media at {entry.id}.")
    seq = load_sequence(dataset, entry)
    if reuse_dir is not None:
        cached_path = reuse_dir / f"{entry.id}.json"
        if cached_path.is_file():
            doc = json.loads(cached_path.read_bytes())
            if doc.get("id") == entry.id and doc.get("sha256") == entry.video.sha256 and doc.get("schema") == 1:
                stats = Counter()
                decoded = [(row[0], row[1] is not None, row[2], row[3] is not None) for row in doc["samples"]]
                for f, (ts, idx) in zip(seq.frames, doc["clock"], strict=True):
                    f_status, has_f, p_status, has_b = decoded[idx]
                    stats["frames"] += 1
                    stats[f"face:{f_status}"] += 1
                    stats[f"pose:{p_status}"] += 1
                    if f.valid and f.hands:
                        stats["hand_frames"] += 1
                        stats["hand_and_face_frames"] += int(has_f)
                        stats["hand_and_body_frames"] += int(has_b)
                        stats["hand_and_both_frames"] += int(has_f and has_b)
                doc = {**doc, "split": entry.split, "label": entry.label}
                return entry, doc, stats, [], []
    samples = []
    clock = []
    face_lat = []
    pose_lat = []
    stats = Counter()
    last_key = None
    with (FaceTracker(FACE_MODEL, interval_ms=face_interval_ms, full_frame_fallback=True) as face_tracker,
          UpperBodyTracker(POSE_MODEL, interval_ms=pose_interval_ms) as body_tracker,
          closing(frame_stream(entry.video.path)) as video):
        video_iter = iter(video)
        for f in seq.frames:
            try:
                raw = next(video_iter)
            except StopIteration as err:
                raise ValueError(f"Holistic and hand source frame counts differ at {entry.id}.") from err
            if (f.timestamp_ms != raw.timestamp_ms
                    or raw.bgr is not None and raw.bgr.shape[:2] != (seq.height, seq.width)):
                raise ValueError(f"Holistic and hand source clocks or dimensions differ at {entry.id}.")
            prev_f, prev_p = face_tracker.calls, body_tracker.calls
            t0 = perf_counter()
            face = face_tracker.observe_landmarks(raw.bgr, f.timestamp_ms)
            if face_tracker.calls != prev_f:
                face_lat.append((perf_counter() - t0) * 1000)
            t1 = perf_counter()
            body = body_tracker.observe(raw.bgr, f.timestamp_ms)
            if body_tracker.calls != prev_p:
                pose_lat.append((perf_counter() - t1) * 1000)

            stats["frames"] += 1
            stats[f"face:{face_tracker.status}"] += 1
            stats[f"pose:{body_tracker.status}"] += 1
            if f.valid and f.hands:
                stats["hand_frames"] += 1
                stats["hand_and_face_frames"] += int(face is not None)
                stats["hand_and_body_frames"] += int(body is not None)
                stats["hand_and_both_frames"] += int(face is not None and body is not None)

            key = (face_tracker.status, face is not None, id(face),
                   body_tracker.status, body is not None, id(body))
            if key != last_key or not samples:
                samples.append([
                    face_tracker.status, _encode_face(face),
                    body_tracker.status, _encode_body(body),
                ])
                last_key = key
            clock.append([f.timestamp_ms, len(samples) - 1])
        try:
            next(video_iter)
        except StopIteration:
            pass
        except MediaError:
            # Some public clips raise a trailing timestamp/corrupt error at EOF after all valid frames in seq.frames.
            pass
        else:
            raise ValueError(f"Holistic and hand source frame counts differ at {entry.id}.")

    doc = {
        "schema": 1,
        "id": entry.id,
        "sha256": entry.video.sha256,
        "source": entry.video.source,
        "split": entry.split,
        "label": entry.label,
        "samples": samples,
        "clock": clock,
    }
    return entry, doc, stats, face_lat, pose_lat


def extract_holistic(
    dataset: Path = EXPANDED_WORDS,
    output: Path = HOLISTIC_CACHE,
    *,
    face_interval_ms: int = DEFAULT_FACE_INTERVAL_MS,
    pose_interval_ms: int = DEFAULT_POSE_INTERVAL_MS,
    workers: int = 2,
    reuse: Path | None = None,
) -> dict:
    if not FACE_MODEL.is_file() or file_digest(FACE_MODEL) != FACE_MODEL_SHA256:
        raise ValueError("Install the pinned face asset in model/assets/README.md.")
    if not POSE_MODEL.is_file() or file_digest(POSE_MODEL) != POSE_SHA256:
        raise ValueError("Install the pinned pose asset in model/assets/README.md.")
    entries = [e for e in load_entries(dataset) if not e.excluded]
    if not entries:
        raise ValueError("The public word inventory has no active clips.")
    reuse_dir: Path | None = None
    if reuse is not None and (reuse / "summary.json").is_file():
        prev_summary = json.loads((reuse / "summary.json").read_text(encoding="utf-8"))
        if (prev_summary.get("face_model_sha256") == FACE_MODEL_SHA256
                and prev_summary.get("pose_model_sha256") == POSE_SHA256
                and prev_summary.get("face_interval_ms") == face_interval_ms
                and prev_summary.get("pose_interval_ms") == pose_interval_ms):
            reuse_dir = reuse

    totals = Counter()
    by_source = defaultdict(Counter)
    all_face_lat = []
    all_pose_lat = []
    with staged_output(output) as stage, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        tasks = [(dataset, entry, face_interval_ms, pose_interval_ms, reuse_dir) for entry in entries]
        for idx, (entry, doc, stats, face_lat, pose_lat) in enumerate(pool.map(_extract_clip, tasks), 1):
            (stage / f"{entry.id}.json").write_text(
                json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8",
            )
            totals.update(stats)
            by_source[entry.video.source].update(stats)
            all_face_lat.extend(face_lat)
            all_pose_lat.extend(pose_lat)
            if idx % 50 == 0 or idx == len(entries):
                print(f"Extracted holistic landmarks: {idx}/{len(entries)}", flush=True)

        summary = {
            "schema": 1,
            "inventory_sha256": file_digest(dataset / "inventory.json"),
            "face_model_sha256": FACE_MODEL_SHA256,
            "pose_model_sha256": POSE_SHA256,
            "face_interval_ms": face_interval_ms,
            "pose_interval_ms": pose_interval_ms,
            "videos": len(entries),
            "totals": dict(totals),
            "by_source": {src: dict(cnt) for src, cnt in sorted(by_source.items())},
            "face_calls": len(all_face_lat),
            "face_ms_median": float(np.median(all_face_lat)) if all_face_lat else None,
            "face_ms_p95": float(np.percentile(all_face_lat, 95)) if all_face_lat else None,
            "face_ms_per_frame": sum(all_face_lat) / totals["frames"] if totals["frames"] else None,
            "pose_calls": len(all_pose_lat),
            "pose_ms_median": float(np.median(all_pose_lat)) if all_pose_lat else None,
            "pose_ms_p95": float(np.percentile(all_pose_lat, 95)) if all_pose_lat else None,
            "pose_ms_per_frame": sum(all_pose_lat) / totals["frames"] if totals["frames"] else None,
        }
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def check_holistic_cache(dataset: Path, cache: Path) -> dict:
    summary = json.loads((cache / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("schema") != 1
            or summary.get("inventory_sha256") != file_digest(dataset / "inventory.json")
            or summary.get("face_model_sha256") != FACE_MODEL_SHA256
            or summary.get("pose_model_sha256") != POSE_SHA256):
        raise ValueError("Holistic cache does not match the pinned inventory or MediaPipe models.")
    return summary


def load_holistic(cache: Path, entry, sequence) -> dict[int, tuple[str, FaceLandmarks | None, str, UpperBodyLandmarks | None]]:
    doc = json.loads((cache / f"{entry.id}.json").read_bytes())
    if doc["id"] != entry.id or doc["sha256"] != entry.video.sha256:
        raise ValueError(f"Holistic cache video mismatch at {entry.id}.")
    decoded = [
        (f_status, _decode_face(f_raw), p_status, _decode_body(p_raw))
        for f_status, f_raw, p_status, p_raw in doc["samples"]
    ]
    result = {}
    for frame, (ts, idx) in zip(sequence.frames, doc["clock"], strict=True):
        if ts != frame.timestamp_ms or not 0 <= idx < len(decoded):
            raise ValueError(f"Holistic cache clock mismatch at {entry.id}.")
        result[ts] = decoded[idx]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=EXPANDED_WORDS)
    cli.add_argument("--output", type=Path, default=HOLISTIC_CACHE)
    cli.add_argument("--face-interval-ms", type=int, default=DEFAULT_FACE_INTERVAL_MS)
    cli.add_argument("--pose-interval-ms", type=int, default=DEFAULT_POSE_INTERVAL_MS)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--reuse", type=Path, default=None)
    print(json.dumps(extract_holistic(**vars(cli.parse_args())), indent=2))
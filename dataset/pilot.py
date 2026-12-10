"""Replay and validate individual recording-rehearsal samples."""

import argparse
import csv
import json
import sys
from importlib.metadata import version
from pathlib import Path

import cv2

from config.settings import HAND_MODEL_PATH
from dataset.exports import feature_row, finite_values
from dataset.manifest import file_digest, read_manifest
from dataset.media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, frame_stream
from dataset.pilot_annotations import read_json, run_digest, validate_annotation
from dataset.pilot_inspection import check_static as _check_static, summarize_replay
from dataset.pilot_metadata import load_pilot_take
from hand_features import FeatureExtractor
from hand_tracking.detector import HandDetector, HandTrackingError


def replay_media(media: Path, model: Path) -> dict:
    """Decode original media once and capture only the technical review evidence."""
    digest = file_digest(media)
    model_digest = file_digest(model)
    frames = []
    dimensions = None
    extractor = FeatureExtractor()
    with HandDetector(model) as detector:
        for frame in frame_stream(media):
            tracked = detector.detect(frame.bgr, timestamp_ms=frame.timestamp_ms)
            tracks = []
            if frame.bgr is not None:
                height, width = frame.bgr.shape[:2]
                if dimensions is not None and dimensions != [width, height]:
                    raise ValueError("Pilot replay requires fixed display dimensions.")
                dimensions = [width, height]
                features = extractor.extract(tracked, frame_width=width, frame_height=height,
                                             timestamp_ms=frame.timestamp_ms)
                for hand in features.hands:
                    observation = hand.source.observation
                    tracks.append({
                        "track_id": hand.hand_id,
                        "handedness": observation.handedness,
                        "handedness_confidence": observation.handedness_confidence,
                        "landmarks": [[point.id, point.x, point.y, point.z] for point in observation.landmarks],
                        "usable": hand.orientation is not None and finite_values(
                            feature_row((hand, None), None, dynamic=True),
                        ),
                        "has_motion_features": hand.motion is not None,
                    })
                if features.relationship is not None and not finite_values(
                    feature_row(features.hands, features.relationship, dynamic=True),
                ):
                    raise ValueError("Two-hand frame produced nonfinite or out-of-range features.")
            frames.append(frame.timestamp_metadata() | {
                "end_timestamp_ms": frame.end_timestamp_ms, "has_image": frame.bgr is not None, "tracks": tracks,
            })
    if file_digest(media) != digest or file_digest(model) != model_digest:
        raise ValueError("Replay input changed while being read.")
    if not frames or dimensions is None:
        raise ValueError("No usable images were decoded.")
    return {
        "schema_version": 1, "media_sha256": digest, "frame_size": dimensions,
        "mediapipe_version": version("mediapipe"), "pyav_version": version("av"),
        "model_sha256": model_digest, "detector_mode": "VIDEO", "frames": frames,
    }


def _references(payload: dict) -> dict:
    digest = run_digest(payload)
    return {"detector_run_ref": f"run-{digest}", "frame_provenance_ref": f"frames-{digest}"}


def _selection(take: dict, session: dict) -> dict:
    return {field: take[field] for field in ("sample_id", "video_id", "take_id", "session_id")} | {
        "saved_mirrored": session["saved_mirrored"] == "true",
    }


def _replay(args: argparse.Namespace, take: dict, session: dict) -> dict:
    suffix = args.media.suffix.lower()
    if (take["video_id"] and suffix not in VIDEO_EXTENSIONS) or (not take["video_id"] and suffix not in IMAGE_EXTENSIONS):
        raise ValueError("Media type must match video_id. Leave video_id blank only for a still image.")
    if take["video_id"] and session["clock_basis"] != "video_pts_relative_ms":
        raise ValueError("Video takes require the video_pts_relative_ms session clock.")
    if args.output.exists():
        raise ValueError("Replay output already exists. Use a new output path.")
    if file_digest(args.media) != take["media_sha256"]:
        raise ValueError("Media SHA-256 does not match the selected take.")
    payload = replay_media(args.media, args.model)
    if payload["media_sha256"] != take["media_sha256"]:
        raise ValueError("Replayed media SHA-256 does not match the selected take.")
    if payload["frame_size"] != [int(session["actual_width"]), int(session["actual_height"])]:
        raise ValueError("Actual replay dimensions do not match the session ledger.")
    payload["selection"] = _selection(take, session)
    references = _references(payload)
    content = json.dumps(payload | references, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
    return references | {"decoded_frames": len(payload["frames"]), "frame_size": payload["frame_size"]}


def _load_run(args: argparse.Namespace, take: dict, session: dict) -> dict:
    run = read_json(args.run)
    references = {key: run.pop(key, None) for key in ("detector_run_ref", "frame_provenance_ref")}
    if run.get("schema_version") != 1 or references != _references(run):
        raise ValueError("Replay does not match its saved provenance references.")
    if run.get("media_sha256") != take["media_sha256"] or run.get("selection") != _selection(take, session):
        raise ValueError("Replay is for different media, sample, take, session, or mirror settings.")
    if run.get("frame_size") != [int(session["actual_width"]), int(session["actual_height"])]:
        raise ValueError("Replay dimensions do not match the session ledger.")
    return run | references


def _inspect(args: argparse.Namespace, raw: Path) -> dict:
    if args.media is not None:
        return summarize_replay(replay_media(args.media, args.model), args.expected_hands)
    sample = next(
        (entry for entry in read_manifest(raw / "pilot.jsonl") if entry.sample_id == args.licensed_sample),
        None,
    )
    if sample is None:
        raise ValueError("Licensed sample ID is missing from dataset/raw/pilot.jsonl.")
    media = sample.resolve_media(raw)
    if file_digest(media) != sample.sha256:
        raise ValueError("Licensed sample SHA-256 does not match the raw manifest.")
    run = replay_media(media, args.model)
    if run["media_sha256"] != sample.sha256:
        raise ValueError("Replayed sample SHA-256 does not match the raw manifest.")
    expected_hands = args.expected_hands
    if expected_hands is None and sample.kind == "static":
        expected_hands = sample.expected_hands
    return summarize_replay(run, expected_hands) | {
        "licensed_source": {
            "sample_id": sample.sample_id, "dataset": sample.dataset, "release": sample.release,
            "publisher_label": sample.label, "kind": sample.kind, "license": sample.license,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Check local or licensed media and suggest a static frame.")
    source = inspect.add_mutually_exclusive_group(required=True)
    source.add_argument("--media", type=Path)
    source.add_argument("--licensed-sample", metavar="SAMPLE_ID", help="Sample ID from dataset/raw/pilot.jsonl.")
    inspect.add_argument("--expected-hands", type=int, choices=(1, 2), help="Suggest a frame for a static pose.")
    inspect.add_argument("--model", type=Path, default=HAND_MODEL_PATH)
    replay = commands.add_parser("replay", help="Write a new technical replay JSON for a consented take.")
    replay.add_argument("--media", required=True, type=Path)
    replay.add_argument("--model", type=Path, default=HAND_MODEL_PATH)
    replay.add_argument("--output", required=True, type=Path)
    dynamic = commands.add_parser("check-dynamic", help="Validate a dynamic sidecar and audit signing coverage.")
    dynamic.add_argument("--annotation", required=True, type=Path)
    static = commands.add_parser("check-static", help="Audit a human-selected representative frame.")
    static.add_argument("--frame-index", required=True, type=int)
    static.add_argument("--expected-hands", required=True, type=int, choices=(1, 2))
    for command in (replay, dynamic, static):
        command.add_argument("--ledgers", required=True, type=Path)
        command.add_argument("--sample-id", required=True)
    for command in (dynamic, static):
        command.add_argument("--run", required=True, type=Path)
        command.add_argument("--media", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect":
            result = _inspect(args, Path(__file__).resolve().parent / "raw")
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0
        take, session = load_pilot_take(args.ledgers, args.sample_id)
        if args.command == "replay":
            result = _replay(args, take, session)
        else:
            if file_digest(args.media) != take["media_sha256"]:
                raise ValueError("Media SHA-256 does not match the selected take.")
            run = _load_run(args, take, session)
            if args.command == "check-dynamic":
                result = validate_annotation(read_json(args.annotation), take, run)
            else:
                result = _check_static(run, args.frame_index, args.expected_hands)
    except (OSError, ValueError, csv.Error, cv2.error, HandTrackingError) as error:
        print(f"Pilot validation error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

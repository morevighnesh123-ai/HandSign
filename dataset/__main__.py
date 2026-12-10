"""Run the offline pilot acquisition and preprocessing commands."""

import argparse
import json
from pathlib import Path
from urllib.error import URLError
from zipfile import BadZipFile

import cv2

from camera.webcam import CameraError
from config.settings import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH, HAND_MODEL_PATH
from dataset.acquisition import acquire, acquire_static, acquire_static_digits, load_catalog, official_releases, save_catalog
from dataset.dynamic_webcam import DEFAULT_RAW as DYNAMIC_RAW, DEFAULT_WORD_RAW, PARTITIONS
from dataset.manifest import read_manifest
from dataset.webcam_static import CAPTURE_HAND_COUNTS, DEFAULT_RAW, NEW_LETTERS
from hand_tracking.detector import HandTrackingError
from recognition.dynamic_jz import PROMPTS
from recognition.word_recognition import WORD_PROMPTS


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare HandSign's offline ISL dataset pilot.")
    commands = parser.add_subparsers(dest="command", required=True)
    digits_raw = Path("dataset/raw/static-digits")
    acquire_digits = commands.add_parser("acquire-digits", help="Acquire Multimodal v2 RGB digits 1 and 2.")
    acquire_digits.add_argument("--raw", type=Path, default=digits_raw)
    acquire_digits.add_argument("--catalog", type=Path, default=Path("dataset/raw/publisher_catalog.json"))
    acquire_digits.add_argument("--publisher-manifest", type=Path, default=Path(
        "dataset/raw/multimodal/v2/archives/manifest.csv",
    ))
    acquire_signs = commands.add_parser("acquire-static", help="Acquire declared Multimodal v2 static classes.")
    acquire_signs.add_argument("--raw", type=Path, default=Path("dataset/raw/static-signs"))
    acquire_signs.add_argument("--catalog", type=Path, default=Path("dataset/raw/publisher_catalog.json"))
    acquire_signs.add_argument("--publisher-manifest", type=Path, default=Path(
        "dataset/raw/multimodal/v2/archives/manifest.csv",
    ))
    acquire_signs.add_argument("--class", dest="classes", action="append", required=True,
                               metavar="CATEGORY/LABEL=HANDS")
    acquire_signs.add_argument("--reuse-manifest", type=Path, action="append", default=[])
    prepare_digits = commands.add_parser("prepare-digits", help="Export static digit features and audit reports.")
    prepare_digits.add_argument("--raw", type=Path, default=digits_raw)
    prepare_digits.add_argument("--output", type=Path, required=True)
    prepare_digits.add_argument("--model", type=Path, default=HAND_MODEL_PATH)
    capture = commands.add_parser("capture-static", help="Capture and label individual static webcam poses.")
    capture.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    capture.add_argument("--model", type=Path, default=HAND_MODEL_PATH)
    capture.add_argument("--signer", required=True, help="Stable pseudonymous signer ID.")
    capture.add_argument("--session", required=True, help="Recording session ID for this signer.")
    capture.add_argument("--consent-ref", required=True, help="ID of the private consent record.")
    capture.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
    capture.add_argument("--width", type=int, default=FRAME_WIDTH)
    capture.add_argument("--height", type=int, default=FRAME_HEIGHT)
    capture.add_argument("--labels", nargs="+", type=str.upper, choices=tuple(CAPTURE_HAND_COUNTS),
                         default=NEW_LETTERS, help="Static prompts to collect (default: C E F G).")
    for name, raw, prompts, help_text in (
        ("dynamic", DYNAMIC_RAW, PROMPTS, "Record timestamped J, Z and OTHER webcam takes."),
        ("words", DEFAULT_WORD_RAW, WORD_PROMPTS, "Record timestamped complete word signs and controls."),
    ):
        recorder = commands.add_parser(f"capture-{name}", help=help_text)
        review = commands.add_parser(f"review-{name}", help="List, replay or delete a confirmed take.")
        for command in (recorder, review):
            command.add_argument("--raw", type=Path, default=raw)
            command.add_argument("--signer", required=True)
            command.add_argument("--session", required=True)
        recorder.add_argument("--split", choices=PARTITIONS, required=True)
        recorder.add_argument("--consent-ref", required=True, help="Reference to the private consent record.")
        recorder.add_argument("--labels", nargs="+", type=str.upper, choices=prompts, default=prompts)
        recorder.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
        recorder.add_argument("--width", type=int, default=FRAME_WIDTH)
        recorder.add_argument("--height", type=int, default=FRAME_HEIGHT)
        recorder.add_argument("--model", type=Path, default=HAND_MODEL_PATH, help="MediaPipe hand landmarker asset.")
        take_action = review.add_mutually_exclusive_group()
        take_action.add_argument("--take", help="Replay this take ID as timestamped landmarks.")
        take_action.add_argument("--delete", help="Delete only this take ID from the session.")
    import_webcam = commands.add_parser("prepare-webcam", help="Validate confirmed webcam takes and export features.")
    import_webcam.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    import_webcam.add_argument("--model", type=Path, default=HAND_MODEL_PATH)
    import_webcam.add_argument("--output", type=Path, required=True)
    for name in ("catalog", "acquire", "preprocess"):
        command = commands.add_parser(name)
        command.add_argument("--raw", type=Path, default=Path("dataset/raw"))
        if name == "acquire":
            command.add_argument("--catalog", type=Path)
            command.add_argument("--photos-per-class", type=int, default=3)
            command.add_argument("--clips-per-source", type=int, default=4)
        elif name == "preprocess":
            command.add_argument("--manifest", type=Path)
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--model", type=Path, default=HAND_MODEL_PATH)
            command.add_argument("--sample-ms", type=int, default=0)
            command.add_argument("--min-coverage", type=float, default=0.25)
            command.add_argument("--seed", type=int, default=52)
    args = parser.parse_args()
    try:
        if args.command == "acquire-static":
            release = next(item for item in load_catalog(args.catalog) if item.dataset == "multimodal")
            selection = {}
            for item in args.classes:
                category, entry = item.split("/", 1)
                label, count = entry.rsplit("=", 1)
                if (category, label) in selection:
                    raise ValueError(f"Repeated publisher class: {item}.")
                selection[category, label] = int(count)
            reuse = {sample.sample_id: sample.resolve_media(path.parent)
                     for path in args.reuse_manifest for sample in read_manifest(path)
                     if (sample.dataset, sample.release) == (release.dataset, release.version)}
            samples = acquire_static(args.raw, release, args.publisher_manifest, selection, reuse=reuse)
            print(f"Verified {len(samples)} unpadded RGB photos. Manifest: {args.raw / 'static.jsonl'}")
        elif args.command == "acquire-digits":
            release = next(item for item in load_catalog(args.catalog) if item.dataset == "multimodal")
            samples = acquire_static_digits(args.raw, release, args.publisher_manifest)
            print(f"Verified {len(samples)} unpadded RGB photos. Manifest: {args.raw / 'digits.jsonl'}")
        elif args.command == "prepare-digits":
            from dataset.static_digits import prepare_static_digits

            print(json.dumps(prepare_static_digits(args.raw, args.output, args.model), indent=2))
        elif args.command == "capture-static":
            from camera.webcam import Webcam
            from dataset.webcam_static import capture_static

            camera = Webcam(args.camera_index, width=args.width, height=args.height)
            counts = capture_static(camera, args.raw, args.model, signer=args.signer, session=args.session,
                                    consent_ref=args.consent_ref, labels=tuple(args.labels))
            print(json.dumps({"raw": str(args.raw.resolve()), "saved": counts}, indent=2))
        elif args.command in ("capture-dynamic", "capture-words"):
            from camera.webcam import Webcam
            from dataset.dynamic_webcam import capture_dynamic, open_session

            camera = Webcam(args.camera_index, width=args.width, height=args.height)
            session = open_session(args.raw, args.signer, args.session, split=args.split, consent_ref=args.consent_ref)
            counts = capture_dynamic(camera, session, args.model, tuple(args.labels), word_mode=args.command == "capture-words")
            print(json.dumps({"session": str(session.path), "saved": counts}, indent=2))
        elif args.command in ("review-dynamic", "review-words"):
            from dataset.dynamic_webcam import completed_count, delete_take, load_take, open_session, replay_take, session_takes

            session = open_session(args.raw, args.signer, args.session)
            if args.take:
                replay_take(load_take(session, args.take))
            elif args.delete:
                delete_take(session, args.delete)
                print(f"Deleted take {args.delete}.")
            else:
                print(json.dumps({"split": session.split, "takes": [
                    {"take_id": take_id, "label": take.label, "duration_ms": take.frames[-1].timestamp_ms,
                     "frames": len(take.frames), "frames_with_hands": sum(bool(frame.hands) for frame in take.frames),
                     "completed_segments": completed_count(take, word_mode=args.command == "review-words")}
                    for take_id, take in session_takes(session)
                ]}, indent=2))
        elif args.command == "prepare-webcam":
            from dataset.webcam_static import prepare_webcam

            print(json.dumps(prepare_webcam(args.raw, args.output, args.model), indent=2))
        elif args.command == "catalog":
            path = args.raw / "publisher_catalog.json"
            save_catalog(path, official_releases())
            print(f"Publisher snapshot saved to {path}.")
        elif args.command == "acquire":
            catalog = args.catalog or args.raw / "publisher_catalog.json"
            if catalog.is_file():
                releases = load_catalog(catalog)
            elif args.catalog is not None:
                raise FileNotFoundError(f"Publisher catalog not found: {catalog}.")
            else:
                releases = official_releases()
                save_catalog(catalog, releases)
            samples = acquire(
                args.raw, releases, photos_per_class=args.photos_per_class,
                clips_per_source=args.clips_per_source,
            )
            print(f"Verified {len(samples)} pilot files. Manifest: {args.raw / 'pilot.jsonl'}")
        else:
            from dataset.preprocessing import preprocess

            samples = read_manifest(args.manifest or args.raw / "pilot.jsonl")
            report = preprocess(
                samples, args.raw, args.output, args.model, sample_ms=args.sample_ms,
                min_coverage=args.min_coverage, seed=args.seed,
            )
            print(json.dumps(report, indent=2))
    except (OSError, URLError, BadZipFile, ValueError, KeyError, HandTrackingError, CameraError, cv2.error) as error:
        parser.exit(1, f"{error}\nSee DATASET_PREPROCESSING.md for recovery and manual acquisition.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

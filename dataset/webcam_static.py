"""Capture reviewed static poses and import them through the offline dataset pipeline."""

import re
from collections import Counter
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from camera.webcam import CameraError, Webcam
from dataset.manifest import Sample, file_digest, read_manifest, write_manifest
from dataset.preprocessing import preprocess
from hand_features import FeatureExtractor
from hand_tracking.detector import HandDetector
from recognition.sign_events import STATIC_SIGN_HAND_COUNTS
from recognition.static_features import frame_features
from utils.artifacts import staged_output
from video_processing.frames import is_valid_frame

NEW_LETTERS = ("C", "E", "F", "G")
CAPTURE_HAND_COUNTS = {**STATIC_SIGN_HAND_COUNTS, "C": 1, "E": 2, "F": 2, "G": 2}
DEFAULT_RAW = Path("dataset/raw/webcam-static")
_SOURCE = "owner_webcam_static"
_RELEASE = "owner-reviewed-v1"
_TERMS = "private consent reference for HandSign training and evaluation"
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
_TITLE = "HandSign - Collect Static Samples"


def _key(value: str) -> str:
    if not _IDENTIFIER.fullmatch(value) or value.lower() in {"none", "unknown", "unverified"}:
        raise ValueError("Use pseudonymous IDs and consent references with 1–32 letters, digits, underscores or hyphens.")
    return value.lower()


def _session_path(root: Path, signer: str, session: str) -> Path:
    directory = root / f"signer-{signer}" / f"session-{session}"
    if not directory.resolve().is_relative_to(root.resolve()):
        raise ValueError("The capture session resolves outside the raw dataset.")
    return directory


def _create_sample(
    root: Path, signer: str, session: str, consent_ref: str, label: str, image: NDArray[np.uint8],
) -> Sample:
    sample_id = uuid4().hex
    destination = _session_path(root, signer, session) / sample_id
    relative_media = (destination / "frame.png").relative_to(root).as_posix()
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError("Could not encode the captured webcam frame.")
    with staged_output(destination) as pending:
        path = pending / "frame.png"
        path.write_bytes(encoded.tobytes())
        sample = Sample(
            sample_id, _SOURCE, _RELEASE, relative_media, relative_media, sample_id, "static",
            "numeral" if label.isdigit() else "fingerspelling", label, CAPTURE_HAND_COUNTS[label],
            file_digest(path), _TERMS, signer_id=signer,
            signer_evidence=f"owner-confirmed:{consent_ref}", recording_group=f"{signer}/{session}",
            variant_id=f"{_RELEASE}-{label}",
        )
        write_manifest(pending / "sample.jsonl", [sample])
    return sample


def _check_pose(image: NDArray[np.uint8], expected: int, model_path: Path) -> None:
    with HandDetector(model_path) as detector:
        hands = detector.detect(image, timestamp_ms=0)
    if len(hands) != expected:
        raise ValueError(f"Expected {expected} hands, detected {len(hands)}. Retake.")
    height, width = image.shape[:2]
    features = FeatureExtractor().extract(hands, frame_width=width, frame_height=height, timestamp_ms=0)
    frame_features(features, (expected,))


def capture_static(
    camera: Webcam, root: Path, model_path: Path, *,
    signer: str, session: str, consent_ref: str, labels: tuple[str, ...] = NEW_LETTERS,
) -> Counter[str]:
    """Freeze and review one image at a time. Enter confirms the displayed label."""
    signer, session, consent_ref = map(_key, (signer, session, consent_ref))
    _session_path(root, signer, session)
    if not labels or len(set(labels)) != len(labels) or any(label not in CAPTURE_HAND_COUNTS for label in labels):
        raise ValueError("Choose distinct static labels from digits 1–5 and letters A–G.")
    if not model_path.is_file():
        raise FileNotFoundError(f"Hand Landmarker model not found: {model_path}.")
    saved: Counter[str] = Counter()
    current = failures = 0
    frozen = None
    message = ""
    window_opened = False
    try:
        with camera:
            cv2.namedWindow(_TITLE, cv2.WINDOW_NORMAL)
            window_opened = True
            while True:
                label = labels[current]
                image = camera.read() if frozen is None else frozen
                valid = is_valid_frame(image)
                failures = 0 if valid else failures + 1
                if valid:
                    preview = image.copy()
                    hints = (
                        f"Label {label} | {CAPTURE_HAND_COUNTS[label]} hands | Saved this run: {saved[label]}",
                        "Enter: confirm label and save | R: discard" if frozen is not None
                        else "Space: freeze | N: next label | Esc: finish",
                        message,
                    )
                    for line, hint in enumerate(hints, 1):
                        for color, size in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                            cv2.putText(preview, hint, (10, line * 24), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.52, color, size, cv2.LINE_AA)
                    cv2.imshow(_TITLE, preview)
                key = cv2.waitKey(50 if failures else 20) & 0xFF
                if key == 27:
                    break
                try:
                    if cv2.getWindowProperty(_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                if failures >= 20:
                    raise CameraError("The camera stopped providing usable frames. Saved takes are available to import.")
                if frozen is None:
                    if key in (ord("n"), ord("N")):
                        current, message = (current + 1) % len(labels), ""
                    elif key == ord(" ") and valid:
                        frozen, message = image.copy(), "Review the pose, visibility and label before saving."
                elif key in (ord("r"), ord("R")):
                    frozen, message = None, "Discarded. Reset your hands before the next take."
                elif key in (10, 13):
                    try:
                        _check_pose(frozen, CAPTURE_HAND_COUNTS[label], model_path)
                    except ValueError as error:
                        message = str(error)
                    else:
                        sample = _create_sample(root, signer, session, consent_ref, label, frozen)
                        saved[label] += 1
                        message = "Saved. Lower and reform your hands for the next take."
                        print(f"Saved {label} take {sample.sample_id}.", flush=True)
                    frozen = None
    finally:
        if window_opened:
            with suppress(cv2.error):
                cv2.destroyWindow(_TITLE)
    return saved


def prepare_webcam(root: Path, output: Path, model_path: Path) -> dict:
    """Import confirmed photo takes, preserving their signer links and source hashes."""
    samples = []
    for manifest in sorted(root.glob("signer-*/session-*/*/sample.jsonl")):
        signer_dir, session_dir, take_dir, _ = manifest.relative_to(root).parts
        if take_dir.startswith(".artifact-"):
            continue
        signer = _key(signer_dir.removeprefix("signer-"))
        session = _key(session_dir.removeprefix("session-"))
        if not manifest.resolve().is_relative_to(root.resolve()):
            raise ValueError("A webcam manifest resolves outside the raw dataset.")
        rows = read_manifest(manifest)
        media = manifest.with_name("frame.png").relative_to(root).as_posix()
        if len(rows) != 1:
            raise ValueError(f"Expected one reviewed sample per capture: {manifest}.")
        sample = rows[0]
        evidence = sample.signer_evidence or ""
        if (
            (sample.dataset, sample.release, sample.kind, sample.license) != (_SOURCE, _RELEASE, "static", _TERMS)
            or sample.sample_id != take_dir or sample.sequence_id != take_dir
            or sample.label not in CAPTURE_HAND_COUNTS or sample.expected_hands != CAPTURE_HAND_COUNTS[sample.label]
            or sample.source_file != media or sample.media_path != media or sample.signer_id != signer
            or sample.recording_group != f"{signer}/{session}"
            or sample.variant_id != f"{_RELEASE}-{sample.label}"
            or not evidence.startswith("owner-confirmed:")
        ):
            raise ValueError(f"Webcam sample metadata disagrees with its confirmed capture: {manifest}.")
        _key(evidence.removeprefix("owner-confirmed:"))
        samples.append(sample)
    if not samples:
        raise ValueError(f"No confirmed webcam takes in {root}. Run capture-static first.")
    return preprocess(samples, root, output, model_path)

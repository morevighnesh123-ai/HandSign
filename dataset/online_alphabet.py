"""Stage source-labelled alphabet media and run an offline technical audit."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath
from string import ascii_uppercase
from zipfile import BadZipFile, ZipFile
from zlib import crc32

import cv2

from config.settings import HAND_MODEL_PATH
from dataset.acquisition import _archive_member, _save
from dataset.manifest import Sample, file_digest, read_manifest
from dataset.media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, MediaError, frame_stream
from dataset.preprocessing import preprocess
from hand_tracking.detector import HandTrackingError
from utils.artifacts import staged_output

VIDEO_LETTERS = frozenset("JZ")
STATIC_CANDIDATES = tuple(letter for letter in ascii_uppercase if letter not in VIDEO_LETTERS)
ONE_HAND_CHART_FORMS = frozenset("CILOUV")
REALSIGN_SHA256 = "008cae248e346b8c31fbbea057fcc3f69c6909d29a88e6bb1fb0369f528de2b5"
ISLAN_INDEX = "Multi-Signers.zip.index.json"
ISLAN_SIGNERS = "Dataset_ISLAN_MultiSigner.csv"


def _csv(path: Path, columns: tuple[str, ...], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_inputs(path: Path, samples: list[Sample]) -> None:
    ordered = sorted(samples, key=lambda row: row.sample_id)
    content = "".join(json.dumps(asdict(row), ensure_ascii=False) + "\n" for row in ordered)
    _save(path, content.encode("utf-8"))


def _id(source: str, member: str) -> str:
    return hashlib.sha256(f"{source}/{member}".encode()).hexdigest()[:24]


def stage_realsign(root: Path, per_folder: int = 6) -> dict:
    """Index the entire pinned ZIP and extract a deterministic review subset."""
    if per_folder < 1:
        raise ValueError("Choose at least one image per publisher folder and letter.")
    archive = root / "Dataset.zip"
    if file_digest(archive) != REALSIGN_SHA256:
        raise ValueError("RealSign archive SHA-256 differs from the publisher's Git LFS object.")
    groups = defaultdict(list)
    samples = []
    with ZipFile(archive) as source:
        for member in source.infolist():
            match = re.fullmatch(r"(Training|Testing|Validation)/([A-Z])/([^/]+\.jpg)", member.filename)
            if match:
                folder, label, filename = match.groups()
                sort_key = re.sub(r"\d+", lambda match: match[0].zfill(12), filename.casefold())
                groups[folder, label].append((sort_key, member.filename, member))
        if set(groups) != {(folder, label) for folder in ("Training", "Testing", "Validation") for label in ascii_uppercase}:
            raise ValueError("RealSign archive is missing a publisher folder or letter.")
        for (folder, label), members in sorted(groups.items()):
            if label not in STATIC_CANDIDATES:
                continue
            ordered = sorted(members, key=lambda entry: entry[:2])
            count = min(per_folder, len(ordered))
            for position in range(count):
                member = ordered[(2 * position + 1) * len(ordered) // (2 * count)][2]
                content = _archive_member(source, member)
                relative = f"members/{member.filename}"
                _save(root / relative, content)
                key = _id("realsign", member.filename)
                samples.append(Sample(
                    key, "realsign", f"lfs-{REALSIGN_SHA256[:12]}", member.filename, relative, key,
                    "static", "fingerspelling", label, 1 if label in ONE_HAND_CHART_FORMS else 2,
                    hashlib.sha256(content).hexdigest(), "CC0-1.0",
                    variant_id=f"realsign-{label}",
                ))
    report = {
        "archive_sha256": REALSIGN_SHA256,
        "publisher_folders_ignored_for_evaluation": True,
        "archive_image_counts": {
            label: sum(len(members) for (_, letter), members in groups.items() if letter == label)
            for label in ascii_uppercase
        },
        "selected_counts": dict(sorted(Counter(sample.label for sample in samples).items())),
    }
    _write_inputs(root / "static.jsonl", samples)
    _save(root / "inventory.json", (json.dumps(report, indent=2) + "\n").encode())
    return report


def stage_islan(root: Path) -> dict:
    """Join available original members to the exact publisher signer/filename keys."""
    with (root / ISLAN_SIGNERS).open(encoding="utf-8-sig", newline="") as stream:
        labels = {}
        for signer, filename, label in list(csv.reader(stream))[1:]:
            key = signer.strip(), filename.strip()
            if labels.setdefault(key, label.strip()) != label.strip():
                raise ValueError(f"Conflicting ISLAN publisher labels for {key}.")
    hand_forms = {}
    for filename, count in (("Single", 1), ("Double", 2)):
        with (root / f"Dataset_ISLAN_Alphabet_{filename}_Handed.csv").open(
            encoding="utf-8-sig", newline="",
        ) as stream:
            for entry in csv.DictReader(stream):
                key = entry["Sign File"].strip(), entry["Label"].strip()
                if hand_forms.setdefault(key, count) != count:
                    raise ValueError(f"Conflicting hand-form tables for {key}.")
    index = json.loads((root / ISLAN_INDEX).read_text(encoding="utf-8"))
    samples, available = [], Counter()
    for record in index:
        path = PurePosixPath(record["name"])
        parts, name = path.parts, path.name
        if len(parts) < 3 or parts[0] != "Multi-Signers" or not re.fullmatch(r"Signer_[1-9][0-9]*", parts[1]):
            continue
        signer = parts[1]
        label = labels.get((signer, name))
        suffix = path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS and label in VIDEO_LETTERS:
            kind = "dynamic"
        elif suffix in IMAGE_EXTENSIONS and label in STATIC_CANDIDATES:
            kind = "static"
        else:
            continue
        available[kind, label] += 1
        hands = hand_forms.get((name, label))
        if hands is None:
            continue
        # Several ISLAN members in the same folder differ only by case. Keep
        # newly extracted stills under their variant so Windows preserves both.
        prefix = "Multi-Signers" if kind == "dynamic" else f"photos/{hands}h"
        relative = f"{prefix}/{path.as_posix()}"
        media = root / relative
        if not media.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"ISLAN member path exceeds raw directory: {path}.")
        if not media.is_file():
            continue
        content = media.read_bytes()
        if len(content) != record["bytes"] or f"{crc32(content):08x}" != record["crc32"]:
            raise ValueError(f"ISLAN media disagrees with the archive member: {path}.")
        sample_id = _id("islan-v1", path.as_posix())
        samples.append(Sample(
            sample_id, "islan", "v1", path.as_posix(), relative, sample_id, kind, "fingerspelling",
            label, hands, hashlib.sha256(content).hexdigest(), "CC-BY-4.0",
            signer_id=f"islan-v1-{signer}", signer_evidence=f"{ISLAN_SIGNERS}:{signer}/{name}",
            variant_id=f"islan-v1-{label}-{hands}h",
        ))
    report = {}
    for kind in ("static", "dynamic"):
        rows = [sample for sample in samples if sample.kind == kind]
        if rows:
            _write_inputs(root / f"{kind}.jsonl", rows)
        report[kind] = {
            "archive_counts": {label: available[kind, label] for label in ascii_uppercase
                               if available[kind, label]},
            "staged_counts": dict(sorted(Counter(row.label for row in rows).items())),
        }
    return report


def _inputs(raw: Path, manifests: list[Path], kind: str) -> list[Sample]:
    samples = []
    allowed = STATIC_CANDIDATES if kind == "static" else VIDEO_LETTERS
    extensions = IMAGE_EXTENSIONS if kind == "static" else VIDEO_EXTENSIONS
    for manifest in manifests:
        base = manifest.parent.resolve().relative_to(raw.resolve())
        for row in read_manifest(manifest):
            if row.kind != kind or row.label not in allowed or Path(row.media_path).suffix.lower() not in extensions:
                raise ValueError(f"Ineligible {kind} alphabet input: {row.source_file}.")
            samples.append(replace(row, media_path=(base / row.media_path).as_posix()))
    return samples


def _visual_metrics(path: Path) -> dict | None:
    """Measure decoded size and an advisory blur signal for static photographs."""
    try:
        with closing(frame_stream(path)) as frames:
            image = next(frames).bgr
    except (MediaError, StopIteration):
        return None
    height, width = image.shape[:2]
    scale = 384 / max(width, height)
    scaled = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    return {"width": width, "height": height,
            "laplacian_variance_384": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)}


def prepare(raw: Path, manifests: list[Path], kind: str, output: Path, model: Path) -> dict:
    samples = _inputs(raw, manifests, kind)
    if output.resolve().is_relative_to(raw.resolve()):
        raise ValueError("The audit output must stay outside the source directory.")
    with staged_output(output) as staging:
        technical = staging / "technical"
        validation = preprocess(samples, raw, technical, model, assign_splits=False)
        rows = [json.loads(line) for line in
                (technical / "manifests/samples.jsonl").read_text(encoding="utf-8").splitlines()]
        audit = defaultdict(Counter)
        for row in rows:
            counts = audit[row["dataset"], row["label"]]
            counts["staged"] += 1
            counts["landmark_passed"] += row["status"] == "accepted"
            counts["signers_mapped"] += row["signer_id"] is not None
            row["requires_form_review"] = True
            row["admitted_to_training"] = False
            if kind == "static" and row["decoded_file"]:
                row["visual_metrics"] = _visual_metrics(raw / row["media_path"])
        summary = {
            "by_source": {source: {label: dict(counts) for (dataset, label), counts in audit.items()
                                   if dataset == source} for source in sorted({key[0] for key in audit})},
            "validation": validation,
            "admitted_training_samples": 0,
        }
        (staging / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (staging / "samples.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8",
        )
    return summary


def audit_realsign_archive(root: Path, output: Path) -> dict:
    """Hash every labelled JPEG, keeping archive folder labels as provenance."""
    archive = root / "Dataset.zip"
    if file_digest(archive) != REALSIGN_SHA256:
        raise ValueError("RealSign archive SHA-256 differs from the publisher's Git LFS object.")
    entries = []
    raw_groups = defaultdict(list)
    with ZipFile(archive) as source:
        for member in source.infolist():
            if re.fullmatch(r"(Training|Testing|Validation)/[A-Z]/[^/]+\.jpg", member.filename):
                folder, label, _ = member.filename.split("/")
                with source.open(member) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                row = {"member": member.filename, "publisher_folder": folder, "label": label,
                       "bytes": member.file_size, "sha256": digest}
                entries.append(row)
                raw_groups[digest].append(row)
    duplicates = {key: group for key, group in raw_groups.items() if len(group) > 1}
    report = {
        "images_by_label": dict(sorted(Counter(row["label"] for row in entries).items())),
        "labelled_images": len(entries),
        "unique_image_hashes": len(raw_groups),
        "exact_duplicate_groups": len(duplicates),
        "additional_exact_copies": len(entries) - len(raw_groups),
        "groups_across_publisher_folders": sum(
            len({row["publisher_folder"] for row in group}) > 1 for group in duplicates.values()
        ),
        "groups_with_conflicting_labels": sum(
            len({row["label"] for row in group}) > 1 for group in duplicates.values()
        ),
    }
    with staged_output(output) as staging:
        _csv(staging / "members.csv", ("member", "publisher_folder", "label", "bytes", "sha256"), entries)
        (staging / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("stage-realsign", "stage-islan", "prepare", "audit-realsign-archive"):
        command = commands.add_parser(name)
        command.add_argument("--raw", type=Path, required=True)
        if name == "stage-realsign":
            command.add_argument("--per-folder", type=int, default=6)
        if name == "audit-realsign-archive":
            command.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--manifest", type=Path, action="append", required=True)
            command.add_argument("--kind", choices=("static", "dynamic"), required=True)
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--model", type=Path, default=HAND_MODEL_PATH)
    args = parser.parse_args()
    try:
        if args.action == "stage-realsign":
            report = stage_realsign(args.raw, args.per_folder)
        elif args.action == "stage-islan":
            report = stage_islan(args.raw)
        elif args.action == "audit-realsign-archive":
            report = audit_realsign_archive(args.raw, args.output)
        else:
            report = prepare(args.raw, args.manifest, args.kind, args.output, args.model)
    except (BadZipFile, OSError, ValueError, HandTrackingError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

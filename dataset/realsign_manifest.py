"""Prepare a development-only RealSign manifest from audited text metadata."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase

from utils.artifacts import staged_output

DEFAULT_INDEX = Path("dataset/processed/alphabet_archive_inventory/members.csv")
AUDIT_DIRECTORY = Path("reports/dataset_compatibility_audit/realsign_archive_investigation")
DEFAULT_INVESTIGATION = AUDIT_DIRECTORY / "investigation_summary.json"
DEFAULT_OUTPUT = AUDIT_DIRECTORY / "prepared"
_RAW_DIRECTORY = Path(__file__).resolve().parents[1] / "dataset/raw"
_SPLITS = ("Training", "Testing", "Validation")
_INDEX_COLUMNS = ("member", "publisher_folder", "label", "bytes", "sha256")
_MEMBER_PATH = re.compile(r'(Training|Testing|Validation)/([A-Z])/[^/\\:\x00-\x1f]+\.jpg')
_DIGEST = re.compile(r"[a-f0-9]{64}")
_MANIFEST_COLUMNS = (
    "label", "archive_member", "publisher_split", "bytes", "sha256", "duplicate_group_id",
    "selected_representative", "group_member_count", "duplicates_within_split", "duplicates_across_splits",
    "development_eligible", "evaluation_eligible", "signer_id", "session_id", "isl_form_status",
    "source_members_json",
)


@dataclass(frozen=True, slots=True)
class Member:
    path: str
    publisher_split: str
    label: str
    size_bytes: int
    sha256: str

    def provenance(self) -> dict:
        return {"archive_member": self.path, "publisher_split": self.publisher_split,
                "label": self.label, "bytes": self.size_bytes}


def _read_index(payload: bytes) -> dict[str, list[Member]]:
    groups = defaultdict(list)
    seen = set()
    with io.StringIO(payload.decode("utf-8-sig"), newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != _INDEX_COLUMNS:
            raise ValueError("Unexpected RealSign archive index columns or order.")
        for row in reader:
            if len(row) != len(_INDEX_COLUMNS):
                raise ValueError(f"Invalid archive index row at line {reader.line_num}.")
            path, split, label, size, digest = row
            match = _MEMBER_PATH.fullmatch(path)
            if match is None or match.groups() != (split, label):
                raise ValueError(f"Archive member path disagrees with publisher label or split: {path}.")
            if path.casefold() in seen:
                raise ValueError(f"Repeated archive member path: {path}.")
            if not size.isascii() or not size.isdecimal() or int(size) <= 0:
                raise ValueError(f"Missing or invalid size for archive member: {path}.")
            if _DIGEST.fullmatch(digest) is None:
                raise ValueError(f"Missing or invalid SHA-256 for archive member: {path}.")
            seen.add(path.casefold())
            groups[digest].append(Member(path, split, label, int(size), digest))
    for digest, members in groups.items():
        if len({member.size_bytes for member in members}) != 1:
            raise ValueError(f"Archive members with SHA-256 {digest} disagree on byte size.")
        members.sort(key=lambda member: member.path)
    return dict(sorted(groups.items()))


def _audit_groups(records: list[dict]) -> dict[str, list[Member]]:
    groups = {}
    for record in records:
        digest = record["sha256"]
        if digest in groups:
            raise ValueError(f"Repeated duplicate group in investigation: {digest}.")
        members = [Member(row["path"], row["split"], row["label"], row["bytes"], row["sha256"])
                   for row in record["members"]]
        if set(record["labels"]) != {row.label for row in members} or (
            set(record["splits"]) != {row.publisher_split for row in members}
        ):
            raise ValueError(f"Inconsistent duplicate group metadata in investigation: {digest}.")
        groups[digest] = sorted(members, key=lambda member: member.path)
    return groups


def _validate_investigation(investigation: dict, groups: dict[str, list[Member]]) -> tuple[dict, dict, list[str]]:
    archive = investigation["archive"]
    audited = investigation["duplicates"]
    split_counts = {split: dict.fromkeys(ascii_uppercase, 0) for split in _SPLITS}
    for members in groups.values():
        for member in members:
            split_counts[member.publisher_split][member.label] += 1
    originals = {label: sum(split_counts[split][label] for split in _SPLITS) for label in ascii_uppercase}
    if any(count == 0 for count in originals.values()):
        raise ValueError("The archive index must represent every letter A–Z.")
    total = sum(originals.values())
    if (total != archive["labelled_samples"] or originals != investigation["counts"]["by_letter"]
            or split_counts != investigation["counts"]["by_split_and_letter"]):
        raise ValueError("Archive index counts disagree with the completed investigation.")
    duplicates = {digest: members for digest, members in groups.items() if len(members) > 1}
    conflicts = {digest: members for digest, members in duplicates.items()
                 if len({member.label for member in members}) > 1}
    observed = {
        "labelled_images": total, "unique_image_hashes": len(groups),
        "exact_duplicate_groups": len(duplicates), "additional_exact_copies": total - len(groups),
        "groups_across_publisher_folders": sum(
            len({member.publisher_split for member in members}) > 1 for members in duplicates.values()
        ),
        "groups_with_conflicting_labels": len(conflicts),
    }
    if any(audited[key] != value for key, value in observed.items()) or (
        _audit_groups(audited["groups"]) != duplicates or _audit_groups(audited["cross_label_groups"]) != conflicts
    ):
        raise ValueError("SHA-256 groups or label conflicts disagree with the completed investigation.")
    reference_labels = sorted(investigation["counts"]["reference_labels"])
    if reference_labels != list(ascii_uppercase) or archive["reference_images"] != len(reference_labels):
        raise ValueError("Unexpected publisher reference inventory.")
    if _DIGEST.fullmatch(archive["sha256"]) is None:
        raise ValueError("Missing or invalid archive SHA-256 in the investigation.")
    return observed, originals, [f"Letters/{label}.jpg" for label in reference_labels]


def _manifest_row(digest: str, members: list[Member]) -> dict:
    splits = Counter(member.publisher_split for member in members)
    return members[0].provenance() | {
        "sha256": digest, "duplicate_group_id": f"sha256:{digest}", "selected_representative": "true",
        "group_member_count": len(members),
        "duplicates_within_split": str(max(splits.values()) > 1).lower(),
        "duplicates_across_splits": str(len(splits) > 1).lower(),
        "development_eligible": "true", "evaluation_eligible": "false",
        "signer_id": None, "session_id": None, "isl_form_status": "manual_review_required",
        "source_members_json": json.dumps([member.provenance() for member in members], separators=(",", ":")),
    }


def _write_reports(directory: Path, rows: list[dict], summary: dict) -> None:
    with (directory / "realsign_deduplicated_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (directory / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    columns = ("original", "retained_unique", "duplicate_aliases_excluded", "conflicting_entries_excluded")
    lines = [
        "# RealSign class counts", "",
        "The retained counts cover development candidates. Every class still requires ISL form review.", "",
        "| Letter | Original entries | Retained unique | Same-label aliases excluded | Conflict entries excluded |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, counts in summary["class_counts"].items():
        lines.append(f"| {label} | " + " | ".join(f"{counts[key]:,}" for key in columns) + " |")
    totals = (sum(row[key] for row in summary["class_counts"].values()) for key in columns)
    lines.append("| **Total** | " + " | ".join(f"**{count:,}**" for count in totals) + " |")
    (directory / "CLASS_COUNTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    notes = """# RealSign preparation notes

The manifest uses the audited member CSV and investigation JSON. The preparation reads those text files and leaves media and the archive untouched.

Each SHA-256 group retains one representative when all its publisher labels agree. The representative is the lexicographically first original member path. `source_members_json` preserves all paths, original labels, split names and byte counts for the group. A group can contain repeats within a publisher split and across publisher splits.

Conflicting hashes are excluded as complete groups. The summary preserves their original member records for review. Publisher references under `Letters/` are listed separately in the summary.

The original split field records where the publisher placed the representative. The manifest defines no evaluation partitions. The dataset lacks per-sample signer and session metadata, which appears as blank CSV fields. All labels require form review before training. The J and Z entries are still photographs.

Reproduce from the HandSign project root with a new output directory.

```powershell
.\\.venv\\Scripts\\python.exe -B -m dataset.realsign_manifest --output reports/dataset_compatibility_audit/realsign_archive_investigation/prepared_rebuild
```
"""
    (directory / "PREPARATION_NOTES.md").write_text(notes, encoding="utf-8", newline="\n")


def prepare(index: Path, investigation_file: Path, output: Path) -> dict:
    if output.resolve().is_relative_to(_RAW_DIRECTORY):
        raise ValueError("Write the prepared manifest outside the raw dataset directory.")
    index_bytes = index.read_bytes()
    investigation_bytes = investigation_file.read_bytes()
    investigation = json.loads(investigation_bytes)
    groups = _read_index(index_bytes)
    observed, originals, references = _validate_investigation(investigation, groups)
    rows, conflicts = [], []
    conflict_counts = Counter()
    for digest, members in groups.items():
        if len({member.label for member in members}) > 1:
            conflicts.append({"sha256": digest, "duplicate_group_id": f"sha256:{digest}",
                              "members": [member.provenance() for member in members]})
            conflict_counts.update(member.label for member in members)
        else:
            rows.append(_manifest_row(digest, members))
    rows.sort(key=lambda row: (row["label"], row["archive_member"]))
    retained = Counter(row["label"] for row in rows)
    if set(retained) != set(ascii_uppercase):
        raise ValueError("The prepared manifest lost one or more alphabet classes.")
    class_counts = {
        label: {"original": originals[label], "retained_unique": retained[label],
                "duplicate_aliases_excluded": originals[label] - retained[label] - conflict_counts[label],
                "conflicting_entries_excluded": conflict_counts[label]}
        for label in ascii_uppercase
    }
    summary = {
        "input_sha256": {"member_index": hashlib.sha256(index_bytes).hexdigest(),
                         "investigation": hashlib.sha256(investigation_bytes).hexdigest()},
        "source": {key: investigation["archive"][key] for key in ("path", "sha256")},
        "publisher": {key: investigation["provenance"][key] for key in ("dataset", "publisher_url", "license")},
        **observed,
        "retained_unique_samples": len(rows),
        "same_label_duplicate_entries_excluded": sum(row["duplicate_aliases_excluded"] for row in class_counts.values()),
        "conflicting_entries_excluded": conflict_counts.total(),
        "class_counts": class_counts, "excluded_conflict_groups": conflicts,
        "publisher_references": {"count": len(references), "archive_members": references},
        "selection_rule": "lexicographically_first_original_archive_member",
        "eligibility": {"development_only": True, "evaluation_partitions_assigned": False,
                        "training_approved": False, "signer_and_session_ids_available": False,
                        "isl_form_status": "manual_review_required"},
    }
    with staged_output(output) as directory:
        _write_reports(directory, rows, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--investigation", type=Path, default=DEFAULT_INVESTIGATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        summary = prepare(args.members, args.investigation, args.output)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Prepared {summary['retained_unique_samples']:,} unique development candidates from "
          f"{summary['labelled_images']:,} archive entries. Output directory: {args.output}")


if __name__ == "__main__":
    main()

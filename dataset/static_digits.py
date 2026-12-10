"""Prepare the provisional digit 1 and 2 dataset with auditable reports."""

import json
from pathlib import Path

from dataset.manifest import read_manifest
from dataset.preprocessing import preprocess
from utils.artifacts import staged_output


def prepare_static_digits(raw: Path, output: Path, model: Path) -> dict:
    samples = read_manifest(raw / "digits.jsonl")
    if {sample.label for sample in samples} != {"1", "2"} or any(
        sample.kind != "static" or sample.expected_hands != 1 for sample in samples
    ):
        raise ValueError("The digit dataset requires static one-hand samples for digits 1 and 2.")
    if output.exists() or output.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Choose a new processed output directory outside the raw dataset.")
    catalog = json.loads((raw / "acquisition.json").read_text(encoding="utf-8"))
    releases = {(row["dataset"], row["version"]): row for row in catalog["releases"]}
    acquired = {row["sample_id"]: row for row in catalog["members"] if row["status"] == "acquired"}
    excluded = [row for row in catalog["members"] if row["status"] == "excluded_publisher_padding"]
    for sample in samples:
        member = acquired[sample.sample_id]
        source = releases[sample.dataset, sample.release]
        if (sample.label, sample.source_file, sample.license) != (
            member["publisher_label"], member["zip_member"], source["license"],
        ):
            raise ValueError(f"Digit manifest disagrees with publisher provenance for {sample.sample_id}.")
    with staged_output(output) as staged:
        # The generic exporter publishes into this staging directory first.
        # Its outputs are ready before the final provenance and reports are added.
        validation = preprocess(samples, raw, staged / "prepared", model)
        prepared = staged / "prepared"
        for entry in prepared.iterdir():
            entry.rename(staged / entry.name)
        prepared.rmdir()
        manifest = staged / "manifests" / "samples.jsonl"
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            source = releases[row["dataset"], row["release"]]
            member = acquired[row["sample_id"]]
            row.update(
                source_url=source["page"], archive_url=source["archive"]["url"],
                publisher_filename=member["publisher_filename"], publisher_label=member["publisher_label"],
                license_url=source["license_url"], source_origin="external_publisher",
                label_provenance="publisher_manifest_provisional",
            )
        manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
            encoding="utf-8",
        )

        distribution = {}
        for label in ("1", "2"):
            label_rows = [row for row in rows if row["label"] == label]
            passed = sum(row["status"] == "accepted" for row in label_rows)
            padding = sum(row["publisher_label"] == label for row in excluded)
            distribution[label] = {
                "publisher_rgb_entries": len(label_rows) + padding, "excluded_padding": padding,
                "acquired": len(label_rows), "usable": passed, "rejected": len(label_rows) - passed,
            }
        preparation = {
            "features": "static/features.csv", "manifest": "manifests/samples.jsonl",
            "distribution": distribution, "missing_signer_ids": validation["missing_signer_ids"],
            "missing_labels": validation["missing_labels"],
            "exact_duplicate_samples": validation["exact_duplicate_samples"],
            "near_duplicate_pairs": validation["near_duplicate_pairs"],
            "split_status": validation["split_status"], "split_counts": validation["split_counts"],
        }
        reports = {
            "rejections.json": {"publisher_exclusions": excluded, "rejected_samples": [
                row for row in rows if row["status"] == "rejected"
            ]},
            "class_distribution.json": distribution,
            "preparation.json": preparation,
        }
        for name, report in reports.items():
            (staged / "reports" / name).write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
    return preparation

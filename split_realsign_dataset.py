import csv
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "reports/dataset_compatibility_audit/"
    "realsign_archive_investigation/prepared_v1/"
    "final_candidates_v1/accepted_candidates.csv"
)

OUTPUT = (
    ROOT / "dataset/processed/realsign_alphabet_v1"
)

if OUTPUT.exists():
    raise SystemExit(
        f"Output already exists: {OUTPUT}\n"
        "Choose a new output directory. Nothing was overwritten."
    )

OUTPUT.mkdir(parents=True)

with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit("No candidate records found.")

splits = {
    "Training": [],
    "Validation": [],
    "Testing": []
}

for row in rows:
    source_split = row["publisher_split"].strip().lower()

    if source_split == "training":
        splits["Training"].append(row)
    elif source_split == "validation":
        splits["Validation"].append(row)
    elif source_split == "testing":
        splits["Testing"].append(row)
    else:
        raise ValueError(
            f"Unknown publisher split: {row['publisher_split']}"
        )

# Check duplicate hashes across partitions.
hash_sets = {}

for name, records in splits.items():
    hashes = [r["sha256"] for r in records]

    if len(hashes) != len(set(hashes)):
        raise ValueError(f"Duplicate hashes inside {name}.")

    hash_sets[name] = set(hashes)

names = list(splits)

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        overlap = hash_sets[names[i]] & hash_sets[names[j]]

        if overlap:
            raise ValueError(
                f"Hash leakage between {names[i]} and {names[j]}: "
                f"{len(overlap)} duplicates"
            )

# Export partitions.
for name, records in splits.items():
    path = OUTPUT / f"{name.lower()}.csv"

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

# Class-wise counts.
class_report = defaultdict(dict)

for split_name, records in splits.items():
    counts = defaultdict(int)

    for row in records:
        counts[row["label"]] += 1

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        class_report[letter][split_name] = counts[letter]

missing = {
    split: [
        letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if class_report[letter][split] == 0
    ]
    for split in splits
}

summary = {
    "total_candidates": len(rows),
    "split_counts": {
        name: len(records)
        for name, records in splits.items()
    },
    "unique_hashes": len(set(
        row["sha256"] for row in rows
    )),
    "cross_split_hash_overlap": 0,
    "missing_classes": missing,
    "class_counts": dict(class_report),
    "split_method": (
        "Preserved original publisher split of each "
        "globally deduplicated representative."
    ),
    "signer_independent": False
}

with (OUTPUT / "split_summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\nREALSign SPLIT COMPLETE")
print("-----------------------")

for name, records in splits.items():
    print(f"{name}: {len(records)}")

print(f"Total: {len(rows)}")
print("Cross-split duplicate hashes: 0")

print("\nMissing classes:")
for name, missing_letters in missing.items():
    print(name, missing_letters or "None")

print("\nOutput:", OUTPUT)
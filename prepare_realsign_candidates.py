import csv
import json
import hashlib
import zipfile
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent

BASE = ROOT / "reports/dataset_compatibility_audit/realsign_archive_investigation"
PREPARED = BASE / "prepared_v1"
REVIEW = BASE / "review"

ARCHIVE = ROOT / "dataset/raw/online/other/realsign/Dataset.zip"
MANIFEST = PREPARED / "realsign_deduplicated_manifest.csv"
REVIEWED = PREPARED / "realsign_reviewed_manifest.csv"
DECISIONS = REVIEW / "realsign_review_decisions.csv"

OUTPUT = PREPARED / "final_candidates_v1"
OUTPUT.mkdir(parents=True, exist_ok=False)

def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

print("Reading manifests...")

manifest = read_csv(MANIFEST)
reviewed = read_csv(REVIEWED)
decisions = read_csv(DECISIONS)

if len(manifest) != 25085:
    raise ValueError(f"Unexpected manifest count: {len(manifest)}")

if len(reviewed) != len(manifest):
    raise ValueError("Reviewed manifest row count does not match original manifest.")

decision_map = {
    row["archive_member"]: row["decision"]
    for row in decisions
}

review_map = {
    row["archive_member"]: row["manual_review_status"]
    for row in reviewed
}

if len(decision_map) != len(decisions):
    raise ValueError("Duplicate archive_member found in review decisions.")

# Verify that review decisions agree with reviewed manifest.
for member, decision in decision_map.items():
    if review_map.get(member) != decision:
        raise ValueError(f"Review status mismatch: {member}")

print("Checking archive integrity and candidate files...")

correct = []
questionable = []
incorrect = []
not_reviewed = []

for row in manifest:
    member = row["archive_member"]
    status = review_map.get(member, "NotReviewed")

    item = dict(row)
    item["manual_review_status"] = status

    if status == "Correct":
        correct.append(item)
    elif status == "Questionable":
        questionable.append(item)
    elif status == "Incorrect":
        incorrect.append(item)
    elif status == "NotReviewed":
        not_reviewed.append(item)
    else:
        raise ValueError(f"Unexpected review status: {status}")

# No sample with an incorrect or questionable manual decision
# is included in the accepted candidate list.
accepted = correct + not_reviewed

# Verify hashes are present and unique in the original manifest.
hashes = [row["sha256"] for row in manifest]

if any(not value for value in hashes):
    raise ValueError("Missing SHA-256 hash detected.")

if len(hashes) != len(set(hashes)):
    raise ValueError("Duplicate hashes detected in deduplicated manifest.")

# Verify ZIP member availability and file integrity.
missing = []
bad_crc = []
unreadable = []

with zipfile.ZipFile(ARCHIVE, "r") as archive:
    bad_member = archive.testzip()

    if bad_member:
        raise ValueError(f"ZIP CRC failure: {bad_member}")

    archive_names = set(archive.namelist())

    for row in accepted:
        member = row["archive_member"]

        if member not in archive_names:
            missing.append(member)
            continue

        try:
            # Read bytes without displaying or decoding images.
            data = archive.read(member)

            actual_hash = hashlib.sha256(data).hexdigest()

            if actual_hash != row["sha256"]:
                bad_crc.append(member)

        except Exception:
            unreadable.append(member)

# Produce separate candidate lists.
write_csv(OUTPUT / "accepted_candidates.csv", accepted)
write_csv(OUTPUT / "manually_correct.csv", correct)
write_csv(OUTPUT / "not_yet_reviewed.csv", not_reviewed)
write_csv(OUTPUT / "questionable_hold.csv", questionable)
write_csv(OUTPUT / "incorrect_excluded.csv", incorrect)

# Class-wise counts.
class_counts = defaultdict(Counter)

for row in manifest:
    label = row["label"]
    status = review_map.get(row["archive_member"], "NotReviewed")
    class_counts[label][status] += 1

summary = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "original_manifest_count": len(manifest),
    "accepted_candidate_count": len(accepted),
    "correct": len(correct),
    "questionable": len(questionable),
    "incorrect": len(incorrect),
    "not_reviewed": len(not_reviewed),
    "archive_integrity": {
        "missing_members": len(missing),
        "hash_mismatches": len(bad_crc),
        "unreadable_members": len(unreadable)
    },
    "class_counts": {
        label: dict(counts)
        for label, counts in sorted(class_counts.items())
    }
}

with (OUTPUT / "preparation_summary.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

with (OUTPUT / "integrity_issues.json").open("w", encoding="utf-8") as f:
    json.dump({
        "missing_members": missing,
        "hash_mismatches": bad_crc,
        "unreadable_members": unreadable
    }, f, indent=2)

report = [
    "# RealSign Candidate Preparation Report",
    "",
    f"Original samples: {len(manifest)}",
    f"Accepted candidates: {len(accepted)}",
    f"Correct: {len(correct)}",
    f"Questionable: {len(questionable)}",
    f"Incorrect: {len(incorrect)}",
    f"Not reviewed: {len(not_reviewed)}",
    "",
    "## Archive integrity",
    f"Missing members: {len(missing)}",
    f"Hash mismatches: {len(bad_crc)}",
    f"Unreadable members: {len(unreadable)}",
    "",
    "## Class-wise review status",
    "",
    "| Letter | Correct | Questionable | Incorrect | Not Reviewed |",
    "|---|---:|---:|---:|---:|"
]

for label, counts in sorted(class_counts.items()):
    report.append(
        f"| {label} | {counts['Correct']} | "
        f"{counts['Questionable']} | {counts['Incorrect']} | "
        f"{counts['NotReviewed']} |"
    )

report += [
    "",
    "## Important limitations",
    "",
    "- Unreviewed images are provisional development candidates.",
    "- Manual review does not verify every unreviewed image.",
    "- No automatic relabeling was performed.",
    "- This report does not establish model accuracy.",
    "- Signer-independent evaluation is not possible without signer IDs.",
    "- Original archive and manifests were not modified."
]

(OUTPUT / "TRAINING_CANDIDATE_REPORT.md").write_text(
    "\n".join(report), encoding="utf-8"
)

print("\nPreparation complete.")
print("Output:", OUTPUT)
print("\nStatus counts:")
print("Correct:", len(correct))
print("Questionable:", len(questionable))
print("Incorrect:", len(incorrect))
print("NotReviewed:", len(not_reviewed))
print("\nIntegrity:")
print("Missing:", len(missing))
print("Hash mismatches:", len(bad_crc))
print("Unreadable:", len(unreadable))
print("\nTotal accepted candidates:", len(accepted))
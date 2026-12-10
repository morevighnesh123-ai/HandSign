"""Select RealSign review samples and persist manual decisions."""

import csv
import hashlib
import io
import os
import re
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from string import ascii_uppercase
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

LETTERS = tuple(ascii_uppercase)
DECISIONS = ("Correct", "Questionable", "Incorrect", "Skip")
SAMPLES_PER_LETTER = 10
REVIEW_TARGET = 50
SAMPLE_SEED = 52
PUBLISHER_SPLITS = ("Training", "Testing", "Validation")
_SAMPLE_PATH = re.compile(r"(?:Training|Testing|Validation)/([A-Z])/[^/\\:\x00-\x1f]+\.jpg")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVIEW_COLUMNS = ("archive_member", "sha256", "assigned_label", "decision", "notes", "reviewed_at_utc")


@dataclass(frozen=True)
class Sample:
    archive_member: str
    sha256: str
    label: str
    size: int

    @property
    def publisher_split(self) -> str:
        return self.archive_member.split("/", 1)[0]


@dataclass(frozen=True)
class Decision:
    archive_member: str
    sha256: str
    assigned_label: str
    decision: str
    notes: str
    reviewed_at_utc: str


@dataclass(frozen=True)
class ReviewPlan:
    baseline: dict[str, Decision]
    candidates: tuple[Sample, ...]
    target_per_letter: int

    def remaining_at_start(self, letter: str) -> int:
        return self.target_per_letter - sum(
            row.assigned_label == letter and row.decision != "Skip" for row in self.baseline.values()
        )


def _read_manifest(manifest: Path, *, reviewed: bool = False) -> tuple[tuple[Sample, ...], dict[str, str]]:
    samples = []
    statuses = {}
    known_hashes, known_paths = set(), set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {"archive_member", "sha256", "label", "bytes", "selected_representative"}
        if reviewed:
            required.update(("manual_review_status", "publisher_split"))
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("The prepared manifest is missing required columns.")
        for row in reader:
            member, digest, label, size = (row[key] for key in ("archive_member", "sha256", "label", "bytes"))
            match = _SAMPLE_PATH.fullmatch(member or "")
            if (match is None or label != match[1] or not _SHA256.fullmatch(digest or "")
                    or not size or not size.isascii() or not size.isdecimal() or not int(size)
                    or row["selected_representative"] != "true"):
                raise ValueError(f"Invalid prepared manifest row at line {reader.line_num}.")
            if digest in known_hashes or member.casefold() in known_paths:
                raise ValueError(f"Repeated sample in the prepared manifest: {member}.")
            known_hashes.add(digest)
            known_paths.add(member.casefold())
            sample = Sample(member, digest, label, int(size))
            if reviewed:
                status = row["manual_review_status"]
                if status not in (*DECISIONS, "NotReviewed") or row["publisher_split"] != sample.publisher_split:
                    raise ValueError(f"Invalid review status or publisher split for {member}.")
                if status != "NotReviewed":
                    statuses[digest] = status
            samples.append(sample)
    return tuple(samples), statuses


def _rank(sample: Sample, seed: int) -> bytes:
    return hashlib.sha256(f"{seed}:{sample.label}:{sample.sha256}".encode("ascii")).digest()


def select_samples(manifest: Path, per_letter: int = SAMPLES_PER_LETTER, seed: int = SAMPLE_SEED) -> tuple[Sample, ...]:
    """Reproduce the original review sample."""
    if per_letter < 1:
        raise ValueError("The sample count per letter must be positive.")
    samples, _ = _read_manifest(manifest)
    candidates = defaultdict(list)
    for sample in samples:
        candidates[sample.label].append(sample)
    missing = [letter for letter in LETTERS if len(candidates[letter]) < per_letter]
    if missing:
        raise ValueError(f"Fewer than {per_letter} eligible samples for {', '.join(missing)}.")
    return tuple(sample for letter in LETTERS
                 for sample in sorted(candidates[letter], key=lambda item: (_rank(item, seed), item.archive_member))[:per_letter])


def build_extension_plan(
    manifest: Path, baseline_path: Path, target: int = REVIEW_TARGET, seed: int = SAMPLE_SEED,
) -> ReviewPlan:
    """Order new samples by letter, favoring the least represented publisher split."""
    if target < 1:
        raise ValueError("The review target per letter must be positive.")
    samples, statuses = _read_manifest(manifest, reviewed=True)
    baseline = load_decisions(baseline_path, samples)
    if statuses != {digest: row.decision for digest, row in baseline.items()}:
        raise ValueError("The reviewed manifest and the original decision CSV disagree. Check both files to resume.")
    reviewed_counts = defaultdict(Counter)
    pools = defaultdict(list)
    for sample in samples:
        if sample.sha256 not in baseline:
            pools[sample.label, sample.publisher_split].append(sample)
        elif baseline[sample.sha256].decision != "Skip":
            reviewed_counts[sample.label][sample.publisher_split] += 1

    ordered = []
    for letter in LETTERS:
        counts = reviewed_counts[letter]
        queues = {split: deque(sorted(pools[letter, split], key=lambda item: (_rank(item, seed), item.archive_member)))
                  for split in PUBLISHER_SPLITS if pools[letter, split]}
        if counts.total() > target or counts.total() + sum(map(len, queues.values())) < target:
            raise ValueError(f"The available {letter} samples do not support {target} reviews.")
        # Retain the rest of the queue as replacements for skipped images.
        while queues:
            split = min(queues, key=counts.__getitem__)
            queue = queues[split]
            ordered.append(queue.popleft())
            counts[split] += 1
            if not queue:
                del queues[split]
    return ReviewPlan(baseline, tuple(ordered), target)


def read_member(archive: Path, sample: Sample) -> bytes:
    """Read and verify just the selected ZIP member for display."""
    with ZipFile(archive) as source:
        try:
            member = source.getinfo(sample.archive_member)
        except KeyError as error:
            raise ValueError(f"ZIP member is missing: {sample.archive_member}.") from error
        if member.is_dir() or member.file_size != sample.size:
            raise ValueError(f"ZIP member size disagrees with the manifest: {sample.archive_member}.")
        payload = source.read(member)
    if hashlib.sha256(payload).hexdigest() != sample.sha256:
        raise ValueError(f"ZIP member SHA-256 disagrees with the manifest: {sample.archive_member}.")
    return payload


def load_decisions(path: Path, samples: tuple[Sample, ...]) -> dict[str, Decision]:
    """Read completed decisions and confirm they still refer to the same review plan."""
    plan = {sample.sha256: sample for sample in samples}
    decisions = {}
    try:
        stream = path.open(encoding="utf-8-sig", newline="")
    except FileNotFoundError:
        return decisions
    with stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != _REVIEW_COLUMNS:
            raise ValueError(f"Unexpected review CSV columns in {path.name}.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Incomplete review CSV row at line {reader.line_num}.")
            decision = Decision(**row)
            sample = plan.get(decision.sha256)
            if (sample is None or sample.archive_member != decision.archive_member
                    or sample.label != decision.assigned_label or decision.decision not in DECISIONS
                    or not decision.reviewed_at_utc or decision.sha256 in decisions):
                raise ValueError(f"Review CSV row disagrees with the review plan at line {reader.line_num}.")
            decisions[decision.sha256] = decision
    return decisions


def accepted_candidates_csv(decisions: dict[str, Decision]) -> str:
    """Export only samples manually marked Correct for development."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("label", "archive_member", "sha256", "publisher_split", "manual_review_status",
                     "development_eligible", "evaluation_eligible"))
    for row in sorted(decisions.values(), key=lambda row: (row.assigned_label, row.archive_member)):
        if row.decision == "Correct":
            writer.writerow((row.assigned_label, row.archive_member, row.sha256, row.archive_member.split("/", 1)[0],
                             row.decision, "true", "false"))
    return stream.getvalue()


@contextmanager
def _lock(path: Path):
    """Serialize saves across tabs and locally running app processes."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def save_decision(
    path: Path, samples: tuple[Sample, ...], sample: Sample, decision: str, notes: str, *,
    remaining_at_start: int | None = None,
) -> None:
    if sample not in samples or decision not in DECISIONS:
        raise ValueError("Choose a sample and decision from the review plan.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    with _lock(path.with_suffix(".lock")):
        completed = load_decisions(path, samples)
        if sample.sha256 in completed:
            raise ValueError("This sample already has a saved decision.")
        if remaining_at_start is not None and sum(
            row.assigned_label == sample.label and row.decision != "Skip" for row in completed.values()
        ) >= remaining_at_start:
            raise ValueError(f"The review target for {sample.label} has already been reached.")
        entry = Decision(sample.archive_member, sample.sha256, sample.label, decision, notes, datetime.now(UTC).isoformat())
        try:
            # A fresh file is published only after every row is safely written.
            with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False,
                                    encoding="utf-8-sig", newline="") as stream:
                temporary = Path(stream.name)
                writer = csv.DictWriter(stream, fieldnames=_REVIEW_COLUMNS)
                writer.writeheader()
                writer.writerows(asdict(row) for row in (*completed.values(), entry))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

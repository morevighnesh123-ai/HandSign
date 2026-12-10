"""Prepare and audit timestamped word landmarks from public ISL clip inventories."""

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import NamedTemporaryFile

import cv2

from config.settings import HAND_MODEL_PATH
from dataset.dynamic_webcam import PARTITIONS, Frame, frames_from_rows
from dataset.manifest import file_digest
from dataset.media import MediaError, frame_stream
from dataset.word_sources import Annotation, WordVideo
from hand_tracking.detector import HandDetector, HandTrackingError
from recognition.word_recognition import LEGACY_WORD_PROFILE, PHASE_WORD_PROFILE, WordClip, WordEncoding, assess_word_window
from utils.artifacts import staged_output


DEFAULT_WORD_DATASET = Path("dataset/processed/words_online_v1")
REVIEW_DECISIONS = ("accepted", "rejected", "mislabelled", "variant")


@dataclass(frozen=True, slots=True)
class Entry:
    video: WordVideo
    split: str | None = None
    split_basis: str | None = None
    excluded: str | None = None
    duplicate_of: str | None = None

    @property
    def id(self) -> str:
        return self.video.sample_id

    @property
    def label(self) -> str:
        return self.video.annotation.label

    def document(self) -> dict:
        row = asdict(self)
        row["video"]["path"] = str(self.video.path)
        return {"sample_id": self.id, **row}


def _assign_groups(groups: list[list[Entry]], seed: int) -> list[tuple[str, list[Entry]]]:
    """Keep related rows together while balancing unpinned label coverage."""
    if not groups:
        return []
    totals = Counter(entry.label for group in groups for entry in group)
    ratios = dict(zip(PARTITIONS, (0.60, 0.20, 0.20), strict=True))
    rng = Random(seed)
    best = None
    for _ in range(32):
        order = list(groups)
        rng.shuffle(order)
        counts = {split: Counter() for split in PARTITIONS}
        split_groups = []
        for group in order:
            labels = Counter(entry.label for entry in group)

            def cost(split: str) -> float:
                return sum(amount * (2 * (counts[split][label] - totals[label] * ratios[split]) + amount)
                           / totals[label] for label, amount in labels.items())

            split = min(PARTITIONS, key=cost)
            counts[split].update(labels)
            split_groups.append((split, group))
        missing = sum(counts[split][label] < (3 if split == "training" and label not in ("OTHER", "INCOMPLETE") else 1)
                      for split in PARTITIONS for label in totals)
        error = sum((counts[split][label] - amount * ratios[split]) ** 2 / amount
                    for split in PARTITIONS for label, amount in totals.items())
        if best is None or (missing, error) < best[:2]:
            best = (missing, error, split_groups)
    assert best is not None
    return best[2]


def partition_videos(videos: Iterable[WordVideo], *, seed: int = 52) -> list[Entry]:
    entries = {video.sample_id: Entry(video) for video in sorted(videos, key=lambda video: video.sample_id)}
    duplicates = defaultdict(list)
    for entry in entries.values():
        duplicates[entry.video.sha256].append(entry)
    for same_bytes in duplicates.values():
        if len({entry.label for entry in same_bytes}) > 1:
            for entry in same_bytes:
                entries[entry.id] = replace(entry, excluded="conflicting_labels_for_hash")
            continue
        # Keep the most restrictive publisher split for an exact duplicate.
        priority = {None: -1, **{split: i for i, split in enumerate(PARTITIONS)}}
        keep = max(same_bytes, key=lambda entry: priority[entry.video.annotation.official_split])
        for entry in same_bytes:
            if entry.id != keep.id:
                entries[entry.id] = replace(entry, excluded="exact_duplicate", duplicate_of=keep.id)

    remaining = [entry for entry in entries.values() if not entry.excluded]
    parents = list(range(len(remaining)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    keys = {}
    for index, entry in enumerate(remaining):
        row = entry.video.annotation
        for category, value in (("signer", row.signer_id), ("recording", row.recording_group)):
            if value:
                owner = keys.setdefault((entry.video.source, category, value), index)
                parents[root(index)] = root(owner)

    grouped = defaultdict(list)
    for index, entry in enumerate(remaining):
        grouped[root(index)].append(entry)
    groups = defaultdict(list)
    for group in grouped.values():
        groups[group[0].video.source].append(group)

    for source_groups in groups.values():
        unassigned = []
        for group in source_groups:
            pinned = {entry.video.annotation.official_split for entry in group} - {None}
            if not pinned:
                unassigned.append(group)
                continue
            for entry in group:
                official = entry.video.annotation.official_split
                if official:
                    entries[entry.id] = replace(entry, split=official, split_basis="publisher")
                elif len(pinned) == 1:
                    entries[entry.id] = replace(entry, split=next(iter(pinned)), split_basis="related_publisher_group")
                else:
                    entries[entry.id] = replace(entry, excluded="group_crosses_publisher_splits")
        for split, group in _assign_groups(unassigned, seed):
            for entry in group:
                row = entry.video.annotation
                basis = "signer" if row.signer_id else "recording_group" if row.recording_group else "video"
                entries[entry.id] = replace(entry, split=split, split_basis=basis)
    return list(entries.values())


@dataclass(frozen=True, slots=True)
class Sequence:
    width: int
    height: int
    frames: tuple[Frame, ...]
    error: str | None = None

    def suggested_window(self) -> tuple[int, int] | None:
        seen = [frame.timestamp_ms for frame in self.frames if frame.hands]
        return (seen[0], seen[-1]) if seen else None

    def assess(self, window: tuple[int, int] | None, *, profile: str = LEGACY_WORD_PROFILE) -> WordEncoding:
        if self.error or self.width <= 0 or self.height <= 0:
            return WordEncoding(None, "unusable_video")
        if window is None:
            return WordEncoding(None, "no_hand_tracks")
        start, end = window
        return assess_word_window((frame for frame in self.frames if start <= frame.timestamp_ms <= end),
                                  aspect=self.height / self.width, profile=profile)

    def clip(self, window: tuple[int, int] | None, *, profile: str = LEGACY_WORD_PROFILE) -> WordClip | None:
        return self.assess(window, profile=profile).clip

    def quality(self) -> dict:
        counts = Counter(len(frame.hands) if frame.valid else -1 for frame in self.frames)
        window = self.suggested_window()
        clip = self.clip(window)
        return {"frames": len(self.frames), "invalid_frames": counts[-1], "no_hand_frames": counts[0],
                "one_hand_frames": counts[1], "two_hand_frames": counts[2], "suggested_window_ms": window,
                "usable_window": clip is not None, "window_hand_count": clip.hands if clip else None,
                "error": self.error}


def _extract(path: Path, model_path: Path, detector_factory) -> tuple[Sequence, list]:
    frames, clocks = [], []
    dimensions = (0, 0)
    error = None
    with detector_factory(model_path) as detector, closing(frame_stream(path)) as stream:
        try:
            for frame in stream:
                valid = frame.bgr is not None
                hands = ()
                if valid:
                    size = (frame.bgr.shape[1], frame.bgr.shape[0])
                    if dimensions == (0, 0):
                        dimensions = size
                    elif dimensions != size:
                        error = "changing_video_dimensions"
                        break
                    try:
                        hands = detector.detect(frame.bgr, timestamp_ms=frame.timestamp_ms)
                    except (HandTrackingError, cv2.error):
                        valid = False
                frames.append(Frame(frame.timestamp_ms, hands, valid))
                base = frame.time_base
                clocks.append([frame.source_pts, [base.numerator, base.denominator] if base else None])
        except MediaError as failure:
            error = failure.reason
    return Sequence(*dimensions, tuple(frames), error), clocks


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")


def import_words(
    videos: Iterable[WordVideo], output: Path, *, hand_model: Path = HAND_MODEL_PATH, seed: int = 52,
    detector_factory=HandDetector, progress: Callable[[str, int, int | None], None] | None = None,
    reuse: Iterable[Path] = (), extend: Path | None = None, holdout_sources: Iterable[str] = (),
) -> dict:
    """Cache one sequence per eligible original video in a new versioned output."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new dataset directory or review the existing one: {output}.")
    acquired = []
    for video in videos:
        acquired.append(video)
        if progress:
            progress("Verified source clips", len(acquired), None)
    videos = acquired
    if not videos or len({video.sample_id for video in videos}) != len(videos):
        raise ValueError("Provide a nonempty set of unique source video IDs.")
    expansion = {}
    reuse = tuple(reuse)
    holdout_sources = tuple(sorted(set(holdout_sources)))
    if extend is None:
        if holdout_sources:
            raise ValueError("A new-source holdout requires an inventory to extend.")
        entries = partition_videos(videos, seed=seed)
    else:
        from dataset.word_expansion import expanded_partition, fingerprints

        parent = _inventory(extend)
        prior = _entries(parent)
        media = [*(entry.video for entry in prior), *videos]
        for video in media:
            if file_digest(video.path) != video.sha256:
                raise ValueError(f"Source media no longer matches its SHA-256: {video.path}.")
        known_fingerprints = dict(parent.get("video_fingerprints", {}))
        for earlier in reuse:
            known_fingerprints.update(_inventory(earlier).get("video_fingerprints", {}))
        signatures, document = fingerprints(media, known_fingerprints, progress)
        entries, evidence = expanded_partition(prior, videos, signatures, seed=seed, holdout_sources=holdout_sources)
        expansion = evidence | {"parent_inventory_sha256": file_digest(extend / "inventory.json"),
                                "video_fingerprints": document, "inherited_ids": [e.id for e in prior],
                                "holdout_sources": holdout_sources}
        reuse = (extend, *reuse)
    active = [entry for entry in entries if not entry.excluded]
    model_sha = file_digest(hand_model)
    cached = _cached_sequences(reuse, model_sha)
    qualities, reused = {}, 0
    with staged_output(output) as stage, ThreadPoolExecutor(max_workers=2) as executor:
        (stage / "sequences").mkdir()
        fresh = executor.map(
            lambda entry: _extract(entry.video.path, hand_model, detector_factory),
            (entry for entry in active if (entry.id, entry.video.sha256) not in cached),
        )
        for index, entry in enumerate(active, 1):
            path = stage / "sequences" / f"{entry.id}.json"
            previous = cached.get((entry.id, entry.video.sha256))
            if previous is not None:
                source, qualities[entry.id] = previous
                # Both artifacts are read-only landmark caches. Reviews live separately.
                try:
                    path.hardlink_to(source)
                except OSError:
                    copyfile(source, path)
                reused += 1
            else:
                sequence, clocks = next(fresh)
                qualities[entry.id] = sequence.quality()
                _write_json(path, {"version": 1, "sample_id": entry.id, "video_sha256": entry.video.sha256,
                                   **asdict(sequence), "presentation_clock": clocks})
            if progress:
                progress("Tracked clips", index, len(active))
        summary = _summary(entries, qualities)
        summary["reused_sequences"] = reused
        if extend is not None:
            reviews = {}
            phase_quality = {}
            inherited = set(expansion["inherited_ids"])
            for entry in active:
                if entry.id in inherited and (review := load_review(extend, entry)):
                    path = stage / "review" / f"{entry.id}.json"
                    path.parent.mkdir(exist_ok=True)
                    _write_json(path, review)
                    reviews[entry.id] = review
                sequence = load_sequence(stage, entry)
                review = reviews.get(entry.id)
                window = tuple(review["window_ms"]) if review and review["decision"] == "accepted" else sequence.suggested_window()
                result = sequence.assess(window, profile=PHASE_WORD_PROFILE)
                phase_quality[entry.id] = {"status": result.reason, "review": review["decision"] if review else "pending",
                                           "hands": result.clip.hands if result.clip else None, "window_ms": window}
            summary.update(expansion_summary(entries, phase_quality))
            expansion["phase_quality"] = phase_quality
        _write_json(stage / "inventory.json", {"version": 1, "seed": seed, "entries": [
            entry.document() | {"quality": qualities.get(entry.id)} for entry in entries
        ], "hand_model_sha256": model_sha, **expansion})
        (stage / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def expansion_summary(entries, phase_quality) -> dict:
    outcomes = defaultdict(Counter)
    groups, signers = defaultdict(set), defaultdict(set)
    for entry in entries:
        if entry.excluded:
            continue
        annotation = entry.video.annotation
        if annotation.recording_group:
            groups[entry.split].add((entry.video.source, annotation.recording_group))
        if annotation.signer_id:
            signers[entry.split].add((entry.video.source, annotation.signer_id))
        quality = phase_quality[entry.id]
        outcome = outcomes[entry.split, entry.video.source, entry.label]
        outcome["total"] += 1
        outcome[quality["review"]] += 1
        usable_review = quality["review"] in ("pending", "accepted")
        outcome["usable"] += usable_review and quality["status"] == "usable"
        if quality["status"] != "usable":
            outcome[f"technical_{quality['status']}"] += 1
    return {
        "phase_by_split_source_and_label": [dict(split=split, source=source, label=label, **counts)
                                            for (split, source, label), counts in sorted(outcomes.items())],
        "known_recording_groups": {split: len(groups[split]) for split in PARTITIONS},
        "known_signers": {split: len(signers[split]) for split in PARTITIONS},
    }


def _cached_sequences(roots: Iterable[Path], hand_model_sha256: str) -> dict:
    cached = {}
    for root in roots:
        data = _inventory(root)
        if data["hand_model_sha256"] != hand_model_sha256:
            raise ValueError(f"The source dataset used a different MediaPipe model: {root}.")
        for entry, row in zip(_entries(data), data["entries"], strict=True):
            if not entry.excluded and row["quality"] and not row["quality"]["error"]:
                path = root / "sequences" / f"{entry.id}.json"
                # Validate the provenance and contents before reusing the cache.
                if path.is_file() and load_sequence(root, entry).quality() == (
                    row["quality"] | {"suggested_window_ms": (
                        tuple(row["quality"]["suggested_window_ms"]) if row["quality"]["suggested_window_ms"] else None
                    )}
                ):
                    cached[entry.id, entry.video.sha256] = (path, row["quality"])
    return cached


def _summary(entries: list[Entry], qualities: dict[str, dict]) -> dict:
    rows = defaultdict(Counter)
    for entry in entries:
        quality = qualities.get(entry.id)
        row = rows[entry.video.source, entry.label]
        row["videos"] += 1
        row["excluded_before_tracking"] += entry.excluded is not None
        if quality is not None:
            row["decoded_videos"] += quality["error"] is None
            row["decode_or_format_failures"] += quality["error"] is not None
            row["videos_without_hand_tracks"] += (quality["error"] is None
                                                   and not (quality["one_hand_frames"] + quality["two_hand_frames"]))
            row["usable_landmark_sequences"] += quality["usable_window"]
            for name in ("frames", "invalid_frames", "no_hand_frames", "one_hand_frames", "two_hand_frames"):
                row[name] += quality[name]
    return {
        "by_source_and_label": [
            {"source": source, "label": label, **counts,
             "no_track_video_rate": (counts["videos_without_hand_tracks"] / counts["decoded_videos"]
                                     if counts["decoded_videos"] else None)}
            for (source, label), counts in sorted(rows.items())
        ],
        "splits": {split: dict(sorted(Counter(entry.label for entry in entries if entry.split == split and not entry.excluded).items()))
                   for split in PARTITIONS},
        "excluded": dict(Counter(entry.excluded for entry in entries if entry.excluded)),
        "grouping": dict(Counter(entry.split_basis for entry in entries if entry.split_basis)),
        "verified_signer_ids": sum(entry.video.annotation.signer_id is not None for entry in entries),
        "initial_review_status": "pending",
    }


def _inventory(root: Path) -> dict:
    data = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise ValueError("Choose a supported imported word dataset.")
    return data


def _entries(data: dict) -> list[Entry]:
    entries = []
    for row in data["entries"]:
        video = row["video"].copy()
        video["annotation"] = Annotation(**video["annotation"])
        video["path"] = Path(video["path"])
        entry = Entry(WordVideo(**video), row["split"], row["split_basis"], row["excluded"], row["duplicate_of"])
        if entry.id != row["sample_id"]:
            raise ValueError("Inventory sample ID disagrees with its original video ID.")
        entries.append(entry)
    return entries


def load_entries(root: Path) -> list[Entry]:
    return _entries(_inventory(root))


def load_sequence(root: Path, entry: Entry) -> Sequence:
    row = json.loads((root / "sequences" / f"{entry.id}.json").read_text(encoding="utf-8"))
    if row["version"] != 1 or row["sample_id"] != entry.id or row["video_sha256"] != entry.video.sha256:
        raise ValueError(f"Cached landmarks disagree with video provenance: {entry.id}.")
    return Sequence(row["width"], row["height"], frames_from_rows(row["frames"]), row["error"])


def load_review(root: Path, entry: Entry) -> dict | None:
    path = root / "review" / f"{entry.id}.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    if (row["sample_id"] != entry.id or row["video_sha256"] != entry.video.sha256
            or row["label"] != entry.label or row["decision"] not in REVIEW_DECISIONS):
        raise ValueError(f"Review disagrees with video provenance: {entry.id}.")
    return row


def save_review(root: Path, entry: Entry, decision: str, *, window: tuple[int, int] | None = None,
                reason: str | None = None) -> None:
    if decision not in REVIEW_DECISIONS or entry.excluded:
        raise ValueError("Choose a review decision for an eligible source video.")
    if decision == "accepted":
        sequence = load_sequence(root, entry)
        if sequence.error or not sequence.frames:
            raise ValueError("A failed or incomplete decode cannot be accepted.")
        suggested = sequence.suggested_window()
        window = window or (suggested if suggested and suggested[0] < suggested[1] else
                            (0, sequence.frames[-1].timestamp_ms))
        if not sequence.frames[0].timestamp_ms <= window[0] < window[1] <= sequence.frames[-1].timestamp_ms:
            raise ValueError("Choose an increasing start and end inside the decoded video.")
    else:
        window = None
    path = root / "review" / f"{entry.id}.json"
    path.parent.mkdir(exist_ok=True)
    # Publish each decision independently so the next session can resume.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        document = {"sample_id": entry.id, "video_sha256": entry.video.sha256, "label": entry.label,
                    "decision": decision, "window_ms": window}
        if reason:
            document["reason"] = reason
        _write_json(temp, document)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

"""Verified CC-BY-4.0 ISL vocabulary expansion manifest and incremental preparation."""

import argparse
import json
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from sys import stderr
from zipfile import ZipFile

from dataset.acquisition import PublisherFile, RemoteZip, _archive_member, _open, _save
from dataset.media import VIDEO_EXTENSIONS
from dataset.word_holistic import HOLISTIC_CACHE, extract_holistic
from dataset.word_import import DEFAULT_WORD_DATASET, import_words, load_entries
from dataset.word_sources import (
    AMRITA_URL, AMRITA_ZIP, INCLUDE_URL, PUBLIC_MEDIA, Annotation, WordVideo,
    _amrita_annotation, _cached_index, _video_id, archive_video_path, source_videos,
)

EXPANDED_V1_DATASET = Path("dataset/processed/words_online_expanded_v1")
EXPANDED_V2_DATASET = Path("dataset/processed/words_online_expanded_v2")
HOLISTIC_V2_CACHE = Path("dataset/processed/words_online_holistic_v2")

EXISTING_SIX_WORDS = ("HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME")

# Verified everyday ISL candidates across CC-BY-4.0 INCLUDE (Zenodo 4010759) & Amrita SLR v1.
CANDIDATE_EXPANDED_WORDS = (
    *EXISTING_SIX_WORDS,
    "GOOD AFTERNOON",
    "GOOD NIGHT",
    "HOW ARE YOU",
    "FRIEND",
    "FAMILY",
    "MOTHER",
    "FATHER",
    "BROTHER",
    "STUDENT",
    "DOCTOR",
    "GOOD",
    "BAD",
    "HOUSE",
    "SCHOOL",
    "HOSPITAL",
    "WORK",
    "NAME",
    "FOOD",
    "DRINK",
    "TODAY",
    "TOMORROW",
    "YESTERDAY",
    "NIGHT",
)

# Verified 15-class reliable ISL subset after validation-only screening & OOD calibration:
# preserves all 6 existing words plus 9 high-precision everyday ISL words (>=75% validation recall
# without cross-word HELLO collisions); omits 14 weaker/colliding/sparse candidates.
BODY_V3_WORDS = (
    *EXISTING_SIX_WORDS,
    "FAMILY",
    "STUDENT",
    "SCHOOL",
    "WORK",
    "NAME",
    "FOOD",
    "DRINK",
    "YESTERDAY",
    "NIGHT",
)

EXCLUDED_CANDIDATE_WORDS = {
    "FRIEND": "Visually overlaps with HELP/FOOD in validation (0/6 calibrated, false-fires HELP).",
    "TODAY": "Zero validation separation (0/3 raw accuracy; overlaps TOMORROW/GOOD).",
    "TOMORROW": "Low validation separation (1/3 raw, 0/3 calibrated; overlaps FRIEND/WORK/TODAY).",
    "DOCTOR": "Sparse dataset support (only 4 training and 1 validation clip; 0/1 live replay).",
    "GOOD AFTERNOON": "Single validation clip and greeting-prefix collision with GOOD MORNING.",
    "GOOD NIGHT": "Single validation clip (0/1 calibrated) and collides with GOOD MORNING.",
    "HOSPITAL": "Single validation clip (0/1 calibrated) and triggers house/unknown overlaps.",
    "HOW ARE YOU": "Single validation clip (0/1 calibrated) and collides with greeting signs.",
    "HOUSE": "Collided directly with HELLO in validation (2/7 HELLO clips predicted HOUSE); only 7 train clips.",
    "GOOD": "Low validation recall (2/6 calibrated) due to mouth/chin overlap with FOOD/NAME/MOTHER.",
    "BAD": "Low validation recall (3/6 calibrated) with WELCOME/no-segment ambiguity.",
    "BROTHER": "Moderate validation recall (3/6 calibrated) across conflicting speaker variations.",
    "MOTHER": "Moderate validation recall (4/6 calibrated); mutual chin/mouth confusion with FATHER.",
    "FATHER": "Moderate validation recall (4/6 calibrated); mutual chin/mouth confusion with MOTHER.",
}

# High-value INCLUDE everyday words not already cached in words_online_expanded_v1 or covered in Amrita.
EXPANDED_INCLUDE_CLASSES: tuple[tuple[str, str, str, str], ...] = (
    ("Greetings_1of2.zip", "Greetings/49. How are you", "howareyou", "HOW ARE YOU"),
    ("Greetings_1of2.zip", "Greetings/52. Good afternoon", "goodafternoon", "GOOD AFTERNOON"),
    ("Greetings_2of2.zip", "Greetings/54. Good night", "goodnight", "GOOD NIGHT"),
    ("People_3of5.zip", "People/68. Family", "family", "FAMILY"),
    ("Places_1of4.zip", "Places/19. House", "house", "HOUSE"),
    ("Places_2of4.zip", "Places/24. School", "school", "SCHOOL"),
    ("Places_3of4.zip", "Places/30. Hospital", "hospital", "HOSPITAL"),
    ("Jobs_1of2.zip", "Jobs/87. Doctor", "doctor", "DOCTOR"),
)

# Verified Amrita everyday classes + 3 unrelated OTHER controls (9, 21, 24, 32, 38, 41 already inherited).
EXPANDED_AMRITA_CLASSES: dict[str, str] = {
    "7.goodmorning": "GOOD MORNING",
    "14.bad": "BAD",
    "16.eat": "FOOD",
    "17.friend": "FRIEND",
    "18.drinking": "DRINK",
    "20.brother": "BROTHER",
    "22.father": "FATHER",
    "25.mother": "MOTHER",
    "26.NAME": "NAME",
    "27.Night": "NIGHT",
    "35.student": "STUDENT",
    "39.today": "TODAY",
    "40.tommorow": "TOMORROW",
    "42.work": "WORK",
    "43.yesterday": "YESTERDAY",
    # Extra unrelated controls for unknown-sign evaluation (alongside inherited Emergency ISL call).
    "1.bird": "OTHER",
    "2.black": "OTHER",
    "47.umberlla": "OTHER",
}

V3_LABEL_PROMOTIONS: dict[tuple[str, str], str] = {
    ("include", "goodmorning"): "GOOD MORNING",
    ("amrita", "welcome"): "WELCOME",
    ("amrita", "good"): "GOOD",
}


def expanded_include_annotations(cache: Path, *, indexes: Path | None = None) -> dict[str, Annotation]:
    """Read verified INCLUDE official splits for every folder in EXPANDED_INCLUDE_CLASSES."""
    label_map = json.loads(_cached_index(cache, "label_map_include.json", "label_maps", indexes))
    folders = {folder: (pub, lbl) for _, folder, pub, lbl in EXPANDED_INCLUDE_CLASSES}
    missing = {pub for pub, _ in folders.values()} - set(label_map)
    if missing:
        raise ValueError(f"INCLUDE publisher label map is missing: {', '.join(sorted(missing))}.")
    selected: dict[str, Annotation] = {}
    for name, split in (("train", "training"), ("val", "validation"), ("test", "testing")):
        contents = _cached_index(cache, f"include_{name}.txt", "train_test_paths", indexes)
        for line in contents.splitlines():
            video_id = line.strip()
            if not video_id:
                continue
            parent = PurePosixPath(video_id).parent.as_posix()
            if parent.endswith("/Extra"):
                parent = PurePosixPath(parent).parent.as_posix()
            mapped = folders.get(parent)
            if mapped is None:
                continue
            clean_id = _video_id(video_id)
            if clean_id in selected:
                raise ValueError(f"Repeated INCLUDE split entry: {clean_id}.")
            selected[clean_id] = Annotation(clean_id, *mapped, official_split=split)
    if not selected:
        raise ValueError("No expanded INCLUDE target clips matched the index.")
    return selected


def zenodo_include_specs(keys: tuple[str, ...]) -> list[PublisherFile]:
    """Resolve open CC-BY-4.0 archive specs from Zenodo record 4010759."""
    with _open("https://zenodo.org/api/records/4010759") as response:
        doc = json.load(response)
    meta = doc.get("metadata", {})
    if meta.get("access_right") != "open" or meta.get("license", {}).get("id") != "cc-by-4.0":
        raise ValueError("INCLUDE Zenodo record is no longer open CC-BY-4.0.")
    by_key = {row["key"]: row for row in doc["files"]}
    return [
        PublisherFile(row["key"], row["links"]["self"], int(row["size"]), row["checksum"])
        for key in keys for row in (by_key[key],)
    ]


def _amrita_annotations_for_expanded(amrita_input: PublisherFile) -> dict[str, Annotation]:
    result: dict[str, Annotation] = {}
    with RemoteZip(amrita_input) as remote, ZipFile(remote) as archive:
        for info in archive.infolist():
            if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            vid = _video_id(info.filename)
            ann = _amrita_annotation(vid, folders=EXPANDED_AMRITA_CLASSES)
            if ann is not None:
                result[vid] = ann
    return result


def _prefetch_remote_members(
    cache: Path,
    specs: list[PublisherFile],
    *,
    source: str,
    release: str,
    annotations: dict[str, Annotation],
    inherited_keys: set[tuple[str, str]],
    workers: int = 8,
) -> None:
    """Download selected remote ZIP members concurrently with CRC verification before ingestion."""
    tasks: list[tuple[PublisherFile, object, Path]] = []
    for spec in specs:
        with RemoteZip(spec) as remote, ZipFile(remote) as archive:
            for info in archive.infolist():
                if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                vid = _video_id(info.filename)
                if (source, vid) in inherited_keys or vid not in annotations:
                    continue
                dest = archive_video_path(cache, source, release, vid, info.filename)
                if dest.is_file() and dest.stat().st_size == info.file_size:
                    crc = 0
                    with dest.open("rb") as f:
                        for blk in iter(lambda: f.read(1024 * 1024), b""):
                            crc = zlib.crc32(blk, crc)
                    if crc == info.CRC:
                        continue
                tasks.append((spec, info, dest))
    if not tasks:
        return
    print(f"Fetching {len(tasks)} {source} clips across {workers} concurrent streams...", file=stderr, flush=True)

    def download_one(item):
        spec, info, dest = item
        with RemoteZip(spec) as remote, ZipFile(remote) as archive:
            payload = _archive_member(archive, info)
        _save(dest, payload)
        return info.filename

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, t) for t in tasks]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f"Downloaded {source}: {done}/{len(tasks)}", file=stderr, flush=True)


def prepare_expanded_dataset(
    *,
    cache: Path = PUBLIC_MEDIA,
    extend: Path = EXPANDED_V1_DATASET,
    output: Path = EXPANDED_V2_DATASET,
    holistic_reuse: Path = HOLISTIC_CACHE,
    holistic_output: Path = HOLISTIC_V2_CACHE,
    download: bool = True,
    download_workers: int = 8,
) -> dict:
    """Acquire new CC-BY-4.0 INCLUDE/Amrita clips, reuse existing tracks, and extract holistic features."""
    if not download:
        raise ValueError("Pass --download to acquire the expanded remote ZIP selections via Range requests.")
    inherited_keys = {(e.video.source, e.video.annotation.video_id) for e in load_entries(extend)}
    selected = (*CANDIDATE_EXPANDED_WORDS, "OTHER")

    inc_annotations = expanded_include_annotations(cache)
    inc_keys = tuple(sorted({zip_name for zip_name, *_ in EXPANDED_INCLUDE_CLASSES}))
    inc_specs = zenodo_include_specs(inc_keys)
    am_annotations = _amrita_annotations_for_expanded(AMRITA_ZIP)

    _prefetch_remote_members(
        cache, [AMRITA_ZIP], source="amrita", release="v1",
        annotations=am_annotations, inherited_keys=inherited_keys, workers=download_workers,
    )
    _prefetch_remote_members(
        cache, inc_specs, source="include", release="4010759",
        annotations=inc_annotations, inherited_keys=inherited_keys, workers=download_workers,
    )

    new_videos: list[WordVideo] = []

    def report_progress(stage: str, count: int, total: int | None) -> None:
        if total is None:
            if count % 25 == 0:
                print(f"{stage}: {count}", file=stderr, flush=True)
        elif count % 25 == 0 or count == total:
            print(f"{stage}: {count}/{total}", file=stderr, flush=True)

    for video in source_videos(
        cache, inc_specs, source="include", release="4010759", license="CC-BY-4.0",
        source_url=INCLUDE_URL, annotations=inc_annotations, selected=selected,
    ):
        if (video.source, video.annotation.video_id) not in inherited_keys:
            new_videos.append(video)

    for video in source_videos(
        cache, [AMRITA_ZIP], source="amrita", release="v1", license="CC-BY-4.0",
        source_url=AMRITA_URL, annotations=am_annotations, selected=selected,
    ):
        if (video.source, video.annotation.video_id) not in inherited_keys:
            new_videos.append(video)

    print(f"Prepared {len(new_videos)} new CC-BY-4.0 clips to extend {extend}.", file=stderr, flush=True)
    import_summary = import_words(
        new_videos, output, extend=extend, reuse=(extend, DEFAULT_WORD_DATASET), progress=report_progress,
    )
    holistic_summary = extract_holistic(
        dataset=output, output=holistic_output, reuse=holistic_reuse, workers=2,
    )
    return {"import_summary": import_summary, "holistic_summary": holistic_summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--cache", type=Path, default=PUBLIC_MEDIA)
    cli.add_argument("--extend", type=Path, default=EXPANDED_V1_DATASET)
    cli.add_argument("--output", type=Path, default=EXPANDED_V2_DATASET)
    cli.add_argument("--holistic-reuse", type=Path, default=HOLISTIC_CACHE)
    cli.add_argument("--holistic-output", type=Path, default=HOLISTIC_V2_CACHE)
    cli.add_argument("--download-workers", type=int, default=8)
    args = cli.parse_args()
    res = prepare_expanded_dataset(
        cache=args.cache,
        extend=args.extend,
        output=args.output,
        holistic_reuse=args.holistic_reuse,
        holistic_output=args.holistic_output,
        download=args.download,
        download_workers=args.download_workers,
    )
    print(json.dumps(res, indent=2, allow_nan=False))

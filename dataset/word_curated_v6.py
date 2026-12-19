"""Assemble the curated v6 public Word Mode dataset with YESTERDAY restored and weak classes expanded online."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import zipfile

from dataset.acquisition import PublisherFile, RemoteZip, _json
from dataset.manifest import file_digest
from dataset.word_curated_v3 import (
    CURATED_V3_DATASET,
    EXPANDED_V2_DATASET,
    HOLISTIC_V3_CACHE,
    OMKAR_URL,
    PUBLIC_MEDIA,
    _fetch_member_if_missing,
    collect_curated_videos,
)
from dataset.word_curated_v5 import (
    CURATED_V5_DATASET,
    HOLISTIC_V5_CACHE,
    PRASADSHET_URL,
    collect_v5_videos,
)
from dataset.word_holistic import extract_holistic
from dataset.word_import import import_words
from dataset.word_sources import Annotation, INCLUDE_URL, WordVideo

CURATED_V6_DATASET = Path("dataset/processed/words_online_v6_curated")
HOLISTIC_V6_CACHE = Path("dataset/processed/words_online_holistic_v6")

SUBHI01_URL = "https://www.kaggle.com/datasets/subhi01/indian-sign-language-dataset"

CURATED_V6_WHITELIST = (
    "HELLO",
    "THANK YOU",
    "HELP",
    "SORRY",
    "GOOD MORNING",
    "WELCOME",
    "FAMILY",
    "STUDENT",
    "SCHOOL",
    "WORK",
    "NAME",
    "FOOD",
    "DRINK",
    "YESTERDAY",
    "NIGHT",
    "I",
    "YOU",
    "LOVE",
)

# Verified INCLUDE Days_and_Time folders not yet imported into v5.
_INCLUDE_V6_CLASSES = (
    ("Days_and_Time_3of3.zip", "Days_and_Time/82. Morning/", "morning", "GOOD MORNING"),
    ("Days_and_Time_3of3.zip", "Days_and_Time/85. Night/", "night", "NIGHT"),
)

# Signer-disjoint ISL-50 subsets from subhi01 (CC-BY-4.0); kept strictly in training because all bursts feature 1 signer.
_SUBHI01_V6_CLASSES: dict[str, tuple[str, str, int]] = {
    "ISL-50/Family": ("family", "FAMILY", 10),
    "ISL-50/eat": ("eat", "FOOD", 10),
    "ISL-50/drink": ("drink", "DRINK", 10),
    "ISL-50/work": ("work", "WORK", 10),
    "ISL-50/sorry": ("sorry", "SORRY", 10),
    "ISL-50/student": ("student", "STUDENT", 6),
    "ISL-50/doctor": ("doctor", "OTHER", 4),
    "ISL-50/teacher": ("teacher", "OTHER", 4),
}

# Unique un-tilted multi-signer webcam recordings from prasadshet (MIT License).
_PRASADSHET_V6_CLASSES: dict[str, tuple[str, str]] = {
    "Good Morning": ("good_morning", "GOOD MORNING"),
    "Hello": ("hello", "HELLO"),
    "Thank you": ("thank_you", "THANK YOU"),
    "Drink": ("drink", "DRINK"),
}

# Missing verified Omkar equivalents (ODC-By-1.0); boy/uniform takes kept strictly in training.
_OMKAR_V6_CLASSES: dict[str, tuple[str, str]] = {
    "NAME": ("name", "NAME"),
    "SORRY": ("sorry", "SORRY"),
    "FOOD": ("food", "FOOD"),
    "THANK": ("thank", "THANK YOU"),
}


def _include_dt_burst_split(filename: str) -> tuple[str, str]:
    digits = "".join(ch for ch in Path(filename).stem if ch.isdigit())
    num = int(digits) if digits else 0
    if 4600 <= num < 4700:
        return "training", "include-burst-reddress"
    if 5000 <= num < 5150:
        return "training", "include-burst-pinkplaid"
    if 5500 <= num < 5600:
        return "training", "include-burst-denim"
    if 9150 <= num < 9250:
        return "validation", "include-burst-checkered"
    return "training", f"include-dt-{num // 100}"


def _prasadshet_rank_split(idx: int, total: int) -> tuple[str, str]:
    # Each prasadshet class has 4 consecutive signer blocks of 5 takes each (1..10 train, 11..15 val, 16..20 test).
    if idx < max(1, total // 2):
        block = 1 if idx < max(1, total // 4) else 2
        return "training", f"prasadshet-20231103-s{block}"
    if idx < (total * 3) // 4:
        return "validation", "prasadshet-20231103-s3-olive"
    return "testing", "prasadshet-20231103-s4-stripe"


def _ensure_v6_raw(cache: Path, download: bool) -> None:
    if not download:
        return
    import requests

    def kaggle_zip(slug: str) -> tuple[str, zipfile.ZipFile]:
        resp = requests.get(
            f"https://www.kaggle.com/api/v1/datasets/download/{slug}",
            headers={"User-Agent": "HandSign/0.6"},
            allow_redirects=False,
            timeout=25,
        )
        if resp.status_code not in (301, 302, 303, 307, 308):
            resp.raise_for_status()
        url = resp.headers["Location"]
        size = int(requests.head(url, headers={"User-Agent": "HandSign/0.6"}, timeout=25).headers["Content-Length"])
        rz = RemoteZip(PublisherFile(f"{slug.replace('/', '_')}.zip", url, size, ""))
        return url, zipfile.ZipFile(rz)

    jobs: list[tuple[str, zipfile.ZipInfo, Path]] = []

    # 1. INCLUDE Days_and_Time 82. Morning + 85. Night from Zenodo 4010759
    rec = _json("https://zenodo.org/api/records/4010759")
    zfiles = {f["key"]: f for f in rec["files"]}
    z_entry = zfiles["Days_and_Time_3of3.zip"]
    rz_inc = RemoteZip(PublisherFile(z_entry["key"], z_entry["links"]["self"], int(z_entry["size"]), str(z_entry["checksum"])))
    zf_inc = zipfile.ZipFile(rz_inc)
    url_inc = getattr(rz_inc, "_url", z_entry["links"]["self"])
    for m in zf_inc.infolist():
        if m.is_dir() or not m.filename.lower().endswith((".mov", ".mp4")):
            continue
        if any(m.filename.startswith(prefix) for _, prefix, _, _ in _INCLUDE_V6_CLASSES):
            jobs.append((url_inc, m, cache / "include_curated" / m.filename))

    # 2. subhi01 ISL-50 (CC-BY-4.0)
    url_sub, zf_sub = kaggle_zip("subhi01/indian-sign-language-dataset")
    by_folder: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
    for m in sorted(zf_sub.infolist(), key=lambda x: x.filename):
        if m.is_dir() or not m.filename.lower().endswith((".mov", ".mp4")):
            continue
        folder = "/".join(m.filename.split("/")[:-1])
        if folder in _SUBHI01_V6_CLASSES:
            by_folder[folder].append(m)
    for folder, (_, _, limit) in _SUBHI01_V6_CLASSES.items():
        members = by_folder.get(folder, [])
        if limit < len(members):
            step = max(1, len(members) // limit)
            chosen = members[::step][:limit]
        else:
            chosen = members
        cls_dir = folder.split("/", 1)[-1].lower().replace(" ", "_")
        for m in chosen:
            jobs.append((url_sub, m, cache / "subhi01" / cls_dir / Path(m.filename).name))

    # 3. prasadshet (MIT, unique originals without _tilt duplicates)
    url_pr, zf_pr = kaggle_zip("prasadshet/indian-sign-language-video-dataset")
    for m in sorted(zf_pr.infolist(), key=lambda x: x.filename):
        if m.is_dir() or not m.filename.lower().endswith(".mp4") or "_tilt" in m.filename:
            continue
        prefix = "Video_Dataset/Video_Dataset/"
        if not m.filename.startswith(prefix):
            continue
        cls_name = m.filename[len(prefix):].split("/", 1)[0]
        if cls_name in _PRASADSHET_V6_CLASSES:
            local_sub, _ = _PRASADSHET_V6_CLASSES[cls_name]
            jobs.append((url_pr, m, cache / "prasadshet" / local_sub / Path(m.filename).name))

    # 4. omkar missing words (ODC-By-1.0)
    url_om, zf_om = kaggle_zip("omkarshaniltarve/indian-words-sign-videos")
    for m in sorted(zf_om.infolist(), key=lambda x: x.filename):
        if m.is_dir() or not m.filename.lower().endswith(".mp4"):
            continue
        top = m.filename.split("/", 1)[0]
        if top in _OMKAR_V6_CLASSES and Path(m.filename).stem.startswith("2026"):
            jobs.append((url_om, m, cache / "omkar" / m.filename))

    print(f"Checking/fetching {len(jobs)} candidate media files across INCLUDE/subhi01/prasadshet/omkar...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_fetch_member_if_missing, url, info, dest) for url, info, dest in jobs]
        for idx, fut in enumerate(futures, 1):
            fut.result()
            if idx % 20 == 0 or idx == len(futures):
                print(f"  fetched/verified {idx}/{len(futures)}", flush=True)


def collect_v6_videos(cache: Path = PUBLIC_MEDIA, *, parent: Path = EXPANDED_V2_DATASET) -> list[WordVideo]:
    parent_inv = json.loads((parent / "inventory.json").read_text(encoding="utf-8"))
    seen_sha = {e["video"]["sha256"] for e in parent_inv["entries"] if not e.get("excluded")}
    seen_ids = {e["sample_id"] for e in parent_inv["entries"]}
    videos: list[WordVideo] = []

    def add_video(item: WordVideo) -> None:
        if item.sha256 in seen_sha or item.sample_id in seen_ids:
            return
        seen_sha.add(item.sha256)
        seen_ids.add(item.sample_id)
        videos.append(item)

    # 1. Preserve curated v5 additions (keeping YESTERDAY via collect_curated_videos!)
    for item in collect_v5_videos(cache, parent=parent):
        add_video(item)

    # 2. INCLUDE Days_and_Time 82. Morning -> GOOD MORNING, 85. Night -> NIGHT
    inc_root = cache / "include_curated"
    for _, prefix, pub_lbl, target_lbl in _INCLUDE_V6_CLASSES:
        fld = inc_root / prefix.rstrip("/")
        if not fld.is_dir():
            continue
        for path in sorted(fld.glob("*")):
            if not path.is_file() or path.suffix.lower() not in {".mov", ".mp4"}:
                continue
            member = path.relative_to(inc_root).as_posix()
            sp, grp = _include_dt_burst_split(path.name)
            add_video(WordVideo(
                annotation=Annotation(member, pub_lbl, target_lbl, sp, grp, grp),
                source="include",
                release="4010759",
                license="CC-BY-4.0",
                source_url=INCLUDE_URL,
                path=path.resolve(),
                sha256=file_digest(path),
            ))

    # 3. subhi01 ISL-50 (CC-BY-4.0), strictly in training ONLY
    subhi_root = cache / "subhi01"
    if subhi_root.is_dir():
        for folder, (pub_lbl, target_lbl, _) in _SUBHI01_V6_CLASSES.items():
            cls_dir = subhi_root / folder.split("/", 1)[-1].lower().replace(" ", "_")
            if not cls_dir.is_dir():
                continue
            for path in sorted(cls_dir.glob("*")):
                if not path.is_file() or path.suffix.lower() not in {".mov", ".mp4"}:
                    continue
                member = f"subhi01/{cls_dir.name}/{path.name}"
                add_video(WordVideo(
                    annotation=Annotation(member, pub_lbl, target_lbl, "training", "subhi01-isl50", "subhi01-isl50"),
                    source="subhi01_isl",
                    release="kaggle-v1",
                    license="CC-BY-4.0",
                    source_url=SUBHI01_URL,
                    path=path.resolve(),
                    sha256=file_digest(path),
                ))

    # 4. prasadshet multi-signer webcam recordings (MIT), strictly grouped by session block
    prasad_root = cache / "prasadshet"
    if prasad_root.is_dir():
        for _, (local_sub, target_lbl) in _PRASADSHET_V6_CLASSES.items():
            fld = prasad_root / local_sub
            if not fld.is_dir():
                continue
            files = sorted(f for f in fld.glob("*.mp4") if "_tilt" not in f.name)
            for idx, path in enumerate(files):
                member = f"{local_sub}/{path.name}"
                sp, grp = _prasadshet_rank_split(idx, len(files))
                add_video(WordVideo(
                    annotation=Annotation(member, local_sub, target_lbl, sp, grp, grp),
                    source="prasadshet_isl",
                    release="kaggle-v1",
                    license="MIT",
                    source_url=PRASADSHET_URL,
                    path=path.resolve(),
                    sha256=file_digest(path),
                ))

    # 5. Omkar missing boy/school takes (ODC-By-1.0), strictly training ONLY with fresh IDs
    omk_root = cache / "omkar"
    if omk_root.is_dir():
        for top, (pub_lbl, target_lbl) in _OMKAR_V6_CLASSES.items():
            fld = omk_root / top
            if not fld.is_dir():
                continue
            for path in sorted(fld.glob("2026*.mp4")):
                member = f"{top}/{path.name}"
                grp = f"omkar-v6-{pub_lbl}"
                add_video(WordVideo(
                    annotation=Annotation(member, pub_lbl, target_lbl, "training", grp, grp),
                    source="omkar_isl",
                    release="kaggle-v1",
                    license="ODC-By-1.0",
                    source_url=OMKAR_URL,
                    path=path.resolve(),
                    sha256=file_digest(path),
                ))

    if not videos:
        raise ValueError("No curated v6 videos resolved in cache.")
    return videos


def prepare_curated_v6_dataset(
    cache: Path = PUBLIC_MEDIA,
    *,
    parent: Path = EXPANDED_V2_DATASET,
    dataset: Path = CURATED_V6_DATASET,
    reuse_dataset: Path = CURATED_V5_DATASET,
    parent_holistic: Path = HOLISTIC_V5_CACHE,
    holistic_output: Path = HOLISTIC_V6_CACHE,
    download: bool = False,
) -> dict:
    _ensure_v6_raw(cache, download=download)
    videos = collect_v6_videos(cache, parent=parent)
    summary = import_words(
        videos,
        dataset,
        extend=parent,
        reuse=(reuse_dataset, CURATED_V3_DATASET, parent),
        progress=lambda stage, done, total: (
            print(f"{stage}: {done}" + (f"/{total}" if total else ""), flush=True)
            if total and (done % 40 == 0 or done == total) else None
        ),
    )
    hol_summary = extract_holistic(dataset, holistic_output, reuse=parent_holistic)
    return {
        "whitelist": list(CURATED_V6_WHITELIST),
        "new_videos_added": len(videos),
        "dataset_summary": summary,
        "holistic_summary": hol_summary,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=CURATED_V6_DATASET)
    cli.add_argument("--holistic-output", type=Path, default=HOLISTIC_V6_CACHE)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    out = prepare_curated_v6_dataset(
        dataset=args.dataset,
        holistic_output=args.holistic_output,
        download=args.download,
    )
    print(json.dumps({
        "whitelist_size": len(out["whitelist"]),
        "new_videos_added": out["new_videos_added"],
        "reused_sequences": out["dataset_summary"].get("reused_sequences"),
        "split_conflicts": out["dataset_summary"].get("split_conflicts"),
        "holistic_videos": out["holistic_summary"].get("videos"),
    }, indent=2), flush=True)

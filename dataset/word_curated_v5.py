"""Assemble the curated v5 public Word Mode dataset with ME/I, YOU, LOVE and multi-signer greetings."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from dataset.manifest import file_digest
from dataset.word_curated_v3 import (
    CURATED_V3_DATASET,
    EXPANDED_V2_DATASET,
    HOLISTIC_V3_CACHE,
    OMKAR_URL,
    PUBLIC_MEDIA,
    collect_curated_videos,
)
from dataset.word_holistic import extract_holistic
from dataset.word_import import import_words
from dataset.word_sources import Annotation, INCLUDE_URL, WordVideo

CURATED_V5_DATASET = Path("dataset/processed/words_online_v5_curated")
HOLISTIC_V5_CACHE = Path("dataset/processed/words_online_holistic_v5")

PRASADSHET_URL = "https://www.kaggle.com/datasets/prasadshet/indian-sign-language-video-dataset"
SHREYASS03_URL = "https://www.kaggle.com/datasets/shreyass03/indian-sign-language-words"

CURATED_V5_WHITELIST = (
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
    "NIGHT",
    "ME / I",
    "YOU",
    "LOVE",
)

# Verified Omkar equivalents only (explicitly omitting noisy omkar/FOOD and static-chin omkar/THANK).
_OMKAR_V5_MAP = {
    "HELLO_HI": "HELLO",
    "HELP": "HELP",
    "WELCOME": "WELCOME",
}


def _include_split_lookup(raw: Path) -> dict[str, str]:
    splits: dict[str, str] = {}
    for name, sp in (("train", "training"), ("val", "validation"), ("test", "testing")):
        fp = raw / "include-index" / f"include_{name}.txt"
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8-sig").splitlines():
            item = line.strip().lstrip("./")
            if item:
                splits[item] = sp
    return splits


def _prasadshet_gm_split(filename: str) -> tuple[str, str]:
    match = re.search(r"_(\d{2}_\d{2})_", filename)
    hhmm = match.group(1) if match else "00_00"
    if hhmm in {"13_19", "13_20", "13_21"}:
        return "validation", "prasadshet-gm-s3-olive"
    if hhmm in {"13_49", "13_50"}:
        return "testing", "prasadshet-gm-s4-stripe"
    return "training", f"prasadshet-gm-{hhmm}"


def _include_pronoun_split(filename: str) -> tuple[str, str]:
    digits = "".join(ch for ch in Path(filename).stem if ch.isdigit())
    num = int(digits) if digits else 0
    if num in {64, 65, 66, 67, 68, 69}:
        return "validation", "inc-pron-maroon"
    if num in {9957, 9958, 9959, 9960, 9961, 9962}:
        return "testing", "inc-pron-darkgrey"
    if num in {1, 2, 3, 9995, 9996, 9997, 9998, 9999}:
        return "training", "inc-pron-bluecheck"
    if num in {12, 13, 14, 15, 16, 17}:
        return "training", "inc-pron-brownstripe"
    if num in {9878, 9879, 9880, 9881, 9885, 9886, 9887, 9888}:
        return "training", "inc-pron-blackred"
    return "training", "inc-pron-greycoral"


def collect_v5_videos(cache: Path = PUBLIC_MEDIA, *, parent: Path = EXPANDED_V2_DATASET) -> list[WordVideo]:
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

    # 1. Verified curated_v3 additions (Include Student/Yesterday, Biswajit THANK YOU, and Omkar
    # HELLO_HI/HELP/WELCOME — omitting 158 extra Amrita OTHER classes, Biswajit OTHER bloat, and noisy Omkar FOOD/THANK).
    for item in collect_curated_videos(cache, parent=parent):
        if item.source == "omkar_isl" and item.annotation.publisher_label.lower() in {"food", "thank"}:
            continue
        if item.source in {"amrita", "biswajit_isl"} and item.annotation.label == "OTHER":
            continue
        add_video(item)

    # 2. INCLUDE50G CC-BY-4.0 verified Pronouns (ME / I, YOU) partitioned by verified signer outfit burst
    inc50_map = {
        "Pronouns/40. I": ("i_me", "ME / I"),
        "Pronouns/41. you": ("you", "YOU"),
    }
    inc50_root = cache / "include50g_extra"
    if inc50_root.is_dir():
        for rel_fld, (pub_lbl, target_lbl) in inc50_map.items():
            fld_dir = inc50_root / rel_fld
            if not fld_dir.is_dir():
                continue
            for path in sorted(fld_dir.glob("*")):
                if not path.is_file() or path.suffix.lower() not in {".mov", ".mp4"}:
                    continue
                member = path.relative_to(inc50_root).as_posix()
                sp, grp = _include_pronoun_split(path.name)
                add_video(WordVideo(
                    annotation=Annotation(member, pub_lbl, target_lbl, sp, grp, grp),
                    source="include",
                    release="4010759",
                    license="CC-BY-4.0",
                    source_url=INCLUDE_URL,
                    path=path.resolve(),
                    sha256=file_digest(path),
                ))

    # 3. Omkar curated candidates (ME / I, YOU, LOVE, HEART control)
    omk_cand = cache / "omkar_candidates"
    if omk_cand.is_dir():
        cand_specs = (
            ("I_ME_MINE_MY", "ME / I"),
            ("YOU", "YOU"),
            ("LIKE_LOVE", "LOVE"),
            ("HEART", "OTHER"),
        )
        for fld, lbl in cand_specs:
            sub = omk_cand / fld
            if not sub.is_dir():
                continue
            for path in sorted(sub.glob("*.mp4")):
                member = f"{fld}/{path.name}"
                if lbl == "ME / I":
                    sp, grp = ("validation", "omkar-churidar-me") if path.name == "i.mp4" else ("training", f"omkar-boy-{path.stem}")
                elif lbl == "YOU":
                    sp, grp = ("validation", "omkar-churidar-you") if path.name == "you.mp4" else ("training", f"omkar-boy-{path.stem}")
                elif lbl == "LOVE":
                    if path.name == "Love.mp4":
                        sp, grp = "testing", "omkar-churidar-love"
                    elif path.name == "20260108_162440.mp4":
                        sp, grp = "validation", f"omkar-boy-{path.stem}"
                    else:
                        sp, grp = "training", f"omkar-boy-{path.stem}"
                else:  # HEART OTHER control
                    sp, grp = ("testing", "omkar-churidar-heart") if path.name == "heart.mp4" else ("training", f"omkar-boy-{path.stem}")
                add_video(WordVideo(
                    annotation=Annotation(member, fld.lower(), lbl, sp, grp, grp),
                    source="omkar_isl",
                    release="kaggle-v1",
                    license="ODC-By-1.0",
                    source_url=OMKAR_URL,
                    path=path.resolve(),
                    sha256=file_digest(path),
                ))

    # 4. Prasadshet Hug OTHER control (MIT; 2-word good_morning concat & close-up drink omitted to avoid distorting single-sign baselines)
    prasad_root = cache / "prasadshet"
    if prasad_root.is_dir():
        for sub, lbl in (("hug", "OTHER"),):
            fld = prasad_root / sub
            if not fld.is_dir():
                continue
            for path in sorted(fld.glob("*.mp4")):
                member = f"{sub}/{path.name}"
                sp, grp = "training", f"prasadshet-{sub}"
                add_video(WordVideo(
                    annotation=Annotation(member, sub, lbl, sp, grp, grp),
                    source="prasadshet_isl",
                    release="kaggle-v1",
                    license="MIT",
                    source_url=PRASADSHET_URL,
                    path=path.resolve(),
                    sha256=file_digest(path),
                ))

    # 5. Shreyass03 webcam greetings strictly in training ONLY (Apache-2.0, single signer)
    shrey_root = cache / "shreyass03"
    if shrey_root.is_dir():
        for sub, lbl in (("hello", "HELLO"), ("thank_you", "THANK YOU"), ("sorry", "SORRY")):
            fld = shrey_root / sub
            if not fld.is_dir():
                continue
            for path in sorted(fld.glob("*.mp4")):
                member = f"{sub}/{path.name}"
                add_video(WordVideo(
                    annotation=Annotation(member, sub, lbl, "training", "shreyass03-webcam", "shreyass03-webcam"),
                    source="shreyass03_isl",
                    release="kaggle-v1",
                    license="Apache-2.0",
                    source_url=SHREYASS03_URL,
                    path=path.resolve(),
                    sha256=file_digest(path),
                ))

    if not videos:
        raise ValueError("No verified curated v5 videos found in raw cache.")
    return videos


def prepare_curated_v5_dataset(
    cache: Path = PUBLIC_MEDIA,
    *,
    parent: Path = EXPANDED_V2_DATASET,
    dataset: Path = CURATED_V5_DATASET,
    reuse_dataset: Path = CURATED_V3_DATASET,
    parent_holistic: Path = HOLISTIC_V3_CACHE,
    holistic_output: Path = HOLISTIC_V5_CACHE,
) -> dict:
    videos = collect_v5_videos(cache, parent=parent)
    summary = import_words(
        videos,
        dataset,
        extend=parent,
        reuse=(reuse_dataset, parent),
        progress=lambda stage, done, total: (
            print(f"{stage}: {done}" + (f"/{total}" if total else ""), flush=True)
            if total and (done % 40 == 0 or done == total) else None
        ),
    )
    hol_summary = extract_holistic(dataset, holistic_output, reuse=parent_holistic)
    return {
        "whitelist": list(CURATED_V5_WHITELIST),
        "new_videos_added": len(videos),
        "dataset_summary": summary,
        "holistic_summary": hol_summary,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=CURATED_V5_DATASET)
    cli.add_argument("--holistic-output", type=Path, default=HOLISTIC_V5_CACHE)
    args = cli.parse_args()
    out = prepare_curated_v5_dataset(dataset=args.dataset, holistic_output=args.holistic_output)
    print(json.dumps({
        "new_videos_added": out["new_videos_added"],
        "reused_sequences": out["dataset_summary"].get("reused_sequences"),
        "split_conflicts": out["dataset_summary"].get("split_conflicts"),
        "holistic_videos": out["holistic_summary"].get("videos"),
    }, indent=2), flush=True)

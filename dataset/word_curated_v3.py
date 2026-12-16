"""Build the whitelist-restricted, multi-signer curated Word Mode dataset (words_online_v3_curated)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import struct
import threading
import zipfile
import zlib

from dataset.acquisition import PublisherFile, RemoteZip, _json
from dataset.manifest import file_digest
from dataset.word_expanded_catalog import (
    BODY_V3_WORDS,
    EXPANDED_V2_DATASET,
    HOLISTIC_V2_CACHE,
    PUBLIC_MEDIA,
    V3_LABEL_PROMOTIONS,
)
from dataset.word_holistic import extract_holistic
from dataset.word_import import import_words, load_entries
from dataset.word_sources import AMRITA_URL, AMRITA_ZIP, Annotation, INCLUDE_URL, WordVideo, _amrita_annotation
from recognition.word_recognition import WORD_CONTROLS

CURATED_V3_DATASET = Path("dataset/processed/words_online_v3_curated")
HOLISTIC_V3_CACHE = Path("dataset/processed/words_online_holistic_v3")
CURATED_WHITELIST = BODY_V3_WORDS

BISWAJIT_URL = "https://www.kaggle.com/datasets/biswajit002/isl-video-sentences-dataset-for-recognition"
OMKAR_URL = "https://www.kaggle.com/datasets/omkarshaniltarve/indian-words-sign-videos"

# Verified non-whitelist Amrita and INCLUDE gestures already cached in expanded_v2, mapped strictly
# to negative OTHER controls (never expanding the 15-word output vocabulary).
NON_WHITELIST_OTHER_PROMOTIONS: dict[tuple[str, str], str] = {
    ("amrita", "bad"): "OTHER",
    ("amrita", "brother"): "OTHER",
    ("amrita", "father"): "OTHER",
    ("amrita", "friend"): "OTHER",
    ("amrita", "mother"): "OTHER",
    ("amrita", "today"): "OTHER",
    ("amrita", "tommorow"): "OTHER",
    ("include", "doctor"): "OTHER",
    ("include", "goodafternoon"): "OTHER",
    ("include", "goodnight"): "OTHER",
    ("include", "hospital"): "OTHER",
    ("include", "house"): "OTHER",
    ("include", "howareyou"): "OTHER",
}

CURATED_V3_PROMOTIONS: dict[tuple[str, str], str] = {
    **{k: v for k, v in V3_LABEL_PROMOTIONS.items() if v in CURATED_WHITELIST},
    **NON_WHITELIST_OTHER_PROMOTIONS,
}

_AMRITA_EXTRA_OTHER_FOLDERS: dict[str, str] = {
    "12.afternoon": "OTHER",
    "13.angry": "OTHER",
    "23.evening": "OTHER",
    "29.nose": "OTHER",
    "30.sleep": "OTHER",
    "36.study": "OTHER",
    "37.teacher": "OTHER",
    "44.teeth": "OTHER",
    "45.hand": "OTHER",
    "46.write": "OTHER",
}

_OMKAR_EQUIVALENT_MAP: dict[str, str] = {
    "FOOD": "FOOD",
    "HELLO_HI": "HELLO",
    "HELP": "HELP",
    "THANK": "THANK YOU",
    "WELCOME": "WELCOME",
}

_tls = threading.local()


def _biswajit_val_and_test_stems(bis_root: Path) -> tuple[set[str], set[str]]:
    """Resolve exact sorted Biswajit clips into verified validation (navy_man) and testing (striped_glasses)."""
    all_rows = sorted(
        [(p.parent.name.lower(), p.name, p) for p in bis_root.rglob("*.mp4")],
        key=lambda item: (item[0], item[1]),
    )
    val_idx = {16, 24, 38, 41, 49, 52, 56, 63, 75, 80, 85, 87, 88, 90, 92, 94, 96, 97, 98, 112, 115, 123}
    test_idx = {53, 58, 77, 81, 83}
    val_rel = {f"{all_rows[i][0]}/{all_rows[i][1]}" for i in val_idx if i < len(all_rows)}
    test_rel = {f"{all_rows[i][0]}/{all_rows[i][1]}" for i in test_idx if i < len(all_rows)}
    return val_rel, test_rel


def _validate_whitelist_label(label: str) -> str:
    if label not in CURATED_WHITELIST and label not in WORD_CONTROLS:
        raise ValueError(f"Vocabulary expansion is prohibited: {label!r} is outside CURATED_WHITELIST.")
    return label


def _include_burst_assignment(member: str) -> tuple[str, str]:
    stem = Path(member).stem
    num = int("".join(ch for ch in stem if ch.isdigit()) or 0)
    if num in {4462, 4463, 4464, 4465, 4623, 4624, 4625, 4626}:
        return "include-burst-reddress", "training"
    if num in {4747, 4748, 4749, 5037, 5038, 5040}:
        return "include-burst-pinkplaid", "training"
    if num in {5314, 5315, 5316, 5317, 5478, 5479, 5480, 5481}:
        return "include-burst-denim", "training"
    return "include-burst-checkered", "validation"


def _fetch_member_if_missing(url: str, info: zipfile.ZipInfo, dest: Path) -> None:
    import requests

    s = getattr(_tls, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "HandSign/0.5 (ISL dataset preparation)", "Accept-Encoding": "identity"})
        _tls.session = s
    if dest.is_file() and (zlib.crc32(dest.read_bytes()) & 0xFFFFFFFF) == info.CRC:
        return
    start = info.header_offset
    r1 = s.get(url, headers={"Range": f"bytes={start}-{start + 29}"}, timeout=30)
    r1.raise_for_status()
    hdr = r1.content
    if hdr[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"Invalid header for {info.filename}")
    name_len, extra_len = struct.unpack_from("<HH", hdr, 26)
    d0 = start + 30 + name_len + extra_len
    d1 = d0 + info.compress_size - 1
    r2 = s.get(url, headers={"Range": f"bytes={d0}-{d1}"}, timeout=60)
    r2.raise_for_status()
    payload = r2.content
    if info.compress_type == zipfile.ZIP_STORED:
        raw = payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(payload, -zlib.MAX_WBITS)
    else:
        raise NotImplementedError(f"Unsupported ZIP compression {info.compress_type}")
    if (zlib.crc32(raw) & 0xFFFFFFFF) != info.CRC:
        raise zipfile.BadZipFile(f"CRC mismatch for {info.filename}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)


def _ensure_curated_raw(cache: Path, download: bool) -> None:
    if not download:
        return
    import requests

    def kaggle_pub(slug: str) -> PublisherFile:
        resp = requests.get(
            f"https://www.kaggle.com/api/v1/datasets/download/{slug}",
            headers={"User-Agent": "HandSign/0.5"},
            allow_redirects=False,
            timeout=20,
        )
        resp.raise_for_status() if resp.status_code not in (301, 302, 303, 307, 308) else None
        url = resp.headers["Location"]
        size = int(requests.head(url, headers={"User-Agent": "HandSign/0.5"}, timeout=20).headers["Content-Length"])
        return PublisherFile(f"{slug.replace('/', '_')}.zip", url, size, "")

    def inc_pub(fname: str) -> PublisherFile:
        rec = _json("https://zenodo.org/api/records/4010759")
        for f in rec["files"]:
            if f["key"] == fname:
                return PublisherFile(fname, f["links"]["self"], int(f["size"]), str(f["checksum"]))
        raise FileNotFoundError(fname)

    for zname, prefix in (("Jobs_1of2.zip", "Jobs/85. Student/"), ("Days_and_Time_2of3.zip", "Days_and_Time/75. Yesterday/")):
        rz = RemoteZip(inc_pub(zname))
        zf = zipfile.ZipFile(rz)
        url = getattr(rz, "_url", "")
        for m in zf.infolist():
            if not m.is_dir() and m.filename.startswith(prefix) and m.filename.lower().endswith((".mp4", ".mov")):
                _fetch_member_if_missing(url, m, cache / "include_curated" / m.filename)

    rz_a = RemoteZip(AMRITA_ZIP)
    zf_a = zipfile.ZipFile(rz_a)
    url_a = getattr(rz_a, "_url", AMRITA_ZIP.url)
    for m in zf_a.infolist():
        if not m.is_dir() and m.filename.lower().endswith(".mp4"):
            if any(m.filename.startswith(f"sign project/{fld}/") for fld in _AMRITA_EXTRA_OTHER_FOLDERS):
                _fetch_member_if_missing(url_a, m, cache / "amrita_controls" / m.filename)

    rz_o = RemoteZip(kaggle_pub("omkarshaniltarve/indian-words-sign-videos"))
    zf_o = zipfile.ZipFile(rz_o)
    url_o = getattr(rz_o, "_url", "")
    for m in zf_o.infolist():
        if not m.is_dir() and m.filename.lower().endswith(".mp4"):
            if m.filename.split("/")[0] in _OMKAR_EQUIVALENT_MAP:
                _fetch_member_if_missing(url_o, m, cache / "omkar" / m.filename)

    rz_b = RemoteZip(kaggle_pub("biswajit002/isl-video-sentences-dataset-for-recognition"))
    zf_b = zipfile.ZipFile(rz_b)
    url_b = getattr(rz_b, "_url", "")
    by_fld = defaultdict(list)
    for m in sorted(zf_b.infolist(), key=lambda x: x.filename):
        if not m.is_dir() and m.filename.lower().endswith(".mp4"):
            fld = Path(m.filename).parts[-2].lower() if len(Path(m.filename).parts) >= 2 else ""
            if fld in {"thank you", "congratulations", "yes", "no"}:
                by_fld[fld].append(m)
    for fld, items in by_fld.items():
        chosen = items if fld == "thank you" else items[:: max(1, len(items) // 25)][:25]
        for m in chosen:
            _fetch_member_if_missing(url_b, m, cache / "biswajit" / fld / Path(m.filename).name)


def collect_curated_videos(cache: Path = PUBLIC_MEDIA, *, parent: Path = EXPANDED_V2_DATASET) -> list[WordVideo]:
    """Assemble verified, deduplicated, strictly whitelist-conforming new clips for words_online_v3_curated."""
    prior_shas = {e.video.sha256 for e in load_entries(parent)}
    seen_shas = set(prior_shas)
    videos: list[WordVideo] = []

    def add_video(wv: WordVideo) -> None:
        _validate_whitelist_label(wv.annotation.label)
        if wv.sha256 in seen_shas:
            return
        seen_shas.add(wv.sha256)
        videos.append(wv)

    # 1. INCLUDE Jobs/85. Student + Days_and_Time/75. Yesterday (burst-pinned to prevent signer leakage)
    inc_root = cache / "include_curated"
    if inc_root.is_dir():
        for path in sorted(inc_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".mp4", ".mov", ".avi"}:
                continue
            member = path.relative_to(inc_root).as_posix()
            if "85. Student" in member:
                lbl, pub_lbl = "STUDENT", "student"
            elif "75. Yesterday" in member:
                lbl, pub_lbl = "YESTERDAY", "yesterday"
            else:
                continue
            grp, sp = _include_burst_assignment(member)
            add_video(WordVideo(
                annotation=Annotation(member, pub_lbl, lbl, sp, grp, grp),
                source="include", release="4010759", license="CC-BY-4.0",
                source_url=INCLUDE_URL, path=path, sha256=file_digest(path),
            ))

    # 2. Amrita hard OTHER controls (respecting existing amrita-filename recording groups)
    amr_root = cache / "amrita_controls"
    if amr_root.is_dir():
        for path in sorted(amr_root.rglob("*.mp4")):
            member = path.relative_to(amr_root).as_posix()
            ann = _amrita_annotation(member, _AMRITA_EXTRA_OTHER_FOLDERS)
            if ann is None:
                continue
            add_video(WordVideo(
                annotation=ann, source="amrita", release="v1", license="CC-BY-4.0",
                source_url=AMRITA_URL, path=path, sha256=file_digest(path),
            ))

    # 3. OMKAR verified equivalent classes (training-only with separate room/session groups)
    omkar_root = cache / "omkar"
    if omkar_root.is_dir():
        for path in sorted(omkar_root.rglob("*.mp4")):
            member = path.relative_to(omkar_root).as_posix()
            top = member.split("/", 1)[0]
            lbl = _OMKAR_EQUIVALENT_MAP.get(top)
            if lbl is None:
                continue
            grp = "omkar-white-churidar" if path.name in {"food.mp4", "hello.mp4", "help.mp4", "thank.mp4", "welcome.mp4"} else "omkar-school-curtain"
            add_video(WordVideo(
                annotation=Annotation(member, top.lower(), lbl, "training", grp, grp),
                source="omkar_isl", release="kaggle-v1", license="ODC-By-1.0",
                source_url=OMKAR_URL, path=path, sha256=file_digest(path),
            ))

    # 4. Biswajit verified Thank You (1-hand chin-outward) + standalone yes/no/Congratulations OTHER controls
    bis_root = cache / "biswajit"
    if bis_root.is_dir():
        val_rel, test_rel = _biswajit_val_and_test_stems(bis_root)
        for path in sorted(bis_root.rglob("*.mp4")):
            rel = path.relative_to(bis_root).as_posix()
            folder = path.parent.name.lower()
            lbl = "THANK YOU" if folder == "thank you" else "OTHER"
            if rel in val_rel:
                grp, sp = "biswajit-signer-navyman", "validation"
            elif rel in test_rel:
                grp, sp = "biswajit-signer-stripedglasses", "testing"
            else:
                grp, sp = "biswajit-signer-trainpool", "training"
            add_video(WordVideo(
                annotation=Annotation(f"{folder}/{path.name}", folder, lbl, sp, grp, grp),
                source="biswajit_isl", release="kaggle-v1", license="MIT",
                source_url=BISWAJIT_URL, path=path, sha256=file_digest(path),
            ))

    if not videos:
        raise ValueError("No verified curated videos found in cache; run with --download.")
    return videos


def prepare_curated_dataset(
    cache: Path = PUBLIC_MEDIA,
    *,
    parent: Path = EXPANDED_V2_DATASET,
    dataset: Path = CURATED_V3_DATASET,
    parent_holistic: Path = HOLISTIC_V2_CACHE,
    holistic_output: Path = HOLISTIC_V3_CACHE,
    download: bool = False,
) -> dict:
    """Import curated additions onto expanded_v2 and extract matching holistic landmarks."""
    _ensure_curated_raw(cache, download)
    videos = collect_curated_videos(cache, parent=parent)
    summary = import_words(
        videos,
        dataset,
        extend=parent,
        reuse=(parent,),
        progress=lambda stage, done, total: (
            print(f"{stage}: {done}" + (f"/{total}" if total else ""), flush=True)
            if total and (done % 50 == 0 or done == total) else None
        ),
    )
    hol_summary = extract_holistic(dataset, holistic_output, reuse=parent_holistic)
    return {
        "whitelist": list(CURATED_WHITELIST),
        "new_videos_added": len(videos),
        "dataset_summary": summary,
        "holistic_summary": hol_summary,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=PUBLIC_MEDIA)
    cli.add_argument("--parent", type=Path, default=EXPANDED_V2_DATASET)
    cli.add_argument("--dataset", type=Path, default=CURATED_V3_DATASET)
    cli.add_argument("--parent-holistic", type=Path, default=HOLISTIC_V2_CACHE)
    cli.add_argument("--holistic-output", type=Path, default=HOLISTIC_V3_CACHE)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    res = prepare_curated_dataset(
        args.cache,
        parent=args.parent,
        dataset=args.dataset,
        parent_holistic=args.parent_holistic,
        holistic_output=args.holistic_output,
        download=args.download,
    )
    print(json.dumps({
        "whitelist_size": len(res["whitelist"]),
        "new_videos_added": res["new_videos_added"],
        "reused_sequences": res["dataset_summary"].get("reused_sequences"),
        "known_recording_groups": res["dataset_summary"].get("known_recording_groups"),
        "holistic_videos": res["holistic_summary"].get("videos"),
    }, indent=2))

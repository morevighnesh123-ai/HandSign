"""Acquire only the original HELLO and THANK YOU takes from the PES authors' v1 ZIP."""

import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from dataset.acquisition import PublisherFile, RemoteZip, _save
from dataset.manifest import file_digest
from dataset.word_sources import Annotation, WordVideo, _materialize, archive_video_path


SOURCE = "pes_greetings"
RELEASE = "v1"
LICENSE = "MIT"
_SLUG = "prasadshet/indian-sign-language-video-dataset"
SOURCE_URL = f"https://www.kaggle.com/datasets/{_SLUG}"
ARCHIVE = PublisherFile("indian-sign-language-video-dataset.zip",
                        f"https://www.kaggle.com/api/v1/datasets/download/{_SLUG}?datasetVersionNumber=1",
                        3_468_322_502, "")
_ORIGINAL = re.compile(r"Video_Dataset/Video_Dataset/(Hello|Thank you)/WIN_\d{8}_\d{2}_\d{2}_\d{2}_Pro\.mp4", re.ASCII)
_EXPECTED = {"HELLO": 20, "THANK YOU": 20}


def _annotation(member: str) -> Annotation | None:
    match = _ORIGINAL.fullmatch(member)
    if match is None:
        return None
    label = match[1]
    # The release names four contributors overall but has no clip-to-signer map.
    # Treat its original greetings as a single conservative cross-word block.
    return Annotation(member, label, label.upper(), recording_group="unresolved-pes-greetings")


def _selection(members):
    selected = {}
    for row in members:
        name = row if isinstance(row, str) else row.filename
        if _annotation(name) is not None:
            if name in selected:
                raise ValueError(f"Repeated publisher ZIP path: {name}.")
            selected[name] = row
    if Counter(_annotation(name).label for name in selected) != _EXPECTED:
        raise ValueError("PES v1 should contain 20 original clips per greeting.")
    return selected


def pes_videos(cache: Path, *, download: bool = False):
    receipt = cache / SOURCE / RELEASE / "original-selection.json"
    if not receipt.is_file():
        if not download:
            raise FileNotFoundError(f"No archived PES greeting selection at {receipt}. Enable --download.")
        rows = {}
        with RemoteZip(ARCHIVE) as remote, ZipFile(remote) as bundle:
            selected = _selection(bundle.infolist())
            for name, info in sorted(selected.items()):
                video = _materialize(cache, _annotation(name), SOURCE, RELEASE, LICENSE, SOURCE_URL,
                                     name, None, bundle, info, None)
                rows[name] = {"sha256": video.sha256, "zip_crc32": f"{info.CRC:08x}"}
        _save(receipt, (json.dumps(rows, indent=2) + "\n").encode("utf-8"))
    rows = json.loads(receipt.read_text(encoding="utf-8"))
    if set(_selection(rows)) != set(rows):
        raise ValueError("The PES cache receipt includes media outside the original selection.")
    for name, row in sorted(rows.items()):
        path = archive_video_path(cache, SOURCE, RELEASE, name, name)
        if file_digest(path) != row["sha256"]:
            raise ValueError(f"Cached PES video changed: {path}.")
        yield WordVideo(_annotation(name), SOURCE, RELEASE, LICENSE, SOURCE_URL, path.resolve(), row["sha256"], name,
                        ARCHIVE.url, "zip-crc32:" + row["zip_crc32"])

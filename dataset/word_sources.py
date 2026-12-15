"""Read exact ISL word labels and acquire only the matching source videos."""

import csv
import hashlib
import json
import re
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from sys import stderr
from zipfile import ZipFile

from dataset.acquisition import PublisherFile, RemoteZip, _MAX_MEMBER, _archive_member, _open, _save
from dataset.manifest import file_digest, read_manifest
from dataset.media import VIDEO_EXTENSIONS
from recognition.word_recognition import WORDS, WORD_CONTROLS


STARTER_WORDS = ("HELLO", "THANK YOU", "HELP", "SORRY")
BODY_V2_WORDS = ("HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME")
DEFAULT_PROMOTIONS: dict[tuple[str, str], str] = {
    ("include", "goodmorning"): "GOOD MORNING",
    ("amrita", "welcome"): "WELCOME",
}
PUBLIC_MEDIA = Path("dataset/raw/word-signs-online")
INCLUDE_INDEX = "https://raw.githubusercontent.com/AI4Bharat/INCLUDE/df348f4a640060d4d39f02556d9f96851e8c46c7"
INCLUDE_URL = "https://zenodo.org/records/4010759"
AMRITA_URL = "https://data.mendeley.com/datasets/dtg9s785v8/1"
AMRITA_ZIP = PublisherFile(
    "Amrita SLR Dataset.zip",
    "https://data.mendeley.com/public-files/datasets/dtg9s785v8/files/e575af73-1d81-44ff-82ec-07786b5e5d19/file_downloaded",
    1465051081, "sha256:663997e687fd0beccfe3102fa93864df1e18ac4109c74b4ee71de601eb135f53",
)
INCLUDE_ZIPS = tuple(PublisherFile(
    name, f"https://zenodo.org/api/records/4010759/files/{name}/content", size, checksum,
) for name, size, checksum in (
    ("Greetings_1of2.zip", 1573733886, "md5:457624ce89b2d32520d6b61bd1f113a2"),
    ("Greetings_2of2.zip", 1208700458, "md5:2dd843662545b0ca57e79cff84562698"),
))
_INCLUDE_FOLDERS = {
    "Greetings/48. Hello": ("hello", "HELLO"),
    "Greetings/55. Thank you": ("thankyou", "THANK YOU"),
    "Greetings/51. Good Morning": ("goodmorning", "OTHER"),
}
_AMRITA_FOLDERS = {
    "9.hello": "HELLO", "24.help": "HELP", "32.sorry": "SORRY", "38.thankyou": "THANK YOU",
    "41.welcome": "OTHER", "21.good": "OTHER",
}
_SPLITS = {"train": "training", "training": "training", "val": "validation", "validation": "validation",
           "test": "testing", "testing": "testing"}


@dataclass(frozen=True, slots=True)
class Annotation:
    video_id: str
    publisher_label: str
    label: str
    official_split: str | None = None
    signer_id: str | None = None
    recording_group: str | None = None


@dataclass(frozen=True, slots=True)
class WordVideo:
    annotation: Annotation
    source: str
    release: str
    license: str
    source_url: str
    path: Path
    sha256: str
    archive_member: str | None = None
    download_url: str | None = None
    publisher_checksum: str | None = None

    @property
    def sample_id(self) -> str:
        identity = (self.source, self.release, self.annotation.video_id)
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]


def _media_id(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if not path.parts or path.is_absolute() or ".." in path.parts or ":" in value or "\0" in value:
        raise ValueError(f"Unsafe video ID: {value!r}. Use a relative path inside the media input.")
    return path.as_posix()


def _video_id(value: str) -> str:
    video = _media_id(value)
    if PurePosixPath(video).suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video file: {video}.")
    return video


def _cached_index(cache: Path, name: str, remote: str, supplied: Path | None) -> str:
    path = (supplied if supplied is not None else cache / "include-index") / name
    if not path.is_file() and supplied is None:
        with _open(f"{INCLUDE_INDEX}/{remote}/{name}") as response:
            payload = response.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            raise ValueError(f"Unexpected INCLUDE index size: {name}.")
        _save(path, payload)
    return path.read_text(encoding="utf-8-sig")


def include_annotations(cache: Path, *, indexes: Path | None = None) -> dict[str, Annotation]:
    label_map = json.loads(_cached_index(cache, "label_map_include.json", "label_maps", indexes))
    if not {label for label, _ in _INCLUDE_FOLDERS.values()} <= set(label_map):
        raise ValueError("The INCLUDE publisher label map is missing a selected exact class.")
    selected = {}
    for name, split in (("train", "training"), ("val", "validation"), ("test", "testing")):
        contents = _cached_index(cache, f"include_{name}.txt", "train_test_paths", indexes)
        found = 0
        for line in contents.splitlines():
            video_id = line.strip()
            folder = _INCLUDE_FOLDERS.get(PurePosixPath(video_id).parent.as_posix())
            if folder is None:
                continue
            video_id = _video_id(video_id)
            if video_id in selected:
                raise ValueError(f"Repeated INCLUDE split entry: {video_id}.")
            selected[video_id] = Annotation(video_id, *folder, official_split=split)
            found += 1
        if not found:
            raise ValueError(f"No target clips found in INCLUDE's {name} index.")
    return selected


def _amrita_annotation(path: str, folders: dict[str, str] | None = None) -> Annotation | None:
    folder_map = _AMRITA_FOLDERS if folders is None else folders
    parts = PurePosixPath(path).parts
    if len(parts) != 3 or parts[0] != "sign project" or parts[1] not in folder_map:
        return None
    publisher = parts[1].split(".", 1)[1]
    stem = PurePosixPath(parts[2]).stem.lower()
    # Map explicit Amrita signer handles first (even with misspelled class stems) so one person never splits.
    if stem.startswith("0403"):
        token = "0403"
    elif "krishnaraj" in stem or "krish3naraj" in stem:
        token = "krishnaraj"
    elif "manideep" in stem:
        token = "manideep"
    elif "nachiketh" in stem:
        token = "nachiketh"
    else:
        prefix = re.match(rf"([a-z]+){re.escape(publisher.lower())}[-_ ]?\d", stem)
        token = prefix[1] if prefix else None
    group = hashlib.sha256(token.encode()).hexdigest()[:12] if token else "unattributed"
    return Annotation(path, publisher, folder_map[parts[1]], recording_group=f"amrita-filename-{group}")


def read_annotations(path: Path) -> dict[str, Annotation]:
    """Read a publisher CSV or a documented transcription of its annotations."""
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"video_id", "label"} <= set(reader.fieldnames or ()):
            raise ValueError("The annotations CSV requires video_id and label columns.")
        for row in reader:
            original = (row["label"] or "").strip()
            label = " ".join(original.replace("_", " ").upper().split())
            label = {"THANKYOU": "THANK YOU", "GOOD BYE": "GOODBYE"}.get(label, label)
            if label not in (*WORDS, *WORD_CONTROLS):
                continue
            video_id = _video_id((row["video_id"] or "").strip())
            partition = (row.get("split") or "").strip().lower()
            if partition and partition not in _SPLITS:
                raise ValueError(f"Unknown publisher split for {video_id}: {partition}.")
            if video_id in rows:
                raise ValueError(f"Repeated annotation: {video_id}.")
            rows[video_id] = Annotation(
                video_id, (row.get("publisher_label") or original).strip(), label, _SPLITS.get(partition),
                (row.get("signer_id") or "").strip() or None,
                (row.get("recording_group") or "").strip() or None,
            )
    if not rows:
        raise ValueError("The annotations CSV contains no exact supported labels or controls.")
    return rows


@contextmanager
def _input(source: Path | PublisherFile) -> Iterator[tuple[dict[str, Path], ZipFile | None]]:
    if isinstance(source, PublisherFile):
        with RemoteZip(source) as remote, ZipFile(remote) as archive:
            yield {}, archive
    elif source.is_dir():
        yield {file.relative_to(source).as_posix(): file for file in source.rglob("*")
               if file.suffix.lower() in VIDEO_EXTENSIONS and file.is_file()
               and file.resolve().is_relative_to(source.resolve())}, None
    else:
        with ZipFile(source) as archive:
            yield {}, archive


def _default_media(cache: Path, name: str, spec: PublisherFile, download: bool) -> Path | PublisherFile:
    path = cache / name / spec.name
    if path.is_file():
        return path
    if download:
        return spec
    raise FileNotFoundError(f"Place {spec.name} in {path.parent}, supply a local input, or enable --download.")


def _pilot_media(path: Path | None) -> dict[tuple[str, str], tuple[Path, str]]:
    if path is None or not path.is_file():
        return {}
    return {(row.dataset, row.source_file): (row.resolve_media(path.parent), row.sha256)
            for row in read_manifest(path) if row.dataset in {"include", "amrita"} and row.kind == "dynamic"}


def archive_video_path(cache: Path, source: str, release: str, video_id: str, member: str) -> Path:
    identity = hashlib.sha256(f"{source}/{release}/{video_id}".encode()).hexdigest()[:24]
    return cache / source / "videos" / f"{identity}{PurePosixPath(member).suffix.lower()}"


def _materialize(cache: Path, annotation: Annotation, source: str, release: str, license: str, source_url: str,
                 original: str, local: Path | None, archive: ZipFile | None, info, reuse: tuple[Path, str] | None) -> WordVideo:
    # Store a selected ZIP member once. A directory input keeps its existing path.
    path = local
    if archive is not None:
        if not 0 < info.file_size <= _MAX_MEMBER or info.compress_size > _MAX_MEMBER:
            raise ValueError(f"Unexpected selected video size in the archive: {original}.")
        path = archive_video_path(cache, source, release, annotation.video_id, original)
        if reuse and reuse[0].is_file() and reuse[0].stat().st_size == info.file_size:
            payload = reuse[0].read_bytes()
            if zlib.crc32(payload) == info.CRC and hashlib.sha256(payload).hexdigest() == reuse[1]:
                path = reuse[0]
        if path.exists():
            with path.open("rb") as stream:
                crc = 0
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    crc = zlib.crc32(block, crc)
            if path.stat().st_size != info.file_size or crc != info.CRC:
                raise ValueError(f"Cached source video differs from its archive member: {path}.")
        else:
            _save(path, _archive_member(archive, info))
    assert path is not None
    return WordVideo(annotation, source, release, license, source_url, path.resolve(), file_digest(path),
                     info.filename if archive is not None else None)


def source_videos(
    cache: Path, inputs: list[Path | PublisherFile], *, source: str, release: str, license: str, source_url: str,
    annotations: dict[str, Annotation] | None, reuse: dict[tuple[str, str], tuple[Path, str]] | None = None,
    selected: tuple[str, ...] = (*WORDS, *WORD_CONTROLS),
) -> Iterator[WordVideo]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", source) or not all((release.strip(), license.strip(), source_url.strip())):
        raise ValueError("Provide a dataset ID (letters, digits, hyphens or underscores), release, license and provenance URL.")
    seen = set()
    for media in inputs:
        with _input(media) as (paths, archive):
            entries = {}
            members = archive.infolist() if archive is not None else ()
            for info in members:
                if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() in VIDEO_EXTENSIONS:
                    name = _video_id(info.filename)
                    if name in entries:
                        raise ValueError(f"Ambiguous archive member: {name}.")
                    entries[name] = info
            for original in sorted(entries if archive is not None else paths):
                video_id = original
                if source == "amrita" and PurePosixPath(original).parts[0] in _AMRITA_FOLDERS:
                    video_id = "sign project/" + original
                annotation = annotations.get(video_id) if annotations is not None else _amrita_annotation(video_id)
                if annotation is None or annotation.label not in selected:
                    continue
                if video_id in seen:
                    raise ValueError(f"Supply only one copy of {source} video {video_id}.")
                seen.add(video_id)
                previous = (reuse or {}).get((source, video_id))
                yield _materialize(cache, annotation, source, release, license, source_url, original,
                                   paths.get(original), archive, entries.get(original), previous)
    if annotations is not None:
        missing = {item.video_id for item in annotations.values() if item.label in selected} - seen
        if missing:
            print(f"{source}: {len(missing)} selected annotation paths were absent from the supplied media.", file=stderr)


def public_videos(cache: Path = PUBLIC_MEDIA, *, include: list[Path] | None = None, amrita: list[Path] | None = None,
                  indexes: Path | None = None, download: bool = False,
                  labels: tuple[str, ...] = STARTER_WORDS,
                  publishers: tuple[str, ...] = ("include", "amrita"),
                  pilot: Path | None = Path("dataset/raw/pilot.jsonl")) -> Iterator[WordVideo]:
    selected = (*labels, "OTHER")
    reuse = _pilot_media(pilot)
    if include is not None or download and "include" in publishers:
        inputs = include or [_default_media(cache, "include", spec, download) for spec in INCLUDE_ZIPS]
        indexed = include_annotations(cache, indexes=indexes)
        yield from source_videos(cache, inputs, source="include", release="4010759", license="CC-BY-4.0",
                                 source_url=INCLUDE_URL, annotations=indexed, reuse=reuse, selected=selected)
    if amrita is not None or download and "amrita" in publishers:
        inputs = amrita or [_default_media(cache, "amrita", AMRITA_ZIP, download)]
        yield from source_videos(cache, inputs, source="amrita", release="v1", license="CC-BY-4.0",
                                 source_url=AMRITA_URL, annotations=None, reuse=reuse, selected=selected)

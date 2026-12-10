"""Check official releases and acquire only the selected, verified ZIP members."""

import csv
import hashlib
import http.client
import io
import json
import re
import struct
import urllib.request
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError

from dataset.manifest import Sample, file_digest, read_manifest, write_manifest

LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
_INCLUDE_API = "https://zenodo.org/api/records/4010759"
_STATIC_LABELS = {"Numbers": set("12345"), "English": set("ABD")}
_MAX_MEMBER = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PublisherFile:
    name: str
    url: str
    size: int
    checksum: str


@dataclass(frozen=True, slots=True)
class Release:
    dataset: str
    version: str
    citation: str
    page: str
    archive: PublisherFile
    manifest: PublisherFile | None = None


def _open(url: str, **headers: str):
    request = urllib.request.Request(url, headers={
        "User-Agent": "HandSign/0.5 (ISL dataset preparation)",
        "Accept-Encoding": "identity",
        **headers,
    })
    return urllib.request.urlopen(request, timeout=30)


def _json(url: str):
    with _open(url) as response:
        return json.load(response)


def _mendeley(
    dataset: str, ident: str, version: int, archive_name: str, citation: str,
) -> Release:
    base = "https://data.mendeley.com"
    files = {
        row["filename"]: PublisherFile(
            row["filename"], row["content_details"]["download_url"], row["size"],
            "sha256:" + row["content_details"]["sha256_hash"],
        )
        for row in _json(f"{base}/public-api/datasets/{ident}/files?folder_id=root&version={version}")
    }
    return Release(dataset, f"v{version}", citation, f"{base}/datasets/{ident}/{version}",
                   files[archive_name], files.get("manifest.csv"))


def official_releases() -> list[Release]:
    include = _json(_INCLUDE_API)
    metadata = include["metadata"]
    if metadata["access_right"] != "open" or metadata["license"]["id"] != "cc-by-4.0":
        raise ValueError("INCLUDE release is no longer listed as open CC BY 4.0.")
    part = next(row for row in include["files"] if row["key"] == "Greetings_1of2.zip")
    return [
        _mendeley("amrita", "dtg9s785v8", 1, "Amrita SLR Dataset.zip",
                  "Sasidharan et al. (2025), Amrita SLR, DOI 10.17632/dtg9s785v8.1"),
        Release("include", "4010759",
                "Sridhar, Ganesan, Kumar and Khapra (2020), INCLUDE, DOI 10.5281/zenodo.4010759",
                "https://zenodo.org/records/4010759",
                PublisherFile(part["key"], part["links"]["self"], part["size"], part["checksum"])),
        _mendeley("multimodal", "2tj6c7pzfk", 2, "Dataset.zip",
                  "Hambir et al. (2026), Multimodal ISL, DOI 10.17632/2tj6c7pzfk.2"),
    ]


def load_catalog(path: Path) -> list[Release]:
    """Read a previously saved publisher snapshot for local-archive acquisition."""
    catalog = json.loads(path.read_text(encoding="utf-8-sig"))
    records = catalog["releases"]
    releases = []
    for row in records:
        if row["license"] != "CC-BY-4.0" or row["dataset"] not in {"amrita", "include", "multimodal"}:
            raise ValueError("Catalog must describe the verified pilot releases and license.")
        licenses = ("amrita", "v1"), ("include", "4010759"), ("multimodal", "v2")
        if (row["dataset"], row["version"]) not in licenses:
            raise ValueError("Unexpected release in publisher catalog.")
        archive = PublisherFile(**row["archive"])
        manifest = PublisherFile(**row["manifest"]) if row["manifest"] else None
        for entry in (archive, manifest):
            if entry is not None and ("/" in entry.name or "\\" in entry.name or ":" in entry.name):
                raise ValueError("Catalog archive names must be basenames.")
        releases.append(Release(row["dataset"], row["version"], row["citation"], row["page"], archive, manifest))
    if {item.dataset for item in releases} != {"amrita", "include", "multimodal"} or len(releases) != 3:
        raise ValueError("Catalog must contain each of the three pilot releases exactly once.")
    return releases


def _catalog_records(releases: list[Release]) -> list[dict]:
    return [asdict(release) | {"license": "CC-BY-4.0", "license_url": LICENSE_URL} for release in releases]


def save_catalog(path: Path, releases: list[Release]) -> None:
    payload = json.dumps({"releases": _catalog_records(releases)}, indent=2) + "\n"
    _save(path, payload.encode("utf-8"))


class RemoteZip(io.RawIOBase):
    """Read exact byte intervals and refuse whole-file responses."""

    def __init__(self, file: PublisherFile) -> None:
        self._file = file
        self._url = file.url
        self._position = 0
        self._etag = None
        self._cached_start = 0
        self._cached_bytes = b""
        self._range(0, 1)

    def _range(self, start: int, amount: int) -> bytes:
        for attempt in range(3):
            try:
                return self._fetch_range(start, amount)
            except (URLError, TimeoutError, http.client.IncompleteRead) as error:
                if attempt == 2 or (isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}):
                    raise
                self._url = self._file.url
                sleep(attempt + 1)
        raise AssertionError("Unreachable range retry state.")

    def _fetch_range(self, start: int, amount: int) -> bytes:
        end = start + amount - 1
        headers = {"Range": f"bytes={start}-{end}"}
        if self._etag and not self._etag.startswith("W/"):
            headers["If-Range"] = self._etag
        with _open(self._url, **headers) as response:
            if response.status != 206 or response.headers.get("Content-Range") != (
                f"bytes {start}-{end}/{self._file.size}"
            ):
                raise ValueError("Publisher did not return the expected archive byte range.")
            etag = response.headers.get("ETag")
            if self._etag and etag and self._etag != etag:
                raise ValueError("Publisher archive changed during acquisition.")
            self._etag = self._etag or etag
            payload = response.read(amount + 1)
        if len(payload) != amount:
            raise http.client.IncompleteRead(payload, amount - len(payload))
        self._url = response.geturl()
        return payload

    def cache_member(self, info: zipfile.ZipInfo) -> None:
        """Fetch the selected member in two ranges and let ZipFile validate its CRC."""
        start = info.header_offset
        header = self._range(start, 30)
        if header[:4] != b"PK\x03\x04":
            raise zipfile.BadZipFile("Invalid selected ZIP member header.")
        name_length, extra_length = struct.unpack_from("<HH", header, 26)
        length = name_length + extra_length + info.compress_size
        if start + len(header) + length > self._file.size:
            raise zipfile.BadZipFile("Selected ZIP member exceeds the archive size.")
        self._cached_bytes = header + self._range(start + len(header), length)
        self._cached_start = start

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = 0) -> int:
        position = (0, self._position, self._file.size)[whence] + offset
        if position < 0:
            raise OSError("Negative archive offset.")
        self._position = position
        return position

    def read(self, amount: int = -1) -> bytes:
        remaining = self._file.size - self._position
        amount = remaining if amount < 0 else min(amount, remaining)
        if amount <= 0:
            return b""
        if amount > _MAX_MEMBER:
            raise ValueError("Requested archive range exceeds the pilot size limit.")
        offset = self._position - self._cached_start
        if 0 <= offset and offset + amount <= len(self._cached_bytes):
            payload = self._cached_bytes[offset:offset + amount]
        else:
            payload = self._range(self._position, amount)
        self._position += amount
        return payload


def verify_publisher_file(path: Path, file: PublisherFile) -> None:
    algorithm, expected = file.checksum.split(":", 1)
    if path.stat().st_size != file.size or file_digest(path, algorithm) != expected:
        raise ValueError(f"Incomplete or corrupt publisher file: {path}.")


def _save(path: Path, payload: bytes) -> None:
    """Publish verified bytes atomically and preserve any existing raw file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing raw file differs from the publisher: {path}.")
        return
    with NamedTemporaryFile(dir=path.parent, prefix=".incoming-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        # Hard-link publication fails if a concurrently acquired file already exists.
        path.hardlink_to(temporary)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f"Existing raw file differs from the publisher: {path}.")
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _archive(release: Release, local: Path) -> Iterator[zipfile.ZipFile]:
    original = local / release.archive.name
    if original.exists():
        verify_publisher_file(original, release.archive)
        with zipfile.ZipFile(original) as archive:
            yield archive
    else:
        with RemoteZip(release.archive) as remote, zipfile.ZipFile(remote) as archive:
            yield archive


def _static_index(release: Release, local: Path) -> dict[str, set[int]]:
    assert release.manifest is not None
    spec = release.manifest
    path = local / spec.name
    if not path.exists():
        with _open(spec.url) as response:
            payload = response.read(spec.size + 1)
        if len(payload) != spec.size or "sha256:" + hashlib.sha256(payload).hexdigest() != spec.checksum:
            raise ValueError("Incomplete or corrupt Multimodal sample manifest.")
        _save(path, payload)
    verify_publisher_file(path, spec)
    allowed: dict[str, set[int]] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            language, label = row["language"], row["class"]
            if label in _STATIC_LABELS.get(language, ()) and row["is_padded_duplicate"] == "False":
                allowed.setdefault(f"{language}/{label}", set()).add(int(row["index"]))
    return allowed


def _candidates(
    release: Release, archive: zipfile.ZipFile, static_index: dict[str, set[int]],
) -> dict[str, list[zipfile.ZipInfo]]:
    classes: dict[str, list[zipfile.ZipInfo]] = {}
    used: set[tuple[str, int, int]] = set()
    for info in archive.infolist():
        parts = PurePosixPath(info.filename).parts
        label = None
        if release.dataset == "multimodal" and len(parts) == 5 and parts[0] == "Dataset" and parts[2] == "RGB":
            if re.fullmatch(r"\d+\.jpg", parts[4]) and int(parts[4][:-4]) in static_index.get(
                f"{parts[1]}/{parts[3]}", (),
            ):
                label = parts[3]
        elif release.dataset == "amrita" and parts[:2] == ("sign project", "9.hello") and len(parts) == 3:
            if parts[2].lower().endswith(".mp4"):
                label = "HELLO"
        elif release.dataset == "include" and parts[:2] == ("Greetings", "48. Hello") and len(parts) == 3:
            if parts[2].lower().endswith(".mov"):
                label = "HELLO"
        if label is not None and 0 < info.file_size <= _MAX_MEMBER and info.compress_size <= _MAX_MEMBER:
            identity = (label, info.file_size, info.CRC)
            if identity not in used:
                classes.setdefault(label, []).append(info)
                used.add(identity)
    return classes


def _archive_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    if isinstance(archive.fp, RemoteZip):
        archive.fp.cache_member(info)
    payload = archive.read(info)  # ZipFile checks CRC.
    if len(payload) != info.file_size:
        raise ValueError(f"Incomplete ZIP member: {info.filename}.")
    return payload


def acquire_static_digits(raw: Path, release: Release, publisher_manifest: Path) -> list[Sample]:
    """Acquire the publisher's unpadded RGB photos for digits 1 and 2."""
    return acquire_static(raw, release, publisher_manifest, {("Numbers", "1"): 1, ("Numbers", "2"): 1},
                          manifest_name="digits.jsonl")


def acquire_static(
    raw: Path, release: Release, publisher_manifest: Path, selection: dict[tuple[str, str], int],
    *, manifest_name: str = "static.jsonl", reuse: dict[str, Path] | None = None,
) -> list[Sample]:
    """Acquire declared publisher classes with their original member paths."""
    if (release.dataset, release.version) != ("multimodal", "v2") or release.manifest is None:
        raise ValueError("Static acquisition requires the Multimodal v2 release.")
    if not selection or len({label for _, label in selection}) != len(selection) or any(
        type(hands) is not int or hands not in (1, 2) for hands in selection.values()
    ):
        raise ValueError("Select distinct publisher labels and one or two hands per label.")
    manifest_path = raw / manifest_name
    if manifest_path.is_file():
        existing = {
            (PurePosixPath(sample.source_file).parts[1], sample.label): sample.expected_hands
            for sample in read_manifest(manifest_path)
        }
        if existing != selection:
            raise ValueError(f"Choose a new raw directory when changing classes: {raw}.")
    elif (raw / "acquisition.json").exists():
        raise ValueError(f"Choose a new raw directory for this acquisition: {raw}.")
    base = raw / release.dataset / release.version
    local = base / "archives"
    verify_publisher_file(publisher_manifest, release.manifest)
    _save(local / release.manifest.name, publisher_manifest.read_bytes())
    with publisher_manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if (row["language"], row["class"]) in selection]
    if {(row["language"], row["class"]) for row in rows if row["is_padded_duplicate"] == "False"} != set(selection):
        raise ValueError("A selected class is missing unpadded photos in the publisher manifest.")
    samples, records = [], []
    with _archive(release, local) as archive:
        for row in rows:
            language, label, index = row["language"], row["class"], int(row["index"])
            member = f"Dataset/{language}/RGB/{label}/{index}.jpg"
            if row["is_padded_duplicate"] == "True":
                records.append({
                    "zip_member": member, "publisher_label": label, "publisher_filename": row["source_filename"],
                    "status": "excluded_publisher_padding", "duplicate_of_index": int(row["duplicate_of_index"]),
                })
                continue
            if row["is_padded_duplicate"] != "False":
                raise ValueError(f"Unexpected padding flag for {member}.")
            info = archive.getinfo(member)
            if not 0 < info.file_size <= _MAX_MEMBER or info.compress_size > _MAX_MEMBER:
                raise ValueError(f"Unexpected image size for {member}.")
            media = base / Path(member)
            sample_id = hashlib.sha256(f"{release.dataset}/{release.version}/{member}".encode()).hexdigest()[:24]
            if not media.exists():
                previous = (reuse or {}).get(sample_id)
                original = previous.read_bytes() if previous is not None else _archive_member(archive, info)
                if len(original) != info.file_size or zlib.crc32(original) != info.CRC:
                    raise ValueError(f"Reusable media does not match the publisher: {previous}.")
                _save(media, original)
            # These media are small. Check the existing copy without downloading it again.
            original = media.read_bytes()
            if len(original) != info.file_size or zlib.crc32(original) != info.CRC:
                raise ValueError(f"Existing raw member is damaged: {media}.")
            samples.append(Sample(
                sample_id, release.dataset, release.version, member, media.relative_to(raw).as_posix(),
                sample_id, "static", "numeral" if language == "Numbers" else "fingerspelling",
                label, selection[language, label], hashlib.sha256(original).hexdigest(), "CC-BY-4.0",
                variant_id=f"multimodal-v2-{language.lower()}-{label}",
            ))
            records.append({
                "sample_id": sample_id, "zip_member": member, "publisher_label": label,
                "publisher_filename": row["source_filename"], "zip_crc32": f"{info.CRC:08x}",
                "status": "acquired",
            })
    if len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("Expected unique publisher entries.")
    payload = "".join(json.dumps(asdict(sample), ensure_ascii=False) + "\n" for sample in samples)
    _save(manifest_path, payload.encode("utf-8"))
    _save(raw / "acquisition.json", (json.dumps({
        "releases": _catalog_records([release]),
        "archive_verification": "publisher_checksum" if (local / release.archive.name).is_file()
        else "http_range_and_member_crc",
        "members": records,
    }, indent=2) + "\n").encode("utf-8"))
    attribution = f"{release.citation}\n{release.page}\nCC BY 4.0 · {LICENSE_URL}\n"
    _save(base / "ATTRIBUTION.txt", attribution.encode("utf-8"))
    return samples


def acquire(
    raw: Path, releases: list[Release], *, photos_per_class: int = 3, clips_per_source: int = 4,
) -> list[Sample]:
    """Save byte-identical pilot files and write acquisition provenance."""
    if photos_per_class < 1 or clips_per_source < 1:
        raise ValueError("Pilot sample counts must be positive.")
    raw.mkdir(parents=True, exist_ok=True)
    samples = []
    provenance = []
    for release in releases:
        base = raw / release.dataset / release.version
        local = base / "archives"
        is_static = release.dataset == "multimodal"
        static_index = _static_index(release, local) if is_static else {}
        limit = photos_per_class if is_static else clips_per_source
        with _archive(release, local) as archive:
            candidates = _candidates(release, archive, static_index)
            if not candidates:
                raise ValueError(f"The expected pilot members were not found in {release.archive.name}.")
            for label, members in sorted(candidates.items()):
                count = min(limit, len(members))
                members.sort(key=lambda entry: entry.filename)
                for index in range(count):
                    info = members[index * len(members) // count]
                    sample_id = hashlib.sha256(
                        f"{release.dataset}/{release.version}/{info.filename}".encode()
                    ).hexdigest()[:24]
                    media = (base / ("images" if is_static else "videos")
                             / (sample_id + PurePosixPath(info.filename).suffix.lower()))
                    reused = media.exists()
                    if reused:
                        with media.open("rb") as stream:
                            crc = 0
                            for block in iter(lambda: stream.read(1024 * 1024), b""):
                                crc = zlib.crc32(block, crc)
                        if media.stat().st_size != info.file_size or crc != info.CRC:
                            raise ValueError(f"Existing raw member is damaged: {media}.")
                    else:
                        _save(media, _archive_member(archive, info))
                    samples.append(Sample(
                        sample_id, release.dataset, release.version, info.filename,
                        media.relative_to(raw).as_posix(), sample_id, "static" if is_static else "dynamic",
                        "fingerspelling" if label in "ABD" else "numeral" if is_static else "greeting",
                        label, 2 if label in {"A", "B", "D"} else 1, file_digest(media), "CC-BY-4.0",
                    ))
                    provenance.append({
                        "sample_id": sample_id, "zip_member": info.filename, "size": info.file_size,
                        "zip_crc32": f"{info.CRC:08x}", "reused": reused,
                        "archive_verification": "publisher_checksum" if (local / release.archive.name).exists()
                        else "http_range_and_member_crc",
                    })
        attribution = f"{release.citation}\n{release.page}\nCC BY 4.0 · {LICENSE_URL}\n"
        _save(base / "ATTRIBUTION.txt", attribution.encode("utf-8"))
    write_manifest(raw / "pilot.jsonl", samples)
    (raw / "acquisition.json").write_text(json.dumps({
        "releases": _catalog_records(releases),
        "members": provenance,
    }, indent=2) + "\n", encoding="utf-8")
    return samples

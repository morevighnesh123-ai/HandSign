"""Acquire the pinned original HELP and CALL videos released by Adithya and Rajesh."""

import re
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from dataset.acquisition import PublisherFile, _open, verify_publisher_file
from dataset.word_sources import Annotation, source_videos


SOURCE = "emergency_isl"
RELEASE = "2vfdm42337.1"
LICENSE = "CC-BY-4.0"
SOURCE_URL = "https://data.mendeley.com/datasets/2vfdm42337/1"
PUBLISHER = "https://data.mendeley.com/public-files/datasets/2vfdm42337/files"
ARCHIVES = {
    "help": PublisherFile("help_Raw.zip", f"{PUBLISHER}/c4f71f09-517e-4fb3-b290-0ffafe31f3b2/file_downloaded",
                          334_783_565, "sha256:520e7af067f2508f308fc89c0dff8de50401bb338419e697635cf2625a024f7f"),
    "call": PublisherFile("call_Raw.zip", f"{PUBLISHER}/bdbeb86a-8354-43ff-ad2d-d820a02cc693/file_downloaded",
                          310_954_777, "sha256:1ab6a2d4dc1ed4cad637ed5e4693c65bad0c5c2c9b4eda7f74cd5fed114260c7"),
}


def download_archive(root: Path, spec: PublisherFile, *, download: bool) -> Path:
    """Cache a publisher ZIP only after verification. Never replace cached input."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / spec.name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Place the publisher archive at {path} or enable --download.")
        with NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            try:
                with _open(spec.url) as response:
                    remaining = spec.size
                    while block := response.read(min(1024 * 1024, remaining + 1)):
                        remaining -= len(block)
                        if remaining < 0:
                            raise ValueError(f"Publisher response exceeded archive size for {spec.name}.")
                        stream.write(block)
                stream.close()
                verify_publisher_file(temp, spec)
                # A second process can finish first. Confirm its file rather
                # than overwriting a previously cached archive.
                try:
                    path.hardlink_to(temp)
                except FileExistsError:
                    verify_publisher_file(path, spec)
            finally:
                stream.close()
                temp.unlink(missing_ok=True)
    else:
        verify_publisher_file(path, spec)
    return path


def annotations(archive: Path, kind: str) -> dict[str, Annotation]:
    """Retain the publisher's participant and take codes on the two raw takes."""
    if kind not in ARCHIVES:
        raise ValueError("Use a selected original Emergency ISL archive.")
    pattern = re.compile(rf"{kind}_Raw/{kind}_(\d{{3}})_(01|02)\.avi", flags=re.IGNORECASE | re.ASCII)
    rows, identities = {}, set()
    with ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if member.endswith("/"):
                continue
            match = pattern.fullmatch(member)
            if match is None:
                raise ValueError(f"Unexpected member in {archive.name}: {member}.")
            signer, take = match.groups()
            if (signer, take) in identities:
                raise ValueError(f"Repeated participant take in {archive.name}: {member}.")
            identities.add((signer, take))
            rows[member] = Annotation(member, kind, "HELP" if kind == "help" else "OTHER",
                                      signer_id=signer, recording_group=f"participant-{signer}")
    expected = {(f"{i:03d}", take) for i in range(1, 27) for take in ("01", "02")}
    if identities != expected:
        raise ValueError(f"{archive.name} does not cover the 26 published participants and their two takes.")
    return rows


def emergency_videos(cache: Path, *, download: bool = False):
    for kind, spec in ARCHIVES.items():
        archive = download_archive(cache / SOURCE / RELEASE, spec, download=download)
        for video in source_videos(cache, [archive], source=SOURCE, release=RELEASE, license=LICENSE,
                                   source_url=SOURCE_URL, annotations=annotations(archive, kind)):
            yield replace(video, download_url=spec.url, publisher_checksum=spec.checksum)

"""Validated input records and file provenance for dataset runs."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

_IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}\Z")


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


@dataclass(frozen=True, slots=True)
class Sample:
    sample_id: str
    dataset: str
    release: str
    source_file: str
    media_path: str
    sequence_id: str
    kind: str
    category: str
    label: str | None
    expected_hands: int | None
    sha256: str
    license: str
    signer_id: str | None = None
    signer_evidence: str | None = None
    recording_group: str | None = None
    duplicate_group: str | None = None
    variant_id: str | None = None

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.sample_id) or not _IDENTIFIER.fullmatch(self.sequence_id):
            raise ValueError("Sample and sequence IDs must be safe filename identifiers.")
        if self.kind not in {"static", "dynamic"} or self.expected_hands not in {None, 1, 2}:
            raise ValueError("Expected static/dynamic sample and zero configured or one/two expected hands.")
        for field in (self.dataset, self.release, self.source_file, self.category, self.license, self.media_path):
            if not isinstance(field, str) or not field.strip():
                raise ValueError("Source, category, license, and media fields are required.")
        for field in (self.label, self.signer_id, self.signer_evidence, self.recording_group,
                      self.duplicate_group, self.variant_id):
            if field is not None and (not isinstance(field, str) or not field.strip() or field != field.strip()):
                raise ValueError("Optional metadata must be null or a nonempty, trimmed string.")
        if self.signer_id is not None and self.signer_id.casefold() in {"unknown", "unverified", "n/a", "none"}:
            raise ValueError("Use null for an unknown signer.")
        if bool(self.signer_id) != bool(self.signer_evidence):
            raise ValueError("A signer ID requires a verifiable evidence reference.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Expected a lowercase SHA-256 digest.")
        relative = PurePosixPath(self.media_path)
        if relative.is_absolute() or ".." in relative.parts or any(c in self.media_path for c in ("\\", ":")):
            raise ValueError("Media paths must stay within the raw dataset directory.")

    def resolve_media(self, raw: Path) -> Path:
        path = (raw / self.media_path).resolve()
        if not path.is_relative_to(raw.resolve()):
            raise ValueError("Media path resolves outside the raw dataset directory.")
        return path


def read_manifest(path: Path) -> list[Sample]:
    samples = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                sample = Sample(**json.loads(line))
                if sample.sample_id in seen:
                    raise ValueError(f"Duplicate sample ID {sample.sample_id}.")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            seen.add(sample.sample_id)
            samples.append(sample)
    return samples


def write_manifest(path: Path, samples: list[Sample]) -> None:
    path.write_text(
        "".join(json.dumps(asdict(sample), ensure_ascii=False) + "\n" for sample in samples),
        encoding="utf-8",
    )

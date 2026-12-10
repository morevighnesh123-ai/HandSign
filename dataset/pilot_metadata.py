"""Validate collection ledger links without loading private enrollment records."""

import csv
import re
from datetime import datetime
from math import isfinite
from pathlib import Path

SIGNER_FIELDS = (
    "signer_id verification_ref verified_by verified_at consent_ref permission_status declared_dominance"
).split()
SESSION_FIELDS = (
    "session_id signer_id started_at setup_id camera_ref actual_width actual_height clock_basis "
    "preview_mirrored saved_mirrored distance_m lighting background operator_id"
).split()
TAKE_FIELDS = (
    "take_id session_id signer_id recording_id video_id sample_id media_sha256 view_id label_id "
    "variant_id prompt_revision retake_of consent_or_license_ref annotation_ref review_status"
).split()

_TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def identifier(value: object, field: str) -> str:
    if (not isinstance(value, str) or not _TOKEN.fullmatch(value)
            or value.casefold() in {"unknown", "unverified", "none", "null", "pending", "na"}):
        raise ValueError(f"{field} needs an opaque identifier.")
    return value


def sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} needs a lowercase SHA-256 digest.")
    return value


def zoned_datetime(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.utcoffset() is not None:
                return stamp
        except ValueError:
            pass
    raise ValueError(f"{field} needs an ISO 8601 date and time with an offset.")


def _read_ledger(directory: Path, name: str, fields: list[str], key: str) -> dict[str, dict[str, str]]:
    records = {}
    with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"{name} header must match the collection protocol.")
        for row in reader:
            if None in row or None in row.values() or any(value != value.strip() for value in row.values()):
                raise ValueError(f"{name} row {reader.line_num} has malformed columns or padding.")
            record_id = identifier(row[key], key)
            if record_id in records:
                raise ValueError(f"{name} row {reader.line_num} repeats {key}.")
            records[record_id] = row
    return records


def _check_signer(row: dict[str, str]) -> None:
    for field in ("verification_ref", "verified_by", "consent_ref"):
        identifier(row[field], field)
    zoned_datetime(row["verified_at"], "verified_at")
    if row["permission_status"] not in {"active", "pending", "restricted", "withdrawn"}:
        raise ValueError("Invalid permission_status.")
    if row["declared_dominance"] not in {"left", "right", "ambidextrous", "unknown"}:
        raise ValueError("Invalid declared_dominance.")


def _check_session(row: dict[str, str], signers: dict) -> None:
    signer = signers.get(row["signer_id"])
    if signer is None:
        raise ValueError("Session must refer to a signer in the enrollment ledger.")
    if zoned_datetime(row["started_at"], "started_at") < zoned_datetime(signer["verified_at"], "verified_at"):
        raise ValueError("Session starts before signer verification.")
    for field in ("setup_id", "camera_ref", "operator_id"):
        identifier(row[field], field)
    for field in ("actual_width", "actual_height"):
        if not re.fullmatch(r"[1-9][0-9]*", row[field]):
            raise ValueError(f"{field} needs a positive integer.")
    for field in ("preview_mirrored", "saved_mirrored"):
        if row[field] not in {"true", "false"}:
            raise ValueError(f"{field} needs true or false.")
    try:
        distance = float(row["distance_m"])
    except ValueError as error:
        raise ValueError("distance_m needs a positive finite number.") from error
    if not isfinite(distance) or distance <= 0:
        raise ValueError("distance_m needs a positive finite number.")
    if row["clock_basis"] not in {"video_pts_relative_ms", "still_image"}:
        raise ValueError("Invalid session clock_basis.")
    if not row["lighting"] or not row["background"]:
        raise ValueError("Session needs lighting and background descriptions.")


def _check_takes(takes: dict, sessions: dict) -> None:
    take_groups, recording_signers, video_digests, digest_groups = {}, {}, {}, {}
    take_views = set()
    for row in takes.values():
        session = sessions.get(row["session_id"])
        if session is None or row["signer_id"] != session["signer_id"]:
            raise ValueError("Take must link to a session with the same enrolled signer.")
        for field in ("take_id", "recording_id", "view_id", "label_id", "variant_id",
                      "prompt_revision", "consent_or_license_ref"):
            identifier(row[field], field)
        for field in ("annotation_ref", "retake_of"):
            if row[field]:
                identifier(row[field], field)
        if row["review_status"] not in {"draft", "approved", "needs_adjudication", "rejected"}:
            raise ValueError("Invalid take review_status.")
        digest = sha256(row["media_sha256"], "media_sha256")
        key = (row["recording_id"], row["signer_id"])
        if recording_signers.setdefault(key[0], key[1]) != key[1]:
            raise ValueError("A pilot parent recording must link to one enrolled signer.")
        grouping = tuple(row[field] for field in (
            "session_id", "signer_id", "recording_id", "label_id", "variant_id", "prompt_revision", "retake_of",
        ))
        if take_groups.setdefault(row["take_id"], grouping) != grouping:
            raise ValueError("Views of the same take disagree on take metadata.")
        view = row["take_id"], row["view_id"]
        if view in take_views:
            raise ValueError("Repeated view_id in one take.")
        take_views.add(view)
        if row["video_id"]:
            video_id = identifier(row["video_id"], "video_id")
            if video_digests.setdefault(video_id, (digest, key)) != (digest, key):
                raise ValueError("One video_id must refer to one parent recording and checksum.")
        media_group = (row["recording_id"], row["video_id"], row["signer_id"], row["view_id"])
        if not row["video_id"]:
            media_group += (row["take_id"],)
        if digest_groups.setdefault(digest, media_group) != media_group:
            raise ValueError("Duplicate media must retain its original recording and view links.")
    for take_id, grouping in take_groups.items():
        seen = {take_id}
        parent = grouping[-1]
        while parent:
            original = take_groups.get(parent)
            if parent in seen or original is None or original[1] != grouping[1] or original[3:5] != grouping[3:5]:
                raise ValueError("Retake links must be acyclic and refer to the same signer, label and variant.")
            seen.add(parent)
            parent = original[-1]


def load_pilot_take(directory: Path, sample_id: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return a selected take and session after checking the pseudonymous ledgers."""
    signers = _read_ledger(directory, "signers.csv", SIGNER_FIELDS, "signer_id")
    sessions = _read_ledger(directory, "sessions.csv", SESSION_FIELDS, "session_id")
    takes = _read_ledger(directory, "takes.csv", TAKE_FIELDS, "sample_id")
    verification_refs = set()
    for signer in signers.values():
        _check_signer(signer)
        if signer["verification_ref"] in verification_refs:
            raise ValueError("One verification reference must link to one signer ID.")
        verification_refs.add(signer["verification_ref"])
    for session in sessions.values():
        _check_session(session, signers)
    _check_takes(takes, sessions)
    take = takes.get(identifier(sample_id, "sample_id"))
    if take is None:
        raise ValueError("Selected sample is missing from takes.csv.")
    signer = signers[take["signer_id"]]
    if signer["permission_status"] != "active" or take["consent_or_license_ref"] != signer["consent_ref"]:
        raise ValueError("Selected take needs active permission and the enrolled consent reference.")
    return take, sessions[take["session_id"]]

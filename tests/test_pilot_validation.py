import csv
import json
from fractions import Fraction

import pytest

from dataset.manifest import file_digest
from dataset.media import OfflineFrame
from dataset.pilot import main
from dataset.pilot_annotations import read_json, validate_annotation
from dataset.pilot_metadata import SESSION_FIELDS, SIGNER_FIELDS, TAKE_FIELDS, load_pilot_take


@pytest.fixture
def records():
    # Schema fixtures only. No enrollment records or benchmark media are created.
    signer = {
        "signer_id": "test-signer", "verification_ref": "test-verification", "verified_by": "test-coordinator",
        "verified_at": "2026-01-01T09:00:00+05:30", "consent_ref": "test-consent",
        "permission_status": "active", "declared_dominance": "unknown",
    }
    session = {
        "session_id": "test-session", "signer_id": signer["signer_id"], "started_at": "2026-01-01T10:00:00+05:30",
        "setup_id": "test-setup", "camera_ref": "test-camera", "actual_width": "1280", "actual_height": "720",
        "clock_basis": "video_pts_relative_ms", "preview_mirrored": "true", "saved_mirrored": "false",
        "distance_m": "1.2", "lighting": "even", "background": "plain", "operator_id": "test-operator",
    }
    take = {
        "take_id": "test-take", "session_id": session["session_id"], "signer_id": signer["signer_id"],
        "recording_id": "test-recording", "video_id": "test-video", "sample_id": "test-sample",
        "media_sha256": "b" * 64, "view_id": "front", "label_id": "HELLO", "variant_id": "test-variant",
        "prompt_revision": "1", "retake_of": "", "consent_or_license_ref": signer["consent_ref"],
        "annotation_ref": "test-annotation", "review_status": "draft",
    }
    return signer, session, take


def _write_ledgers(path, records, extra_takes=()):
    signer, session, take = records
    for name, fields, rows in (
        ("signers", SIGNER_FIELDS, (signer,)),
        ("sessions", SESSION_FIELDS, (session,)),
        ("takes", TAKE_FIELDS, (take, *extra_takes)),
    ):
        with (path / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _span(start, end, **fields):
    return {"start_ms": start, "end_ms": end, **fields}


@pytest.fixture
def case(records):
    take = records[2]
    run = {
        "detector_run_ref": "test-run", "frame_provenance_ref": "test-pts",
        "frames": [
            {
                "timestamp_ms": time, "end_timestamp_ms": time + 40, "timestamp_source": "media_pts",
                "tracks": [{"track_id": track_id, "usable": True} for track_id in (1, 2)],
            }
            for time in range(0, 480, 40)
        ],
    }
    sidecar = {
        "schema_version": 1, "annotation_id": take["annotation_ref"], "revision": 1,
        **{key: take[key] for key in ("sample_id", "video_id", "take_id", "media_sha256", "label_id", "variant_id")},
        "time_basis": "video_pts_relative_ms",
        "frame_provenance_ref": run["frame_provenance_ref"], "detector_run_ref": run["detector_run_ref"],
        "source_gloss": "HELLO", "variant_notes": None,
        "annotation_source": {"kind": "human_video_review", "reference": "test-source"},
        "signing_interval": _span(40, 440),
        "distinguishing_spans": [_span(80, 400, cue="test movement")],
        "hands": [{"hand_id": "h1", "anatomical_side": "right"}, {"hand_id": "h2", "anatomical_side": "left"}],
        "role_spans": [_span(40, 440, active_hand_ids=["h1"], resting_hand_ids=["h2"])],
        "quality_spans": [],
        "track_bindings": [_span(40, 440, hand_id="h1", track_id=1), _span(40, 440, hand_id="h2", track_id=2)],
        "review": {"state": "draft", "annotator_id": "test-annotator", "reviewer_id": None, "reviewed_at": None,
                   "evidence_ref": None, "notes": None},
    }
    return sidecar, take, run


def test_hello_counts_active_hand_when_resting_hand_is_visible(case):
    annotation, take, run = case
    run["frames"][3]["tracks"] = [{"track_id": 2, "usable": True}]
    result = validate_annotation(annotation, take, run)
    assert result["signing_frames"] == 10
    assert result["usable_active_frames"] == result["usable_with_additional_detections"] == 9
    assert result["uncovered_signing_ms"] == 40
    assert result["distinguishing"][0]["longest_uncovered_ms"] == 40
    assert result["quality_target_met"]
    assert result["annotation_review_state"] == "draft"


def test_active_and_frame_quality_masks_preserve_denominator(case):
    annotation, take, run = case
    annotation["quality_spans"] = [
        _span(40, 80, hand_id="h2", reason="occluded", notes=None),
        _span(80, 120, hand_id="h1", reason="occluded", notes=None),
        _span(120, 160, hand_id=None, reason="role_uncertain", notes=None),
    ]
    result = validate_annotation(annotation, take, run)
    assert result["quality_excluded_frames"] == 2
    assert result["active_frame_coverage"] == 0.8
    assert result["uncovered_signing_ms"] == 80
    assert not result["quality_target_met"]


def test_unbound_active_hand_is_not_guessed_from_handedness(case):
    annotation, take, run = case
    annotation["track_bindings"].pop(0)
    result = validate_annotation(annotation, take, run)
    assert result["usable_active_frames"] == 0
    assert not result["quality_target_met"]


def test_active_track_can_change_after_reviewed_rebinding(case):
    annotation, take, run = case
    annotation["track_bindings"][0]["end_ms"] = 240
    annotation["track_bindings"].append(_span(240, 440, hand_id="h1", track_id=3))
    for frame in run["frames"][6:]:
        frame["tracks"][0]["track_id"] = 3
    assert validate_annotation(annotation, take, run)["usable_active_frames"] == 10


def test_both_required_hands_must_be_reliable_during_cue(case):
    annotation, take, run = case
    annotation["role_spans"][0].update(active_hand_ids=["h1", "h2"], resting_hand_ids=[])
    run["frames"][4]["tracks"][1]["usable"] = False
    result = validate_annotation(annotation, take, run)
    assert result["active_frame_coverage"] == 0.9
    assert result["distinguishing"][0]["missed_two_active_hand_frames"] == 1
    assert not result["quality_target_met"]


def test_pts_gap_does_not_vanish_into_frame_ratio(case):
    annotation, take, run = case
    del run["frames"][3:7]
    result = validate_annotation(annotation, take, run)
    assert result["active_frame_coverage"] == 1.0
    assert result["uncovered_signing_ms"] == 160
    assert result["distinguishing"][0]["longest_uncovered_ms"] == 160
    assert not result["quality_target_met"]


def test_final_duration_permits_half_open_terminal_boundary(case):
    annotation, take, run = case
    annotation["signing_interval"]["end_ms"] = 480
    assert validate_annotation(annotation, take, run)["signing_frames"] == 11
    run["frames"][-1]["end_timestamp_ms"] = None
    with pytest.raises(ValueError, match="signing interval"):
        validate_annotation(annotation, take, run)


@pytest.mark.parametrize(("path", "value", "message"), [
    (("signing_interval", "start_ms"), True, "signing interval"),
    (("signing_interval", "start_ms"), 44, "boundaries"),
    (("signing_interval", "end_ms"), 40, "signing interval"),
    (("signing_interval", "end_ms"), 800, "signing interval"),
    (("time_basis",), "wall_clock", "time_basis"),
    (("detector_run_ref",), "other-run", "detector_run_ref"),
    (("media_sha256",), "a" * 64, "media_sha256"),
    (("role_spans", 0, "resting_hand_ids"), ["h1"], "disjoint"),
    (("role_spans", 0, "active_hand_ids"), ["ghost"], "declared hand"),
    (("track_bindings", 1, "track_id"), 1, "one-to-one"),
    (("track_bindings", 1, "track_id"), 500, "observed during its span"),
    (("annotation_source", "reference"), "", "source reference"),
    (("review", "annotator_id"), None, "annotator_id"),
    (("quality_spans",), [{"start_ms": 40, "end_ms": 80}], "quality_spans"),
])
def test_annotation_rejects_invalid_fields(case, path, value, message):
    annotation, take, run = case
    parent = annotation
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_annotation(annotation, take, run)


def test_approved_record_requires_independent_review_and_complete_roles(case):
    annotation, take, run = case
    annotation["review"]["state"] = take["review_status"] = "approved"
    with pytest.raises(ValueError, match="reviewer_id"):
        validate_annotation(annotation, take, run)
    annotation["review"].update(reviewer_id="test-annotator", reviewed_at="2026-01-02T09:00:00+05:30",
                                evidence_ref="test-review")
    with pytest.raises(ValueError, match="second reviewer"):
        validate_annotation(annotation, take, run)
    annotation["review"]["reviewer_id"] = "test-reviewer"
    annotation["role_spans"][0]["start_ms"] = 41
    with pytest.raises(ValueError, match="complete role spans"):
        validate_annotation(annotation, take, run)
    annotation["role_spans"][0]["start_ms"] = 40
    assert validate_annotation(annotation, take, run)["annotation_review_state"] == "approved"


@pytest.mark.parametrize("content", ["[]", '{"x":NaN}', '{"x":1,"x":2}', '{"x":'])
def test_invalid_json_is_rejected(tmp_path, content):
    path = tmp_path / "annotation.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


@pytest.mark.parametrize(("record", "field", "value", "message"), [
    (0, "verification_ref", "", "verification_ref"),
    (0, "signer_id", "unverified", "signer_id"),
    (0, "verified_at", "2026-01-01T09:00:00", "offset"),
    (0, "permission_status", "withdrawn", "active permission"),
    (1, "signer_id", "missing", "enrollment ledger"),
    (2, "signer_id", "foreign-signer", "same enrolled signer"),
    (2, "session_id", "missing", "same enrolled signer"),
    (2, "consent_or_license_ref", "other-consent", "enrolled consent"),
    (2, "retake_of", "test-take", "acyclic"),
])
def test_roster_validation_rejects_incomplete_or_conflicting_links(tmp_path, records, record, field, value, message):
    records[record][field] = value
    _write_ledgers(tmp_path, records)
    with pytest.raises(ValueError, match=message):
        load_pilot_take(tmp_path, "test-sample")


def test_views_share_take_and_duplicate_bytes_keep_recording_provenance(tmp_path, records):
    signer, session, take = records
    other_view = take | {"sample_id": "other-sample", "video_id": "other-video",
                         "view_id": "side", "media_sha256": "a" * 64}
    _write_ledgers(tmp_path, records, [other_view])
    assert load_pilot_take(tmp_path, "other-sample") == (other_view, session)
    other_view["media_sha256"] = take["media_sha256"]
    _write_ledgers(tmp_path, records, [other_view])
    with pytest.raises(ValueError, match="Duplicate media"):
        load_pilot_take(tmp_path, "other-sample")


def test_cli_joins_metadata_replay_and_annotation_without_emitting_enrollment_ids(
    tmp_path, records, case, monkeypatch, capsys,
):
    import dataset.pilot as pilot

    annotation, take, replay = case
    media = tmp_path / "take.mp4"
    media.write_bytes(b"test-only digest input")
    take["media_sha256"] = annotation["media_sha256"] = file_digest(media)
    _write_ledgers(tmp_path, records)
    monkeypatch.setattr(pilot, "replay_media", lambda *_: {
        "schema_version": 1, "media_sha256": take["media_sha256"], "frame_size": [1280, 720],
        "frames": replay["frames"],
    })
    output, sidecar = tmp_path / "replay.json", tmp_path / "annotation.json"
    args = ["--ledgers", str(tmp_path), "--sample-id", take["sample_id"], "--media", str(media)]
    assert main(["replay", *args, "--output", str(output)]) == 0
    references = json.loads(capsys.readouterr().out)
    text = output.read_text(encoding="utf-8")
    assert all(records[0][field] not in text for field in ("signer_id", "consent_ref", "verification_ref"))
    annotation.update({key: references[key] for key in ("detector_run_ref", "frame_provenance_ref")})
    sidecar.write_text(json.dumps(annotation), encoding="utf-8")
    assert main(["check-dynamic", *args, "--run", str(output), "--annotation", str(sidecar)]) == 0
    assert json.loads(capsys.readouterr().out)["usable_active_frames"] == 10
    assert main(["check-static", *args, "--run", str(output), "--frame-index", "0", "--expected-hands", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["quality_target_met"]
    assert main(["replay", *args, "--output", str(output)]) == 1
    assert output.read_text(encoding="utf-8") == text
    media.write_bytes(b"digest changed")
    assert main(["check-dynamic", *args, "--run", str(output), "--annotation", str(sidecar)]) == 1


def test_importer_end_is_separate_from_legacy_timestamp_metadata():
    frame = OfflineFrame(None, 3, 120, 1200, Fraction(1, 10000), "media_pts", 160)
    assert frame.end_timestamp_ms == 160
    assert frame.timestamp_metadata() == {
        "frame_index": 3, "timestamp_ms": 120, "source_pts": 1200,
        "time_base": [1, 10000], "timestamp_source": "media_pts",
    }

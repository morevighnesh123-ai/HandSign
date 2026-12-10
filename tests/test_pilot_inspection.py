import json
from pathlib import Path

import pytest

from dataset import pilot
from dataset.manifest import Sample
from dataset.pilot_inspection import summarize_replay


def track(track_id=1, x=0.5, *, usable=True):
    return {"track_id": track_id, "landmarks": [[0, x, 0.5, 0.0]], "usable": usable}


def frame(timestamp, *tracks, source="media_pts"):
    return {"timestamp_ms": timestamp, "timestamp_source": source, "has_image": True, "tracks": tracks}


def replay(*frames):
    return {"media_sha256": "a" * 64, "frame_size": [1280, 720], "frames": frames}


def test_suggests_center_of_steady_span_after_signer_moves_into_pose():
    run = replay(
        frame(0), frame(100, track(x=0.2)),
        *(frame(time, track()) for time in range(200, 801, 100)),
        frame(900, track(x=0.7)), frame(1000),
    )
    result = summarize_replay(run, 1)
    assert result["decoded_frames"] == 11
    assert result["detected_hand_counts"] == {0: 2, 1: 9}
    assert result["matching_usable_frames"] == 9
    suggested = result["suggested_static_frame"]
    assert suggested["selection"] == "steady_span"
    assert (suggested["steady_start_ms"], suggested["steady_end_ms"]) == (200, 800)
    assert suggested["timestamp_ms"] == 500
    assert suggested["quality_target_met"]


def test_gaps_track_changes_and_cumulative_movement_break_steadiness():
    run = replay(
        frame(0, track()), frame(100, track()), frame(300, track()), frame(400, track(2)),
        frame(500, track(2, 0.515)), frame(600, track(2, 0.530)), frame(700, track(2, 0.545)),
        frame(800, track(2, 0.560)),
    )
    result = summarize_replay(run, 1)
    assert result["max_timestamp_step_ms"] == 200
    assert result["suggested_static_frame"]["selection"] == "nearest_clip_midpoint"


def test_still_and_unusable_hand_counts():
    run = replay(frame(0, track(), track(2, usable=False), source="still_image"))
    result = summarize_replay(run, 2)
    assert result["frames_with_usable_hands"] == 1
    assert result["matching_usable_frames"] == 0
    assert result["suggested_static_frame"] is None
    run = replay(frame(0, track(), track(2), source="still_image"))
    suggested = summarize_replay(run, 2)["suggested_static_frame"]
    assert suggested["frame_index"] == 0
    assert suggested["selection"] == "still_image"


def test_inspect_local_media_produces_summary_without_a_ledger(monkeypatch, capsys):
    run = replay(frame(0, track()), frame(33))
    monkeypatch.setattr(pilot, "replay_media", lambda media, model: run)
    assert pilot.main(["inspect", "--media", "operator-video.mp4", "--expected-hands", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["purpose"] == "technical_sample_inspection"
    assert result["matching_usable_frames"] == 1
    assert "licensed_source" not in result


@pytest.mark.parametrize("kind", ["static", "dynamic"])
def test_inspect_licensed_media_checks_hash_and_reports_source(monkeypatch, capsys, kind):
    raw_run = replay(frame(0, track()))
    sample = Sample(
        sample_id="unit-sample", dataset="unit-source", release="v1", source_file="original",
        media_path="original", sequence_id="unit-sample", kind=kind, category="unit-category",
        label="unit-label", expected_hands=1, sha256=raw_run["media_sha256"], license="unit-license",
    )
    monkeypatch.setattr(pilot, "read_manifest", lambda path: [sample])
    monkeypatch.setattr(pilot, "file_digest", lambda path: sample.sha256)
    monkeypatch.setattr(pilot, "replay_media", lambda media, model: raw_run)
    assert pilot.main(["inspect", "--licensed-sample", sample.sample_id]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["licensed_source"]["publisher_label"] == sample.label
    assert result["licensed_source"]["license"] == sample.license
    assert ("suggested_static_frame" in result) is (kind == "static")

    def unexpected_replay(path: Path, model: Path) -> dict:
        pytest.fail("Media changed and should have been rejected before replay")

    monkeypatch.setattr(pilot, "file_digest", lambda path: "b" * 64)
    monkeypatch.setattr(pilot, "replay_media", unexpected_replay)
    assert pilot.main(["inspect", "--licensed-sample", sample.sample_id]) == 1
    assert "does not match the raw manifest" in capsys.readouterr().err

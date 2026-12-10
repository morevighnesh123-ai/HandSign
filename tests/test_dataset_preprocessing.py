import csv
import hashlib
import io
import json
import zipfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from dataset.acquisition import PublisherFile, Release, RemoteZip, acquire, verify_publisher_file
from dataset.exports import DYNAMIC_COLUMNS, STATIC_COLUMNS
from dataset.manifest import Sample, file_digest, read_manifest, write_manifest
from dataset.media import MediaError, OfflineFrame, frame_stream, sampled_frames
from dataset.preprocessing import preprocess
from dataset.splitting import Fingerprint, split_samples
from tests.test_hand_features import make_hand


def sample(name, source, *, label="1", kind="static", signer=None, sequence=None, expected_hands=1):
    return Sample(
        name, "synthetic", "v1", source.name, source.name, sequence or name, kind, "fixture",
        label, expected_hands, file_digest(source), "CC-BY-4.0",
        signer_id=signer, signer_evidence="fixture roster" if signer else None,
    )


def video(path):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "bgr0"
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.time_base = Fraction(1, 1000)
        for timestamp, value in [(0, 20), (40, 0), (115, 50), (181, 80)]:
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), value, dtype=np.uint8), format="bgr24")
            frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def test_manifest_roundtrip_and_validation(tmp_path):
    media = tmp_path / "source.jpg"
    media.write_bytes(b"fixture")
    row = sample("one", media)
    manifest = tmp_path / "input.jsonl"
    write_manifest(manifest, [row])
    assert read_manifest(manifest) == [row]
    assert row.signer_id is None
    with pytest.raises(ValueError, match="evidence"):
        replace(row, signer_id="unchecked")
    with pytest.raises(ValueError, match="Use null"):
        replace(row, signer_id="unknown", signer_evidence="unchecked")
    with pytest.raises(ValueError, match="within"):
        replace(row, media_path="../outside.mp4")
    write_manifest(manifest, [row, row])
    with pytest.raises(ValueError, match="Duplicate sample ID"):
        read_manifest(manifest)


def test_existing_archive_is_verified_and_members_are_not_duplicated(tmp_path):
    raw = tmp_path / "raw"
    folder = raw / "amrita" / "v1" / "archives"
    folder.mkdir(parents=True)
    path = folder / "pilot.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("sign project/9.hello/take1.mp4", b"video-a")
        archive.writestr("sign project/9.hello/take2.mp4", b"video-a")
        archive.writestr("sign project/9.hello/take3.mp4", b"video-b")
        archive.writestr("sign project/8.other/ignored.mp4", b"don't select")
    spec = PublisherFile(path.name, "https://example.invalid", path.stat().st_size,
                         "sha256:" + file_digest(path))
    release = Release("amrita", "v1", "synthetic fixture", "https://example.invalid", spec)
    rows = acquire(raw, [release])
    assert len(rows) == 2 and all(row.signer_id is None for row in rows)
    assert all(row.label == "HELLO" for row in rows)
    assert {row.resolve_media(raw).read_bytes() for row in rows} == {b"video-a", b"video-b"}
    assert acquire(raw, [release]) == rows
    assert all(row["reused"] for row in json.loads((raw / "acquisition.json").read_text())["members"])
    original = path.read_bytes()
    path.write_bytes(original[:-1])
    with pytest.raises(ValueError, match="Incomplete or corrupt"):
        verify_publisher_file(path, spec)
    path.write_bytes(original[:-1] + b"5")
    with pytest.raises(ValueError, match="Incomplete or corrupt"):
        verify_publisher_file(path, spec)


def test_remote_archive_selects_exact_ranges(monkeypatch):
    backing = io.BytesIO()
    with zipfile.ZipFile(backing, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("pilot.jpg", b"pixels" * 100)
    content = backing.getvalue()

    class Response(io.BytesIO):
        status = 206

        def geturl(self):
            return "https://example.invalid"

    requests = []

    def fetch(url, **headers):
        start, end = map(int, headers["Range"].split("=")[1].split("-"))
        requests.append((start, end))
        response = Response(content[start:end + 1])
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(content)}"}
        return response

    monkeypatch.setattr("dataset.acquisition._open", fetch)
    spec = PublisherFile("pilot.zip", "https://example.invalid", len(content),
                         "sha256:" + hashlib.sha256(content).hexdigest())
    with RemoteZip(spec) as source, zipfile.ZipFile(source) as archive:
        source.cache_member(archive.getinfo("pilot.jpg"))
        assert archive.read("pilot.jpg") == b"pixels" * 100
    assert requests[0] == (0, 0)
    Response.status = 200
    with pytest.raises(ValueError, match="byte range"):
        RemoteZip(spec)


def test_vfr_frames_and_timestamp_provenance(tmp_path):
    path = tmp_path / "vfr.mkv"
    video(path)
    frames = list(frame_stream(path))
    assert [frame.timestamp_ms for frame in frames] == [0, 40, 115, 181]
    assert [frame.source_pts for frame in frames] == [0, 40, 115, 181]
    assert all(frame.time_base == Fraction(1, 1000) for frame in frames)
    assert all(frame.timestamp_source == "media_pts" and frame.bgr.shape == (48, 64, 3) for frame in frames)
    assert [frame.timestamp_ms for frame in sampled_frames(frames, 120)] == [0, 181]


def test_sampling_retains_empty_observations_and_last_frame():
    pixels = np.zeros((3, 3, 3), dtype=np.uint8)
    frames = [
        OfflineFrame(None if index == 1 else pixels, index, timestamp, timestamp, Fraction(1, 1000), "media_pts")
        for index, timestamp in enumerate((0, 40, 80, 120))
    ]
    assert list(sampled_frames(frames, 200))[1] is frames[1]
    assert [frame.timestamp_ms for frame in sampled_frames(frames, 200)] == [0, 40, 120]


@pytest.mark.parametrize(("suffix", "expected"), [(".mp4", "corrupt_video"), (".jpg", "corrupt_image")])
def test_corrupt_media_is_rejected(tmp_path, suffix, expected):
    path = tmp_path / ("bad" + suffix)
    path.write_bytes(b"")
    with pytest.raises(MediaError) as captured:
        list(frame_stream(path))
    assert captured.value.reason == expected


class FixtureDetector:
    def __init__(self, model):
        self.timestamps = []

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def detect(self, image, *, timestamp_ms):
        assert not self.timestamps or timestamp_ms > self.timestamps[-1]
        self.timestamps.append(timestamp_ms)
        if image is None or image[0, 0, 0] == 0:
            return ()
        return (make_hand(x=0.4 + timestamp_ms / 5000),)


def test_real_decode_export_reload_with_phase4_features(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    photo = raw / "photo.png"
    assert cv2.imwrite(str(photo), np.full((64, 64, 3), 120, dtype=np.uint8))
    movie = raw / "clip.mkv"
    video(movie)
    bad = raw / "bad.mp4"
    bad.write_bytes(b"broken movie")
    model = tmp_path / "test.task"
    model.touch()
    samples = [
        sample("photo", photo), sample("repeat", photo),
        sample("movie", movie, label="HELLO", kind="dynamic"),
        sample("broken", bad, kind="dynamic"),
        sample("unlabeled", photo, label=None),
    ]
    output = tmp_path / "processed"
    report = preprocess(samples, raw, output, model, detector_factory=FixtureDetector)
    assert report["accepted"] == 2 and report["rejected"] == 3
    assert report["rejection_reasons"] == {"corrupt_video": 1, "exact_duplicate": 1, "missing_label": 1}
    assert report["corrupt_videos"] == 1 and report["corrupt_images"] == 0
    assert report["frame_counts_by_kind"]["dynamic"]["sampled_frames"] == 4
    assert report["no_hand_frames"] == 1 and report["missing_signer_ids"] == 5
    assert report["split_status"] == "unavailable" and report["unassigned_accepted"] == 2
    with np.load(output / "dynamic/movie.npz", allow_pickle=False) as archive:
        assert archive["values"].shape == archive["valid"].shape == (4, len(DYNAMIC_COLUMNS))
        assert archive["timestamps_ms"].tolist() == [0, 40, 115, 181]
        assert archive["hand_present"].tolist() == [[True, False], [False, False], [True, False], [True, False]]
        assert not archive["valid"][1].any()
        velocity = DYNAMIC_COLUMNS.index("hand0.motion.velocity_per_second.0")
        assert archive["valid"][2, velocity] and archive["values"][2, velocity] == pytest.approx(0.2)
    with (output / "static/features.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and len(rows[0]) == len(STATIC_COLUMNS) + 2
    assert float(rows[0]["hand0.fingers.1.angles_deg.0"]) == pytest.approx(180)
    landmarks = [json.loads(line) for line in (output / "landmarks/movie.jsonl").read_text().splitlines()]
    assert landmarks[1]["slots"] == [None, None] and landmarks[2]["source_pts"] == 115
    assert landmarks[2]["time_base"] == [1, 1000] and landmarks[2]["timestamp_source"] == "media_pts"
    assert len(landmarks[2]["slots"][0]["landmarks"]) == 21
    assert json.loads((output / "reports/validation.json").read_text()) == report
    with pytest.raises(FileExistsError):
        preprocess(samples, raw, output, model, detector_factory=FixtureDetector)


def test_two_hand_export_preserves_slots_and_masks(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    movie = raw / "clip.mkv"
    video(movie)
    model = tmp_path / "test.task"
    model.touch()

    class TwoHandDetector(FixtureDetector):
        def detect(self, image, *, timestamp_ms):
            first = super().detect(image, timestamp_ms=timestamp_ms)
            if timestamp_ms == 40:
                return (make_hand(2, x=0.72),)
            return (*first, make_hand(2, x=0.7))

    row = sample("pair", movie, label="pair-fixture", kind="dynamic", expected_hands=2)
    output = tmp_path / "processed"
    report = preprocess([row], raw, output, model, detector_factory=TwoHandDetector)
    assert report["hand_detection_coverage"] == {"pair": 1.0}
    assert report["usable_hand_coverage"] == {"pair": 0.75}
    with np.load(output / "dynamic/pair.npz", allow_pickle=False) as saved:
        assert saved["hand_present"].tolist() == [[True, True], [False, True], [True, True], [True, True]]
        assert saved["usable"].tolist() == [True, False, True, True]
        column = DYNAMIC_COLUMNS.index("pair.center_distance")
        assert saved["valid"][:, column].tolist() == [True, False, True, True]
        assert saved["values"][0, column] == pytest.approx(0.3)


def test_split_groups_signers_takes_and_duplicate_media(tmp_path):
    rows = []
    for i in range(10):
        path = tmp_path / f"{i}.jpg"
        path.write_bytes(f"image {i}".encode())
        rows.append(sample(f"s{i}", path, signer=f"p{i}"))
    same_signer = replace(rows[0], sample_id="same-signer", sequence_id="other-take",
                          sha256=hashlib.sha256(b"separate take").hexdigest())
    same_take = replace(rows[1], sample_id="same-take", signer_id="p0",
                        sha256=hashlib.sha256(b"alternate frame").hexdigest())
    exact = replace(rows[2], sample_id="exact", signer_id="p3")
    unknown = replace(rows[4], sample_id="unknown", signer_id=None, signer_evidence=None)
    samples = rows + [same_signer, same_take, exact, unknown]
    fingerprints = {"s5": Fingerprint((100,), 0), "s6": Fingerprint((101,), 0)}
    eligible = {row.sample_id for row in samples}
    plan = split_samples(samples, eligible, fingerprints)
    assert plan == split_samples(samples[::-1], eligible, fingerprints)
    assert plan["status"] == "assigned"
    assignment = {sample_id: name for name, ids in plan["partitions"].items() for sample_id in ids}
    assert assignment["s0"] == assignment["same-signer"] == assignment["same-take"] == assignment["s1"]
    assert assignment["s2"] == assignment["s3"] == assignment["exact"]
    assert assignment["s5"] == assignment["s6"]
    assert "s4" not in assignment and "unknown" not in assignment
    assert split_samples(rows[:3], {"s0", "s1", "s2"}, {})["status"] == "unavailable"

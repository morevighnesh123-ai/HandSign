import csv
import json
import zipfile
from dataclasses import replace

import cv2
import numpy as np
import pytest

from dataset.acquisition import PublisherFile, Release, acquire_static, acquire_static_digits
from dataset.manifest import file_digest, write_manifest
from dataset.preprocessing import preprocess
from dataset.static_digits import prepare_static_digits
from tests.test_dataset_preprocessing import FixtureDetector


def publisher_file(path):
    return PublisherFile(path.name, "https://example.invalid/file", path.stat().st_size, "sha256:" + file_digest(path))


@pytest.fixture
def digit_source(tmp_path):
    raw = tmp_path / "raw"
    archives = raw / "multimodal" / "v2" / "archives"
    archives.mkdir(parents=True)
    publisher = tmp_path / "manifest.csv"
    publisher.write_text(
        "language,class,index,source_filename,is_padded_duplicate,duplicate_of_index\n"
        "Numbers,1,1,source-1.jpg,False,\n"
        "Numbers,1,2,source-1.jpg,True,1\n"
        "Numbers,2,1,source-2.jpg,False,\n"
        "Numbers,3,1,source-3.jpg,False,\n",
        encoding="utf-8",
    )
    archive_path = archives / "original.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for digit, index, brightness in ((1, 1, 50), (1, 2, 50), (2, 1, 100), (3, 1, 150)):
            gray = np.full((48, 64, 3), brightness, dtype=np.uint8)
            jpg = cv2.imencode(".jpg", gray)[1].tobytes()
            archive.writestr(f"Dataset/Numbers/RGB/{digit}/{index}.jpg", jpg)
    release = Release("multimodal", "v2", "test", "https://example.invalid/dataset",
                      publisher_file(archive_path), publisher_file(publisher))
    return raw, publisher, release


def test_digit_acquisition_preserves_members_and_excludes_padding(digit_source):
    raw, publisher, release = digit_source
    samples = acquire_static_digits(raw, release, publisher)
    assert {sample.label for sample in samples} == {"1", "2"}
    assert all(sample.signer_id is None for sample in samples)
    assert all(sample.media_path.endswith(sample.source_file) for sample in samples)
    assert all(sample.resolve_media(raw).name == "1.jpg" for sample in samples)
    assert len(list(raw.rglob("*.jpg"))) == 2
    assert acquire_static_digits(raw, release, publisher) == samples
    changed = samples[0].resolve_media(raw)
    changed.write_bytes(b"unexpected contents")
    with pytest.raises(ValueError, match="Existing raw member is damaged"):
        acquire_static_digits(raw, release, publisher)
    assert changed.read_bytes() == b"unexpected contents"


def test_digit_preparation_exports_features_and_preserves_provenance(tmp_path, monkeypatch, digit_source):
    raw, publisher, release = digit_source
    samples = acquire_static_digits(raw, release, publisher)
    output, model = tmp_path / "output", tmp_path / "model.task"
    model.touch()
    monkeypatch.setattr("dataset.static_digits.preprocess",
                        lambda *args: preprocess(*args, detector_factory=FixtureDetector))
    result = prepare_static_digits(raw, output, model)
    assert result["distribution"]["1"] == {
        "publisher_rgb_entries": 2, "excluded_padding": 1, "acquired": 1, "usable": 1, "rejected": 0,
    }
    assert result["split_counts"] == {"train": 0, "validation": 0, "test": 0}
    with (output / "static/features.csv").open(newline="", encoding="utf-8") as stream:
        assert {row["sample_id"] for row in csv.DictReader(stream)} == {sample.sample_id for sample in samples}
    rows = [json.loads(line) for line in (output / "manifests/samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(row["source_origin"] == "external_publisher" and row["source_url"] == release.page for row in rows)
    assert {row["publisher_filename"] for row in rows} == {"source-1.jpg", "source-2.jpg"}
    rejected = json.loads((output / "reports/rejections.json").read_text(encoding="utf-8"))
    assert rejected["publisher_exclusions"][0]["duplicate_of_index"] == 1
    assert rejected["rejected_samples"] == []
    write_manifest(raw / "digits.jsonl", [replace(sample, label="2" if sample.label == "1" else "1")
                                          for sample in samples])
    with pytest.raises(ValueError, match="disagrees with publisher"):
        prepare_static_digits(raw, tmp_path / "bad-label-output", model)


def test_configurable_acquisition_checks_publisher_labels_and_reused_bytes(digit_source, tmp_path):
    raw, publisher, release = digit_source
    with pytest.raises(ValueError, match="missing unpadded photos"):
        acquire_static(raw, release, publisher, {("Numbers", "6"): 1})
    originals = acquire_static_digits(raw, release, publisher)
    original = originals[0]
    copy = tmp_path / "reusable.jpg"
    copy.write_bytes(original.resolve_media(raw).read_bytes())
    selection = {("Numbers", original.label): 1, ("Numbers", "3"): 1}
    with pytest.raises(ValueError, match="Choose a new raw directory"):
        acquire_static(raw, release, publisher, selection, reuse={original.sample_id: copy})
    assert not list(raw.rglob("*/RGB/3/*.jpg"))
    expanded_raw = tmp_path / "expanded"
    archive = expanded_raw / "multimodal/v2/archives" / release.archive.name
    archive.parent.mkdir(parents=True)
    archive.write_bytes((raw / "multimodal/v2/archives" / release.archive.name).read_bytes())
    samples = acquire_static(expanded_raw, release, publisher, selection, reuse={original.sample_id: copy})
    assert {sample.label for sample in samples} == {original.label, "3"}
    assert next(sample for sample in samples if sample.label == original.label) == original
    assert original.resolve_media(expanded_raw).read_bytes() == original.resolve_media(raw).read_bytes() == copy.read_bytes()

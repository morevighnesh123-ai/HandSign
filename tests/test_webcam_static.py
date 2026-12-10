from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock, Mock

import cv2
import numpy as np
import pytest

from dataset import webcam_static
from dataset.manifest import file_digest, read_manifest, write_manifest
from dataset.preprocessing import preprocess
from tests.test_hand_features import make_hand


@pytest.fixture
def webcam(monkeypatch, tmp_path):
    camera = MagicMock()
    image = np.full((80, 160, 3), 64, dtype=np.uint8)
    camera.read.return_value = image
    model = tmp_path / "landmarker.task"
    model.touch()
    for method in ("namedWindow", "imshow", "destroyWindow"):
        monkeypatch.setattr(cv2, method, Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    return camera, image, model


def test_capture_requires_review_and_exports_original_pixels_for_each_new_letter(webcam, tmp_path, monkeypatch):
    camera, original, model = webcam
    keys = [ord(" "), ord("r"), 13]  # Discard and try Enter without freezing.
    keys += [ord(" "), 13, ord("n")] * 4
    keys += [ord(" "), 27]  # Quit with an unconfirmed frame.
    monkeypatch.setattr(cv2, "waitKey", Mock(side_effect=keys))
    check = Mock()
    monkeypatch.setattr(webcam_static, "_check_pose", check)
    root = tmp_path / "raw"
    result = webcam_static.capture_static(
        camera, root, model, signer="P01", session="S01", consent_ref="Consent01",
    )
    assert result == dict.fromkeys("CEFG", 1)
    assert [call.args[1] for call in check.call_args_list] == [1, 2, 2, 2]
    assert np.all(original == 64)
    rows = [read_manifest(manifest)[0] for manifest in root.glob("signer-p01/session-s01/*/sample.jsonl")]
    assert {sample.label for sample in rows} == set("CEFG")
    assert len({sample.sample_id for sample in rows}) == 4
    for sample in rows:
        path = sample.resolve_media(root)
        assert np.array_equal(cv2.imread(str(path)), original)
        assert file_digest(path) == sample.sha256
        assert (sample.signer_id, sample.recording_group, sample.signer_evidence) == (
            "p01", "p01/s01", "owner-confirmed:consent01",
        )
    camera.__exit__.assert_called_once()
    cv2.destroyWindow.assert_called_once()


def test_capture_rejects_wrong_hand_count_and_invalid_signer(webcam, tmp_path, monkeypatch):
    camera, _, model = webcam
    root = tmp_path / "raw"
    with pytest.raises(ValueError, match="pseudonymous"):
        webcam_static.capture_static(camera, root, model, signer="../P1", session="S1", consent_ref="ref")
    camera.__enter__.assert_not_called()
    detector = MagicMock()
    detector.__enter__.return_value.detect.return_value = (make_hand(),)
    monkeypatch.setattr(webcam_static, "HandDetector", Mock(return_value=detector))
    monkeypatch.setattr(cv2, "waitKey", Mock(side_effect=[ord(" "), 13, 27]))
    result = webcam_static.capture_static(camera, root, model, signer="p1", session="s1", consent_ref="ref",
                                          labels=("G",))
    assert not result and not root.exists()


def test_prepare_webcam_links_sessions_and_rejects_duplicate_or_tampered_media(webcam, tmp_path, monkeypatch):
    _, image, model = webcam
    root = tmp_path / "raw"
    first = webcam_static._create_sample(root, "p01", "s01", "ref", "C", image)
    other = webcam_static._create_sample(root, "p01", "s02", "ref", "C", image.copy())
    changed = webcam_static._create_sample(root, "p01", "s02", "ref", "C", 1 + image)
    changed.resolve_media(root).write_bytes(b"changed")
    staged = root / "signer-p01/session-s02/.artifact-incomplete"
    staged.mkdir()
    (staged / "sample.jsonl").write_text("incomplete", encoding="utf-8")

    detector = MagicMock()
    detector.__enter__.return_value.detect.return_value = (make_hand(),)
    monkeypatch.setattr(webcam_static, "preprocess", partial(preprocess, detector_factory=lambda _: detector))
    output = tmp_path / "processed"
    result = webcam_static.prepare_webcam(root, output, model)
    assert result["samples_per_class"] == {"C": 1}
    assert result["rejection_reasons"] == {"exact_duplicate": 1, "raw_integrity": 1}
    assert result["samples_per_signer"] == {"p01": 3}
    assert result["split_counts"] == {"train": 0, "validation": 0, "test": 0}
    assert file_digest(first.resolve_media(root)) == file_digest(other.resolve_media(root)) == first.sha256

    manifest = first.resolve_media(root).with_name("sample.jsonl")
    write_manifest(manifest, [replace(first, label="E")])
    with pytest.raises(ValueError, match="metadata disagrees"):
        webcam_static.prepare_webcam(root, tmp_path / "relabelled", model)


def test_prepare_webcam_requires_explicit_capture_records(tmp_path):
    with pytest.raises(ValueError, match="No confirmed webcam takes"):
        webcam_static.prepare_webcam(tmp_path, tmp_path / "output", tmp_path / "landmarker.task")

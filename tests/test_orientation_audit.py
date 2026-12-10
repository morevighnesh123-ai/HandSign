import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from dataset.manifest import file_digest
from recognition import live_recognition, orientation_audit as audit
from recognition.live_models import LiveVocabulary
from recognition.live_validation import TrialCapture
from recognition.static_features import FEATURE_COLUMNS, TWO_HAND_COLUMNS
from tests.test_hand_features import make_hand
from tests.test_hand_tracking import landmarker, result_for
from video_processing.live_window import LiveWorker


_FRAME_SIZE = (640, 480)


def _points(*hands):
    return np.asarray([[(point.x, point.y, point.z) for point in hand.observation.landmarks] for hand in hands])


@pytest.mark.parametrize(("name", "expected_point", "expected_size"), [
    ("reflected_x", (0.75, 0.125, 0.375), (640, 480)),
    ("rotated_90_ccw", (0.125, 0.75, 0.50), (480, 640)),
    ("rotated_180", (0.75, 0.875, 0.375), (640, 480)),
    ("rotated_90_cw", (0.875, 0.25, 0.50), (480, 640)),
])
def test_organizes_right_angle_coordinates_and_depth(name, expected_point, expected_size):
    points = np.array([[[0.25, 0.125, 0.375]]])
    transformed, size = audit._orient(points, _FRAME_SIZE, name)
    np.testing.assert_allclose(transformed[0, 0], expected_point)
    np.testing.assert_array_equal(points[0, 0], [0.25, 0.125, 0.375])
    assert size == expected_size


@pytest.mark.parametrize("hand_count", [1, 2])
def test_recovers_source_aspect_and_geometry_from_cached_float32(hand_count):
    hands = (make_hand(1, x=0.7, rotation=25, depth=0.03), make_hand(2, x=0.3, rotation=-30))[:hand_count]
    cached_geometry = audit._encode(hands, _FRAME_SIZE)
    raw = _points(*hands).astype(np.float32).astype(np.float64)
    reconstructed_hands = audit._observations(raw)
    size = audit._frame_size(raw[audit._first_slot(reconstructed_hands)], cached_geometry)
    assert size[1] / size[0] == pytest.approx(480 / 640)
    np.testing.assert_allclose(audit._encode(reconstructed_hands, size), cached_geometry, atol=2e-5, rtol=1e-5)


def test_reflection_exchanges_image_slots_independently_of_media_pipe_labels():
    before = (make_hand(1, x=0.25, rotation=25), make_hand(2, x=0.65, rotation=-30, bend="folded"))
    assert audit._first_slot(before) == 0
    flipped_points, size = audit._orient(_points(*before), _FRAME_SIZE, "reflected_x")
    flipped = audit._observations(flipped_points)
    assert audit._first_slot(flipped) == 1
    assert [hand.observation.handedness for hand in before] == ["Right", "Left"]
    labeled = tuple(replace(hand, observation=replace(hand.observation, handedness=label))
                    for hand, label in zip(flipped, ("Right", "Left"), strict=True))
    relabeled = tuple(replace(hand, observation=replace(hand.observation, handedness=label))
                      for hand, label in zip(flipped, ("Left", "Right"), strict=True))

    encoded = audit._encode(flipped, size)
    single = audit._encode(flipped[1:], size)
    np.testing.assert_array_equal(encoded[:len(FEATURE_COLUMNS)], single[:len(FEATURE_COLUMNS)])
    np.testing.assert_array_equal(encoded, audit._encode(labeled, size))
    np.testing.assert_array_equal(encoded, audit._encode(relabeled[::-1], size))
    index = TWO_HAND_COLUMNS.index("pair.center_delta.0")
    assert encoded[index] > 0 and encoded[-1] == 1 and single[-1] == 0


def test_live_frame_reaches_landmarker_and_qt_preview_in_camera_order(monkeypatch, device, landmarker):
    path, backend, _ = landmarker
    source = np.zeros((3, 5, 3), dtype=np.uint8)
    source[0, 0] = (10, 20, 30)
    source[0, -1] = (100, 200, 240)
    device.read.return_value = True, source
    backend.detect_for_video.return_value = result_for()
    monkeypatch.setattr(live_recognition, "load_static_sign_model", lambda _: object())
    settings = live_recognition.LiveCameraSettings(hand_model=path, vocabulary=LiveVocabulary.NUMBERS)
    capture = TrialCapture(settings.stabilization)
    worker = LiveWorker(settings, capture, None)
    stop = Event()

    def publish(update):
        worker._publish(update)
        stop.set()

    live_recognition.run_live_camera(settings, stop, publish)
    image, _ = backend.detect_for_video.call_args.args
    np.testing.assert_array_equal(image.numpy_view(), source[..., ::-1])
    latest, accepted = worker.take_updates()
    preview, update = latest
    assert preview.pixelColor(0, 0).getRgb() == (30, 20, 10, 255)
    assert preview.pixelColor(4, 0).getRgb() == (240, 200, 100, 255)
    assert update.detected_hands == 0 and accepted == []


@pytest.fixture
def pinned_orientation_fixture(tmp_path, monkeypatch):
    dataset, cache, model_path = (tmp_path / child for child in ("dataset", "cache", "forest"))
    dataset.mkdir()
    model_path.mkdir()
    metadata = {
        "dataset_version": "orientation-fixture", "input_sha256": {}, "fit_and_selection_cache_sha256": {},
        "source_provenance": {"archive_sha256": "fixture-archive"}, "feature_extractor": {"mode": "IMAGE"},
        "model_sha256": "fixture-forest", "provisional_static_classes": ["J", "Z"],
    }
    evaluation = {}
    hand = make_hand(rotation=30)
    geometry = np.stack((audit._encode((hand,), _FRAME_SIZE), np.zeros(len(TWO_HAND_COLUMNS), dtype=np.float32)))
    landmarks = np.zeros((2, 2, 21, 3), dtype=np.float32)
    landmarks[0, 0] = _points(hand)[0]

    class SideModel:
        columns = TWO_HAND_COLUMNS

        def predict(self, columns, values):
            index = columns.index("hand0.orientation.forward.0")
            return SimpleNamespace(label="A" if values[index] > 0 else "B")

    monkeypatch.setattr(audit, "load_alphabet_model", lambda _: SideModel())
    for name, label in (("validation", "A"), ("testing", "B")):
        manifest = dataset / f"{name}.csv"
        manifest.write_text(f"label\n{label}\n{label}\n", encoding="utf-8")
        digest = metadata["input_sha256"][manifest.name] = file_digest(manifest)
        (cache / name).mkdir(parents=True)
        arrays = cache / name / "features.npz"
        np.savez(arrays, geometry=geometry, hands=np.asarray([1, 0]), statuses=np.asarray(["ok", "no_hand"]),
                 landmarks=landmarks)
        cache_hash = file_digest(arrays)
        cache_info = {"source": {"partition_sha256": digest, "archive_sha256": "fixture-archive",
                                 "extractor": metadata["feature_extractor"]}, "features_sha256": cache_hash}
        (cache / name / "cache.json").write_text(json.dumps(cache_info), encoding="utf-8")
        evaluation[name] = {"confusion_matrix": [[0] * len(audit.CLASSES) for _ in audit.CLASSES]}
        evaluation[name]["confusion_matrix"][audit.CLASSES.index(label)][0] = 1
        if name == "validation":
            metadata["fit_and_selection_cache_sha256"][name] = cache_hash
        else:
            evaluation["testing_cache_sha256"] = cache_hash
    (model_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (model_path / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")
    return {"dataset": dataset, "cache": cache, "model_path": model_path}


def test_audit_keeps_splits_separate_and_reports_correctness_and_changes(pinned_orientation_fixture):
    result = audit.audit_orientation(**pinned_orientation_fixture)
    assert tuple(result["partitions"]) == ("validation", "testing")
    validation, testing = result["partitions"].values()
    for split in (validation, testing):
        assert split["status_counts"] == {"no_hand": 1, "ok": 1}
        matrices = split["orientations"]["reflected_x"]
        assert matrices["prediction_transition_matrix"][0][1] == 1
        assert matrices["top_label_changes"] == 1 and matrices["two_hand_slot_swaps"] == 0
    assert validation["orientations"]["original"]["accuracy_all_rows"] == 0.5
    assert validation["orientations"]["reflected_x"]["per_letter"]["A"]["correct_to_wrong"] == 1
    assert testing["orientations"]["reflected_x"]["per_letter"]["B"]["wrong_to_correct"] == 1
    assert testing["orientations"]["reflected_x"]["confusion_matrix"][1][1] == 1


@pytest.mark.parametrize(("key", "path", "error"), [
    ("dataset", "validation.csv", "Partition manifest does not match"),
    ("cache", "testing/features.npz", "Feature cache does not match"),
])
def test_audit_refuses_changed_pins(pinned_orientation_fixture, key, path, error):
    (pinned_orientation_fixture[key] / path).write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match=error):
        audit.audit_orientation(**pinned_orientation_fixture)

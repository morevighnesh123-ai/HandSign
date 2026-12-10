import json
from fractions import Fraction
from itertools import count

import cv2
import numpy as np
import pytest

from dataset.manifest import file_digest
from dataset.media import OfflineFrame
from recognition import validation_preview as preview
from recognition import webcam_validation as validation
from recognition.prediction import Prediction
from tests.pose_fixtures import digit_one, signing_b


class Model:
    classes = ("1", "2", "3", "4", "5", "A", "B", "D")

    def predict_frame(self, frame):
        label = "B" if len(frame.hands) == 2 else "1"
        return Prediction(label, {key: float(key == label) for key in self.classes})


def use_detections(monkeypatch, *hands):
    class Detector:
        def __init__(self, path):
            assert path == validation.HAND_MODEL_PATH

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def detect(self, frame, *, timestamp_ms):
            assert frame.shape == (80, 120, 3)
            assert timestamp_ms >= 0
            return hands

    monkeypatch.setattr(validation, "HandDetector", Detector)


def frame_at(index=0, timestamp=0):
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    return OfflineFrame(image, index, timestamp, 100 + timestamp, Fraction(1, 1000), "media_pts")


def test_discovers_named_records_and_maps_older_files_by_checksum(tmp_path):
    for name in ("P1_digit1_01.MP4", "p2_b_02.mov", "P2_neutral_03.webm", "P3_HELLO_04.mp4",
                 "P1_digit1_00.mp4", "unknown.avi", "old.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / "nested.mp4").mkdir()
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({
        file_digest(tmp_path / "old.mp4"): {"participant_id": "p-existing", "label": "2"},
    }), encoding="utf-8")
    found = {row.path.name: row for row in validation.discover_recordings(
        tmp_path, Model.classes, validation.load_legacy_map(mapping),
    )}
    digit = found["P1_digit1_01.MP4"]
    assert (digit.participant_id, digit.label, digit.take_number, digit.metadata_source) == ("P1", "1", 1, "filename")
    assert found["p2_b_02.mov"].label == "B"
    assert found["P2_neutral_03.webm"].label == "neutral"
    assert "outside" in found["P3_HELLO_04.mp4"].issue
    assert "positive" in found["P1_digit1_00.mp4"].issue
    assert found["unknown.avi"].issue is not None
    legacy = found["old.mp4"]
    assert (legacy.participant_id, legacy.label, legacy.take_number, legacy.metadata_source) == (
        "p-existing", "2", None, "legacy_map",
    )
    assert "notes.txt" not in found and "nested.mp4" not in found


@pytest.mark.parametrize(
    ("label", "count", "outcome", "expected_prediction", "matches", "false_positive"),
    [
        ("B", 2, "match", "B", True, None),
        ("B", 1, "mismatch", "1", False, None),
        ("2", 0, "no_hand", None, False, None),
        ("neutral", 1, "false_positive", "1", None, True),
        ("neutral", 0, "neutral_no_prediction", None, None, False),
    ],
)
def test_validates_selected_frame_without_using_the_label_as_a_model_hint(
    monkeypatch, label, count, outcome, expected_prediction, matches, false_positive,
):
    hands = signing_b() if count == 2 else (digit_one(),) if count == 1 else ()
    use_detections(monkeypatch, *hands)
    result = validation.check_frame(frame_at(3, 120), label, Model())
    assert result.outcome == outcome
    assert result.detected_hands == count
    assert result.usable_hands == count
    assert result.predicted_label == expected_prediction
    assert result.match is matches
    assert result.false_positive is false_positive
    assert result.frame["source_pts"] == 220 and result.frame["time_base"] == [1, 1000]
    if expected_prediction:
        assert list(result.probabilities) == list(Model.classes)


def test_no_image_is_reported_without_calling_detector(monkeypatch):
    def unexpected_detector(_path):
        pytest.fail("The detector must not run without a valid frame.")

    monkeypatch.setattr(validation, "HandDetector", unexpected_detector)
    missing = OfflineFrame(None, 4, 77, 177, Fraction(1, 1000), "media_pts")
    result = validation.check_frame(missing, "neutral", Model())
    assert result.outcome == "invalid_frame"
    assert result.false_positive is None


def test_checkpoint_groups_by_participant_and_guards_originals(tmp_path, monkeypatch):
    first = tmp_path / "P1_digit1_01.mp4"
    duplicate = tmp_path / "P2_digit1_01.mp4"
    for path in (first, duplicate):
        path.write_bytes(b"same contents")
    records = validation.discover_recordings(tmp_path, Model.classes)
    digest = file_digest(first)
    use_detections(monkeypatch, digit_one())
    run = validation.ValidationRun(tmp_path / "results", records, "test-model")
    run.select(records[0], frame_at(2, 77), Model(), digest)
    with pytest.raises(ValueError, match="already has"):
        run.select(records[0], frame_at(3, 100), Model(), digest)
    with pytest.raises(ValueError, match="video bytes"):
        run.select(records[1], frame_at(), Model(), digest)
    with pytest.raises(ValueError, match="changed"):
        run.select(records[1], frame_at(), Model(), "old hash")
    report = json.loads(run.path.read_text(encoding="utf-8"))
    assert report["selected_count"] == 1
    assert report["by_participant"] == {"P1": {"match": 1}, "P2": {"pending": 1}}
    assert report["recordings"][0]["selection"]["frame"]["frame_index"] == 2
    assert report["recordings"][0]["media_sha256"] == digest
    assert file_digest(first) == file_digest(duplicate) == digest


def test_cursor_replays_older_frames_and_preserves_source_timestamps(monkeypatch, tmp_path):
    opened = []
    closed = []

    def frames(path):
        opened.append(path)
        try:
            for index in range(20):
                yield frame_at(index, index * index + index)
        finally:
            closed.append(path)

    monkeypatch.setattr(preview, "frame_stream", frames)
    path = tmp_path / "test.mp4"
    cursor = preview.FrameCursor(path)
    assert cursor.move(19)
    assert cursor.following() is None
    assert cursor.current.timestamp_ms == 380
    assert cursor.move(18)
    assert len(opened) == 1
    assert cursor.move(2)
    assert len(opened) == 2 and cursor.current.timestamp_ms == 6
    cursor.close()
    assert opened == closed == [path, path]


def test_interactive_controls_save_the_visible_frame_once(tmp_path, monkeypatch):
    paths = [tmp_path / "P1_digit1_01.mp4", tmp_path / "P2_digit2_01.mp4"]
    for path in paths:
        path.write_bytes(path.name.encode())
    recordings = validation.discover_recordings(tmp_path, Model.classes)
    run = validation.ValidationRun(tmp_path / "results", recordings, "test-model")
    use_detections(monkeypatch, digit_one())
    monkeypatch.setattr(preview, "frame_stream",
                        lambda _path: (frame_at(i, ms) for i, ms in enumerate((0, 33, 110, 230))))
    times = count()
    monkeypatch.setattr(preview, "monotonic", lambda: next(times) * 0.05)
    shown = []
    for method in ("namedWindow", "resizeWindow", "destroyWindow"):
        monkeypatch.setattr(cv2, method, lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda title, image: shown.append(image.shape))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    keys = iter((32, -1, 32, 2555904, 2424832, 13, 13, ord("n"), 27))
    monkeypatch.setattr(cv2, "waitKeyEx", lambda _: next(keys))
    preview.review_videos(recordings, Model(), run)
    assert shown and all(shape == (620, 1100, 3) for shape in shown)
    assert set(run.results) == {paths[0]}
    assert run.results[paths[0]][1].frame["frame_index"] == 1

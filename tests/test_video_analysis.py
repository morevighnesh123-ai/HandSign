import hashlib
import json
from fractions import Fraction
from unittest.mock import MagicMock, Mock

import av
import numpy as np
import pytest

from dataset.media import MediaError, OfflineFrame
from hand_tracking.detector import HandTrackingError
from recognition import video_analysis
from recognition.__main__ import main
from recognition.static_features import TWO_HAND_COLUMNS
from tests.pose_fixtures import digit_one, signing_b
from tests.test_dataset_preprocessing import video as write_vfr_video
from tests.test_hand_features import make_hand

CLASSES = ("1", "2", "3", "4", "5", "A", "B", "D")


@pytest.fixture
def video_file(tmp_path):
    path = tmp_path / "arbitrary filename.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(4):
            image = np.zeros((48, 64, 3), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
        container.mux(stream.encode())
    return path


@pytest.fixture
def model_files(tmp_path, monkeypatch):
    path = tmp_path / "test_model"
    path.mkdir()
    monkeypatch.setattr(video_analysis, "MODEL_PATH", path)

    def write(one_hand_label="1", two_hand_label="B", columns=TWO_HAND_COLUMNS):
        def leaf(label):
            return ["leaf", *(int(name == label) for name in CLASSES)]

        schema = {"version": 2, "classes": CLASSES, "hand_counts": (1, 2)}
        nodes = [
            ["branch", TWO_HAND_COLUMNS.index("hand1.present"), 0.5, 1, 2],
            leaf(one_hand_label),
            leaf(two_hand_label),
        ]
        payload = json.dumps(schema | {"trees": [nodes]}).encode("utf-8")
        (path / "model.json").write_bytes(payload)
        (path / "metadata.json").write_text(json.dumps(schema | {
            "feature_columns": columns,
            "model_sha256": hashlib.sha256(payload).hexdigest(),
        }), encoding="utf-8")

    write()
    return write


@pytest.fixture
def use_detector(monkeypatch):
    def use(detections):
        detector = Mock()
        detector.detect.side_effect = detections
        session = MagicMock()
        session.__enter__.return_value = detector
        factory = Mock(return_value=session)
        monkeypatch.setattr(video_analysis, "HandDetector", factory)
        return detector, session, factory

    return use


def test_mp4_runs_in_source_order_with_one_session_and_real_model(
    video_file, model_files, use_detector, monkeypatch, capsys,
):
    detector, session, factory = use_detector([(), (digit_one(),), signing_b()[::-1], ()])
    extractor = Mock(wraps=video_analysis.FeatureExtractor)
    monkeypatch.setattr(video_analysis, "FeatureExtractor", extractor)
    assert main(["analyze-video", str(video_file)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["video_path"] == str(video_file.resolve())
    assert result["complete"] is True
    assert result["duration_ms"] == 160
    assert result["duration_source"] == "last_frame_end"
    assert result["decoded_frames"] == result["processed_frames"] == 4
    assert result["frames_with_detected_hands"] == result["frames_without_detected_hands"] == 2
    assert result["predicted_frames"] == 2
    assert result["errors"] == []
    assert result["events"] == result["recognized_sequence"] == []
    rows = result["frames"]
    assert [row["frame_index"] for row in rows] == list(range(4))
    assert [row["timestamp_ms"] for row in rows] == [0, 40, 80, 120]
    assert [row["detected_hands"] for row in rows] == [0, 1, 2, 0]
    assert [row["predicted_label"] for row in rows] == [None, "1", "B", None]
    assert rows[1]["model_score"] == rows[2]["model_score"] == 1.0
    assert rows[0]["source_pts"] == 0 and rows[0]["timestamp_source"] == "media_pts"
    factory.assert_called_once_with(video_analysis.HAND_MODEL_PATH)
    extractor.assert_called_once_with()
    session.__exit__.assert_called_once()
    assert [call.kwargs["timestamp_ms"] for call in detector.detect.call_args_list] == [0, 40, 80, 120]


def test_incompatible_hand_count_abstains_without_a_runner_up(video_file, model_files, use_detector):
    model_files(one_hand_label="B", two_hand_label="1")
    left, right = make_hand(1, x=0.3), make_hand(2, x=0.65)
    use_detector([(left,), (left, right), (), ()])
    result = video_analysis.analyze_video(video_file)
    assert result.processed_frames == 4
    assert result.predicted_frames == 0
    assert result.errors == ()
    for frame, raw in zip(result.frames[:2], ("B", "1"), strict=True):
        assert frame.status == "incompatible_hand_count"
        assert frame.predicted_label is None
        assert (frame.raw_model_label, frame.model_score) == (raw, 1.0)


def test_vfr_preserves_source_pts_and_time_base(tmp_path, model_files, use_detector):
    path = tmp_path / "vfr.mkv"
    write_vfr_video(path)
    use_detector([()] * 4)
    result = video_analysis.analyze_video(path)
    assert result.complete
    assert [row.timestamp_ms for row in result.frames] == [0, 40, 115, 181]
    assert [row.source_pts for row in result.frames] == [0, 40, 115, 181]
    assert all(row.time_base == [1, 1000] for row in result.frames)
    assert result.duration_ms >= 181


def test_rejects_missing_directory_and_unsupported_source(tmp_path):
    with pytest.raises(FileNotFoundError, match="Video file not found"):
        video_analysis.analyze_video(tmp_path / "missing.mp4")
    with pytest.raises(FileNotFoundError, match="not a file"):
        video_analysis.analyze_video(tmp_path)
    image = tmp_path / "still.jpg"
    image.touch()
    with pytest.raises(ValueError, match="Unsupported video extension"):
        video_analysis.analyze_video(image)


@pytest.mark.parametrize("contents", [b"", b"invalid mp4"])
def test_unreadable_video_returns_structured_error_and_nonzero_exit(
    tmp_path, model_files, use_detector, contents, capsys,
):
    path = tmp_path / "unreadable.mp4"
    path.write_bytes(contents)
    detector, session, _ = use_detector([])
    assert main(["analyze-video", str(path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["complete"] is False and result["decoded_frames"] == 0
    assert result["duration_ms"] is None and result["frames"] == []
    assert result["errors"][0]["code"] == "corrupt_video"
    detector.detect.assert_not_called()
    session.__exit__.assert_called_once()


def test_reordered_model_features_are_rejected_before_inference(video_file, model_files, use_detector):
    model_files(columns=TWO_HAND_COLUMNS[::-1])
    _, _, factory = use_detector([])
    result = video_analysis.analyze_video(video_file)
    assert not result.complete
    assert result.errors[0].code == "model_load_error"
    assert "feature schema" in result.errors[0].message
    factory.assert_not_called()


def test_invalid_images_and_missing_geometry_are_counted_and_skipped(
    video_file, model_files, use_detector, monkeypatch,
):
    detector, _, _ = use_detector([(make_hand(),), (), (make_hand(),)])
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    frames = [
        OfflineFrame(None if index == 0 else image, index, 40 * index, 40 * index, Fraction(1, 1000), "media_pts")
        for index in range(4)
    ]
    monkeypatch.setattr(video_analysis, "frame_stream", lambda _: (frame for frame in frames))
    extractor = video_analysis.FeatureExtractor()
    valid = extractor.extract((digit_one(),), frame_width=64, frame_height=48, timestamp_ms=120)
    missing_geometry = extractor.extract((), frame_width=64, frame_height=48, timestamp_ms=120)
    monkeypatch.setattr(video_analysis, "FeatureExtractor", lambda: Mock(
        **{"extract.side_effect": [missing_geometry, valid]},
    ))
    result = video_analysis.analyze_video(video_file)
    assert result.complete and result.duration_source == "last_frame_start_lower_bound"
    assert result.duration_ms == 120
    assert result.decoded_frames == 4 and result.processed_frames == 2
    assert result.frames_with_detected_hands == 2 and result.frames_without_detected_hands == 1
    assert [row.status for row in result.frames] == ["invalid_frame", "unusable_features", "no_hands", "predicted"]
    assert result.frames[0].detected_hands is None and result.frames[1].predicted_label is None
    assert [(error.frame_index, error.fatal) for error in result.errors] == [(0, False), (1, False)]
    assert detector.detect.call_count == 3


@pytest.mark.parametrize("failure", ["decoder", "detector"])
def test_partial_report_and_cleanup_after_midstream_failure(
    video_file, model_files, use_detector, monkeypatch, failure,
):
    cleaned_up = []
    image = np.zeros((48, 64, 3), dtype=np.uint8)

    def frames(_path):
        try:
            yield OfflineFrame(image, 0, 0, 0, Fraction(1, 1000), "media_pts", 40)
            if failure == "decoder":
                raise MediaError("unusable_timestamps", "Missing PTS.")
            yield OfflineFrame(image, 1, 40, 40, Fraction(1, 1000), "media_pts", 80)
            pytest.fail("Analysis continued after a detector failure.")
        finally:
            cleaned_up.append(True)

    monkeypatch.setattr(video_analysis, "frame_stream", frames)
    _, session, _ = use_detector([(digit_one(),), HandTrackingError("Detector failed.")])
    result = video_analysis.analyze_video(video_file)
    assert not result.complete
    assert result.duration_ms is None and result.decoded_through_ms == (40 if failure == "decoder" else 80)
    assert result.decoded_frames == (1 if failure == "decoder" else 2)
    assert result.frames[0].predicted_label == "1"
    assert result.errors[0].code == ("unusable_timestamps" if failure == "decoder" else "detector_error")
    assert result.errors[0].fatal
    assert cleaned_up == [True]
    session.__exit__.assert_called_once()


def test_cli_reports_stable_prefix_when_video_analysis_is_incomplete(
    video_file, model_files, use_detector, monkeypatch, capsys,
):
    image = np.zeros((48, 64, 3), dtype=np.uint8)

    def frames(_path):
        for index in range(4):
            start = index * 40
            yield OfflineFrame(image, index, start, start, Fraction(1, 1000), "media_pts", start + 40)
        raise MediaError("corrupt_video", "Video ended unexpectedly.")

    monkeypatch.setattr(video_analysis, "frame_stream", frames)
    use_detector([(digit_one(),)] * 3 + [signing_b()])
    assert main(["analyze-video", str(video_file), "--min-support-ms", "100"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["complete"] and result["duration_ms"] is None
    assert len(result["frames"]) == 4 and result["decoded_through_ms"] == 160
    assert result["recognized_sequence"] == ["1"]
    assert result["events"][0]["end_ms"] == 120
    assert result["uncertain_intervals"] == [
        {"start_ms": 120, "end_ms": 160, "reasons": ["insufficient_stable_support"]},
    ]


def test_reports_decoder_header_and_final_progress(video_file, model_files, use_detector):
    use_detector([()] * 4)
    updates = []
    result = video_analysis.analyze_video(video_file, on_progress=updates.append)
    assert updates[0] == video_analysis.AnalysisProgress(0, 0, 4)
    assert updates[-1] == video_analysis.AnalysisProgress(4, 4, 4)
    assert result.processed_frames == 4


def test_cancellation_closes_the_decoder_and_detector(video_file, model_files, use_detector, monkeypatch):
    _, session, _ = use_detector([()])
    released = []

    def frames(_path, *, on_frame_count):
        on_frame_count(None)
        try:
            for index in range(4):
                yield OfflineFrame(np.zeros((48, 64, 3), dtype=np.uint8), index, index * 40,
                                   index * 40, Fraction(1, 1000), "media_pts")
        finally:
            released.append(True)

    monkeypatch.setattr(video_analysis, "frame_stream", frames)
    updates = []
    with pytest.raises(video_analysis.AnalysisCancelled):
        video_analysis.analyze_video(
            video_file, on_progress=updates.append, cancelled=lambda: bool(updates and updates[-1].decoded_frames),
        )
    assert updates[-1] == video_analysis.AnalysisProgress(1, 1, None)
    assert released == [True]
    session.__exit__.assert_called_once()

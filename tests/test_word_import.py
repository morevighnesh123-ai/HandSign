"""Verify public word intake and fitting with temporary data and numerical tracks."""

import json
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from io import StringIO
from zipfile import ZipFile

import numpy as np
import pytest

from dataset import word_import, word_review
from dataset.manifest import file_digest
from dataset.media import MediaError, OfflineFrame
from dataset.word_import import Sequence, import_words, load_entries, load_review, load_sequence, partition_videos, save_review
from dataset.word_sources import Annotation, WordVideo, include_annotations, public_videos, read_annotations, source_videos
from recognition.__main__ import main as recognition_cli
from recognition import word_training
from recognition.word_audit import compare_word_models
from recognition.word_recognition import MAX_WORD_DISTANCE, PHASE_WORD_PROFILE, TEMPORAL_WORD_PROFILE, WordDecision, WordModel
from recognition.word_training import train_online_words
from tests.test_word_recognition import make_model, take


def _record(root, name, label, *, split=None, signer=None, group=None, payload=None, source="public"):
    path = root / f"{name}.mp4"
    path.write_bytes(name.encode() if payload is None else payload)
    annotation = Annotation(path.name, label.lower(), label, split, signer, group)
    return WordVideo(annotation, source, "v1", "CC-BY-4.0", "https://example.com/source", path, file_digest(path))


def test_csv_exact_labels_zip_directory_and_original_provenance(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    raw = media / "a.mp4"
    raw.write_bytes(b"publisher clip")
    (media / "b.mp4").write_bytes(b"different clip")
    annotation = tmp_path / "labels.csv"
    annotation.write_text("video_id,label,split,signer_id,recording_group\n"
                          "a.mp4,ThankYou,test,p03,session-2\n"
                          "b.mp4,pleased,train,,\n", encoding="utf-8")
    cache = tmp_path / "cache"
    source = dict(source="fixture", release="2026", license="CC-BY-4.0",
                  source_url="https://example.com/source", annotations=read_annotations(annotation))
    one, = source_videos(cache, [media], **source)
    assert one.path == raw.resolve() and not cache.exists()
    assert one.annotation == Annotation("a.mp4", "ThankYou", "THANK YOU", "testing", "p03", "session-2")
    archive = tmp_path / "media.zip"
    with ZipFile(archive, "w") as bundle:
        for path in media.iterdir():
            bundle.write(path, path.name)
    original_hash = file_digest(archive)
    zipped, = source_videos(cache, [archive], **source)
    assert zipped.path.read_bytes() == raw.read_bytes() and zipped.archive_member == "a.mp4"
    assert zipped.sha256 == one.sha256 and zipped.sample_id == one.sample_id
    assert file_digest(archive) == original_hash
    assert list(cache.rglob("*.mp4")) == [zipped.path]
    annotation.write_text("video_id,label\n../a.mp4,HELLO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe video ID"):
        read_annotations(annotation)


def test_public_adapters_keep_include_splits_and_amrita_filename_groups(tmp_path):
    cache, indexes = tmp_path / "cache", tmp_path / "index"
    indexes.mkdir()
    (indexes / "label_map_include.json").write_text('{"hello": 1, "thankyou": 2, "goodmorning": 3}')
    paths = ["Greetings/48. Hello/one.MOV", "Greetings/55. Thank you/two.MOV", "Greetings/51. Good Morning/three.MOV"]
    for name, path in zip(("train", "val", "test"), paths, strict=True):
        (indexes / f"include_{name}.txt").write_text(path + "\n")
    assert include_annotations(cache, indexes=indexes)[paths[-1]].label == "OTHER"
    include = tmp_path / "greetings.zip"
    with ZipFile(include, "w") as bundle:
        for path in paths:
            bundle.writestr(path, path)
        bundle.writestr("Greetings/100. Pleased/example.MOV", "unrelated")
    amrita = tmp_path / "sign project"
    for folder, name in (("9.hello", "grouphello1.mp4"), ("24.help", "GroupHelp1.mov"), ("16.eat", "Eating.mp4")):
        path = amrita / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    clips = list(public_videos(cache, include=[include], amrita=[amrita], indexes=indexes, pilot=None))
    assert {(clip.annotation.label, clip.annotation.official_split) for clip in clips if clip.source == "include"} == {
        ("HELLO", "training"), ("THANK YOU", "validation"), ("OTHER", "testing")}
    grouped = [clip.annotation for clip in clips if clip.source == "amrita"]
    assert len(grouped) == 2 and {clip.label for clip in grouped} == {"HELLO", "HELP"}
    assert grouped[0].recording_group == grouped[1].recording_group and all(clip.signer_id is None for clip in grouped)


def test_split_respects_signers_recording_groups_and_global_payloads(tmp_path):
    videos = []
    for signer in ("s1", "s2", "s3", "s4"):
        for label in ("HELLO", "THANK YOU", "OTHER"):
            core = _record(tmp_path, f"{signer}-{label}-core", label, signer=signer, group=f"{signer}-session")
            extra = _record(tmp_path, f"{signer}-{label}-extra", label, group=f"{signer}-session")
            videos.extend((core, extra))
    training = _record(tmp_path, "dup_train", "HELLO", split="training", payload=b"same")
    testing = _record(tmp_path, "dup_test", "HELLO", split="testing", payload=b"same", source="second")
    first = _record(tmp_path, "conflicting_a", "HELLO", payload=b"conflict")
    second = _record(tmp_path, "conflicting_b", "SORRY", payload=b"conflict")
    videos.extend((training, testing, first, second))
    assigned = partition_videos(videos)
    assert assigned == partition_videos(reversed(videos))
    linked = defaultdict(set)
    for entry in assigned:
        if entry.video.annotation.recording_group:
            linked[entry.video.annotation.recording_group].add(entry.split)
    assert len(set.union(*linked.values())) == 3 and all(len(splits) == 1 for splits in linked.values())
    by_id = {entry.id: entry for entry in assigned}
    assert by_id[testing.sample_id].split == "testing" and by_id[training.sample_id].duplicate_of == testing.sample_id
    assert {by_id[video.sample_id].excluded for video in (first, second)} == {"conflicting_labels_for_hash"}


def test_import_reuses_video_detector_preserves_pts_and_saves_review(tmp_path, monkeypatch):
    frame_data = tuple(frame for frame in take("HELLO", two=True, gap=(800,)).frames if 520 <= frame.timestamp_ms < 1320)
    source = _record(tmp_path, "clip", "HELLO", split="training")
    broken = _record(tmp_path, "broken", "HELP", split="testing")
    model = tmp_path / "landmarker.task"
    model.write_bytes(b"fixture")
    original = source.path.read_bytes()
    image = np.zeros((48, 64, 3), dtype=np.uint8)

    def stream(path):
        for index, frame in enumerate(frame_data):
            yield OfflineFrame(image, index, frame.timestamp_ms - 520, frame.timestamp_ms, Fraction(1, 1000), "media_pts")
            if path == broken.path:
                raise MediaError("corrupt_video", "stopped after one frame")

    monkeypatch.setattr(word_import, "frame_stream", stream)
    instances = []

    class Detector:
        def __init__(self, path):
            assert path == model
            instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def detect(self, _image, *, timestamp_ms):
            return frame_data[timestamp_ms // 40].hands

    output = tmp_path / "prepared"
    summary = import_words([source, broken], output, hand_model=model, detector_factory=Detector)
    assert len(instances) == 2 and summary["initial_review_status"] == "pending"
    assert source.path.read_bytes() == original
    entry = next(entry for entry in load_entries(output) if entry.label == "HELLO")
    failed = next(entry for entry in load_entries(output) if entry.label == "HELP")
    sequence = load_sequence(output, entry)
    assert sequence.quality()["no_hand_frames"] == 1 and sequence.quality()["window_hand_count"] == 2
    row = json.loads((output / "sequences" / f"{entry.id}.json").read_text())
    assert row["presentation_clock"][:2] == [[520, [1, 1000]], [560, [1, 1000]]]
    assert load_review(output, entry) is None
    save_review(output, entry, "accepted", window=(40, 640))
    assert load_review(output, entry)["window_ms"] == [40, 640]
    save_review(output, failed, "rejected")
    assert load_review(output, failed)["decision"] == "rejected"
    assert load_review(output, entry)["decision"] == "accepted"
    withheld = word_review.audit_withheld_words(output)
    assert withheld["visual_assessment"] == "requires_human_review"
    assert withheld["by_legacy_reason"] == {"unusable_video": 1}
    assert withheld["samples"][0]["sample_id"] == failed.id
    with pytest.raises(ValueError, match="decode"):
        save_review(output, failed, "accepted")

    displayed = []
    monkeypatch.setattr(word_review.cv2, "namedWindow", lambda *_: None)
    monkeypatch.setattr(word_review.cv2, "destroyWindow", lambda *_: None)
    monkeypatch.setattr(word_review, "_review_entry", lambda root, entry, position: displayed.append(entry.id) or 1)
    word_review.review_words(output)
    assert displayed == []
    word_review.review_words(output, label="HELLO", revisit=True)
    assert displayed == [entry.id]
    word_review.review_words(output, withheld=True, revisit=True)
    assert displayed[-1] == failed.id
    reused = tmp_path / "reused"
    summary = import_words([source, broken], reused, hand_model=model, detector_factory=Detector, reuse=[output])
    assert summary["reused_sequences"] == 1 and len(instances) == 3
    assert load_sequence(reused, entry) == sequence
    assert load_review(output, entry)["decision"] == "accepted"
    assert load_review(reused, entry) is None


def test_online_fit_requires_review_by_default_and_uses_real_split_rules(tmp_path, monkeypatch, capsys):
    inputs, frames = [], {}
    for split in ("training", "validation", "testing"):
        for label, shape in (("HELLO", "hold"), ("THANK YOU", "move"), ("OTHER", "other")):
            for i in range(3 if split == "training" and label != "OTHER" else 1):
                source = _record(tmp_path, f"{split}-{label}-{i}", label, split=split)
                # The supplied clips start and end with visible hands. Only the
                # isolated-video window is valid in this fixture.
                active = [replace(frame, timestamp_ms=frame.timestamp_ms - 520)
                          for frame in take(label, shape=shape).frames if 520 <= frame.timestamp_ms < 1320]
                inputs.append(source)
                frames[source.path] = Sequence(640, 480, tuple(active))
    model = tmp_path / "landmarker.task"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(word_import, "_extract", lambda path, *_: (frames[path], []))
    prepared = tmp_path / "prepared"
    import_words(inputs, prepared, hand_model=model)
    output = tmp_path / "official-baseline"
    labels = ("HELLO", "THANK YOU")
    with pytest.raises(ValueError, match="Review clips"):
        train_online_words(prepared, output, labels)
    assert recognition_cli(["train-words", "--dataset", str(prepared), "--output", str(output), "--publisher-baseline",
                            "--labels", *labels]) == 0
    report = json.load(StringIO(capsys.readouterr().out))
    assert report["training_templates"] == {"HELLO": 3, "THANK YOU": 3}
    assert report["publisher_baseline"] and all(item["review_status"] == "pending" for item in report["template_sources"])
    assert report["testing"]["gesture_accuracy"] == 1 and report["testing"]["controls"]["OTHER"]["false_accepts"] == 0
    assert report["testing"]["per_word"]["HELLO"] == {"videos": 1, "correct": 1, "accuracy": 1}
    assert report["live_boundary_replay"]["testing"]["gesture_accuracy"] == 0
    assert set(WordModel.load(output).labels) == set(labels)
    assert not (prepared / "review").exists()
    original_hash = file_digest(output / "model.json")
    temporal_output = tmp_path / "temporal"
    temporal = train_online_words(prepared, temporal_output, labels, publisher_baseline=True,
                                  profile=TEMPORAL_WORD_PROFILE, compare_model=output)
    paired = temporal["paired_baseline"]
    assert paired["model_sha256"] == original_hash == file_digest(output / "model.json")
    assert [row["sample_id"] for row in paired["shared_testing_videos"]] == [
        row["take_id"] for row in paired["testing"]["trials"]
    ] == [row["take_id"] for row in temporal["testing"]["trials"]]
    assert temporal["testing"]["false_acceptance_rate"] == temporal["testing"]["false_rejection_rate"] == 0
    assert WordModel.load(temporal_output).profile == TEMPORAL_WORD_PROFILE
    phases_dir = tmp_path / "phases"
    phase = train_online_words(prepared, phases_dir, labels, publisher_baseline=True, profile=PHASE_WORD_PROFILE,
                               compare_model=temporal_output)
    train_ids = {entry.id for entry in load_entries(prepared) if entry.split == "training"}
    provenance = phase["template_sources"] + phase["control_sources"]
    assert len(provenance) == len(train_ids) == len({row["take_id"] for row in provenance})
    assert {row["take_id"] for row in provenance} == train_ids
    assert [c["label"] for c in phase["control_sources"]] == ["OTHER"]
    assert recognition_cli(["compare-words", "--dataset", str(prepared), "--models",
                            str(output), str(temporal_output), str(phases_dir)]) == 0
    comparison = json.load(StringIO(capsys.readouterr().out))
    assert len(comparison["held_out_video_sha256"]) == 3
    assert len(comparison["models"]) == 3
    for item in comparison["models"]:
        assert item["first_80_percent"]["fraction"] == 0.8
        assert item["first_80_percent"]["by_word"]["HELLO"]["checked"] == 1
        assert item["isolated"]["by_detected_hands"]["1"]["target_clips"] == 2
        assert item["isolated"]["known_held_out_groups"]["target_clips"] == 0
        assert item["live_replay"]["with_segment"] == 0
    altered = json.loads((phases_dir / "evaluation.json").read_text())
    altered["paired_baseline"]["shared_testing_videos"][0]["sha256"] = "0" * 64
    (phases_dir / "evaluation.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="hashes differ"):
        compare_word_models(prepared, [temporal_output, phases_dir])
    for entry in load_entries(prepared):
        save_review(prepared, entry, "accepted")
    curated = train_online_words(prepared, tmp_path / "curated", labels)
    assert not curated["publisher_baseline"]
    assert all(item["review_status"] == "accepted" for item in curated["template_sources"])
    rejected = next(entry for entry in load_entries(prepared) if entry.label == "OTHER" and entry.split == "testing")
    save_review(prepared, rejected, "rejected")
    with pytest.raises(ValueError, match="Missing testing word trials: OTHER"):
        train_online_words(prepared, tmp_path / "rejected-control", labels, publisher_baseline=True)


def test_online_calibration_keeps_distinct_supported_limits_when_validation_benefits(tmp_path, monkeypatch):
    candidate = WordModel(make_model().templates, MAX_WORD_DISTANCE)

    def prediction(label, distance):
        return (WordDecision(label, label, distance, None, None, "recognized"),)

    trials = [("hello", "HELLO", prediction("HELLO", 0.4)),
              ("thanks", "THANK YOU", prediction("THANK YOU", 0.9)),
              ("unknown", "OTHER", prediction("HELLO", 0.5))]
    monkeypatch.setattr(word_training, "_trials", lambda *_: trials)
    fitted, policy = word_training._calibrate_online(candidate, [])
    assert policy == "per_word_validation_limits"
    assert fitted.label_limits == {"HELLO": 0.4, "THANK YOU": 0.9}
    (tmp_path / "model.json").write_text(json.dumps(fitted.document()))
    loaded = WordModel.load(tmp_path)
    assert loaded.limit_for("HELLO") == 0.4 and loaded.limit_for("THANK YOU") == 0.9


def test_temporal_validation_cutoffs_include_unknowns_from_live_replay(monkeypatch):
    candidate = WordModel(make_model().templates, MAX_WORD_DISTANCE, profile=TEMPORAL_WORD_PROFILE)

    def prediction(label, distance):
        return (WordDecision(label, label, distance, None, None, "recognized"),)

    isolated = [("h1", "HELLO", prediction("HELLO", 0.2)),
                ("h2", "HELLO", prediction("HELLO", 0.5)),
                ("t1", "THANK YOU", prediction("THANK YOU", 0.6))]
    streaming = [("unknown", "OTHER", prediction("HELLO", 0.4))]
    monkeypatch.setattr(word_training, "_trials", lambda *_, stream=False: streaming if stream else isolated)
    fitted = word_training._calibrate_temporal(candidate, [])
    assert fitted.limit_for("HELLO") == 0.2
    assert fitted.limit_for("THANK YOU") == 0.6

    streaming[:] = [("exact", "OTHER", prediction("HELLO", 0.0))]
    fitted = word_training._calibrate_temporal(candidate, [])
    assert fitted.disabled_labels == {"HELLO"}


def test_phase_calibration_counts_validation_prefixes_and_replay_controls(monkeypatch):
    from recognition.word_training import Trial, _calibrate_phases
    from tests.test_word_recognition import clips

    clip, = clips(take("HELLO"))
    model = WordModel(tuple(replace(t, duration_ms=760) for t in make_model().templates), 1.6,
                      profile=PHASE_WORD_PROFILE)
    def trial(label, score):
        recording = replace(clip, frames=score)
        return Trial(str(score), label, (recording,), {"window_ms": (clip.start_ms, clip.end_ms)}, (recording,))

    votes = {20: "HELLO", 60: "HELLO", 51: "HELLO", 52: "HELLO",
             30: "THANK YOU", 70: "THANK YOU", 50: "THANK YOU"}
    def predict(window):
        label = votes[window.frames]
        return WordDecision(label, label, window.frames / 100, None, None, "recognized")
    monkeypatch.setattr(model, "predict", predict)
    validation = [trial("HELLO", 20), trial("HELLO", 60), trial("THANK YOU", 30), trial("THANK YOU", 70),
                  replace(trial("OTHER", 50), clips=())]
    calibrated = _calibrate_phases(model, validation, [trial("HELLO", 51), trial("HELLO", 52)])
    assert calibrated.label_limits == {"HELLO": 0.2, "THANK YOU": 0.3}


def test_phase_fit_rejects_known_group_crossing_even_if_publisher_assigned_splits(tmp_path):
    a = _record(tmp_path, "a", "HELLO", split="training", group="session-a")
    b = _record(tmp_path, "b", "HELLO", split="testing", group="session-a")
    entries = partition_videos([a, b])
    with pytest.raises(ValueError, match="recording group crosses"):
        word_training._check_word_groups(entries)

"""Test publisher selection, split safety and expanded Word Mode artifacts."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

import pytest

from dataset import word_emergency, word_import, word_pes
from dataset.acquisition import PublisherFile
from dataset.manifest import file_digest
from dataset.splitting import Fingerprint
from dataset.word_expansion import expanded_partition
from dataset.word_faces import load_faces
from dataset.word_import import Entry, Sequence, import_words, load_entries, load_review, load_sequence, save_review
from recognition.live_recognition import _LiveWords
from recognition.word_expanded_training import BASELINE, DATASET, FACE_CACHE, OUTPUT, _partitions
from recognition.word_recognition import WordModel
from tests.test_word_import import _record
from tests.test_word_recognition import take


def test_verified_publisher_download_is_atomic_and_refuses_existing_corruption(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"publisher data")
    spec = PublisherFile("verified.zip", "https://example.org/media", source.stat().st_size,
                         "sha256:" + file_digest(source))
    cache = tmp_path / "cache"
    monkeypatch.setattr(word_emergency, "_open", lambda _: BytesIO(b"short"))
    with pytest.raises(ValueError, match="Incomplete"):
        word_emergency.download_archive(cache, spec, download=True)
    assert list(cache.iterdir()) == []
    monkeypatch.setattr(word_emergency, "_open", lambda _: BytesIO(source.read_bytes()))
    path = word_emergency.download_archive(cache, spec, download=True)
    assert path.read_bytes() == source.read_bytes()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupt"):
        word_emergency.download_archive(cache, spec, download=True)
    assert path.read_bytes() == b"changed"


@pytest.mark.parametrize("kind,label", [("help", "HELP"), ("call", "OTHER")])
def test_emergency_original_takes_keep_participant_codes(tmp_path, kind, label):
    path = tmp_path / "archive.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{kind}_Raw/", b"")
        for number in range(1, 27):
            for code in ("01", "02"):
                archive.writestr(f"{kind}_Raw/{kind}_{number:03}_{code}.AVI", b"fixture")
    annotations = word_emergency.annotations(path, kind)
    assert {a.publisher_label for a in annotations.values()} == {kind}
    assert {a.label for a in annotations.values()} == {label}
    assert set(Counter(a.signer_id for a in annotations.values()).values()) == {2}
    assert all(a.official_split is None and a.recording_group == f"participant-{a.signer_id}" for a in annotations.values())
    with ZipFile(path, "a") as archive:
        archive.writestr(f"{kind}_Cropped/{kind}_001_01.AVI", b"cropped copy")
    with pytest.raises(ValueError, match="Unexpected member"):
        word_emergency.annotations(path, kind)


def test_pes_selection_excludes_tilt_variants_and_dictionary_reference():
    candidates = [f"Video_Dataset/Video_Dataset/{word}/WIN_20231103_13_22_{i:02}_Pro.mp4"
                  for word in ("Hello", "Thank you") for i in range(20)]
    variants = [p.replace(".mp4", "_left_tilt.mp4") for p in candidates]
    assert list(word_pes._selection(candidates + variants + ["Sample Videos/Hello.mp4"])) == candidates
    annotations = [word_pes._annotation(p) for p in candidates]
    assert len({a.recording_group for a in annotations}) == 1
    assert not any(a.signer_id or a.official_split for a in annotations)
    with pytest.raises(ValueError, match="Repeated"):
        word_pes._selection(candidates + [candidates[0]])


def test_expansion_uses_duplicate_aliases_to_keep_related_takes_out_of_development(tmp_path):
    train = _record(tmp_path, "train", "HELLO", group="train_session")
    same_group = _record(tmp_path, "related", "HELP", group="train_session")
    old_test = _record(tmp_path, "old_test", "HELLO", group="test_session", source="old")
    mirror = _record(tmp_path, "mirror", "HELLO", split="testing", source="new", payload=train.path.read_bytes())
    official_train = _record(tmp_path, "official", "SORRY", split="training", source="source_only")
    source_holdout = _record(tmp_path, "holdout", "SORRY", source="source_only")
    pinned = [Entry(train, "training", "recording_group"), Entry(same_group, "training", "recording_group"),
              Entry(old_test, "testing", "recording_group")]
    incoming = [mirror, official_train, source_holdout]
    result, details = expanded_partition(pinned, incoming, {}, seed=52, holdout_sources=["source_only"])
    assert result == expanded_partition(pinned[::-1], incoming[::-1], {}, seed=52,
                                        holdout_sources=["source_only"])[0]
    by_id = {e.id: e for e in result}
    assert by_id[train.sample_id].excluded == by_id[same_group.sample_id].excluded == "related_split_conflict"
    assert by_id[mirror.sample_id].split == by_id[old_test.sample_id].split == "testing"
    assert by_id[official_train.sample_id].split == "training" and by_id[source_holdout.sample_id].split == "testing"
    assert len(details["split_conflicts"]) == 1 and pinned[0].split == "training"


def test_near_matches_are_grouped_and_conflicting_exact_labels_are_withheld(tmp_path):
    a = _record(tmp_path, "base", "HELLO")
    b = _record(tmp_path, "close_render", "HELLO", source="incoming")
    c = _record(tmp_path, "conflicting", "HELP", source="incoming", payload=a.path.read_bytes())
    prior = [Entry(a, "testing", "publisher")]
    signatures = {v.sha256: Fingerprint((17, 23, 45, 55, 89), 1020) for v in (a, b)}
    entries, evidence = expanded_partition(prior, [b, c], signatures, seed=1)
    by_id = {e.id: e for e in entries}
    assert by_id[a.sample_id].excluded == by_id[c.sample_id].excluded == "conflicting_labels_for_hash"
    assert by_id[b.sample_id].split == "testing"
    assert len(evidence["near_duplicate_pairs"]) == 1


def test_expanded_cache_and_review_preserve_parent_and_refuse_moved_clip(tmp_path, monkeypatch):
    from dataset import word_expansion

    pinned = _record(tmp_path, "base", "HELLO", split="training")
    extra = _record(tmp_path, "new", "HELP", source="new_source")
    hand_model = tmp_path / "hand.task"
    hand_model.write_bytes(b"fixture")
    base, expanded = tmp_path / "base", tmp_path / "expanded"
    frame_set = take("HELLO").frames
    calls = []

    def fake_extract(path, *_):
        calls.append(path)
        return Sequence(640, 480, frame_set), [[f.timestamp_ms, [1, 1000]] for f in frame_set]

    monkeypatch.setattr(word_import, "_extract", fake_extract)
    monkeypatch.setattr(word_expansion, "_fingerprint_video", lambda _: None)
    import_words([pinned], base, hand_model=hand_model)
    entry, = load_entries(base)
    parent_digest = file_digest(base / "inventory.json")
    save_review(base, entry, "variant", reason="questionable_sign_variant")
    stats = import_words([extra], expanded, extend=base, hand_model=hand_model, holdout_sources=["new_source"])
    assert stats["reused_sequences"] == 1 and calls == [pinned.path, extra.path]
    assert file_digest(base / "inventory.json") == parent_digest
    assert load_review(expanded, entry) == load_review(base, entry)
    save_review(expanded, entry, "mislabelled", reason="incorrect_publisher_label")
    assert load_review(base, entry)["decision"] == "variant"
    assert load_review(expanded, entry)["label"] == "HELLO"
    path = expanded / "inventory.json"
    inventory = json.loads(path.read_bytes())
    row = next(row for row in inventory["entries"] if row["sample_id"] == extra.sample_id)
    assert row["split"] == "testing"
    row["split"] = "training"
    path.write_text(json.dumps(inventory))
    with pytest.raises(ValueError, match="source-holdout"):
        _partitions(expanded, base, True)


def test_installed_v5_matches_live_replay_and_loads_with_v4():
    if not (OUTPUT / "model.json").is_file():
        pytest.skip("Prepared public videos and the locally fitted v5 candidate are optional.")
    report = json.loads((OUTPUT / "evaluation.json").read_bytes())
    assert report["baseline_sha256"] == file_digest(BASELINE / "model.json")
    old, model = WordModel.load(BASELINE), WordModel.load(OUTPUT)
    assert set(old.labels) == set(model.labels) == {"HELLO", "THANK YOU", "HELP", "SORRY"}
    entries = {e.id: e for e in load_entries(DATASET) if not e.excluded}
    trial = next(row for row in report["live_boundary_replay"]["testing"]["trials"] if row["accepted_events"])
    entry = entries[trial["take_id"]]
    assert entry.split == "testing"
    seq = load_sequence(DATASET, entry)
    faces = load_faces(FACE_CACHE, entry, seq) if model.face_context is not None else {}
    live = _LiveWords(model, False)
    results = []
    for f in seq.frames:
        _, event, _, _ = live.update(f.timestamp_ms, f.hands, seq.height / seq.width, valid=f.valid,
                                     face=faces.get(f.timestamp_ms))
        if event:
            results.append(event.label)
    assert results == trial["accepted_events"]


def test_held_finish_recovers_real_development_help_without_early_or_control_events():
    if not all(p.is_file() for p in (OUTPUT / "model.json", DATASET / "inventory.json", FACE_CACHE / "summary.json")):
        pytest.skip("Prepared Emergency recordings and the fitted v5 model are optional.")
    model = WordModel.load(OUTPUT)
    recovered = 0
    for entry in load_entries(DATASET):
        if entry.excluded or entry.split != "validation" or entry.video.source != "emergency_isl":
            continue
        seq = load_sequence(DATASET, entry)
        anchors = load_faces(FACE_CACHE, entry, seq)
        start, end = seq.suggested_window()
        stream = _LiveWords(model, False, end_hold=True)
        events = []
        for f in seq.frames:
            _, event, _, _ = stream.update(f.timestamp_ms, f.hands, seq.height / seq.width,
                                          valid=f.valid, face=anchors[f.timestamp_ms])
            if event:
                events.append(event)
                assert f.timestamp_ms > start + (end - start) * .6
                assert entry.label == event.label == "HELP"
                assert stream._segmenter.boundary == "held_after_motion"
        assert len(events) <= 1
        recovered += bool(events)
    assert recovered > 0

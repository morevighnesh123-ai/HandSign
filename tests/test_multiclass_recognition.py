import csv
import hashlib
import json
from dataclasses import replace

import pytest

from dataset.exports import STATIC_COLUMNS, feature_row
from hand_features import FeatureExtractor
from recognition.classifier import StaticClassifier
from recognition.static_features import FEATURE_COLUMNS, TWO_HAND_COLUMNS, frame_features, read_feature_rows
from recognition.training import evaluate, load_static_dataset, train
from tests.test_hand_features import make_hand


def write_features(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "timestamp_ms", *STATIC_COLUMNS))
        writer.writerows(rows)


@pytest.fixture
def static_corpus(tmp_path):
    (tmp_path / "static").mkdir()
    (tmp_path / "manifests").mkdir()
    first = set(FEATURE_COLUMNS) | {"hand0.position.0", "hand0.position.1"}
    second = {column.replace("hand0.", "hand1.", 1) for column in first}
    rows, records = [], []
    for index, label in enumerate(("1", "2", "A", "D")):
        count = 1 if index < 2 else 2
        for signer in range(6):
            key = f"{label}-{signer}"
            digest = hashlib.sha256(key.encode()).hexdigest()
            geometry = 10 * index + signer / 10
            values = [
                geometry if column in first else
                geometry + 1 if count == 2 and (column in second or column.startswith("pair.")) else ""
                for column in STATIC_COLUMNS
            ]
            rows.append((key, 0, *values))
            records.append({
                "sample_id": key, "label": label, "status": "accepted", "kind": "static",
                "expected_hands": count, "selected_timestamp": {"timestamp_ms": 0}, "sha256": digest,
                "fingerprint": {"hashes": [digest[:16]], "duration_ms": 0},
                "signer_id": f"participant-{signer}", "signer_evidence": f"fixture-{signer}",
            })
    records.append({
        "sample_id": "motion", "status": "accepted", "kind": "dynamic", "label": "HELLO",
        "fingerprint": {"hashes": ["abcd"] * 5, "duration_ms": 160},
    })
    write_features(tmp_path / "static/features.csv", rows)
    return tmp_path, records


def write_provenance(directory, records, near_pairs=()):
    (directory / "manifests/samples.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
    )
    (directory / "manifests/splits.json").write_text(
        json.dumps({"near_duplicate_pairs": list(near_pairs)}), encoding="utf-8",
    )


def test_discovery_training_and_prediction_for_four_mixed_hand_classes(static_corpus):
    directory, records = static_corpus
    write_provenance(directory, records)
    data = load_static_dataset(directory)
    assert data.classes == ("1", "2", "A", "D")
    assert data.hand_counts == (1, 2)
    assert data.features.shape == (24, 282)
    assert data.features[:, -1].tolist() == [0] * 12 + [1] * 12
    output = directory / "model"
    report = train(data, output)
    assert report["signer_independent"] is True
    assert report["confusion_labels"] == list(data.classes)
    assert report["class_counts"] == dict.fromkeys(data.classes, 6)
    assert report["confusion_matrix"] == [[6 if i == j else 0 for j in range(4)] for i in range(4)]
    assert {item["support"] for item in report["per_class"].values()} == {6}
    assert report["group_count"] == 6
    assert len({group for fold in report["folds"] for group in fold["test_groups"]}) == 6
    model = StaticClassifier.load(output)
    assert model.classes == data.classes
    for expected, row in zip(data.labels, data.features, strict=True):
        prediction = model.predict(model.columns, row)
        assert prediction.label == expected
        assert list(prediction.probabilities) == list(data.classes)
        assert sum(prediction.probabilities.values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="columns or order"):
        model.predict(model.columns[::-1], data.features[0])
    with pytest.raises(ValueError, match="feature values"):
        model.predict(model.columns, data.features[0, :-1])
    invalid = data.features[0].copy()
    invalid[-2] = 1
    with pytest.raises(ValueError, match="presence"):
        model.predict(model.columns, invalid)


def test_select_vocabulary_and_report_missing_or_insufficient_classes(static_corpus):
    directory, records = static_corpus
    write_provenance(directory, records)
    assert load_static_dataset(directory, ("1", "2")).features.shape == (12, 136)
    assert load_static_dataset(directory, ("A", "D")).hand_counts == (2,)
    with pytest.raises(ValueError, match=r"HELLO \(0\)"):
        load_static_dataset(directory, ("B", "HELLO"))
    with pytest.raises(ValueError, match=r"1 \(6\)"):
        load_static_dataset(directory, ("1", "2"), min_samples_per_class=7)


def test_signers_and_duplicate_links_merge_through_a_rejected_record(static_corpus):
    directory, records = static_corpus
    records += [{"sample_id": "rejected", "status": "rejected", "signer_id": "participant-0",
                 "signer_evidence": "fixture-0"}]
    write_provenance(directory, records, [["rejected", "A-1"]])
    data = load_static_dataset(directory)
    groups = dict(zip(data.ids, data.groups, strict=True))
    assert groups["1-0"] == groups["A-1"] == groups["2-1"]
    report = evaluate(data)
    assert report["near_duplicate_pairs"] == 1
    assert report["group_count"] == 5
    assert sum("1-0" in fold["test_ids"] and "A-1" in fold["test_ids"] for fold in report["folds"]) == 1


def test_training_refuses_folds_where_a_class_cannot_be_held_out(static_corpus):
    directory, records = static_corpus
    for record in records:
        if record["label"] == "A":
            record.update(signer_id="participant-0", signer_evidence="fixture-0")
    write_provenance(directory, records)
    data = load_static_dataset(directory)
    assert evaluate(data)["status"] == "unavailable"
    output = directory / "model"
    with pytest.raises(ValueError, match="all classes"):
        train(data, output)
    assert not output.exists()


def test_signer_id_requires_metadata_evidence(static_corpus):
    directory, records = static_corpus
    records[0]["signer_evidence"] = None
    write_provenance(directory, records)
    with pytest.raises(ValueError, match="evidence reference"):
        load_static_dataset(directory)


def test_frame_and_csv_encoders_agree_when_hand_order_changes(tmp_path):
    rightmost = make_hand(1, x=0.7, bend="folded")
    leftmost = make_hand(2, x=0.25, bend="partial")
    frame = FeatureExtractor().extract(
        [rightmost, leftmost], frame_width=640, frame_height=480, timestamp_ms=0,
    )
    first, second = frame.hands
    same_frame = replace(frame, hands=(second, first))
    single = replace(frame, hands=(first,), relationship=None)
    path = tmp_path / "features.csv"
    write_features(path, [
        ("pair", 0, *feature_row(frame.hands, frame.relationship, dynamic=False)),
        ("single", 0, *feature_row((first, None), None, dynamic=False)),
    ])
    rows = read_feature_rows(path, (1, 2))
    assert rows["pair"][1] == frame_features(frame, (1, 2)) == frame_features(same_frame, (1, 2))
    assert rows["pair"][1][-1] == 1
    assert rows["single"][1] == frame_features(single, (1, 2))
    assert rows["single"][1][len(FEATURE_COLUMNS):] == (0.0,) * (len(TWO_HAND_COLUMNS) - len(FEATURE_COLUMNS))


def test_model_loader_keeps_legacy_compatibility(tmp_path):
    payload = b'{"version":1,"trees":[[[0,0.5,1,2],[0.75,0.25],[0,1]]]}'
    (tmp_path / "model.json").write_bytes(payload)
    (tmp_path / "metadata.json").write_text(json.dumps({
        "version": 1, "classes": ["1", "2"], "feature_columns": FEATURE_COLUMNS,
        "model_sha256": hashlib.sha256(payload).hexdigest(),
    }), encoding="utf-8")
    model = StaticClassifier.load(tmp_path)
    assert model.classes == ("1", "2")
    assert model.columns == FEATURE_COLUMNS
    assert model.predict(FEATURE_COLUMNS, [0] * len(FEATURE_COLUMNS)).label == "1"
    assert model.predict(FEATURE_COLUMNS, [1] * len(FEATURE_COLUMNS)).label == "2"

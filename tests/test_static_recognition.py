import csv
import json

import pytest

from dataset.exports import STATIC_COLUMNS
from hand_features import FeatureExtractor
from recognition.__main__ import main
from recognition.classifier import StaticDigitClassifier
from recognition.static_features import FEATURE_COLUMNS, frame_features, read_feature_rows, validate_features
from recognition.training import evaluate, load_dataset, train
from tests.test_hand_features import make_hand


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "data"
    (root / "static").mkdir(parents=True)
    (root / "manifests").mkdir()
    fingerprints = [
        0x0, 0x7, 0x3f, 0xffff0000ffff0000, 0xcccccccccccccccc,
        0xaaaaaaaaaaaaaaaa, 0x5555555555555555, 0xffffffffffffffff, 0xf0f0f0f0f0f0f0f0,
    ]
    rows, records = [], []
    for index, fingerprint in enumerate(fingerprints):
        sample = f"row-{index}"
        label = "1" if index < 5 else "2"
        rows.append((sample, 0, *(
            (index / 10 + int(label)) if column in FEATURE_COLUMNS else "" for column in STATIC_COLUMNS
        )))
        records.append({
            "sample_id": sample, "label": label, "kind": "static", "expected_hands": 1,
            "sha256": f"{index:064x}", "status": "accepted", "selected_timestamp": {"timestamp_ms": 0},
            "fingerprint": {"hashes": [f"{fingerprint:016x}"], "duration_ms": 0},
        })
    with (root / "static/features.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "timestamp_ms", *STATIC_COLUMNS))
        writer.writerows(rows)
    (root / "manifests/samples.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
    )
    (root / "manifests/splits.json").write_text(
        json.dumps({"near_duplicate_pairs": [["row-0", "row-1"], ["row-1", "row-2"]]}), encoding="utf-8",
    )
    return root


def test_dataset_loader_joins_labels_and_transitive_groups(corpus):
    data = load_dataset(corpus)
    assert data.features.shape == (9, 136)
    assert data.labels.tolist() == ["1"] * 5 + ["2"] * 4
    assert data.groups[:3].tolist() == ["row-0"] * 3
    report = evaluate(data)
    assert report["near_duplicate_pairs"] == 2
    assert report["group_count"] == 7
    assert report["signer_independent"] is False
    assert sum(row["test_samples"] for row in report["folds"]) == 9
    containing_group = [fold for fold in report["folds"] if "row-0" in fold["test_groups"]]
    assert len(containing_group) == 1
    assert {"row-0", "row-1", "row-2"} <= set(containing_group[0]["test_ids"])


def test_dataset_loader_rejects_stale_near_duplicate_report(corpus):
    (corpus / "manifests/splits.json").write_text('{"near_duplicate_pairs":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        load_dataset(corpus)


def test_dataset_loader_rejects_unrecognized_label(corpus):
    path = corpus / "manifests/samples.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"label": "1"', '"label": "9"', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="digit 1 or 2"):
        load_dataset(corpus)


@pytest.mark.parametrize("value", ["", "NaN", "inf", "1e100", "no number"])
def test_csv_rejects_missing_and_invalid_geometry(corpus, value):
    path = corpus / "static/features.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    rows[1][rows[0].index(FEATURE_COLUMNS[0])] = value
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(ValueError, match="feature value"):
        read_feature_rows(path)


def test_rejects_duplicate_training_feature_vectors(corpus):
    path = corpus / "static/features.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    rows[2][2:] = rows[1][2:]
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(ValueError, match="Duplicate model feature rows"):
        load_dataset(corpus)


def test_feature_csv_rejects_two_hand_rows(corpus):
    path = corpus / "static/features.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    rows[1][rows[0].index("hand1.handedness")] = "1"
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(ValueError, match="Expected a one-hand row"):
        read_feature_rows(path)


def test_prediction_validation_checks_count_order_and_missing_values():
    with pytest.raises(ValueError, match="Expected 136"):
        validate_features(FEATURE_COLUMNS, [0])
    with pytest.raises(ValueError, match="columns or order"):
        validate_features(FEATURE_COLUMNS[::-1], [0] * len(FEATURE_COLUMNS))
    with pytest.raises(ValueError, match="Missing feature"):
        validate_features(FEATURE_COLUMNS, [None] * len(FEATURE_COLUMNS))


def test_train_load_predict_and_reproduce(corpus, tmp_path, capsys):
    data = load_dataset(corpus)
    first, second = tmp_path / "model-a", tmp_path / "model-b"
    assert train(data, first) == train(data, second)
    assert {path.name: path.read_bytes() for path in first.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()
    }
    classifier = StaticDigitClassifier.load(first)
    for index, expected in ((0, "1"), (-1, "2")):
        prediction = classifier.predict(FEATURE_COLUMNS, data.features[index])
        assert prediction.label == expected
        assert sum(prediction.probabilities.values()) == pytest.approx(1)

    extractor = FeatureExtractor()
    frame = extractor.extract([make_hand()], frame_width=640, frame_height=480, timestamp_ms=0)
    assert classifier.predict_frame(frame) == classifier.predict(FEATURE_COLUMNS, frame_features(frame))
    empty = extractor.extract([], frame_width=640, frame_height=480, timestamp_ms=33)
    with pytest.raises(ValueError, match="exactly one usable hand"):
        classifier.predict_frame(empty)
    assert main(["predict", "--model", str(first), "--features", str(corpus / "static/features.csv"),
                 "--sample-id", "row-0"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "1"
    model_path = first / "model.json"
    model_path.write_bytes(model_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        StaticDigitClassifier.load(first)

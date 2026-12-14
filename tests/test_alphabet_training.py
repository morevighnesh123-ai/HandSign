import json

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from recognition import alphabet_training
from recognition.__main__ import main
from recognition.alphabet_data import CLASSES, PARTITIONS, ArchiveSample, FeaturePartition, RealSignData
from recognition.classifier import StaticClassifier
from recognition.live_models import LiveVocabulary, vocabulary_hand_counts
from recognition.live_recognition import ALPHABET_MODEL_PATH, load_alphabet_model
from recognition.sign_events import DYNAMIC_LETTERS, LiveSignStabilizer, SignEvent
from recognition.static_features import TWO_HAND_COLUMNS


@pytest.fixture
def feature_caches(tmp_path, monkeypatch):
    features_by_partition = {}
    calls = []
    cache = tmp_path / "features"
    for split_index, split in enumerate(PARTITIONS):
        labels = list(CLASSES) * 4 + ["A"]
        samples = tuple(
            ArchiveSample(f"{split.title()}/{label}/{row}.jpg", label, split.title(),
                          f"{split_index * len(labels) + row:064x}", 1, "NotReviewed")
            for row, label in enumerate(labels)
        )
        geometry = np.zeros((len(samples), len(TWO_HAND_COLUMNS)), dtype=np.float32)
        counts = np.zeros(len(samples), dtype=np.uint8)
        for row, label in enumerate(labels[:-1]):
            geometry[row, CLASSES.index(label)] = 1.0
            geometry[row, len(CLASSES)] = split_index
            counts[row] = 1 + row % 2
            geometry[row, -1] = counts[row] - 1
        statuses = np.asarray(["ok"] * (len(samples) - 1) + ["no_hand"])
        features_by_partition[split] = FeaturePartition(samples, geometry, counts, statuses)
        (cache / split).mkdir(parents=True)
        np.savez(cache / split / "features.npz", geometry=geometry, hands=counts, statuses=statuses)

    data = RealSignData("realsign-fixture", {split: batch.samples for split, batch in features_by_partition.items()},
                        {}, tmp_path / "Dataset.zip", "fixture-hash", {"dataset": "RealSign fixture"})
    monkeypatch.setattr(alphabet_training, "load_realsign", lambda *_: data)
    monkeypatch.setattr(alphabet_training, "extractor_identity", lambda _: {"schema": list(TWO_HAND_COLUMNS)})

    def load_partition(_, split, requested_cache, detector_model, workers):
        assert requested_cache == cache
        calls.append(split)
        return features_by_partition[split]

    monkeypatch.setattr(alphabet_training, "load_features", load_partition)
    return cache, features_by_partition, calls


def test_offline_alphabet_training_selects_on_validation_then_tests(feature_caches, tmp_path, monkeypatch, capsys):
    cache, batches, calls = feature_caches

    class CheckedForest(RandomForestClassifier):
        def fit(self, x, y):
            training = batches["training"]
            np.testing.assert_array_equal(x, training.geometry[training.usable])
            np.testing.assert_array_equal(y, np.searchsorted(CLASSES, training.labels[training.usable]))
            calls.append("fit")
            return super().fit(x, y)

    monkeypatch.setattr(alphabet_training, "RandomForestClassifier", CheckedForest)
    output = tmp_path / "static_alphabet_v1"
    assert main(["train-alphabet", "--output", str(output), "--cache", str(cache), "--workers", "1"]) == 0
    assert calls == ["training", "validation", *(["fit"] * len(alphabet_training.CANDIDATE_DEPTHS)), "testing"]
    captured = capsys.readouterr()
    report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert json.loads(captured.out) == report
    assert "Evaluating the held-out partition" in captured.err
    selection = report["model_selection"]
    assert selection["selected_max_depth"] == max(selection["candidates"], key=lambda row: row["macro_f1"])["max_depth"]
    assert report["validation"]["raw_score_diagnostics"]
    for split in ("validation", "testing"):
        evaluation = report[split]
        assert evaluation["confusion_labels"] == list(CLASSES)
        matrix = np.asarray(evaluation["confusion_matrix"])
        assert matrix.shape == (26, 26)
        assert matrix.sum() == 104
        assert matrix.trace() == evaluation["correct"]
        assert evaluation["coverage"]["status_counts"] == {"ok": 104, "no_hand": 1}
        assert evaluation["accuracy_all_images"] == evaluation["correct"] / 105
        assert evaluation["classification_report"]["J"]["support"] == 4

    model = StaticClassifier.load(output)
    assert model.classes == CLASSES and model.hand_counts == (1, 2)
    for row in batches["validation"].geometry[:2]:
        prediction = model.predict(model.columns, row)
        assert tuple(prediction.probabilities) == CLASSES
        assert prediction.probabilities[prediction.label] == max(prediction.probabilities.values())
        assert sum(prediction.probabilities.values()) == pytest.approx(1)

    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset_version"] == "realsign-fixture"
    assert metadata["samples_per_class"] == dict.fromkeys(CLASSES, 4)
    assert metadata["provisional_static_classes"] == ["J", "Z"]
    assert metadata["signer_independent"] is False


def test_existing_model_directory_is_protected_before_loading_inputs(tmp_path, monkeypatch):
    prior_model = tmp_path / "model.json"
    prior_model.write_bytes(b"existing model")
    monkeypatch.setattr(alphabet_training, "load_realsign", lambda *_: pytest.fail("Opened inputs for an existing model"))
    with pytest.raises(FileExistsError, match="Choose a new model directory"):
        alphabet_training.train_alphabet(output=tmp_path)
    assert prior_model.read_bytes() == b"existing model"


def test_inconsistent_cached_hand_count_is_rejected(feature_caches):
    _, partitions, _ = feature_caches
    validation = partitions["validation"]
    validation.geometry[0, -1] = 1
    with pytest.raises(ValueError, match="Invalid geometry or detected hand counts"):
        alphabet_training._usable_rows(validation, "validation")


def test_fitted_alphabet_model_covers_all_26_letters_and_jz_gating(tmp_path):
    from PySide6.QtWidgets import QApplication
    import os
    from video_processing.text_output import TextOutput

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qapp = QApplication.instance() or QApplication([])

    assert len(CLASSES) == 26
    assert "".join(CLASSES) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert DYNAMIC_LETTERS == frozenset({"J", "Z"})
    letters_map = vocabulary_hand_counts(LiveVocabulary.LETTERS, alphabet_ready=True)
    assert set(letters_map) | DYNAMIC_LETTERS == set(CLASSES)

    if not (ALPHABET_MODEL_PATH / "model.json").is_file():
        pytest.skip("Fitted alphabet artifact is optional.")
    model = load_alphabet_model(ALPHABET_MODEL_PATH)
    assert model is not None
    assert model.classes == CLASSES
    report = json.loads((ALPHABET_MODEL_PATH / "evaluation.json").read_text(encoding="utf-8"))
    assert report["testing"]["accuracy"] >= 0.90
    per_letter = report["testing"]["classification_report"]
    for letter in CLASSES:
        assert per_letter[letter]["support"] > 0
        assert per_letter[letter]["recall"] > 0.70

    # Verify all 24 static letters stabilize and append cleanly into TextOutput, while J/Z are gated off.
    from recognition.video_analysis import FramePrediction
    out = TextOutput()
    try:
        t_ms = 0
        emitted = []
        for letter in (c for c in CLASSES if c not in DYNAMIC_LETTERS):
            stabilizer = LiveSignStabilizer(hand_counts=letters_map)
            for step in range(4):
                frame_pred = FramePrediction(
                    step, t_ms + step * 150, None, None, "ms", None,
                    letters_map[letter][0], "predicted", letter, letter, 0.99, 0.90,
                )
                ev = stabilizer.update(frame_pred)
                if ev is not None:
                    emitted.append(ev.label)
            t_ms += 1_000
        for dyn in sorted(DYNAMIC_LETTERS):
            stabilizer = LiveSignStabilizer(hand_counts=letters_map)
            for step in range(4):
                frame_pred = FramePrediction(
                    step, t_ms + step * 150, None, None, "ms", None,
                    1, "requires_motion", dyn, dyn, 0.99, 0.90,
                )
                assert stabilizer.update(frame_pred) is None
            t_ms += 1_000
        out.append_letters(emitted)
        assert out.editor.toPlainText() == "".join(c for c in CLASSES if c not in DYNAMIC_LETTERS)
    finally:
        out.deleteLater()
        qapp.processEvents()

"""Load and run a data-only static Random Forest without pickle."""

import hashlib
import json
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import Sequence

import numpy as np

from hand_features import FrameFeatures
from recognition.prediction import Prediction
from recognition.static_features import feature_columns, frame_features, validate_features

DIGITS = ("1", "2")
LEGACY_MODEL_VERSION = 1
MODEL_VERSION = 2


@dataclass(frozen=True, slots=True)
class Branch:
    feature: int
    threshold: float
    left: int
    right: int


type Node = tuple[float, ...] | Branch
type Tree = tuple[Node, ...]


def _finite(value: object) -> bool:
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def _load_tree(nodes: object, version: int, class_count: int, feature_count: int) -> Tree:
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("Invalid forest tree.")
    parents = [0] * len(nodes)
    parsed = []
    for index, node in enumerate(nodes):
        if not isinstance(node, list):
            raise ValueError("Invalid forest node.")
        if version == LEGACY_MODEL_VERSION:
            tag = {2: "leaf", 4: "branch"}.get(len(node))
            values = node
        else:
            tag, *values = node or [None]
        if tag == "leaf" and len(values) == class_count:
            if not all(_finite(p) and 0 <= p <= 1 for p in values) or not isclose(sum(values), 1):
                raise ValueError("Invalid forest leaf probabilities.")
            parsed.append(tuple(values))
        elif tag == "branch" and len(values) == 4:
            feature, threshold, left, right = values
            if type(feature) is not int or not 0 <= feature < feature_count or not _finite(threshold):
                raise ValueError("Invalid forest branch feature or threshold.")
            for child in (left, right):
                if type(child) is not int or not index < child < len(nodes):
                    raise ValueError("Invalid forest child reference.")
                parents[child] += 1
            parsed.append(Branch(feature, threshold, left, right))
        else:
            raise ValueError("Invalid forest node tag or length.")
    if any(count != 1 for count in parents[1:]):
        raise ValueError("Forest tree contains a disconnected or shared node.")
    return tuple(parsed)


class StaticClassifier:
    """Predict a static label from the model's ordered hand geometry."""

    def __init__(self, trees: tuple[Tree, ...], classes: tuple[str, ...] = DIGITS,
                 hand_counts: tuple[int, ...] = (1,)) -> None:
        self._trees = trees
        self.classes = classes
        self.hand_counts = hand_counts
        self.columns = feature_columns(hand_counts)

    @classmethod
    def load(cls, directory: Path) -> "StaticClassifier":
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        version = metadata.get("version") if isinstance(metadata, dict) else None
        if type(version) is not int or version not in (LEGACY_MODEL_VERSION, MODEL_VERSION):
            raise ValueError("Unsupported static model metadata version.")
        labels = metadata.get("classes")
        if (not isinstance(labels, list) or len(labels) < 2
                or any(not isinstance(label, str) or not label or label != label.strip() for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Invalid static model labels.")
        if version == LEGACY_MODEL_VERSION and labels != list(DIGITS):
            raise ValueError("Legacy static models must use digit labels 1 and 2.")
        counts = [1] if version == LEGACY_MODEL_VERSION else metadata.get("hand_counts")
        if not isinstance(counts, list) or any(type(count) is not int for count in counts):
            raise ValueError("Invalid static model hand counts.")
        hand_counts = tuple(counts)
        columns = feature_columns(hand_counts)
        if metadata.get("feature_columns") != list(columns):
            raise ValueError("Model metadata does not match the static feature schema.")
        content = (directory / "model.json").read_bytes()
        if hashlib.sha256(content).hexdigest() != metadata.get("model_sha256"):
            raise ValueError("Model checksum does not match its metadata.")
        payload = json.loads(content)
        if (not isinstance(payload, dict) or type(payload.get("version")) is not int or payload["version"] != version
                or not isinstance(payload.get("trees"), list) or not payload["trees"]):
            raise ValueError("Invalid static forest.")
        if version == MODEL_VERSION and (payload.get("classes") != labels or payload.get("hand_counts") != counts):
            raise ValueError("Forest schema disagrees with model metadata.")
        trees = tuple(_load_tree(tree, version, len(labels), len(columns)) for tree in payload["trees"])
        return cls(trees, tuple(labels), hand_counts)

    def predict(self, columns: Sequence[str], values: Sequence[object]) -> Prediction:
        # sklearn’s tree inference converts the input to float32 before comparing thresholds.
        geometry = np.asarray(validate_features(columns, values, self.columns), dtype=np.float32)
        if self.hand_counts == (2,) and geometry[-1] != 1:
            raise ValueError("This static model requires two usable hands.")
        totals = [0.0] * len(self.classes)
        for tree in self._trees:
            node = tree[0]
            while isinstance(node, Branch):
                node = tree[node.left if float(geometry[node.feature]) <= node.threshold else node.right]
            for index, probability in enumerate(node):
                totals[index] += probability
        probabilities = dict(zip(self.classes, (total / len(self._trees) for total in totals), strict=True))
        return Prediction(max(probabilities, key=probabilities.__getitem__), probabilities)

    def predict_frame(self, frame: FrameFeatures) -> Prediction:
        return self.predict(self.columns, frame_features(frame, self.hand_counts))


StaticDigitClassifier = StaticClassifier

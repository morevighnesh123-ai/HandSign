"""Score a word by observed hand articulation and travel through its ordered phases."""

from math import log

import numpy as np


_PAIR = np.triu_indices(6, k=1)  # wrist and five fingertips


def _summary(points: np.ndarray) -> np.ndarray:
    thirds = np.array_split(points, 3)
    return np.vstack([*(np.median(part, axis=0) for part in thirds),
                      np.quantile(points, [0.1, 0.9], axis=0)])


def describe_phases(features: np.ndarray) -> np.ndarray:
    """Summarize only observed steps, in order, separately for each retained hand."""
    descriptors = []
    for track in features:
        visible = track[:, 0] == 1
        points = track[visible, 1:].reshape(-1, 10, 2)
        wrist = points[:, 0]
        palm = (np.linalg.norm(points[:, 2] - wrist, axis=1)
                + np.linalg.norm(points[:, 4] - points[:, 1], axis=1)) / 2
        # The input is already in clip-level palm units. Limit amplification of
        # foreshortened observations when normalizing the hand shape per frame.
        pose = (points - wrist[:, None]) / np.maximum(palm, 0.35)[:, None, None]
        tips = pose[:, (0, 5, 6, 7, 8, 9)]
        spans = np.linalg.norm(tips[:, _PAIR[0]] - tips[:, _PAIR[1]], axis=-1)
        center = np.median(wrist, axis=0)
        parts = ((0.5, _summary(pose[:, 1:].reshape(len(points), -1))),
                 (0.6, _summary(spans)), (0.15, _summary(wrist - center)),
                 (0.03, center), (0.15, np.array([visible.mean()])))
        # Each component contributes its mean absolute difference regardless of its width.
        descriptors.append(np.concatenate([weight * part.ravel() / part.size for weight, part in parts]))
    return np.stack(descriptors)


def phase_distance(observed: np.ndarray, reference: np.ndarray, duration_ms: int, reference_ms: int) -> float:
    error = np.abs(observed - reference).sum(axis=1).mean()
    if len(reference) == 2:
        error = min(error, np.abs(observed[::-1] - reference).sum(axis=1).mean())
    # Resampling alone gives a short prefix the same number of steps as a whole sign.
    # Preserve a continuous cost for missing time while allowing slower performances.
    return float(error + 0.45 * max(0.0, log(reference_ms / duration_ms)))

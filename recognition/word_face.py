"""Hand position in a roll-corrected face coordinate system, in outer-eye spans."""

from dataclasses import dataclass, replace
from math import inf, isfinite

import numpy as np

from hand_tracking.face import FaceAnchors
from hand_tracking.landmarks import TrackedHand
from recognition.word_phases import describe_phases, phase_distance
from recognition.word_recognition import MAX_WORD_DISTANCE, WordClip, WordDecision, rank_word


GREETINGS = ("HELLO", "THANK YOU")


def hand_face_position(hands: tuple[TrackedHand, ...], face: FaceAnchors | None, aspect: float) -> np.ndarray | None:
    if face is None or not hands:
        return None
    anchors = np.asarray((face.eye_a, face.eye_b, face.nose, face.mouth, face.chin)) * (1, aspect)
    across = anchors[1] - anchors[0]
    span = np.linalg.norm(across)
    if not np.isfinite(anchors).all() or span < 0.025:
        return None
    across = across / span
    if across[0] < 0:
        across = -across
    axes = np.array([across, (-across[1], across[0])])
    candidates = []
    for hand in hands:
        marks = hand.observation.landmarks
        xy = np.array([(marks[i].x, aspect * marks[i].y) for i in (0, 5, 9, 13, 17, 8, 12)])
        if not np.isfinite(xy).all():
            continue
        tip = xy[-2:].mean(axis=0)
        palm = xy[:5].mean(axis=0)
        tip_x, tip_y = axes @ (tip - anchors[2]) / span
        palm_x, palm_y = axes @ (palm - anchors[2]) / span
        nose, mouth, chin = np.linalg.norm(tip - anchors[2:], axis=1) / span
        candidates.append((nose, np.array([abs(tip_x), tip_y, abs(palm_x), palm_y, nose, mouth, chin])))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def face_descriptor(rows, start_ms: int, end_ms: int) -> np.ndarray | None:
    """Require paired observations throughout the hand window, including both ends."""
    window = [(ts, value) for ts, value in rows if start_ms <= ts <= end_ms]
    paired = [(ts, value) for ts, value in window if value is not None]
    if len(paired) < max(6, 0.65 * len(window)) or end_ms <= start_ms:
        return None
    times, values = zip(*paired, strict=True)
    phases = np.minimum(2, (np.asarray(times) - start_ms) * 3 // (end_ms - start_ms))
    if min(np.bincount(phases, minlength=3)) < 2:
        return None
    # Compress very distant rest positions. Use real observations within each time bin.
    data = np.arcsinh(np.asarray(values))
    thirds = [np.median(data[phases == index], axis=0) for index in range(3)]
    return np.vstack([*thirds, np.quantile(data, 0.10, axis=0), thirds[-1] - thirds[0]])


@dataclass
class FaceContext:
    """Supplement the two greetings using the original, ordered v3 reference windows."""

    references: tuple[np.ndarray | None, ...]
    limits: dict[str, float]

    def scores(self, phases, clip: WordClip, *, with_location: bool = True):
        joint, location = {}, {}
        observed = describe_phases(clip.features[:clip.hands])
        duration = clip.end_ms - clip.start_ms
        for (template, reference), face in zip(phases, self.references, strict=True):
            if face is None or clip.hands > template.hands:
                continue
            if clip.hands == template.hands:
                distance = phase_distance(observed, reference, duration, template.duration_ms)
            else:
                # One observed hand may match either real hand of a two-hand reference.
                distance = min(phase_distance(observed, track[None], duration, template.duration_ms)
                               for track in reference)
            label = template.label
            if with_location:
                spatial = float(np.abs(clip.face - face).mean())
                location[label] = min(location.get(label, inf), spatial)
                distance += 0.5 * spatial
            joint[label] = min(joint.get(label, inf), distance)
        return joint, location

    def resolve(self, phases, clip: WordClip, hand: WordDecision, *, with_location: bool = True) -> WordDecision:
        if hand.label is not None and hand.label not in GREETINGS:
            return hand
        joint, location = self.scores(phases, clip, with_location=with_location)
        combined = rank_word(joint, self.limits, -1.,
                             evidence="hands_and_face" if with_location else "hand_correspondence")
        spatial = rank_word(location, {}, inf)
        if combined.label in GREETINGS and (not with_location or combined.label == spatial.label):
            return combined
        if with_location and hand.label in GREETINGS and spatial.label in GREETINGS and hand.label != spatial.label:
            return replace(hand, label=None, reason="word_face_disagreement", evidence="face_veto")
        return hand

    def document(self):
        return {"version": 1, "limits": self.limits,
                "references": [value.tolist() if value is not None else None for value in self.references]}

    @classmethod
    def load(cls, document, phases):
        if document.get("version") != 1 or not phases or len(document["references"]) != len(phases):
            raise ValueError("Face references must align with a phase model's hand references.")
        refs = tuple(np.asarray(row, dtype=float) if row is not None else None for row in document["references"])
        limits = document["limits"]
        if (any(row is not None and (row.shape != (5, 7) or not np.isfinite(row).all()) for row in refs)
                or not limits.keys() <= set(GREETINGS)
                or any(not isfinite(v) or not 0 <= v <= MAX_WORD_DISTANCE for v in limits.values())):
            raise ValueError("Invalid greeting face descriptor or distance limit.")
        return cls(refs, dict(limits))

"""Check that the forest's top label has evidence in the observed hand shape."""

from math import dist, hypot, isfinite

from hand_features.geometry import FINGERTIP_IDS
from hand_features.models import FingerFeatures, FrameFeatures
from recognition.prediction import Prediction
from recognition.sign_events import STATIC_SIGN_HAND_COUNTS

# This margin supplements the existing temporal score floor. It is not calibrated.
MIN_VOTE_MARGIN = 0.12


def _straight(finger: FingerFeatures, *, reach: float = 0.88, angle: float = 140) -> bool:
    return (finger.reach_ratio is not None and finger.reach_ratio >= reach
            and all(value is not None and value >= angle for value in finger.angles_deg))


def _supported_shape(label: str, frame: FrameFeatures) -> bool:
    if label.isdigit():
        thumb, *fingers = frame.hands[0].fingers
        count = min(int(label), 4)
        if not all(_straight(finger) for finger in fingers[:count]) or any(
            _straight(finger, reach=0.95, angle=155) for finger in fingers[count:]
        ):
            return False
        thumb_extended = _straight(thumb, reach=0.97, angle=155)
        return (int(label) == 5) == thumb_extended if count == 4 else True

    # Use image-plane contact normalized by apparent palm length. Depth and
    # apparent contact are estimated from the landmarks, not physical contact.
    width, height = frame.frame_size
    aspect = height / width
    palms = []
    tips = []
    for hand in frame.hands:
        points = hand.source.observation.landmarks
        palms.append(hypot(points[9].x - points[0].x, (points[9].y - points[0].y) * aspect))
        tips.append(tuple((points[index].x, points[index].y * aspect) for index in FINGERTIP_IDS))
    palm = sum(palms) / len(palms)
    if palm <= 1e-9:
        return False
    fingers = [hand.fingers for hand in frame.hands]
    if label == "D":
        # The accepted D photos have two straight index fingers with the tips
        # close, and a curved-to-folded middle/ring/little group on each hand.
        return (
            all(_straight(hand[1]) and sum(not _straight(finger) for finger in hand[2:]) >= 2 for hand in fingers)
            and dist(tips[0][1], tips[1][1]) <= 0.50 * palm
        )
    if label == "A":
        return (
            all(_straight(hand[0], reach=0.86, angle=125)
                and sum((finger.reach_ratio or 0) <= 0.80 for finger in hand[1:]) >= 3 for hand in fingers)
            and dist(tips[0][0], tips[1][0]) <= palm
        )
    # B uses two near-touching hands with some finger curvature. At least one
    # curved index distinguishes the observed form from two flat open palms.
    return (
        all(sum((finger.reach_ratio or 0) >= 0.68 for finger in hand[1:]) >= 3 for hand in fingers)
        and any(any(angle is not None and angle < 150 for angle in hand[1].angles_deg) for hand in fingers)
        and min(dist(first, second) for first in tips[0] for second in tips[1]) <= 0.50 * palm
    )


def vote_margin(prediction: Prediction) -> float:
    label = prediction.label
    scores = prediction.probabilities
    return scores[label] - max((score for other, score in scores.items() if other != label), default=0.0)


def rejection_reason(frame: FrameFeatures, prediction: Prediction) -> tuple[str | None, float]:
    """Return the rejection status and the raw top-versus-runner-up margin."""
    label = prediction.label
    margin = vote_margin(prediction)
    if STATIC_SIGN_HAND_COUNTS.get(label) != len(frame.hands):
        return "incompatible_hand_count", margin
    if not _supported_shape(label, frame):
        return "unsupported_pose", margin
    if not isfinite(margin) or margin < MIN_VOTE_MARGIN:
        return "ambiguous_model_vote", margin
    return None, margin

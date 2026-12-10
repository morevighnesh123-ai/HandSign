"""Landmark geometry controls for tests. These are never used for training."""

from dataclasses import replace

from tests.test_hand_features import make_hand


def shaped_hand(*, straight: tuple[int, ...], **kwargs):
    hand = make_hand(**kwargs)
    points = list(hand.observation.landmarks)
    for finger in range(5):
        if finger in straight:
            continue
        base = 1 + 4 * finger
        pip = points[base + 1]
        mcp = points[base]
        points[base + 2] = replace(points[base + 2], x=pip.x, y=pip.y, z=pip.z + 0.025)
        points[base + 3] = replace(points[base + 3], x=mcp.x, y=mcp.y, z=mcp.z + 0.025)
    return replace(hand, observation=replace(hand.observation, landmarks=tuple(points)))


def digit_one():
    return shaped_hand(straight=(1,))


def signing_b():
    return (
        make_hand(1, x=0.36, rotation=90, bend="partial"),
        make_hand(2, x=0.60, rotation=-90),
    )


def signing_d():
    return (
        shaped_hand(straight=(1,), hand_id=1, x=0.36, rotation=90),
        shaped_hand(straight=(1,), hand_id=2, x=0.60, y=0.62, rotation=-90),
    )


def signing_a():
    return (
        shaped_hand(straight=(0,), hand_id=1, x=0.40, y=0.50),
        shaped_hand(straight=(0,), hand_id=2, x=0.56, y=0.372, rotation=180),
    )

"""Summarize technical observations from a replay for sample review."""

from collections import Counter
from math import hypot

# These only rank static frame suggestions. The existing quality checks use
# the configured hand count and the same per-hand feature validity as before.
_MAX_DRIFT = 0.025  # fraction of image width
_MAX_STEP_MS = 150
_MIN_STEADY_MS = 400


def _has_expected_hands(frame: dict, expected_hands: int) -> bool:
    tracks = frame["tracks"]
    return len(tracks) == expected_hands and all(track["usable"] for track in tracks)


def check_static(run: dict, frame_index: int, expected_hands: int) -> dict:
    if not 0 <= frame_index < len(run["frames"]):
        raise ValueError("Static frame index is outside the replay.")
    frame = run["frames"][frame_index]
    tracks = frame["tracks"]
    return {
        "frame_index": frame_index, "timestamp_ms": frame["timestamp_ms"],
        "detected_hands": len(tracks), "usable_hands": sum(track["usable"] for track in tracks),
        "expected_hands": expected_hands, "quality_target_met": _has_expected_hands(frame, expected_hands),
    }


def _steady(anchor: dict, current: dict, aspect: float) -> bool:
    before = {track["track_id"]: track["landmarks"] for track in anchor["tracks"]}
    after = {track["track_id"]: track["landmarks"] for track in current["tracks"]}
    return before.keys() == after.keys() and all(
        hypot(x2 - x1, (y2 - y1) * aspect) <= _MAX_DRIFT
        for track_id, points in before.items()
        for (_, x1, y1, _), (_, x2, y2, _) in zip(points, after[track_id], strict=True)
    )


def _suggest_frame(run: dict, expected_hands: int) -> dict | None:
    frames = run["frames"]
    width, height = run["frame_size"]
    times = [frame["timestamp_ms"] for frame in frames]
    eligible = []
    anchor = best_span = None
    for index, frame in enumerate(frames):
        if not _has_expected_hands(frame, expected_hands):
            anchor = None
            continue
        eligible.append(index)
        if anchor is None or times[index] - times[index - 1] > _MAX_STEP_MS or not _steady(
            frames[anchor], frame, height / width,
        ):
            anchor = index
        elapsed = times[index] - times[anchor]
        if elapsed >= _MIN_STEADY_MS and (best_span is None or elapsed > best_span[0]):
            best_span = elapsed, anchor, index
    if not eligible:
        return None
    if best_span is not None:
        _, first, last = best_span
        center = (times[first] + times[last]) / 2
        index = min(range(first, last + 1), key=lambda i: abs(times[i] - center))
        return check_static(run, index, expected_hands) | {
            "selection": "steady_span", "steady_start_ms": times[first], "steady_end_ms": times[last],
        }
    index = min(eligible, key=lambda i: abs(times[i] - times[-1] / 2))
    selection = "still_image" if frames[0]["timestamp_source"] == "still_image" else "nearest_clip_midpoint"
    return check_static(run, index, expected_hands) | {"selection": selection}


def summarize_replay(run: dict, expected_hands: int | None = None) -> dict:
    frames = run["frames"]
    detected = Counter(len(frame["tracks"]) for frame in frames)
    result = {
        "purpose": "technical_sample_inspection",
        "media_sha256": run["media_sha256"],
        "frame_size": run["frame_size"],
        "timestamp_source": frames[0]["timestamp_source"],
        "decoded_frames": len(frames),
        "empty_frames": sum(not frame["has_image"] for frame in frames),
        "last_timestamp_ms": frames[-1]["timestamp_ms"],
        "max_timestamp_step_ms": max(
            (after["timestamp_ms"] - before["timestamp_ms"] for before, after in zip(frames, frames[1:])),
            default=0,
        ),
        "detected_hand_counts": dict(sorted(detected.items())),
        "frames_with_usable_hands": sum(any(track["usable"] for track in frame["tracks"]) for frame in frames),
    }
    if expected_hands is not None:
        result["expected_hands"] = expected_hands
        result["matching_usable_frames"] = sum(_has_expected_hands(frame, expected_hands) for frame in frames)
        result["suggested_static_frame"] = _suggest_frame(run, expected_hands)
    return result

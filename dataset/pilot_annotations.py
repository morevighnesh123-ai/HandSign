"""Validate a dynamic sidecar and measure annotated active-hand evidence."""

import json
from hashlib import sha256
from pathlib import Path

from dataset.pilot_metadata import identifier, zoned_datetime

_REVIEW_STATES = ("draft", "approved", "needs_adjudication", "rejected")
_QUALITY_REASONS = (
    "occluded", "out_of_frame", "motion_blur", "decode_gap", "detector_miss", "role_uncertain",
)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON contains a duplicate field.")
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"JSON contains invalid number {value}.")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        result = json.load(stream, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")
    return result


def run_digest(payload: dict) -> str:
    content = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(content.encode("utf-8")).hexdigest()


def _record(value: object, field: str, keys: str) -> dict:
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"{field} must be an object with fields {keys}.")
    return value


def _entries(value: object, field: str, keys: str) -> list[dict]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array.")
    return [_record(entry, field, keys) for entry in value]


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} needs nonempty text.")
    return value


def _span(entry: dict, limits: tuple[int, int], field: str) -> tuple[int, int]:
    start, end = entry["start_ms"], entry["end_ms"]
    if type(start) is not int or type(end) is not int or not limits[0] <= start < end <= limits[1]:
        raise ValueError(f"{field} needs an increasing integer millisecond interval within {limits}.")
    return start, end


def _hand_ids(value: object, declared: set[str], field: str) -> set[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or item not in declared for item in value):
        raise ValueError(f"{field} must be an array of declared hand IDs.")
    if len(set(value)) != len(value):
        raise ValueError(f"{field} has duplicate hand IDs.")
    return set(value)


def _check_review(review: object) -> str:
    review = _record(review, "review", "state annotator_id reviewer_id reviewed_at evidence_ref notes")
    state = review["state"]
    if state not in _REVIEW_STATES:
        raise ValueError("Invalid annotation review state.")
    annotator = identifier(review["annotator_id"], "annotator_id")
    if state != "draft" or review["reviewer_id"] is not None:
        reviewer = identifier(review["reviewer_id"], "reviewer_id")
        if state == "approved" and reviewer == annotator:
            raise ValueError("Approval requires a second reviewer.")
        zoned_datetime(review["reviewed_at"], "reviewed_at")
        identifier(review["evidence_ref"], "review evidence_ref")
    elif review["reviewed_at"] is not None or review["evidence_ref"] is not None:
        raise ValueError("Review date and evidence require a reviewer.")
    if state in {"needs_adjudication", "rejected"} or review["notes"] is not None:
        _text(review["notes"], "review notes")
    return state


def validate_annotation(annotation: dict, take: dict, run: dict) -> dict:
    """Check a completed working sidecar and return its technical coverage report."""
    _record(annotation, "annotation", (
        "schema_version annotation_id revision sample_id video_id take_id media_sha256 time_basis "
        "frame_provenance_ref label_id source_gloss variant_id variant_notes annotation_source signing_interval "
        "distinguishing_spans hands role_spans quality_spans detector_run_ref track_bindings review"
    ))
    if type(annotation["schema_version"]) is not int or annotation["schema_version"] != 1:
        raise ValueError("Unsupported annotation schema_version.")
    if type(annotation["revision"]) is not int or annotation["revision"] < 1:
        raise ValueError("Annotation revision must be a positive integer.")
    if identifier(annotation["annotation_id"], "annotation_id") != take["annotation_ref"]:
        raise ValueError("Annotation ID must match the take's annotation_ref.")
    expected = {field: take[field] for field in ("sample_id", "video_id", "take_id", "media_sha256", "label_id", "variant_id")}
    expected.update(detector_run_ref=run["detector_run_ref"], frame_provenance_ref=run["frame_provenance_ref"],
                    time_basis="video_pts_relative_ms")
    for field, value in expected.items():
        if annotation[field] != value:
            raise ValueError(f"Annotation {field} does not match the take or replay.")
    _text(annotation["source_gloss"], "source_gloss")
    if annotation["variant_notes"] is not None:
        _text(annotation["variant_notes"], "variant_notes")
    source = _record(annotation["annotation_source"], "annotation_source", "kind reference")
    if source["kind"] not in ("human_video_review", "publisher_annotation"):
        raise ValueError("Invalid annotation source kind.")
    if source["kind"] == "human_video_review":
        identifier(source["reference"], "annotation source reference")
    else:
        _text(source["reference"], "annotation source reference")
    state = _check_review(annotation["review"])
    if state != take["review_status"]:
        raise ValueError("Annotation and selected take review states disagree.")

    frames = run["frames"]
    if not take["video_id"] or not frames or frames[0]["timestamp_source"] != "media_pts":
        raise ValueError("Dynamic annotation requires a decoded video with source PTS.")
    terminal = frames[-1]["end_timestamp_ms"] or frames[-1]["timestamp_ms"]
    signing = _span(_record(annotation["signing_interval"], "signing_interval", "start_ms end_ms"),
                    (0, terminal), "signing interval")
    timestamps = {frame["timestamp_ms"] for frame in frames}
    if signing[0] not in timestamps or signing[1] not in timestamps | {terminal}:
        raise ValueError("Signing boundaries must match frame PTS or the verified final frame end.")

    cues = _entries(annotation["distinguishing_spans"], "distinguishing_spans", "start_ms end_ms cue")
    for cue in cues:
        _span(cue, signing, "Distinguishing span")
        _text(cue["cue"], "distinguishing cue")
    hands = _entries(annotation["hands"], "hands", "hand_id anatomical_side")
    declared, known_sides = set(), set()
    if len(hands) > 2:
        raise ValueError("The pilot supports at most two anatomical hands for one signer.")
    for hand in hands:
        hand_id = identifier(hand["hand_id"], "hand_id")
        side = hand["anatomical_side"]
        if hand_id in declared or side not in ("left", "right", "unknown") or side in known_sides:
            raise ValueError("Hands need unique IDs and valid anatomical sides.")
        declared.add(hand_id)
        if side != "unknown":
            known_sides.add(side)
    roles = _entries(annotation["role_spans"], "role_spans", "start_ms end_ms active_hand_ids resting_hand_ids")
    cursor = signing[0]
    complete_roles = True
    for role in roles:
        start, end = _span(role, signing, "Role span")
        active = _hand_ids(role["active_hand_ids"], declared, "active_hand_ids")
        resting = _hand_ids(role["resting_hand_ids"], declared, "resting_hand_ids")
        if start < cursor or active & resting:
            raise ValueError("Role spans must be ordered and hand roles disjoint.")
        complete_roles &= start == cursor and bool(active)
        cursor = end
    complete_roles &= cursor == signing[1]
    if state == "approved" and (not complete_roles or not cues):
        raise ValueError("Approved annotations need complete role spans and distinguishing cues.")

    quality = _entries(annotation["quality_spans"], "quality_spans", "start_ms end_ms hand_id reason notes")
    for issue in quality:
        _span(issue, (0, terminal), "Quality span")
        if issue["hand_id"] is not None:
            _hand_ids([issue["hand_id"]], declared, "quality span hand_id")
        if issue["reason"] not in _QUALITY_REASONS:
            raise ValueError("Unknown quality span reason.")
        if issue["notes"] is not None:
            _text(issue["notes"], "quality span notes")

    bindings = _entries(annotation["track_bindings"], "track_bindings", "start_ms end_ms hand_id track_id")
    observed_tracks = {}
    for frame in frames:
        for track in frame["tracks"]:
            observed_tracks.setdefault(track["track_id"], []).append(frame["timestamp_ms"])
    for index, binding in enumerate(bindings):
        start, end = _span(binding, signing, "Track binding")
        _hand_ids([binding["hand_id"]], declared, "track binding hand_id")
        track_id = binding["track_id"]
        if type(track_id) is not int or not any(start <= time < end for time in observed_tracks.get(track_id, ())):
            raise ValueError("Track binding must reference a track observed during its span in this replay.")
        for earlier in bindings[:index]:
            same_hand = earlier["hand_id"] == binding["hand_id"]
            same_track = earlier["track_id"] == track_id
            if (same_hand or same_track) and start < earlier["end_ms"] and earlier["start_ms"] < end:
                raise ValueError("Overlapping track bindings must be one-to-one.")
    result = _measure(frames, signing, roles, quality, bindings, cues)
    result["quality_target_met"] &= complete_roles
    return result | {"annotation_review_state": state, "complete_roles": complete_roles}


def _contains(span: dict, time: int) -> bool:
    return span["start_ms"] <= time < span["end_ms"]


def _uncovered(start: int, end: int, covered: list[tuple[int, int]]) -> tuple[int, int]:
    cursor = start
    total = longest = 0
    for left, right in covered:
        left, right = max(left, start), min(right, end)
        if right > left:
            gap = max(0, left - cursor)
            total += gap
            longest = max(longest, gap)
            cursor = max(cursor, right)
    tail = end - cursor
    return total + tail, max(longest, tail)


def _measure(
    frames: list[dict], signing: tuple[int, int], roles: list[dict], quality: list[dict],
    bindings: list[dict], cues: list[dict],
) -> dict:
    start, end = signing
    covered, usable_times, missed_two_hand = [], [], []
    count = excluded = unresolved = usable_with_extra = 0
    for index, frame in enumerate(frames):
        time = frame["timestamp_ms"]
        if not start <= time < end:
            continue
        count += 1
        role = next((span for span in roles if _contains(span, time)), None)
        active = set(role["active_hand_ids"]) if role else set()
        if not active:
            unresolved += 1
            continue
        active_tracks = {span["hand_id"]: span["track_id"] for span in bindings if _contains(span, time)}
        reliable = {track["track_id"] for track in frame["tracks"] if track["usable"]}
        relevant_issues = [span for span in quality if span["hand_id"] is None or span["hand_id"] in active]
        marked = any(_contains(span, time) for span in relevant_issues)
        excluded += int(marked)
        if marked or not all(active_tracks.get(hand) in reliable for hand in active):
            if len(active) == 2:
                missed_two_hand.append(time)
            continue
        usable_times.append(time)
        usable_with_extra += int(len(frame["tracks"]) > len(active))

        # Count only declared PTS support, stopping at later frames or role,
        # binding, or quality boundaries. An absent duration adds no time.
        frame_end = frame["end_timestamp_ms"] or time
        next_time = frames[index + 1]["timestamp_ms"] if index + 1 < len(frames) else end
        matching = (span for span in bindings if span["hand_id"] in active and _contains(span, time))
        until = min(frame_end, next_time, role["end_ms"], end, *(span["end_ms"] for span in matching))
        next_issue = min((span["start_ms"] for span in relevant_issues if time < span["start_ms"]), default=end)
        until = min(until, next_issue)
        if until > time:
            covered.append((time, until))
    uncovered, _ = _uncovered(start, end, covered)
    cue_results = []
    for cue in cues:
        _, gap = _uncovered(cue["start_ms"], cue["end_ms"], covered)
        cue_results.append({
            **cue,
            "longest_uncovered_ms": gap,
            "usable_frames": sum(_contains(cue, time) for time in usable_times),
            "missed_two_active_hand_frames": sum(_contains(cue, time) for time in missed_two_hand),
        })
    coverage = len(usable_times) / count
    return {
        "signing_frames": count, "usable_active_frames": len(usable_times), "active_frame_coverage": coverage,
        "usable_with_additional_detections": usable_with_extra, "quality_excluded_frames": excluded,
        "unresolved_role_frames": unresolved, "uncovered_signing_ms": uncovered, "distinguishing": cue_results,
        "quality_target_met": coverage >= 0.90 and unresolved == 0 and bool(cue_results) and all(
            cue["longest_uncovered_ms"] <= 150 and cue["usable_frames"] > 0
            and cue["missed_two_active_hand_frames"] == 0 for cue in cue_results
        ),
    }

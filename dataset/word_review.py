"""Review original word videos and their cached landmarks side by side."""

from collections import Counter
from contextlib import suppress
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from dataset.manifest import file_digest
from dataset.media import MediaError
from dataset.word_import import Entry, Sequence, load_entries, load_review, load_sequence, save_review
from hand_tracking.visualization import draw_hands
from recognition.validation_preview import FrameCursor
from recognition.word_recognition import TEMPORAL_WORD_PROFILE


_TITLE = "HandSign - Review Online Word Signs"
_SIZE = (530, 360)
_DECISIONS = {ord("a"): ("accepted", None), ord("x"): ("rejected", "poor_quality"),
              ord("k"): ("rejected", "incomplete_sign"), ord("l"): ("mislabelled", "incorrect_publisher_label"),
              ord("v"): ("variant", "questionable_sign_variant")}
_REASONS = {
    "usable": "encodable",
    "fragmented_tracks": "fragmented hand IDs",
    "tracking_gap": "long tracking gap",
    "unstable_track": "unstable hand track",
    "short_observation": "short hand observation",
    "low_hand_coverage": "low hand coverage",
    "insufficient_track_overlap": "low resampled track coverage",
    "no_hand_tracks": "no hands tracked",
    "long_window": "window too long",
    "unusable_video": "invalid or unreadable video",
}


def _priority(entry: Entry) -> tuple[int, int, str, str]:
    split_order = {"training": 0, "validation": 1, "testing": 2}
    label_order = {"HELLO": 0, "THANK YOU": 1, "HELP": 2, "SORRY": 3}
    return split_order.get(entry.split, 3), label_order.get(entry.label, 4), entry.video.source, entry.id


def _technical_status(sequence: Sequence, window: tuple[int, int] | None) -> str:
    legacy = _REASONS[sequence.assess(window).reason]
    temporal = _REASONS[sequence.assess(window, profile=TEMPORAL_WORD_PROFILE).reason]
    return f"Original: {legacy}  |  Candidate: {temporal}"


def audit_withheld_words(root: Path) -> dict:
    """Prioritize clips withheld by the original encoder and expose the evidence."""
    rows = []
    entries = sorted((entry for entry in load_entries(root) if not entry.excluded), key=_priority)
    for entry in entries:
        sequence = load_sequence(root, entry)
        window = sequence.suggested_window()
        legacy = sequence.assess(window)
        if legacy.clip is not None:
            continue
        updated = sequence.assess(window, profile=TEMPORAL_WORD_PROFILE)
        times = [frame.timestamp_ms for frame in sequence.frames if frame.valid and frame.hands]
        review = load_review(root, entry)
        rows.append({
            "priority": len(rows) + 1, "sample_id": entry.id, "sha256": entry.video.sha256,
            "source": entry.video.source, "original_video_id": entry.video.annotation.video_id,
            "label": entry.label, "split": entry.split, "legacy_reason": legacy.reason, "candidate_reason": updated.reason,
            "review_status": review["decision"] if review else "pending",
            "frames": len(sequence.frames), "tracked_frames": len(times),
            "longest_observation_gap_ms": max((right - left for left, right in zip(times, times[1:])), default=None),
            "first_last_hand_ms": window, "decode_error": sequence.error,
        })
    return {
        "review_checks": ["Verify the visual form against the publisher label",
                          "Check sign completeness and mark the true start and end",
                          "Check camera angle and occlusion against the landmark replay"],
        "visual_assessment": "requires_human_review",
        "withheld": len(rows), "by_legacy_reason": dict(Counter(row["legacy_reason"] for row in rows)),
        "by_candidate_reason": dict(Counter(row["candidate_reason"] for row in rows)),
        "samples": rows,
    }


def _preview(pixels, sequence, hands):
    panels = np.zeros((_SIZE[1], 2 * _SIZE[0], 3), dtype=np.uint8)
    if pixels is not None or sequence.width > 0 and sequence.height > 0:
        width, height = (pixels.shape[1], pixels.shape[0]) if pixels is not None else (sequence.width, sequence.height)
        scale = min(_SIZE[0] / width, _SIZE[1] / height)
        width, height = max(1, round(scale * width)), max(1, round(scale * height))
        x, y = (_SIZE[0] - width) // 2, (_SIZE[1] - height) // 2
        if pixels is not None:
            panels[y:y + height, x:x + width] = cv2.resize(pixels, (width, height))
        # Keep the skeleton in the source video's coordinate system.
        landmark_panel = np.zeros((height, width, 3), dtype=np.uint8)
        draw_hands(landmark_panel, hands)
        x += _SIZE[0]
        panels[y:y + height, x:x + width] = landmark_panel
    return panels


def _show(entry, position, sequence, source_frame, window, message, playing):
    frame = sequence.frames[source_frame.index] if source_frame and source_frame.index < len(sequence.frames) else None
    hands = frame.hands if frame and frame.timestamp_ms == source_frame.timestamp_ms else ()
    pixels = source_frame.bgr if source_frame else None
    timestamp = source_frame.timestamp_ms if source_frame else 0
    image = np.full((542, 2 * _SIZE[0], 3), 28, dtype=np.uint8)
    image[64:64 + _SIZE[1]] = _preview(pixels, sequence, hands)
    lines = (
        (f"{entry.video.annotation.publisher_label} -> {entry.label}  |  {position}  |  {entry.video.source}  |  {entry.split}", 18, 28),
        (entry.video.annotation.video_id[:115], 18, 52),
        ("Original video", 18, 446),
        ("Cached hand landmarks", _SIZE[0] + 18, 446),
        (f"{timestamp / 1000:.2f}s   |   In/Out {window[0] / 1000:.2f}s - {window[1] / 1000:.2f}s"
         f"   |   {len(hands)} hands   |   {'Playing' if playing else 'Paused'}", 18, 468),
        (message[:124], 18, 490),
        ("Space play/pause   Left/Right step   I/O mark bounds   N/P browse   Esc exit", 18, 512),
        ("A accept   X poor quality   K incomplete   L incorrect label   V questionable variant", 18, 534),
    )
    for line, x, y in lines:
        cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (223, 237, 244), 1, cv2.LINE_AA)
    cv2.imshow(_TITLE, image)


def _review_entry(root: Path, entry: Entry, position: str) -> int:
    if file_digest(entry.video.path) != entry.video.sha256:
        raise ValueError(f"Source video changed after import: {entry.video.path}.")
    sequence = load_sequence(root, entry)
    duration = sequence.frames[-1].timestamp_ms if sequence.frames else 0
    review = load_review(root, entry)
    suggested = sequence.suggested_window()
    window = list((review or {}).get("window_ms") or
                  (suggested if suggested and suggested[0] < suggested[1] else (0, duration)))
    stats = sequence.quality()
    tracked = stats["one_hand_frames"] + stats["two_hand_frames"]
    quality = f"Hands {tracked}/{stats['frames']}  |  {_technical_status(sequence, tuple(window))}"
    message = f"{review.get('reason', review['decision']).replace('_', ' ').title()}. {quality}" if review else quality
    cursor = None
    start = None
    try:
        try:
            cursor = FrameCursor(entry.video.path)
        except MediaError as error:
            message = f"Preview unavailable ({error.reason}). X to reject or N to skip."
        while True:
            try:
                if cursor and start is not None:
                    now = (monotonic() - start) * 1000
                    next_frame = cursor.following()
                    while next_frame is not None and next_frame.timestamp_ms <= now:
                        cursor.move(next_frame.index)
                        next_frame = cursor.following()
                    if next_frame is None:
                        start = None
            except MediaError as error:
                start = None
                message = f"Preview ended early ({error.reason}). X to reject or N to skip."
            _show(entry, position, sequence, cursor.current if cursor else None, window, message, start is not None)
            key = cv2.waitKeyEx(20)
            if key == 27 or cv2.getWindowProperty(_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key in (ord("n"), ord("p")):
                return 1 if key == ord("n") else -1
            if key in _DECISIONS:
                try:
                    decision, reason = _DECISIONS[key]
                    save_review(root, entry, decision, window=tuple(window), reason=reason)
                except ValueError as error:
                    message = str(error)
                else:
                    return 1
            if not cursor:
                continue
            if key == 32:
                if start is None:
                    try:
                        if cursor.following() is None:
                            cursor.move(0)
                        start = monotonic() - cursor.current.timestamp_ms / 1000
                    except MediaError as error:
                        message = f"Cannot start playback ({error.reason})."
                else:
                    start = None
            elif key in (2424832, 2555904, ord(","), ord(".")):
                start = None
                shift = -1 if key in (2424832, ord(",")) else 1
                try:
                    cursor.move(cursor.current.index + shift)
                except MediaError as error:
                    message = f"Cannot step farther ({error.reason})."
            elif key in (ord("i"), ord("o")):
                start = None
                window[0 if key == ord("i") else 1] = cursor.current.timestamp_ms
                message = _technical_status(sequence, tuple(window))
    finally:
        if cursor:
            cursor.close()


def review_words(root: Path, *, label: str | None = None, sample: str | None = None, revisit: bool = False,
                 withheld: bool = False, split: str | None = None, source: str | None = None) -> None:
    entries = [entry for entry in load_entries(root) if not entry.excluded
               and (label is None or entry.label == label) and (sample is None or entry.id == sample)
               and (split is None or entry.split == split) and (source is None or entry.video.source == source)]
    if withheld:
        ids = {row["sample_id"] for row in audit_withheld_words(root)["samples"]}
        entries = sorted((entry for entry in entries if entry.id in ids), key=_priority)
    if sample is not None and not entries:
        raise ValueError(f"No reviewable video with this sample ID: {sample}.")
    pending = [entry for entry in entries if sample or revisit or load_review(root, entry) is None]
    if not pending:
        print("No pending videos for the selected filter. Use --revisit to reopen decisions.")
        return
    cv2.namedWindow(_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    try:
        i = 0
        while i < len(pending):
            step = _review_entry(root, pending[i], f"{i + 1}/{len(pending)}")
            if step == 0:
                break
            i = max(0, i + step)
    finally:
        with suppress(cv2.error):
            cv2.destroyWindow(_TITLE)

"""Collect and review timestamped webcam landmarks for the J/Z recognizer."""

import json
from bisect import bisect_right
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

import cv2
import numpy as np

from camera.webcam import CameraError, Webcam
from dataset.webcam_static import _key, _session_path
from hand_tracking.detector import HandDetector
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from hand_tracking.visualization import draw_hands
from recognition.dynamic_jz import MAX_TAKE_MS, PROMPTS, Motion, MotionSegmenter
from recognition.word_recognition import WORD_PROMPTS, word_clips
from utils.artifacts import staged_output
from video_processing.frames import is_valid_frame

DEFAULT_RAW = Path("dataset/raw/webcam-dynamic")
DEFAULT_WORD_RAW = Path("dataset/raw/webcam-words")
PARTITIONS = ("training", "validation", "testing")
_TITLE = "HandSign - Record Sign Sequences"


@dataclass(frozen=True, slots=True)
class Session:
    path: Path
    signer: str
    session: str
    split: str
    consent_ref: str

    def metadata(self) -> dict:
        return {"signer": self.signer, "session": self.session,
                "split": self.split, "consent_ref": self.consent_ref}


@dataclass(frozen=True, slots=True)
class Frame:
    timestamp_ms: int
    hands: tuple[TrackedHand, ...]
    valid: bool = True


@dataclass(frozen=True, slots=True)
class Take:
    label: str
    recorded_at_utc: str
    width: int
    height: int
    frames: tuple[Frame, ...]

    def __post_init__(self) -> None:
        if self.label not in (*PROMPTS, *WORD_PROMPTS) or self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid take label or frame size.")
        times = [frame.timestamp_ms for frame in self.frames]
        if (len(times) < 2 or times[0] != 0 or times[-1] > MAX_TAKE_MS
                or any(type(time) is not int for time in times)
                or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError("A take needs increasing timestamps starting at zero and at most nine seconds.")
        for frame in self.frames:
            if type(frame.valid) is not bool or not frame.valid and frame.hands:
                raise ValueError("An invalid camera frame cannot contain landmark observations.")
            ids = {hand.track_id for hand in frame.hands}
            if len(ids) != len(frame.hands) or len(ids) > 2 or any(type(i) is not int or i < 1 for i in ids):
                raise ValueError("A take frame must have at most two distinct positive hand track IDs.")


def open_session(root: Path, signer: str, session: str, *, split: str | None = None,
                 consent_ref: str | None = None) -> Session:
    signer, session = _key(signer), _key(session)
    path = _session_path(root, signer, session)
    settings_path = path / "session.json"
    if split is not None:
        if split not in PARTITIONS or consent_ref is None:
            raise ValueError("Choose a partition and provide a private consent reference.")
        expected = Session(path, signer, session, split, _key(consent_ref))
        try:
            with staged_output(path) as stage:
                (stage / "session.json").write_text(json.dumps(expected.metadata(), indent=2) + "\n", encoding="utf-8")
        except FileExistsError:
            pass
    if settings_path.is_symlink():
        raise ValueError("Session metadata must be a local file.")
    row = json.loads(settings_path.read_text(encoding="utf-8"))
    if (row["signer"] != signer or row["session"] != session or row["split"] not in PARTITIONS
            or row["consent_ref"] != _key(row["consent_ref"])):
        raise ValueError(f"Session metadata disagrees with its directory: {path}.")
    stored = Session(path, signer, session, row["split"], row["consent_ref"])
    if split is not None and expected != stored:
        raise ValueError("This session already has a different split or consent reference. Use a new session ID.")
    return stored


def _take_path(session: Session, take_id: str) -> Path:
    if len(take_id) != 32 or any(char not in "0123456789abcdef" for char in take_id):
        raise ValueError("Choose a take ID from review-dynamic.")
    directory = session.path / take_id
    path = directory / "take.json"
    if directory.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(session.path.resolve()):
        raise ValueError("The take must be a local file in this recording session.")
    return path


def save_take(session: Session, take: Take) -> str:
    take_id = uuid4().hex
    with staged_output(session.path / take_id) as stage:
        document = {"version": 1, **session.metadata(), **asdict(take)}
        (stage / "take.json").write_text(json.dumps(document, separators=(",", ":"), allow_nan=False) + "\n",
                                         encoding="utf-8")
    return take_id


def load_take(session: Session, take_id: str) -> Take:
    row = json.loads(_take_path(session, take_id).read_text(encoding="utf-8"))
    if row["version"] != 1 or any(row[key] != value for key, value in session.metadata().items()):
        raise ValueError("Take metadata disagrees with its session or capture format.")
    return Take(row["label"], row["recorded_at_utc"], row["width"], row["height"], frames_from_rows(row["frames"]))


def frames_from_rows(rows: list[dict]) -> tuple[Frame, ...]:
    """Load the timestamped landmark format shared by webcam and imported sequences."""
    frames = []
    for frame in rows:
        hands = []
        for hand in frame["hands"]:
            obs = hand["observation"]
            if obs["handedness"] not in ("Left", "Right", "Unknown"):
                raise ValueError("Unknown handedness value in take.")
            observation = HandObservation(tuple(Landmark(**point) for point in obs["landmarks"]),
                                          obs["handedness"], obs["handedness_confidence"])
            hands.append(TrackedHand(hand["track_id"], observation))
        frames.append(Frame(frame["timestamp_ms"], tuple(hands), frame.get("valid", True)))
    return tuple(frames)


def session_takes(session: Session):
    for path in sorted(session.path.glob("*/take.json")):
        if not path.parent.name.startswith(".artifact-"):
            take_id = path.parent.name
            yield take_id, load_take(session, take_id)


def confirmed_takes(root: Path):
    for path in sorted(root.glob("signer-*/session-*/session.json")):
        signer_dir, session_dir, _ = path.relative_to(root).parts
        session = open_session(root, signer_dir.removeprefix("signer-"), session_dir.removeprefix("session-"))
        for take_id, take in session_takes(session):
            yield session, take_id, take


def partition_takes(root: Path) -> dict[str, list[tuple[Session, str, Take]]]:
    partitions = {name: [] for name in PARTITIONS}
    ids = set()
    for session, take_id, take in confirmed_takes(root):
        if take_id in ids:
            raise ValueError(f"Duplicate take ID in the webcam collection: {take_id}.")
        ids.add(take_id)
        partitions[session.split].append((session, take_id, take))
    return partitions


def segments(take: Take) -> tuple[Motion, ...]:
    segmenter = MotionSegmenter()
    return tuple(segment for frame in take.frames
                 if (segment := segmenter.update(frame.timestamp_ms, frame.hands,
                                                 aspect=take.height / take.width)) is not None)


def completed_count(take: Take, *, word_mode: bool) -> int:
    if word_mode:
        return len(word_clips(take.frames, aspect=take.height / take.width))
    return len(segments(take))


def delete_take(session: Session, take_id: str) -> None:
    path = _take_path(session, take_id)
    load_take(session, take_id)
    path.unlink()
    with suppress(OSError):
        path.parent.rmdir()


def _draw_status(image, lines: tuple[str, ...]) -> None:
    for line, text in enumerate(lines, 1):
        for color, weight in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(image, text, (10, 23 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        color, weight, cv2.LINE_AA)


def _now_ms() -> int:
    return monotonic_ns() // 1_000_000


def _window_visible() -> bool:
    try:
        return cv2.getWindowProperty(_TITLE, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def _show_take(take: Take, times: list[int], elapsed: int, lines: tuple[str, ...]) -> None:
    timestamp = elapsed % (times[-1] + 500)
    frame = take.frames[bisect_right(times, timestamp) - 1]
    preview = np.zeros((take.height, take.width, 3), dtype=np.uint8)
    draw_hands(preview, frame.hands)
    _draw_status(preview, lines + (f"Replay {frame.timestamp_ms / 1000:.2f}s / {times[-1] / 1000:.2f}s",))
    cv2.imshow(_TITLE, preview)


def replay_take(take: Take) -> None:
    cv2.namedWindow(_TITLE, cv2.WINDOW_NORMAL)
    try:
        origin = _now_ms()
        times = [frame.timestamp_ms for frame in take.frames]
        while True:
            _show_take(take, times, _now_ms() - origin, (f"{take.label} | Esc: close landmark replay",))
            if cv2.waitKey(15) & 0xFF == 27 or not _window_visible():
                break
    finally:
        with suppress(cv2.error):
            cv2.destroyWindow(_TITLE)


def capture_dynamic(camera: Webcam, session: Session, model_path: Path, labels: tuple[str, ...], *,
                    word_mode: bool = False) -> Counter[str]:
    """Record a complete take and replay its landmarks before the operator saves it."""
    prompts = WORD_PROMPTS if word_mode else PROMPTS
    if not labels or len(set(labels)) != len(labels) or any(label not in prompts for label in labels):
        raise ValueError("Choose distinct prompts from the selected recording vocabulary.")
    saved: Counter[str] = Counter()
    current = failures = 0
    message = ""
    recording: list[Frame] | None = None
    review: Take | None = None
    start = last = -1
    review_times: list[int] = []
    size = None
    window_opened = False
    try:
        with camera, HandDetector(model_path) as detector:
            cv2.namedWindow(_TITLE, cv2.WINDOW_NORMAL)
            window_opened = True
            while True:
                label = labels[current]
                if review is not None:
                    _show_take(review, review_times, _now_ms() - start, (f"Review {label} | Enter: save | R: discard",
                                                                       message))
                    valid = False
                else:
                    image = camera.read()
                    timestamp = last = max(last + 1, _now_ms())
                    valid = is_valid_frame(image)
                    failures = 0 if valid else failures + 1
                    if failures >= 20:
                        raise CameraError("The camera stopped providing frames. Confirmed takes are saved.")
                    hands = detector.detect(image, timestamp_ms=timestamp) if valid else ()
                    if valid:
                        frame_size = (image.shape[1], image.shape[0])
                        if recording is not None and frame_size != size:
                            recording, message = None, "Frame size changed. Start the take again."
                    if recording is not None and timestamp - start <= MAX_TAKE_MS:
                        recording.append(Frame(timestamp - start, hands, valid))
                    if valid:
                        preview = image.copy()
                        draw_hands(preview, hands)
                        hints = ("Recording: move once, hold end still, Space: finish"
                                 if recording is not None else "Space: start | N: next label | Esc: finish")
                        if word_mode:
                            hints = ("One sign, then clear the frame for 0.5s | Space: finish" if recording is not None
                                     else "Hands out of view | Space: start | N: change label | Esc: finish")
                        _draw_status(preview, (f"{label} | {session.split} | Saved this run: {saved[label]}", hints, message))
                        cv2.imshow(_TITLE, preview)
                key = cv2.waitKey(15) & 0xFF
                if key == 27 or not _window_visible():
                    break
                if review is not None:
                    if key in (10, 13):
                        take_id = save_take(session, review)
                        saved[label] += 1
                        print(f"Saved {label} take {take_id}.", flush=True)
                        review, message = None, "Saved. Reset for the next take."
                    elif key in (ord("r"), ord("R")):
                        review, message = None, "Discarded."
                elif recording is not None:
                    if key == ord(" ") or timestamp - start >= MAX_TAKE_MS:
                        if len(recording) >= 2:
                            review = Take(label, datetime.now(UTC).isoformat(), *size, tuple(recording))
                            review_times = [frame.timestamp_ms for frame in review.frames]
                            kind = "word" if word_mode else "motion"
                            count = completed_count(review, word_mode=word_mode)
                            message = f"{count} completed {kind} segment(s) detected"
                            start = _now_ms()
                        recording = None
                elif key in (ord("n"), ord("N")):
                    current, message = (current + 1) % len(labels), ""
                elif key == ord(" ") and valid:
                    start, size, recording = timestamp, frame_size, [Frame(0, hands)]
                    message = ""
    finally:
        if window_opened:
            with suppress(cv2.error):
                cv2.destroyWindow(_TITLE)
    return saved

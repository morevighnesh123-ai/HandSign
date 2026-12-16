"""Backend capability, model, LAN network, and camera discovery helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import socket
import sys

import cv2

from config.paths import model_path
from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from hand_tracking.body import POSE_MODEL, POSE_SHA256
from hand_tracking.face import FACE_MODEL, FACE_MODEL_SHA256
from api.tts_bridge import HostTTSManager
from recognition.dynamic_jz import DEFAULT_MODEL as DEFAULT_DYNAMIC_MODEL, DynamicModel, LETTERS as DYNAMIC_LETTERS
from recognition.live_confidence import DIGITS_0_9, load_numbers_v1_model
from recognition.live_recognition import (
    LEGACY_ALPHABET_MODEL_PATH,
    V2_ALPHABET_MODEL_PATH,
    default_alphabet_model,
)
from recognition.video_analysis import MODEL_PATH as LEGACY_STATIC_MODEL_PATH
from recognition.word_body_model import BodyAwareWordModel, default_body_word_model
from recognition.word_recognition import DEFAULT_WORD_MODEL, WordModel


@dataclass(frozen=True, slots=True)
class ModelArtifactStatus:
    """Availability metadata for one trained model or tracker asset."""

    name: str
    path: str
    available: bool
    detail: str
    classes: tuple[str, ...] = ()


def discover_lan_ipv4_addresses() -> list[str]:
    """Return non-loopback IPv4 addresses reachable from devices on the same Wi-Fi."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(addr: str) -> None:
        if addr and not addr.startswith("127.") and addr != "0.0.0.0" and addr not in seen:
            seen.add(addr)
            found.append(addr)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        _add(sock.getsockname()[0])
    except OSError:
        pass
    finally:
        sock.close()

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            _add(str(info[4][0]))
    except OSError:
        pass
    return found


def probe_host_cameras(max_index: int = 3) -> list[dict[str, object]]:
    """Probe OpenCV camera indices quickly without retaining hardware locks."""
    cameras: list[dict[str, object]] = []
    for index in range(max_index + 1):
        cap = cv2.VideoCapture()
        try:
            opened = bool(cap.open(index))
            if not opened:
                continue
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            cameras.append(
                {
                    "index": index,
                    "label": f"Host Camera {index} ({width}x{height})",
                    "width": width,
                    "height": height,
                }
            )
        except cv2.error:
            continue
        finally:
            cap.release()
    return cameras


def _check_alphabet_model() -> ModelArtifactStatus:
    active_path = default_alphabet_model()
    available = (active_path / "model.json").is_file()
    v2_ready = (V2_ALPHABET_MODEL_PATH / "model.json").is_file()
    v1_ready = (LEGACY_ALPHABET_MODEL_PATH / "model.json").is_file()
    classes = tuple(chr(code) for code in range(ord("A"), ord("Z") + 1) if chr(code) not in DYNAMIC_LETTERS)
    detail = (
        f"Active: {active_path.name} (v2={'ready' if v2_ready else 'missing'}, v1={'ready' if v1_ready else 'missing'})"
    )
    return ModelArtifactStatus(
        name="static_alphabet",
        path=str(active_path),
        available=available,
        detail=detail,
        classes=classes,
    )


def _check_dynamic_model() -> ModelArtifactStatus:
    model_file = DEFAULT_DYNAMIC_MODEL / "model.json"
    if model_file.is_file():
        try:
            loaded = DynamicModel.load(DEFAULT_DYNAMIC_MODEL)
            return ModelArtifactStatus(
                name="dynamic_jz",
                path=str(DEFAULT_DYNAMIC_MODEL),
                available=True,
                detail=f"Loaded {DEFAULT_DYNAMIC_MODEL.name}",
                classes=tuple(sorted({tpl.label for tpl in loaded.templates})),
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return ModelArtifactStatus(
                name="dynamic_jz",
                path=str(DEFAULT_DYNAMIC_MODEL),
                available=False,
                detail=f"Error loading {DEFAULT_DYNAMIC_MODEL.name}: {exc}",
                classes=(),
            )
    return ModelArtifactStatus(
        name="dynamic_jz",
        path=str(DEFAULT_DYNAMIC_MODEL),
        available=False,
        detail="No dynamic J/Z model found",
        classes=(),
    )


def _check_numbers_model() -> ModelArtifactStatus:
    num_dir = LEGACY_STATIC_MODEL_PATH.with_name("static_numbers_v1")
    loaded = load_numbers_v1_model(num_dir)
    if loaded is not None:
        return ModelArtifactStatus(
            name="static_numbers",
            path=str(num_dir),
            available=True,
            detail="Loaded static_numbers_v1 (0-9)",
            classes=tuple(sorted(DIGITS_0_9)),
        )
    fallback_available = (LEGACY_STATIC_MODEL_PATH / "model.json").is_file()
    return ModelArtifactStatus(
        name="static_numbers",
        path=str(LEGACY_STATIC_MODEL_PATH),
        available=fallback_available,
        detail="static_numbers_v1 missing; fallback 1-5 digits from static_signs" if fallback_available else "Unavailable",
        classes=("1", "2", "3", "4", "5") if fallback_available else (),
    )


def _check_word_model() -> ModelArtifactStatus:
    word_path = default_body_word_model()
    try:
        if (word_path / "model.json").is_file():
            model = WordModel.load(word_path)
            is_body_aware = isinstance(model, BodyAwareWordModel)
            return ModelArtifactStatus(
                name="word_mode",
                path=str(word_path),
                available=True,
                detail=f"Loaded {'body-aware ' if is_body_aware else ''}{word_path.name} ({len(model.labels)} signs)",
                classes=tuple(model.labels),
            )
        fallback = WordModel.load(DEFAULT_WORD_MODEL)
        return ModelArtifactStatus(
            name="word_mode",
            path=str(DEFAULT_WORD_MODEL),
            available=True,
            detail=f"Loaded {DEFAULT_WORD_MODEL.name} ({len(fallback.labels)} signs)",
            classes=tuple(fallback.labels),
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return ModelArtifactStatus(
            name="word_mode",
            path=str(word_path),
            available=False,
            detail=f"Word model error: {exc}",
            classes=(),
        )


def collect_capabilities() -> dict[str, object]:
    """Return real backend model, vocabulary, landmark tracker, and LAN info."""
    alphabet = _check_alphabet_model()
    dynamic = _check_dynamic_model()
    numbers = _check_numbers_model()
    words = _check_word_model()
    v2_word_ready = (DEFAULT_WORD_MODEL.with_name("word_signs_body_v2") / "model.json").is_file() or (
        model_path("trained", "word_signs_body_v2") / "model.json"
    ).is_file()

    hand_ready = HAND_MODEL_PATH.is_file()
    face_ready = FACE_MODEL.is_file() and file_digest(FACE_MODEL) == FACE_MODEL_SHA256
    pose_ready = POSE_MODEL.is_file() and file_digest(POSE_MODEL) == POSE_SHA256

    letters_supported = []
    for code in range(ord("A"), ord("Z") + 1):
        ch = chr(code)
        is_dynamic = ch in DYNAMIC_LETTERS
        letters_supported.append(
            {
                "letter": ch,
                "route": "dynamic_jz" if is_dynamic else "static_alphabet",
                "available": dynamic.available if is_dynamic else alphabet.available,
                "dynamic": is_dynamic,
            }
        )

    numbers_supported = [
        {
            "number": str(digit),
            "route": "static_numbers_v1" if str(digit) in numbers.classes else "unavailable",
            "available": str(digit) in numbers.classes,
        }
        for digit in range(10)
    ]

    tts_manager = HostTTSManager()

    return {
        "engine": "HandSign ISL Studio Backend",
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "lan_ips": discover_lan_ipv4_addresses(),
        "models": {
            "alphabet": asdict(alphabet),
            "dynamic_jz": asdict(dynamic),
            "numbers": asdict(numbers),
            "word": asdict(words),
            "word_rollback_v2_available": v2_word_ready,
        },
        "trackers": {
            "hands": {"available": hand_ready, "landmarks": 21, "path": str(HAND_MODEL_PATH)},
            "face": {"available": face_ready, "path": str(FACE_MODEL)},
            "upper_body": {"available": pose_ready, "path": str(POSE_MODEL)},
            "hybrid_ready": bool(hand_ready and face_ready and pose_ready),
        },
        "supported": {
            "letters": letters_supported,
            "numbers": numbers_supported,
            "words": list(words.classes),
        },
        "confidence_states": ["CONFIRMED", "TENTATIVE", "UNCERTAIN", "UNKNOWN"],
        "tts": {
            "browser_speech_recommended": True,
            "host_offline_windows_sapi": sys.platform == "win32",
            "host_offline_tts": {
                "supported": tts_manager.supported,
                "engine": tts_manager.engine,
            },
        },
    }

"""HandSign application entry point."""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np
from numpy.typing import NDArray

from camera.webcam import CameraError, Webcam
from config.settings import (
    APP_NAME, CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH, HAND_MODEL_PATH, LOG_LEVEL,
    MIN_HAND_DETECTION_CONFIDENCE, MIN_HAND_PRESENCE_CONFIDENCE, MIN_HAND_TRACKING_CONFIDENCE,
)
from hand_features import FeatureExtractor
from hand_features.visualization import draw_feature_debug
from hand_tracking.detector import HandDetector, HandTrackingError
from hand_tracking.visualization import draw_hands
from recognition.sign_events import DEFAULT_STABILIZATION
from utils.logger import configure_logging
from video_processing.processor import show_preview


def _confidence(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a number between 0 and 1") from error
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("expected a number between 0 and 1")
    return threshold


def main(argv: Sequence[str] | None = None) -> int:
    """Parse camera settings, run the preview, and report its exit status."""
    parser = argparse.ArgumentParser(description="Open HandSign or preview webcam tracking.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recorded-video", action="store_true", help="Open HandSign on Recorded Video Analysis.")
    mode.add_argument("--live-recognition", action="store_true", help="Open HandSign on Live Recognition.")
    mode.add_argument("--web", action="store_true", help="Launch the HandSign Studio web backend and UI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for --web mode (use 0.0.0.0 for LAN mobile access).")
    parser.add_argument("--port", type=int, default=8000, help="TCP port for --web mode (default: %(default)s).")
    parser.add_argument("--ssl-certfile", type=Path, help="Optional TLS certificate path for HTTPS mobile webcam support.")
    parser.add_argument("--ssl-keyfile", type=Path, help="Optional TLS private key path for HTTPS mobile webcam support.")
    parser.add_argument("--live-min-support-ms", type=int, default=DEFAULT_STABILIZATION.min_support_ms,
                        help="Minimum compatible evidence time for a live sign in milliseconds.")
    parser.add_argument("--live-max-gap-ms", type=int, default=DEFAULT_STABILIZATION.max_gap_ms,
                        help="Maximum interruption within a live sign in milliseconds.")
    parser.add_argument("--live-min-model-score", type=_confidence, default=DEFAULT_STABILIZATION.min_model_score,
                        help="Minimum raw, uncalibrated score for live recognition evidence.")
    parser.add_argument("--live-diagnostics", action="store_true",
                        help="Log live recognition, display, and validation to standard output.")
    parser.add_argument(
        "--live-alphabet-model", type=Path,
        help="Override static alphabet model directory (defaults to static_alphabet_v2 with v1 rollback).",
    )
    parser.add_argument("--live-dynamic-model", type=Path,
                        help="Override J/Z motion recognition model directory (defaults to trained dynamic_jz_v1).")
    parser.add_argument("--live-mode", choices=("alphabet", "word"), default="alphabet",
                        help="Initial mode in the Live Recognition window.")
    parser.add_argument(
        "--live-word-model", type=Path,
        help="Word model directory used in Word Mode (defaults to body-aware v3 when present, with v2/v1/v5 rollback).",
    )
    parser.add_argument("--live-word-end-hold", action="store_true",
                        help="Enable a held finish after small movements in phase-based Word Mode.")
    parser.add_argument("--live-word-body-diagnostics", action="store_true",
                        help="Measure shoulder-relative hand movement and log Word Mode diagnostics.")
    parser.add_argument("--hide-landmarks", action="store_true",
                        help="Hide landmark overlays in the Live Recognition preview while keeping tracking active.")
    parser.add_argument(
        "--camera-index", type=int, default=CAMERA_INDEX,
        help="Camera index (default: %(default)s)",
    )
    parser.add_argument(
        "--width", type=int, default=FRAME_WIDTH,
        help="Requested frame width (default: %(default)s)",
    )
    parser.add_argument(
        "--height", type=int, default=FRAME_HEIGHT,
        help="Requested frame height (default: %(default)s)",
    )
    parser.add_argument("--camera-only", action="store_true", help="Open the camera preview without tracking.")
    parser.add_argument(
        "--debug-features", action="store_true", help="Show geometric and movement features in the tracking preview.",
    )
    parser.add_argument(
        "--hand-model", type=Path, default=HAND_MODEL_PATH, help="Path to a Hand Landmarker model.",
    )
    parser.add_argument(
        "--min-detection-confidence", type=_confidence, default=MIN_HAND_DETECTION_CONFIDENCE,
        help="Minimum palm detection confidence (default: %(default)s)",
    )
    parser.add_argument(
        "--min-presence-confidence", type=_confidence, default=MIN_HAND_PRESENCE_CONFIDENCE,
        help="Minimum hand presence confidence (default: %(default)s)",
    )
    parser.add_argument(
        "--min-tracking-confidence", type=_confidence, default=MIN_HAND_TRACKING_CONFIDENCE,
        help="Minimum MediaPipe tracking confidence (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.web:
        try:
            import uvicorn
            from api.app import create_app
            from api.capabilities import discover_lan_ipv4_addresses
        except ImportError as error:
            parser.exit(1, f"Web Studio requires uvicorn/starlette from the environment. {error}\n")
        configure_logging(level=LOG_LEVEL, stream=sys.stdout)
        scheme = "https" if (args.ssl_certfile and args.ssl_keyfile) else "http"
        lan_ips = discover_lan_ipv4_addresses() if args.host == "0.0.0.0" else []
        print(f"HandSign Studio Web Server listening on {scheme}://{args.host}:{args.port}")
        for ip in lan_ips:
            print(f"  LAN / Mobile URL: {scheme}://{ip}:{args.port}")
        uvicorn.run(
            create_app(),
            host=args.host,
            port=args.port,
            ssl_certfile=str(args.ssl_certfile) if args.ssl_certfile else None,
            ssl_keyfile=str(args.ssl_keyfile) if args.ssl_keyfile else None,
            log_level="info",
        )
        return 0
    if args.live_dynamic_model is not None and not args.live_recognition:
        parser.error("--live-dynamic-model requires --live-recognition.")
    if (args.live_word_model is not None or args.live_mode != "alphabet") and not args.live_recognition:
        parser.error("--live-mode word and --live-word-model require --live-recognition.")
    if args.live_word_end_hold and not args.live_recognition:
        parser.error("--live-word-end-hold requires --live-recognition.")
    if args.live_word_body_diagnostics and (not args.live_recognition or args.live_mode != "word"):
        parser.error("--live-word-body-diagnostics requires --live-recognition --live-mode word.")
    if args.live_recognition:
        if args.camera_only or args.debug_features:
            parser.error("--live-recognition is a separate mode from --camera-only and --debug-features.")
        try:
            from recognition.dynamic_jz import DEFAULT_MODEL as DEFAULT_DYNAMIC_MODEL
            from recognition.live_recognition import LiveCameraSettings, LiveMode
            from recognition.word_body_model import default_body_word_model
            from recognition.word_recognition import DEFAULT_WORD_MODEL
            from video_processing.desktop import show_desktop
        except ImportError as error:
            parser.exit(1, f"Live Recognition requires PySide6 from requirements.txt. {error}\n")
        try:
            stabilization = replace(
                DEFAULT_STABILIZATION,
                min_support_ms=args.live_min_support_ms,
                max_gap_ms=args.live_max_gap_ms,
                min_model_score=args.live_min_model_score,
            )
            Webcam(args.camera_index, width=args.width, height=args.height)
        except ValueError as error:
            parser.error(str(error))
        diagnostics = args.live_diagnostics or args.live_word_body_diagnostics
        if diagnostics:
            configure_logging(level=LOG_LEVEL, stream=sys.stdout)
        body_default = default_body_word_model()
        default_word_model = (
            body_default if (body_default / "model.json").is_file()
            else DEFAULT_WORD_MODEL
        )
        default_dynamic_model = (
            DEFAULT_DYNAMIC_MODEL if (DEFAULT_DYNAMIC_MODEL / "model.json").is_file()
            else None
        )
        return show_desktop(start_live=True, settings=LiveCameraSettings(
            index=args.camera_index, width=args.width, height=args.height, hand_model=args.hand_model,
            min_detection=args.min_detection_confidence, min_presence=args.min_presence_confidence,
            min_tracking=args.min_tracking_confidence, stabilization=stabilization,
            diagnostics=diagnostics, alphabet_model=args.live_alphabet_model,
            dynamic_model=args.live_dynamic_model or default_dynamic_model,
            mode=LiveMode(args.live_mode), word_model=args.live_word_model or default_word_model,
            word_end_hold=args.live_word_end_hold,
            word_body_diagnostics=args.live_word_body_diagnostics,
            show_landmarks=not args.hide_landmarks,
        ))
    if args.recorded_video:
        if args.camera_only or args.debug_features:
            parser.error("--recorded-video is a separate mode from --camera-only and --debug-features.")
        try:
            from video_processing.recorded_video_window import show_recorded_video
        except ImportError as error:
            parser.exit(1, f"Recorded video requires PySide6 from requirements.txt. {error}\n")
        return show_recorded_video()
    if args.camera_only and args.debug_features:
        parser.error("--debug-features requires hand tracking.")

    try:
        camera = Webcam(args.camera_index, width=args.width, height=args.height)
    except ValueError as error:
        parser.error(str(error))

    configure_logging(level=LOG_LEVEL)
    logger = logging.getLogger(APP_NAME)
    logger.info(
        "Opening camera %d (requested %dx%d). Focus the preview and press Esc to exit.",
        args.camera_index, args.width, args.height,
    )
    try:
        title = f"{APP_NAME} Camera"
        if args.camera_only:
            show_preview(camera, title=title)
        else:
            extractor = FeatureExtractor() if args.debug_features else None
            with HandDetector(
                args.hand_model,
                min_detection_confidence=args.min_detection_confidence,
                min_presence_confidence=args.min_presence_confidence,
                min_tracking_confidence=args.min_tracking_confidence,
            ) as detector:
                def annotate_frame(frame: NDArray[np.uint8]) -> int:
                    features = None
                    if extractor is None:
                        hands = detector.detect(frame)
                    else:
                        timestamp_ms = monotonic_ns() // 1_000_000
                        hands = detector.detect(frame, timestamp_ms=timestamp_ms)
                        height, width = frame.shape[:2]
                        features = extractor.extract(
                            hands, frame_width=width, frame_height=height, timestamp_ms=timestamp_ms,
                        )
                    draw_hands(frame, hands)
                    if features is not None:
                        draw_feature_debug(frame, features)
                    return len(hands)

                show_preview(camera, title=title, annotate_frame=annotate_frame)
    except (CameraError, HandTrackingError, cv2.error) as error:
        logger.error("%s", error)
        return 1
    except KeyboardInterrupt:
        logger.info("Camera preview interrupted.")
        return 130

    logger.info("Camera preview closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

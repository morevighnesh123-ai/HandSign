"""Live Recognition section of the HandSign desktop window."""

import json
import logging
from dataclasses import replace
from threading import Event, Lock

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QImage, QTextCursor
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QPlainTextEdit, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from recognition.live_models import LiveVocabulary, vocabulary_hand_counts
from recognition.live_recognition import LiveCameraSettings, LiveMode, LiveUpdate, run_live_camera
from recognition.live_validation import TrialCapture
from recognition.sign_events import LIVE_EVIDENCE_HAND_COUNTS, STATIC_EVIDENCE_HAND_COUNTS
from video_processing.live_validation_panel import ValidationPanel
from video_processing.recorded_preview import VideoSurface
from video_processing.recorded_video_window import DESKTOP_STYLE, _label
from video_processing.text_output import TextOutput

_LOG = logging.getLogger(__name__)
_UNCERTAIN = {
    "incompatible_hand_count": "Unrecognized · incompatible hand count",
    "unusable_features": "Unrecognized · hand landmarks are incomplete",
    "low_model_score": "Uncertain · low raw model score",
    "ambiguous_model_vote": "Uncertain · model votes are close",
    "unsupported_pose": "Unrecognized · hand shape does not match",
    "requires_motion": "J and Z require motion recognition",
    "number_letter_conflict": "Uncertain · letter and number both possible. Stop the camera and choose a vocabulary.",
    "outside_selected_vocabulary": "Unrecognized · gesture outside the selected vocabulary",
    "predicted": "Waiting for stable evidence…",
    "invalid_frame": "Waiting for a usable camera frame…",
    "no_hands": "No hands detected",
    "word_clear_view": "Lower both hands to start the next word.",
    "word_ready": "Show one complete sign, then lower both hands.",
    "word_collecting": "Tracking this sign · lower both hands when finished",
    "word_collecting_end_hold": "Tracking · hold the finish still or move both hands out of view",
    "word_releasing": "Waiting for the hand-free pause…",
    "word_wait_release": "Lower both hands before the next word.",
    "word_incomplete": "Word withheld · incomplete tracking or sign",
    "word_unknown": "Word withheld · no close template match",
    "word_ambiguous": "Word withheld · competing word templates",
    "word_control_match": "Word withheld · resembles an out-of-vocabulary example",
    "word_face_disagreement": "Word withheld · hand movement and signing location suggest different greetings",
    "word_modality_disagreement": "Word withheld · face or body anchors disagree with hand sign",
    "word_too_short": "Word withheld · sign duration too short",
    "word_low_motion": "Word withheld · too little hand movement",
    "word_no_features": "Word withheld · usable hand landmarks missing",
    "incompatible_hand_tracks": "Word withheld · hand configuration is unfamiliar",
    "word_model_missing": "Record and fit word examples to enable predictions.",
}


class LiveWorker(QThread):
    failed = Signal(str)

    def __init__(self, settings: LiveCameraSettings, capture: TrialCapture, parent: QWidget) -> None:
        super().__init__(parent)
        self.overlay_visible = settings.overlay_visible or Event()
        if settings.overlay_visible is None:
            if settings.show_landmarks:
                self.overlay_visible.set()
            else:
                self.overlay_visible.clear()
        self.settings = replace(settings, overlay_visible=self.overlay_visible)
        self.capture = capture
        self.stop_requested = Event()
        self._lock = Lock()
        self._latest: tuple[QImage | None, LiveUpdate] | None = None
        self._accepted: list[str] = []
        self._seen_events: set[tuple[str, int]] = set()

    def _publish(self, update: LiveUpdate) -> None:
        if update.prediction is not None and update.captured_at_ns is not None:
            self.capture.observe(update.prediction, update.captured_at_ns)
        frame = update.image
        image = None
        if frame is not None:
            h, w = frame.shape[:2]
            image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        with self._lock:
            self._latest = image, replace(update, image=None, prediction=None)
            for event in update.accepted_events:
                key = event.label, event.start_ms
                if key not in self._seen_events:
                    self._seen_events.add(key)
                    self._accepted.append(event.label)

    def take_updates(self) -> tuple[tuple[QImage | None, LiveUpdate] | None, list[str]]:
        with self._lock:
            latest, self._latest = self._latest, None
            accepted, self._accepted = self._accepted, []
        return latest, accepted

    def run(self) -> None:
        try:
            run_live_camera(self.settings, self.stop_requested, self._publish)
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class LiveRecognitionWindow(QWidget):
    idle = Signal()

    def __init__(self, settings: LiveCameraSettings = LiveCameraSettings()) -> None:
        super().__init__()
        self.setObjectName("liveScreen")
        self.setStyleSheet(DESKTOP_STYLE)
        self.settings = replace(settings, enable_hybrid_tracking=True)
        self._worker: LiveWorker | None = None
        self._has_error = False
        self._tentative_candidate: str | None = None
        self.start = QPushButton("Start Camera")
        self.start.setObjectName("startCamera")
        self.stop = QPushButton("Stop Camera")
        self.toggle_landmarks = QPushButton("Hide Landmarks" if settings.show_landmarks else "Show Landmarks")
        self.toggle_landmarks.setAccessibleName("Toggle landmark overlay")
        self.toggle_landmarks.setCheckable(True)
        self.toggle_landmarks.setChecked(settings.show_landmarks)
        self.connection = _label("Camera off", "detail")
        self.error = _label(name="error")
        self.error.hide()
        self.model_warning = _label(name="detail")
        self.model_warning.hide()
        self.word_mode_status = _label("", "detail")
        self.word_mode_status.hide()
        self.preview = VideoSurface(self)
        self.preview.setAccessibleName("Webcam preview with hand landmarks")
        self.metrics = _label("Detected hands: —    ·    Processing FPS: —", "detail")
        self.confidence_badge = _label("Confidence State: —", "detail")
        self.confidence_badge.setAccessibleName("Confidence state")
        self.accept_tentative = QPushButton("Accept Tentative")
        self.accept_tentative.setAccessibleName("Accept tentative prediction")
        self.accept_tentative.setEnabled(False)
        self.accept_tentative.clicked.connect(self._accept_tentative)

        left_panel = QFrame()
        left_panel.setObjectName("panel")
        left = QVBoxLayout(left_panel)
        left.setContentsMargins(16, 16, 16, 16)
        left.setSpacing(10)
        left.addWidget(_label("Webcam preview", "sectionTitle"))
        left.addWidget(self.connection)
        left.addWidget(self.error)
        left.addWidget(self.model_warning)
        left.addWidget(self.word_mode_status)
        left.addWidget(self.preview, 1)
        left.addWidget(self.confidence_badge)
        left.addWidget(self.metrics)
        controls = QHBoxLayout()
        controls.addWidget(self.start)
        controls.addWidget(self.stop)
        controls.addWidget(self.toggle_landmarks)
        controls.addWidget(self.accept_tentative)
        controls.addStretch()
        left.addLayout(controls)

        self.mode_selector = QComboBox()
        self.mode_selector.setAccessibleName("Recognition mode")
        self.mode_selector.addItem("Alphabet Mode", LiveMode.ALPHABET.value)
        self.mode_selector.addItem("Word Mode", LiveMode.WORD.value)
        self.mode_selector.setCurrentIndex(self.mode_selector.findData(settings.mode.value))
        self.vocabulary = QComboBox()
        self.vocabulary.setAccessibleName("Recognition vocabulary")
        for mode in LiveVocabulary:
            self.vocabulary.addItem(mode.value, mode.value)
        self.vocabulary.setCurrentIndex(self.vocabulary.findData(settings.vocabulary.value))
        self.current = _label("—", "sequence")
        self.gesture_details = _label("Gesture type —  ·  Raw model score —", "detail")
        self.gesture_details.setToolTip("Static scores are uncalibrated. Lower motion distance means a closer match.")
        self.recognition_status = _label("Start the camera to recognize a sign.", "detail")
        self.motion_hint = ("J/Z motion is available in Letters only and All signs." if settings.dynamic_model else
                            "J and Z require a trained motion model.")
        self.motion_status = _label(self.motion_hint, "detail")
        self.diagnostics_summary = _label("", "detail")
        self.diagnostics_summary.setVisible(settings.diagnostics)
        self.sequence = QPlainTextEdit()
        self.sequence.setReadOnly(True)
        self.sequence.setAccessibleName("Recognized sequence")
        self.sequence.setPlaceholderText("Accepted signs will appear here.")
        self.sequence.setFixedHeight(53)
        self.clear = QPushButton("Clear Sequence")
        self.clear.setEnabled(False)
        self.text_output = TextOutput()
        self.validation = ValidationPanel(settings.stabilization, diagnostics=settings.diagnostics)
        right_panel = QFrame()
        right_panel.setObjectName("panel")
        right = QVBoxLayout(right_panel)
        right.setContentsMargins(16, 16, 16, 16)
        mode_controls = QHBoxLayout()
        mode_controls.addWidget(self.mode_selector)
        mode_controls.addWidget(self.vocabulary)
        right.addLayout(mode_controls)
        right.addWidget(_label("Current gesture", "sectionTitle"))
        right.addWidget(self.current)
        right.addWidget(self.gesture_details)
        right.addWidget(self.recognition_status)
        sequence_header = QHBoxLayout()
        sequence_header.addWidget(_label("Recognized sequence", "sectionTitle"), 1)
        sequence_header.addWidget(self.clear)
        right.addLayout(sequence_header)
        right.addWidget(self.sequence)
        right.addWidget(self.motion_status)
        right.addWidget(self.diagnostics_summary)
        right.addWidget(self.text_output, 1)
        right.addWidget(self.validation)

        self.panels = QSplitter(Qt.Orientation.Horizontal)
        self.panels.setChildrenCollapsible(False)
        self.panels.addWidget(left_panel)
        self.panels.addWidget(right_panel)
        self.panels.setStretchFactor(0, 3)
        self.panels.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.addWidget(_label("Live Recognition", "title"))
        layout.addWidget(self.panels, 1)

        self.timer = QTimer(self, interval=30)
        self.timer.timeout.connect(self._refresh)
        self.start.clicked.connect(self.start_camera)
        self.stop.clicked.connect(self.stop_camera)
        self.toggle_landmarks.toggled.connect(self._toggle_landmarks)
        self.clear.clicked.connect(self.clear_sequence)
        self.mode_selector.currentIndexChanged.connect(self._select_vocabulary)
        self.vocabulary.currentIndexChanged.connect(self._select_vocabulary)
        self._select_vocabulary()
        self.stop.setEnabled(False)

    @property
    def busy(self) -> bool:
        return self._worker is not None

    def _toggle_landmarks(self, visible: bool) -> None:
        self.toggle_landmarks.setText("Hide Landmarks" if visible else "Show Landmarks")
        self.settings = replace(self.settings, show_landmarks=visible)
        if self._worker is not None:
            if visible:
                self._worker.overlay_visible.set()
            else:
                self._worker.overlay_visible.clear()

    def _select_vocabulary(self) -> None:
        word_mode = self.mode_selector.currentData() == LiveMode.WORD.value
        self.vocabulary.setVisible(not word_mode)
        self.validation.setVisible(not word_mode)
        self.word_mode_status.setVisible(word_mode)
        if word_mode:
            self.word_mode_status.setText(f"Word model: {self.settings.word_model}")
        self.motion_status.setText("Word Mode · one isolated sign at a time" if word_mode else self.motion_hint)
        if word_mode:
            return
        mode = LiveVocabulary(self.vocabulary.currentData())
        labels = tuple(vocabulary_hand_counts(mode, alphabet_ready=True))
        self.validation.set_vocabulary(labels, mode.value)

    def start_camera(self) -> None:
        if self.busy:
            return
        self._has_error = False
        self.error.hide()
        self.model_warning.hide()
        self._select_vocabulary()
        self.connection.setText(f"Opening camera {self.settings.index}…")
        self.recognition_status.setText("Waiting for camera frames…")
        settings = replace(
            self.settings,
            mode=LiveMode(self.mode_selector.currentData()),
            vocabulary=LiveVocabulary(self.vocabulary.currentData()),
            show_landmarks=self.toggle_landmarks.isChecked(),
            overlay_visible=None,
        )
        worker = self._worker = LiveWorker(settings, self.validation.capture, self)
        self.vocabulary.setEnabled(False)
        self.mode_selector.setEnabled(False)
        worker.failed.connect(self._show_error)
        worker.finished.connect(self._finished)
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        self.timer.start()
        worker.start()
        if not self.text_output.editor.textCursor().hasSelection():
            self.text_output.editor.moveCursor(QTextCursor.MoveOperation.End)
        self.text_output.editor.setFocus(Qt.FocusReason.OtherFocusReason)

    def stop_camera(self) -> None:
        if self._worker is not None:
            self.validation.finish(interrupted=True)
            self.validation.set_camera_ready(False)
            self._worker.stop_requested.set()
            self.connection.setText("Stopping camera…")
            self.stop.setEnabled(False)

    def clear_sequence(self) -> None:
        self._refresh()
        self.sequence.clear()
        self.clear.setEnabled(False)

    def _refresh(self) -> None:
        worker = self._worker
        if worker is None:
            return
        word_mode = worker.settings.mode is LiveMode.WORD
        latest, accepted = worker.take_updates()
        if accepted:
            cursor = self.sequence.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            separator = " → " if not self.sequence.document().isEmpty() else ""
            cursor.insertText(separator + " → ".join(accepted))
            self.sequence.setTextCursor(cursor)
            self.clear.setEnabled(True)
            if word_mode:
                self.text_output.append_words(accepted)
            else:
                self.text_output.append_letters(accepted)
        if latest is None or worker.stop_requested.is_set() or self._has_error:
            return
        image, update = latest
        if word_mode:
            labels = tuple(update.supported_labels or ())
            names = ", ".join(labels)
            self.motion_status.setText(f"Fitted words ({len(labels)}) · {names}" if names else "Word model pending")
            diag = update.word_diagnostics
            status_line = update.tracking_summary or ("Body-aware active" if update.body_aware_active else "Hand-only word mode")
            if diag and diag.get("stage_ms"):
                st = diag["stage_ms"]
                status_line += f" · H {st.get('hand_ms', 0):.0f}ms F {st.get('face_ms', 0):.0f}ms P {st.get('pose_ms', 0):.0f}ms"
            self.word_mode_status.setText(status_line)
            self.word_mode_status.setVisible(True)
        elif update.supported_labels is not None:
            self.word_mode_status.setVisible(False)
            vocabulary = worker.settings.vocabulary.value
            if (worker.settings.vocabulary is not LiveVocabulary.NUMBERS
                    and set(update.supported_labels) <= STATIC_EVIDENCE_HAND_COUNTS.keys()):
                vocabulary += " (eight-class fallback)"
            self.validation.set_vocabulary(update.supported_labels, vocabulary)
        self.model_warning.setText(update.model_warning or "")
        self.model_warning.setVisible(update.model_warning is not None)
        if image is not None:
            self.preview.show_image(image)
            self.connection.setText(f"Camera {self.settings.index} connected")
            if not word_mode:
                self.validation.set_camera_ready(True)
        hands = update.detected_hands if update.detected_hands is not None else "—"
        rate = f"{update.fps:.1f}" if update.fps else "—"
        self.metrics.setText(f"Detected hands: {hands}    ·    Processing FPS: {rate}")
        label = update.current_label
        self.current.setText(label if label is not None else "—")
        kind = "—" if label is None else "Word" if word_mode else "Number" if label.isdigit() else "Letter"
        score = update.current_model_score
        raw_score = "—" if score is None else f"{score:.3f}"
        distance = "—" if update.motion_distance is None else f"{update.motion_distance:.3f}"
        if word_mode and update.confidence is not None:
            mods = (
                "+".join(update.word_diagnostics.get("modalities_used", ()))
                if update.word_diagnostics else "hands"
            ) or "hands"
            score_text = f"Confidence {update.confidence:.2f}  ·  {mods}"
        elif word_mode:
            score_text = f"Template distance {distance}"
        elif update.motion_distance is not None:
            score_text = f"Motion distance {distance}"
        else:
            score_text = f"Raw model score {raw_score}"
        self.gesture_details.setText(f"Gesture type {kind}  ·  {score_text}")
        if not word_mode:
            self.motion_status.setText(update.motion_note or self.motion_hint)
        display_state = update.display_state
        if not word_mode and worker.settings.vocabulary is LiveVocabulary.NUMBERS and accepted:
            self.text_output.append_digits(accepted)

        conf_state = update.confidence_state
        if conf_state is None:
            conf_state = "CONFIRMED" if display_state in ("stable", "holding") else (
                "UNKNOWN" if update.status in ("incompatible_hand_count", "unsupported_pose", "outside_selected_vocabulary", "word_control_match")
                else "UNCERTAIN"
            )
        cand = update.candidate_label or label
        cscore = update.confidence_score if update.confidence_score is not None else (
            update.confidence if update.confidence is not None else score
        )
        score_pct = f"{cscore:.0%}" if cscore is not None else "—"
        if conf_state == "TENTATIVE" and cand:
            self._tentative_candidate = cand
            self.accept_tentative.setText(f"Accept Tentative ({cand})")
            self.accept_tentative.setEnabled(True)
            self.confidence_badge.setStyleSheet("color: #9a5b00; font-weight: 650;")
            self.confidence_badge.setText(f"Prediction: {cand}  ·  Confidence: {score_pct}  ·  Status: TENTATIVE")
            if display_state not in ("stable", "holding"):
                self.current.setText(f"{cand} (?)")
        else:
            self._tentative_candidate = None
            self.accept_tentative.setText("Accept Tentative")
            self.accept_tentative.setEnabled(False)
            if conf_state == "CONFIRMED" and (cand or label):
                self.confidence_badge.setStyleSheet("color: #105e55; font-weight: 650;")
                self.confidence_badge.setText(f"Prediction: {label or cand}  ·  Confidence: {score_pct}  ·  Status: CONFIRMED")
            elif conf_state == "UNKNOWN":
                self.confidence_badge.setStyleSheet("color: #9b2d25; font-weight: 600;")
                self.confidence_badge.setText("Status: UNKNOWN · Unknown sign")
            else:
                self.confidence_badge.setStyleSheet("color: #455c59;")
                self.confidence_badge.setText("Status: UNCERTAIN · Uncertain sign")

        if display_state == "stable":
            self.recognition_status.setText("Word accepted" if word_mode else "Stable sign accepted")
        elif display_state == "holding":
            self.recognition_status.setText("Holding last stable sign")
        elif conf_state == "TENTATIVE" and cand:
            runner_txt = f" (vs {update.runner_up_label})" if update.runner_up_label else ""
            self.recognition_status.setText(f"Tentative candidate: {cand} ({score_pct}){runner_txt} — hold steady or accept manually")
        elif conf_state == "UNKNOWN" and update.status not in _UNCERTAIN:
            self.recognition_status.setText("Unknown sign")
        else:
            reason_text = _UNCERTAIN.get(update.status, "Uncertain sign")
            if word_mode and update.word_diagnostics and update.word_diagnostics.get("rejection_reason") == update.status:
                wcand = update.word_diagnostics.get("candidate")
                wconf = update.word_diagnostics.get("confidence")
                if wcand and wconf is not None:
                    reason_text += f" ({wcand} {wconf:.2f})"
            self.recognition_status.setText(reason_text)
        if worker.settings.diagnostics:
            self.diagnostics_summary.setVisible(True)
            sentence_event = {
                "action": ("appended_words" if word_mode else "appended_letters") if accepted else "none",
                "items": accepted,
                "sentence_length": len(self.text_output.editor.toPlainText()),
            }
            diag_raw = (
                (update.word_diagnostics.get("candidate") if update.word_diagnostics else None)
                if word_mode else label
            )
            diag_conf = (
                f"{update.confidence:.2f}" if (word_mode and update.confidence is not None)
                else f"{score:.3f}" if score is not None else "—"
            )
            diag_rej = (
                update.word_diagnostics.get("rejection_reason")
                if (word_mode and update.word_diagnostics)
                else (None if display_state in ("stable", "holding") else update.status)
            )
            self.diagnostics_summary.setText(
                f"Diag [{worker.settings.mode.value}] · raw={diag_raw or '—'} ({diag_conf}) · "
                f"state={display_state} · rej={diag_rej or 'none'} · "
                f"sentence={sentence_event['items'] or '—'}"
            )
            _LOG.info("live_display %s", json.dumps({
                "time_ms": update.timestamp_ms, "final_displayed_prediction": label, "mode": worker.settings.mode.value,
                "status": update.status, "display_state": display_state, "sequence_added": accepted,
                "sentence_output_event": sentence_event,
            }, separators=(",", ":")))

    def _show_error(self, message: str) -> None:
        if self.settings.diagnostics:
            _LOG.error("live_session_error %s", message)
        self._has_error = True
        self.connection.setText("Camera session failed")
        self.recognition_status.setText("Recognition unavailable")
        self.error.setText(message)
        self.error.show()

    def _finished(self) -> None:
        self.timer.stop()
        self.validation.finish(interrupted=True)
        self._refresh()
        self.validation.set_camera_ready(False)
        worker, self._worker = self._worker, None
        worker.deleteLater()
        self.preview.clear()
        self.current.setText("—")
        self.gesture_details.setText("Gesture type —  ·  Raw model score —")
        self._select_vocabulary()
        self.metrics.setText("Detected hands: —    ·    Processing FPS: —")
        if not self.settings.diagnostics:
            self.diagnostics_summary.setVisible(False)
        else:
            self.diagnostics_summary.setText("")
        if not self._has_error:
            self.connection.setText("Camera off")
            self.recognition_status.setText("Start the camera to recognize a sign.")
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        self.vocabulary.setEnabled(True)
        self.mode_selector.setEnabled(True)
        self._tentative_candidate = None
        self.accept_tentative.setText("Accept Tentative")
        self.accept_tentative.setEnabled(False)
        self.confidence_badge.setStyleSheet("")
        self.confidence_badge.setText("Confidence State: —")
        self.idle.emit()

    def _accept_tentative(self) -> None:
        cand = self._tentative_candidate
        if not cand:
            return
        worker = self._worker
        is_word = (worker.settings.mode if worker is not None else self.mode_selector.currentData()) == LiveMode.WORD
        vocab = worker.settings.vocabulary if worker is not None else self.vocabulary.currentData()
        if is_word:
            self.text_output.append_words((cand,))
        elif vocab == LiveVocabulary.NUMBERS or cand in "0123456789":
            self.text_output.append_digits((cand,))
        else:
            self.text_output.append_letters((cand,))
        self._tentative_candidate = None
        self.accept_tentative.setEnabled(False)

    def resizeEvent(self, event) -> None:
        self.panels.setOrientation(Qt.Orientation.Horizontal if event.size().width() >= 760 else Qt.Orientation.Vertical)
        super().resizeEvent(event)

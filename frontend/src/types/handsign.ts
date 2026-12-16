export type RecognitionMode = 'alphabet' | 'numbers' | 'word';

export type RecognitionState =
  | 'CONFIRMED'
  | 'TENTATIVE'
  | 'UNCERTAIN'
  | 'UNKNOWN'
  | 'NO_HAND'
  | 'DISCONNECTED';

export type CameraSourceMode = 'browser' | 'host';

export type CameraConnectionState =
  | 'idle'
  | 'initializing'
  | 'connected'
  | 'permission_denied'
  | 'https_required'
  | 'error';

export type ThemeId = 'obsidian' | 'slate' | 'espresso' | 'paper' | 'botanical';
export type AccentId = 'indigo' | 'terracotta' | 'sage' | 'teal' | 'ochre';

export type PageId =
  | 'dashboard'
  | 'translate'
  | 'alphabet'
  | 'numbers'
  | 'gestures'
  | 'practice'
  | 'history'
  | 'settings'
  | 'help';

export interface StudioTheme {
  id: ThemeId;
  name: string;
  mode: 'dark' | 'light';
  swatch: [string, string, string];
  bgPage: string;
  bgSidebar: string;
  bgCard: string;
  bgInset: string;
  borderHairline: string;
  divideHairline: string;
  textMuted: string;
  btnSecondary: string;
  hoverRow: string;
}

export interface AccentInk {
  id: AccentId;
  name: string;
  hexPrimary: string;
  hexSecondary: string;
  textDark: string;
  textLight: string;
  softDark: string;
  softLight: string;
  solid: string;
}

export interface SerializedHandLandmark {
  track_id: number;
  handedness: string;
  confidence: number;
  points: [number, number][];
}

export interface SerializedFaceLandmarks {
  nose: [number, number];
  mouth: [number, number];
  chin: [number, number];
  eye_a: [number, number];
  eye_b: [number, number];
  mouth_left: [number, number];
  mouth_right: [number, number];
  forehead: [number, number];
  contour: [number, number][];
}

export interface SerializedUpperBodyLandmarks {
  left_shoulder: [number, number] | null;
  right_shoulder: [number, number] | null;
  shoulder_midpoint: [number, number] | null;
  left_elbow: [number, number] | null;
  right_elbow: [number, number] | null;
  left_wrist: [number, number] | null;
  right_wrist: [number, number] | null;
  chest: [number, number] | null;
  chest_source: string;
  elbows_available: boolean;
}

export interface LandmarkPayload {
  hands: SerializedHandLandmark[];
  face: SerializedFaceLandmarks | null;
  upper_body: SerializedUpperBodyLandmarks | null;
}

export interface AcceptedSignEvent {
  label: string;
  category: 'Alphabet' | 'Numbers' | 'Gestures';
  start_ms: number;
  end_ms: number;
  score: number;
}

export interface WordDiagnosticsPayload {
  body_aware_active: boolean;
  face_status: string;
  face_held: boolean;
  pose_status: string;
  pose_held: boolean;
  segment_state: string;
  features_status: string | null;
  predicted_word: string | null;
  rejection_reason: string | null;
}

export interface TemporalStatusPayload {
  window_frames: number;
  window_duration_ms: number;
  min_frames: number;
  min_duration_ms: number;
  ready: boolean;
  segment_state: string;
  in_progress: boolean;
  continuous_active: boolean;
}

export interface RuntimePipelineMetrics {
  cameraFps: number;
  processedFps: number;
  droppedFrames: number;
  wsLatencyMs: number | null;
  avgBackendMs: number | null;
  resolution: string | null;
}

export interface LivePredictionMessage {
  type: 'prediction';
  timestamp_ms: number;
  mode: RecognitionMode;
  fps: number;
  processing_ms: number;
  avg_processing_ms?: number;
  resolution?: [number, number] | null;
  frame_seq?: number;
  client_sent_ms?: number;
  stage_ms: {
    decode_ms?: number;
    hand_ms: number;
    face_ms: number;
    pose_ms: number;
    mediapipe_ms?: number;
    inference_ms?: number;
    total_ms: number;
  };
  detected_hands: number;
  recognition_state: RecognitionState;
  label: string | null;
  candidate: string | null;
  confidence: number | null;
  runner_up: string | null;
  margin: number;
  reason: string;
  promotion_progress: number;
  accepted_event: AcceptedSignEvent | null;
  motion_note: string | null;
  motion_distance: number | null;
  lifecycle_state?: string;
  hybrid_modalities: string[];
  temporal_status?: TemporalStatusPayload | null;
  word_diagnostics: WordDiagnosticsPayload | null;
  landmarks: LandmarkPayload | null;
  preview?: string | null;
}

export interface ModelArtifactInfo {
  name: string;
  path: string;
  available: boolean;
  detail: string;
  classes: string[];
}

export interface CapabilitiesResponse {
  engine: string;
  python_version: string;
  platform: string;
  lan_ips: string[];
  models: {
    alphabet: ModelArtifactInfo;
    dynamic_jz: ModelArtifactInfo;
    numbers: ModelArtifactInfo;
    word: ModelArtifactInfo;
    word_rollback_v2_available: boolean;
  };
  trackers: {
    hands: { available: boolean; landmarks: number; path: string };
    face: { available: boolean; path: string };
    upper_body: { available: boolean; path: string };
    hybrid_ready: boolean;
  };
  supported: {
    letters: Array<{ letter: string; route: string; available: boolean; dynamic: boolean }>;
    numbers: Array<{ number: string; route: string; available: boolean }>;
    words: string[];
  };
  confidence_states: string[];
  tts: {
    browser_speech_recommended: boolean;
    host_offline_windows_sapi: boolean;
    host_offline_tts?: {
      supported: boolean;
      engine: string | null;
    };
  };
}

export interface ImageAnalysisResponse {
  ok: boolean;
  error?: string;
  filename?: string;
  route?: string;
  width?: number;
  height?: number;
  detected_hands?: number;
  face_detected?: boolean;
  body_detected?: boolean;
  chest_source?: string | null;
  modalities_used?: string[];
  missing_modalities?: string[];
  decision?: {
    state: RecognitionState;
    label: string | null;
    candidate: string | null;
    display_label: string | null;
    confidence: number | null;
    raw_score: number | null;
    runner_up: string | null;
    margin: number;
    reason: string;
  };
  dynamic_gesture_notice?: string | null;
  context_limitations?: string[];
  timing_ms?: {
    detection: number;
    feature: number;
    inference: number;
    total: number;
  };
  overlay_image?: string | null;
}

export interface VideoEventPayload {
  label: string | null;
  candidate: string | null;
  state: RecognitionState;
  confidence: number | null;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  modalities_used: string[];
  reason: string;
  source_kind: string;
}

export interface VideoJobStatus {
  job_id: string;
  filename: string;
  route: RecognitionMode;
  status: 'queued' | 'running' | 'completed' | 'cancelling' | 'cancelled' | 'error';
  progress_pct: number;
  decoded_frames: number;
  processed_frames: number;
  total_frames: number | null;
  error: string | null;
  result: {
    video_path: string;
    route: string;
    complete: boolean;
    duration_ms: number | null;
    decoded_frames: number;
    processed_frames: number;
    frames_with_hands: number;
    frames_with_body: number;
    frames_with_face: number;
    avg_frame_ms: number;
    confirmed_sequence: string[];
    events: VideoEventPayload[];
    errors: Array<{ message: string; fatal: boolean }>;
  } | null;
}

export interface SessionRecord {
  id: string;
  created_at: string;
  mode: string;
  text: string;
  words_count: number;
  chars_count: number;
  avg_confidence: number | null;
  duration_sec: number | null;
  events: Array<{ label: string; confidence?: number; time?: string }>;
}

export interface TimelineEvent {
  label: string;
  category: string;
  confidence: number | null;
  state: RecognitionState;
  time: string;
}

export type CameraAspectRatio = 'auto' | '16:9' | '4:3' | '1:1';

export interface StudioSettings {
  backendUrl: string;
  cameraSource: CameraSourceMode;
  hostCameraIndex: number;
  browserDeviceId: string;
  facingMode: 'user' | 'environment';
  targetFps: number;
  resolution: '640x480' | '1280x720';
  aspectRatio?: CameraAspectRatio;
  mirrorCamera: boolean;
  showLandmarks: boolean;
  showHandBodyLinks: boolean;
  showConfidence: boolean;
  showDiagnostics: boolean;
  enableHybridTracking: boolean;
  autoFullscreenCamera: boolean;
  ttsEngine: 'browser' | 'host_windows';
  speechRate: number;
  speechLang: string;
  autoSpeak: boolean;
  density: 'compact' | 'comfortable';
  reducedMotion: boolean;
}

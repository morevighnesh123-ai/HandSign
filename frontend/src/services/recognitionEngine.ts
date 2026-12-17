import {
  analyzeImageFile,
  cancelVideoAnalysisJob,
  clearSessionRecords,
  deleteSessionRecord,
  fetchCapabilities,
  fetchHostCameras,
  fetchHostTtsVoices,
  fetchSessions,
  pollVideoAnalysisJob,
  saveSessionRecord,
  speakViaHostWindows,
  startVideoAnalysisJob,
  stopHostWindowsSpeech,
  testBackendHealth,
} from './apiClient';
import { LiveRecognitionSocket, type LiveSocketCallbacks } from './liveSocket';
import type {
  CapabilitiesResponse,
  ImageAnalysisResponse,
  RecognitionMode,
  SessionRecord,
  VideoJobStatus,
} from '../types/handsign';

export interface LiveRecognitionConnection {
  connect(opts: {
    mode: RecognitionMode;
    showLandmarks: boolean;
    enableHybridTracking: boolean;
    source?: 'browser' | 'host';
    cameraIndex?: number;
    targetFps?: number;
    backendUrl?: string;
  }): void;
  updateConfig(
    config: Partial<{
      mode: RecognitionMode;
      showLandmarks: boolean;
      enableHybridTracking: boolean;
      source: 'browser' | 'host';
      cameraIndex: number;
      targetFps: number;
    }>
  ): void;
  canSendFrame(): boolean;
  sendFrame(dataUrl: string, meta?: { seq?: number; sentMs?: number }): boolean;
  sendBinaryFrame?(blob: Blob, meta?: { seq?: number; sentMs?: number }): Promise<boolean>;
  sendBinaryJpegBuffer?(jpegBuf: ArrayBuffer, meta?: { seq?: number; sentMs?: number }): boolean;
  stopHostCamera(): void;
  reset(): void;
  disconnect(): void;
}

export interface RecognitionEngineAdapter {
  checkHealth(backendOverride?: string): ReturnType<typeof testBackendHealth>;
  getCapabilities(backendOverride?: string): Promise<CapabilitiesResponse>;
  getHostCameras(backendOverride?: string): ReturnType<typeof fetchHostCameras>;
  createLiveConnection(callbacks: LiveSocketCallbacks): LiveRecognitionConnection;
  analyzeImage(
    file: File,
    route: 'alphabet' | 'numbers' | 'word' | 'legacy_static',
    renderOverlay?: boolean,
    backendOverride?: string
  ): Promise<ImageAnalysisResponse>;
  startVideoAnalysis(file: File, route: RecognitionMode, backendOverride?: string): Promise<VideoJobStatus>;
  getVideoJobStatus(jobId: string, backendOverride?: string): Promise<VideoJobStatus>;
  cancelVideoJob(jobId: string, backendOverride?: string): Promise<VideoJobStatus>;
  listSessions(backendOverride?: string): Promise<{
    sessions: SessionRecord[];
    stats: { total_sessions: number; total_words: number; total_events: number };
  }>;
  saveSession(
    payload: {
      mode: string;
      text: string;
      events?: Array<{ label: string; confidence?: number | null; time?: string }>;
      avg_confidence?: number | null;
      duration_sec?: number | null;
    },
    backendOverride?: string
  ): Promise<{ session: SessionRecord; stats: { total_sessions: number; total_words: number; total_events: number } }>;
  deleteSession(sessionId: string, backendOverride?: string): Promise<void>;
  clearSessions(backendOverride?: string): Promise<void>;
  getHostTtsVoices(backendOverride?: string): ReturnType<typeof fetchHostTtsVoices>;
  speakHostTts(
    text: string,
    rate?: number,
    voice?: string,
    backendOverride?: string
  ): Promise<{ ok: boolean; error?: string }>;
  stopHostTts(backendOverride?: string): Promise<void>;
}

export class HttpWebSocketRecognitionAdapter implements RecognitionEngineAdapter {
  checkHealth(backendOverride?: string) {
    return testBackendHealth(backendOverride);
  }
  getCapabilities(backendOverride?: string) {
    return fetchCapabilities(backendOverride);
  }
  getHostCameras(backendOverride?: string) {
    return fetchHostCameras(backendOverride);
  }
  createLiveConnection(callbacks: LiveSocketCallbacks): LiveRecognitionConnection {
    return new LiveRecognitionSocket(callbacks);
  }
  analyzeImage(
    file: File,
    route: 'alphabet' | 'numbers' | 'word' | 'legacy_static',
    renderOverlay = true,
    backendOverride?: string
  ) {
    return analyzeImageFile(file, route, renderOverlay, backendOverride);
  }
  startVideoAnalysis(file: File, route: RecognitionMode, backendOverride?: string) {
    return startVideoAnalysisJob(file, route, backendOverride);
  }
  getVideoJobStatus(jobId: string, backendOverride?: string) {
    return pollVideoAnalysisJob(jobId, backendOverride);
  }
  cancelVideoJob(jobId: string, backendOverride?: string) {
    return cancelVideoAnalysisJob(jobId, backendOverride);
  }
  listSessions(backendOverride?: string) {
    return fetchSessions(backendOverride);
  }
  saveSession(
    payload: {
      mode: string;
      text: string;
      events?: Array<{ label: string; confidence?: number | null; time?: string }>;
      avg_confidence?: number | null;
      duration_sec?: number | null;
    },
    backendOverride?: string
  ) {
    return saveSessionRecord(payload, backendOverride);
  }
  deleteSession(sessionId: string, backendOverride?: string) {
    return deleteSessionRecord(sessionId, backendOverride);
  }
  clearSessions(backendOverride?: string) {
    return clearSessionRecords(backendOverride);
  }
  getHostTtsVoices(backendOverride?: string) {
    return fetchHostTtsVoices(backendOverride);
  }
  speakHostTts(text: string, rate = 1.0, voice?: string, backendOverride?: string) {
    return speakViaHostWindows(text, rate, voice, backendOverride);
  }
  stopHostTts(backendOverride?: string) {
    return stopHostWindowsSpeech(backendOverride);
  }
}

let activeEngine: RecognitionEngineAdapter = new HttpWebSocketRecognitionAdapter();

export function setRecognitionEngineAdapter(adapter: RecognitionEngineAdapter): void {
  activeEngine = adapter;
}

export function getRecognitionEngine(): RecognitionEngineAdapter {
  return activeEngine;
}

export const recognitionEngine: RecognitionEngineAdapter = {
  checkHealth: (b) => activeEngine.checkHealth(b),
  getCapabilities: (b) => activeEngine.getCapabilities(b),
  getHostCameras: (b) => activeEngine.getHostCameras(b),
  createLiveConnection: (cb) => activeEngine.createLiveConnection(cb),
  analyzeImage: (f, r, o, b) => activeEngine.analyzeImage(f, r, o, b),
  startVideoAnalysis: (f, r, b) => activeEngine.startVideoAnalysis(f, r, b),
  getVideoJobStatus: (id, b) => activeEngine.getVideoJobStatus(id, b),
  cancelVideoJob: (id, b) => activeEngine.cancelVideoJob(id, b),
  listSessions: (b) => activeEngine.listSessions(b),
  saveSession: (p, b) => activeEngine.saveSession(p, b),
  deleteSession: (id, b) => activeEngine.deleteSession(id, b),
  clearSessions: (b) => activeEngine.clearSessions(b),
  getHostTtsVoices: (b) => activeEngine.getHostTtsVoices(b),
  speakHostTts: (t, r, v, b) => activeEngine.speakHostTts(t, r, v, b),
  stopHostTts: (b) => activeEngine.stopHostTts(b),
};

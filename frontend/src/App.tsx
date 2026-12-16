import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Command,
  Hash,
  HelpCircle,
  History,
  Info,
  Keyboard,
  LayoutDashboard,
  Maximize2,
  Menu,
  Minimize2,
  Palette,
  RefreshCw,
  Search,
  Settings,
  Sparkles,
  Target,
  Type,
  Video,
  Volume2,
  WifiOff,
  X,
} from 'lucide-react';
import { CameraViewfinder } from './components/CameraViewfinder';
import { ConfidenceBadge } from './components/ConfidenceBadge';
import { HandSignLogo } from './components/StudioDiagrams';
import { ALPHABET_DATA, NUMBERS_DATA, WORD_GESTURE_CATALOG } from './data/signCatalog';
import { DashboardScreen } from './screens/DashboardScreen';
import { HistoryScreen } from './screens/HistoryScreen';
import { HelpScreen } from './screens/HelpScreen';
import { LiveTranslateScreen } from './screens/LiveTranslateScreen';
import { PracticeScreen } from './screens/PracticeScreen';
import { AlphabetScreen, GestureLibraryScreen, NumbersScreen } from './screens/ReferenceScreens';
import { SettingsScreen } from './screens/SettingsScreen';
import { getSavedBackendUrl } from './services/backendConnection';
import {
  captureVideoFrameJpeg,
  getRecommendedStreamProfile,
  openBrowserCamera,
  stopMediaStream,
} from './services/cameraService';
import { subscribeAppLifecycle } from './services/lifecycle';
import type { SocketConnectionStatus } from './services/liveSocket';
import {
  detectPlatform,
  getRuntimeInjectedBackendUrl,
  setRuntimeInjectedBackendUrl,
} from './services/platform';
import {
  fetchTauriBackendStatus,
  restartTauriBackend,
  subscribeTauriBackendStatus,
  type TauriBackendStatus,
} from './services/tauriBackend';
import { recognitionEngine, type LiveRecognitionConnection } from './services/recognitionEngine';
import {
  appStorage,
  initializePlatformStorage,
  parseJsonValue,
  readSyncJson,
  readSyncStorage,
} from './services/storage';
import { resolveTtsAvailability, ttsAdapter } from './services/ttsAdapter';
import type { TtsStatus, TtsVoiceItem } from './services/ttsService';
import { ACCENT_INKS, STUDIO_THEMES } from './theme/studioTokens';
import type {
  AccentId,
  CameraConnectionState,
  CapabilitiesResponse,
  LivePredictionMessage,
  PageId,
  RecognitionMode,
  RecognitionState,
  SessionRecord,
  StudioSettings,
  ThemeId,
  TimelineEvent,
} from './types/handsign';

const STORAGE_SETTINGS_KEY = 'handsign_studio_settings_v1';
const STORAGE_THEME_KEY = 'handsign_theme_id_v1';
const STORAGE_ACCENT_KEY = 'handsign_accent_id_v1';

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
}

const DEFAULT_SETTINGS: StudioSettings = {
  backendUrl: getSavedBackendUrl(),
  cameraSource: 'browser',
  hostCameraIndex: 0,
  browserDeviceId: '',
  facingMode: 'user',
  targetFps: 18,
  resolution: '640x480',
  mirrorCamera: true,
  showLandmarks: true,
  showHandBodyLinks: true,
  showConfidence: true,
  showDiagnostics: false,
  enableHybridTracking: false,
  autoFullscreenCamera: false,
  ttsEngine: 'browser',
  speechRate: 1.0,
  speechLang: 'en-IN',
  autoSpeak: false,
  density: 'comfortable',
  reducedMotion: false,
};

function loadSavedJson<T>(key: string, fallback: T): T {
  return readSyncJson(key, fallback);
}

class StudioErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || 'Unexpected UI error.' };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#09090B] text-zinc-100 flex items-center justify-center p-6">
          <div className="max-w-md w-full rounded-2xl border border-white/10 bg-[#121216] p-6 space-y-4">
            <div className="flex items-center gap-2 text-amber-400">
              <AlertTriangle className="w-5 h-5" />
              <h2 className="text-sm font-semibold">HandSign Studio Recovery</h2>
            </div>
            <p className="text-xs text-zinc-400 leading-relaxed">{this.state.message}</p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold"
            >
              Reload Interface
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export function HandSignStudioApp() {
  // Appearance & Layout State
  const [themeId, setThemeId] = useState<ThemeId>(() => {
    const raw = readSyncStorage(STORAGE_THEME_KEY) as ThemeId | null;
    return raw && raw in STUDIO_THEMES ? raw : 'obsidian';
  });
  const [accentId, setAccentId] = useState<AccentId>(() => {
    const raw = readSyncStorage(STORAGE_ACCENT_KEY) as AccentId | null;
    return raw && raw in ACCENT_INKS ? raw : 'indigo';
  });
  const [settings, setSettings] = useState<StudioSettings>(() => {
    const loaded = loadSavedJson(STORAGE_SETTINGS_KEY, DEFAULT_SETTINGS);
    if (detectPlatform() === 'tauri') {
      return { ...loaded, backendUrl: getRuntimeInjectedBackendUrl() || '' };
    }
    return loaded;
  });
  const [activePage, setActivePage] = useState<PageId>('dashboard');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [signsMenuOpen, setSignsMenuOpen] = useState(true);
  const [isCameraFullscreen, setIsCameraFullscreen] = useState(false);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [commandQuery, setCommandQuery] = useState('');
  const [quickRefOpen, setQuickRefOpen] = useState(false);
  const [shortcutsModalOpen, setShortcutsModalOpen] = useState(false);
  const [themeMenuOpen, setThemeMenuOpen] = useState(false);
  const [deferredInstallPrompt, setDeferredInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);

  // Toast State
  const [toasts, setToasts] = useState<Array<{ id: number; message: string; type: 'info' | 'success' | 'warning' | 'error' }>>([]);
  const addToast = useCallback((message: string, type: 'info' | 'success' | 'warning' | 'error' = 'info') => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-3), { id, message, type }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3600);
  }, []);

  // Backend Capabilities & Sessions
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [tauriBackend, setTauriBackend] = useState<TauriBackendStatus | null>(() =>
    detectPlatform() === 'tauri'
      ? {
          phase: getRuntimeInjectedBackendUrl() ? 'ready' : 'starting',
          url: getRuntimeInjectedBackendUrl(),
          wsUrl: null,
          port: null,
          message: getRuntimeInjectedBackendUrl()
            ? 'Connected to local HandSign backend.'
            : 'Starting local HandSign recognition backend...',
          detail: null,
          mode: 'Bundled Sidecar',
          pid: null,
          startupMs: null,
        }
      : null
  );
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [sessionsStats, setSessionsStats] = useState({ total_sessions: 0, total_words: 0, total_events: 0 });
  const [masteredAlphabets, setMasteredAlphabets] = useState<string[]>(() =>
    readSyncJson<string[]>('handsign_mastered_alpha', [])
  );
  const [masteredNumbers, setMasteredNumbers] = useState<string[]>(() =>
    readSyncJson<string[]>('handsign_mastered_nums', [])
  );

  // Recognition & Camera State
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>('alphabet');
  const [cameraState, setCameraState] = useState<CameraConnectionState>('idle');
  const [cameraErrorMsg, setCameraErrorMsg] = useState<string | null>(null);
  const [socketStatus, setSocketStatus] = useState<SocketConnectionStatus>('disconnected');
  const [latestPrediction, setLatestPrediction] = useState<LivePredictionMessage | null>(null);
  const [hostPreviewUrl, setHostPreviewUrl] = useState<string | null>(null);
  const [recentTimeline, setRecentTimeline] = useState<TimelineEvent[]>([]);

  // Sentence Builder State (clean separation between character stream and word stream)
  const [sentence, setSentence] = useState('');
  const [currentWordLetters, setCurrentWordLetters] = useState<string[]>([]);
  const [isManualEdit, setIsManualEdit] = useState(false);
  const [undoStack, setUndoStack] = useState<Array<{ sentence: string; letters: string[] }>>([]);

  // Practice Target State
  const [practiceTarget, setPracticeTarget] = useState<{ category: RecognitionMode; value: string }>({
    category: 'alphabet',
    value: 'A',
  });
  const [practiceLaunchMode, setPracticeLaunchMode] = useState<'webcam' | 'media'>('webcam');

  // TTS State
  const [voices, setVoices] = useState<TtsVoiceItem[]>([]);
  const [hostVoices, setHostVoices] = useState<Array<{ name: string; lang: string }>>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState('');
  const [ttsStatus, setTtsStatus] = useState<TtsStatus>('idle');

  // Refs for High-Frequency Video, Navigation History, & Lifecycle Safety
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fullscreenVideoRef = useRef<HTMLVideoElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const framePumpTimerRef = useRef<number | null>(null);
  const socketRef = useRef<LiveRecognitionConnection | null>(null);
  const lastAcceptedEventSigRef = useRef<string | null>(null);
  const cameraLaunchSeqRef = useRef(0);
  const resumeCameraOnForegroundRef = useRef(false);
  const pageHistoryRef = useRef<PageId[]>([]);
  const cameraStateRef = useRef<CameraConnectionState>('idle');
  cameraStateRef.current = cameraState;
  const activePageRef = useRef<PageId>('dashboard');
  activePageRef.current = activePage;
  const autoSpeakRef = useRef(settings.autoSpeak);
  autoSpeakRef.current = settings.autoSpeak;

  // Derived Theme Tokens
  const activeTheme = STUDIO_THEMES[themeId] || STUDIO_THEMES.obsidian;
  const darkMode = activeTheme.mode === 'dark';
  const accent = ACCENT_INKS[accentId] || ACCENT_INKS.indigo;
  const accentText = darkMode ? accent.textDark : accent.textLight;
  const accentSoft = darkMode ? accent.softDark : accent.softLight;
  const padCard = settings.density === 'compact' ? 'p-3.5 sm:p-4' : 'p-4 sm:p-5';

  const navigateTo = useCallback((next: PageId) => {
    setActivePage((prev) => {
      if (prev !== next) {
        pageHistoryRef.current = [...pageHistoryRef.current.slice(-15), prev];
      }
      return next;
    });
  }, []);

  // Hydrate native Capacitor Preferences (migrating non-empty localStorage once safely)
  useEffect(() => {
    let active = true;
    void initializePlatformStorage().then((hydrated) => {
      if (!active) return;
      const savedTheme = hydrated[STORAGE_THEME_KEY] as ThemeId | undefined;
      if (savedTheme && savedTheme in STUDIO_THEMES) setThemeId(savedTheme);
      const savedAccent = hydrated[STORAGE_ACCENT_KEY] as AccentId | undefined;
      if (savedAccent && savedAccent in ACCENT_INKS) setAccentId(savedAccent);
      const savedSettingsRaw = hydrated[STORAGE_SETTINGS_KEY];
      const savedUrl = hydrated['handsign_backend_url'];
      if (savedSettingsRaw || savedUrl) {
        setSettings((prev) => {
          const merged = savedSettingsRaw ? parseJsonValue(savedSettingsRaw, prev) : prev;
          if (detectPlatform() === 'tauri') {
            return { ...merged, backendUrl: getRuntimeInjectedBackendUrl() || prev.backendUrl || '' };
          }
          return savedUrl ? { ...merged, backendUrl: savedUrl } : merged;
        });
      }
      if (hydrated['handsign_mastered_alpha']) {
        setMasteredAlphabets(parseJsonValue(hydrated['handsign_mastered_alpha'], []));
      }
      if (hydrated['handsign_mastered_nums']) {
        setMasteredNumbers(parseJsonValue(hydrated['handsign_mastered_nums'], []));
      }
    });
    return () => {
      active = false;
    };
  }, []);

  // Persist user preferences cleanly via platform storage adapter
  useEffect(() => {
    void appStorage.setItem(STORAGE_THEME_KEY, themeId);
  }, [themeId]);

  useEffect(() => {
    void appStorage.setItem(STORAGE_ACCENT_KEY, accentId);
  }, [accentId]);

  useEffect(() => {
    const toPersist =
      detectPlatform() === 'tauri' ? { ...settings, backendUrl: '' } : settings;
    void appStorage.setJson(STORAGE_SETTINGS_KEY, toPersist);
  }, [settings]);

  useEffect(() => {
    void appStorage.setJson('handsign_mastered_alpha', masteredAlphabets);
  }, [masteredAlphabets]);

  useEffect(() => {
    void appStorage.setJson('handsign_mastered_nums', masteredNumbers);
  }, [masteredNumbers]);

  // Capture PWA beforeinstallprompt
  useEffect(() => {
    const handler = (e: Event) => {
      e.preventDefault();
      setDeferredInstallPrompt(e as BeforeInstallPromptEvent);
    };
    window.addEventListener('beforeinstallprompt', handler);
    return () => window.removeEventListener('beforeinstallprompt', handler);
  }, []);

  const applyTauriStatus = useCallback((snap: TauriBackendStatus) => {
    setTauriBackend(snap);
    if (snap.phase === 'ready' && snap.url) {
      setRuntimeInjectedBackendUrl(snap.url);
      setSettings((prev) => (prev.backendUrl === snap.url ? prev : { ...prev, backendUrl: snap.url! }));
      setBackendError(null);
    } else if (snap.phase === 'starting' || snap.phase === 'connecting') {
      setBackendError(null);
    } else if (snap.phase === 'failed' || snap.phase === 'stopped') {
      setRuntimeInjectedBackendUrl(null);
      setBackendError(snap.detail ? `${snap.message} — ${snap.detail}` : snap.message);
    }
  }, []);

  useEffect(() => {
    if (detectPlatform() !== 'tauri') return;
    let active = true;
    const unlisten = subscribeTauriBackendStatus((snap) => {
      if (active) applyTauriStatus(snap);
    });
    void fetchTauriBackendStatus().then((snap) => {
      if (active && snap) applyTauriStatus(snap);
    });
    return () => {
      active = false;
      unlisten();
    };
  }, [applyTauriStatus]);

  const handleRestartTauriBackend = useCallback(async () => {
    if (detectPlatform() !== 'tauri') return;
    setRuntimeInjectedBackendUrl(null);
    setSettings((prev) => ({ ...prev, backendUrl: '' }));
    setBackendError(null);
    const snap = await restartTauriBackend();
    if (snap) applyTauriStatus(snap);
  }, [applyTauriStatus]);

  // Load real capabilities + sessions from recognition engine adapter
  const loadBackendData = useCallback(async () => {
    const plat = detectPlatform();
    if (plat === 'capacitor' && !settings.backendUrl.trim()) {
      setBackendError(
        'Enter your Windows laptop Wi-Fi IP (for example http://192.168.1.100:8000) under Settings → Connection.'
      );
      return;
    }
    if (plat === 'tauri' && !settings.backendUrl.trim()) {
      return;
    }
    try {
      const [caps, sessData] = await Promise.all([
        recognitionEngine.getCapabilities(settings.backendUrl),
        recognitionEngine.listSessions(settings.backendUrl),
      ]);
      setCapabilities(caps);
      setSessions(sessData.sessions);
      setSessionsStats(sessData.stats);
      setBackendError(null);
      if (resolveTtsAvailability(caps).hostOfflineSupported) {
        recognitionEngine
          .getHostTtsVoices(settings.backendUrl)
          .then((res) => setHostVoices(res.voices || []))
          .catch(() => {});
      }
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : 'Unable to reach Python HandSign backend.');
    }
  }, [settings.backendUrl]);

  useEffect(() => {
    loadBackendData();
  }, [loadBackendData]);

  // Load Device Voices (Browser SpeechSynthesis or Capacitor Android TTS) & cleanup on unmount
  useEffect(() => {
    let mounted = true;
    const sync = () => {
      void ttsAdapter.listDeviceVoices().then((list) => {
        if (mounted) setVoices(list);
      });
    };
    sync();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.onvoiceschanged = sync;
    }
    return () => {
      mounted = false;
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.onvoiceschanged = null;
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  // Sentence Builder Computed Text & Undo Helpers
  const fullComposedText = useMemo(() => {
    const pending = currentWordLetters.join('');
    if (!sentence && !pending) return '';
    if (!pending) return sentence;
    if (!sentence) return pending;
    return `${sentence} ${pending}`;
  }, [sentence, currentWordLetters]);

  const pushUndo = useCallback(() => {
    setUndoStack((prev) => [...prev.slice(-24), { sentence, letters: currentWordLetters }]);
  }, [sentence, currentWordLetters]);

  const handleSpeak = useCallback(
    (overrideText?: string) => {
      const target = (overrideText !== undefined ? overrideText : fullComposedText).trim();
      void ttsAdapter.speak(target, {
        engine: settings.ttsEngine,
        rate: settings.speechRate,
        lang: settings.speechLang,
        voiceURI: selectedVoiceURI,
        backendUrl: settings.backendUrl,
        onStatus: setTtsStatus,
        onError: (msg) => addToast(msg, 'warning'),
      });
    },
    [fullComposedText, settings.ttsEngine, settings.speechRate, settings.speechLang, settings.backendUrl, selectedVoiceURI, addToast]
  );

  const handleStopSpeech = useCallback(() => {
    ttsAdapter.stop(settings.ttsEngine, setTtsStatus, settings.backendUrl);
  }, [settings.ttsEngine, settings.backendUrl]);

  const appendConfirmedToken = useCallback(
    (label: string, category: 'Alphabet' | 'Numbers' | 'Gestures', scorePercent: number | null) => {
      pushUndo();
      if (category === 'Gestures') {
        const cleanWord = label.trim().toUpperCase();
        setSentence((prev) => {
          const pending = currentWordLetters.join('');
          return [prev, pending, cleanWord].filter(Boolean).join(' ');
        });
        setCurrentWordLetters([]);
        if (autoSpeakRef.current) handleSpeak(cleanWord);
      } else {
        setCurrentWordLetters((prev) => [...prev, label]);
        if (autoSpeakRef.current) handleSpeak(label);
      }
      setRecentTimeline((prev) => [
        {
          label,
          category,
          confidence: scorePercent,
          state: 'CONFIRMED',
          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
        },
        ...prev.slice(0, 19),
      ]);
    },
    [pushUndo, currentWordLetters, handleSpeak]
  );

  // Stop & cleanup live WebSocket + Camera stream cleanly (invalidating pending launches)
  const stopCamera = useCallback(() => {
    cameraLaunchSeqRef.current += 1;
    if (framePumpTimerRef.current !== null) {
      window.clearInterval(framePumpTimerRef.current);
      framePumpTimerRef.current = null;
    }
    if (socketRef.current) {
      socketRef.current.stopHostCamera();
      socketRef.current.disconnect();
      socketRef.current = null;
    }
    stopMediaStream(mediaStreamRef.current);
    mediaStreamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    if (fullscreenVideoRef.current) fullscreenVideoRef.current.srcObject = null;
    setHostPreviewUrl(null);
    setCameraState('idle');
    setLatestPrediction(null);
    setSocketStatus('disconnected');
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  // Attach browser video stream when switching active page or fullscreen modal
  useEffect(() => {
    if (settings.cameraSource !== 'browser' || cameraState !== 'connected' || !mediaStreamRef.current) return;
    const el = isCameraFullscreen ? fullscreenVideoRef.current : videoRef.current;
    if (el && el.srcObject !== mediaStreamRef.current) {
      el.srcObject = mediaStreamRef.current;
    }
  }, [isCameraFullscreen, cameraState, settings.cameraSource, activePage]);

  // Release camera cleanly when leaving active recognition screens (Dashboard, Translate, Practice)
  useEffect(() => {
    const usesCamera =
      isCameraFullscreen ||
      activePage === 'dashboard' ||
      activePage === 'translate' ||
      activePage === 'practice';
    if (!usesCamera && (cameraState === 'connected' || cameraState === 'initializing')) {
      stopCamera();
    }
  }, [activePage, isCameraFullscreen, cameraState, stopCamera]);

  // Start Real Recognition Session (Browser WebRTC OR Host PC Webcam) with overlap protection
  const startCamera = useCallback(
    async (overrideSource?: 'browser' | 'host') => {
      stopCamera();
      const launchSeq = cameraLaunchSeqRef.current;
      const source = overrideSource || settings.cameraSource;
      setCameraErrorMsg(null);
      setCameraState('initializing');

      let stream: MediaStream | null = null;
      if (source === 'browser') {
        const res = await openBrowserCamera({
          deviceId: settings.browserDeviceId || undefined,
          facingMode: settings.facingMode,
          resolution: settings.resolution,
        });
        // Prevent leaked parallel streams if Stop Camera or another Start ran during permission prompt.
        if (launchSeq !== cameraLaunchSeqRef.current) {
          stopMediaStream(res.stream || null);
          return;
        }
        if (!res.ok || !res.stream) {
          setCameraErrorMsg(res.message || 'Unable to start camera.');
          if (res.errorType === 'https_required') setCameraState('https_required');
          else if (res.errorType === 'permission_denied') setCameraState('permission_denied');
          else setCameraState('error');
          addToast(res.message || 'Camera initialization failed.', 'warning');
          return;
        }
        stream = res.stream;
        mediaStreamRef.current = stream;
        if (videoRef.current) videoRef.current.srcObject = stream;
        if (fullscreenVideoRef.current) fullscreenVideoRef.current.srcObject = stream;
      }

      const streamProfile = getRecommendedStreamProfile(detectPlatform() === 'capacitor');
      const effectiveFps = Math.max(5, Math.min(streamProfile.maxFps, settings.targetFps));

      const socket = recognitionEngine.createLiveConnection({
        onStatusChange: (status, detail) => {
          setSocketStatus(status);
          if (status === 'error' && detail) {
            setBackendError(detail);
          } else if (status === 'connected') {
            setBackendError(null);
          }
        },
        onReady: (msg) => {
          if (msg.warnings && msg.warnings.length > 0) {
            addToast(msg.warnings[0], 'warning');
          }
        },
        onPrediction: (pred) => {
          setLatestPrediction(pred);
          if (pred.preview) setHostPreviewUrl(pred.preview);
          if (pred.accepted_event) {
            const sig = `${pred.accepted_event.label}:${pred.accepted_event.start_ms}`;
            if (lastAcceptedEventSigRef.current !== sig) {
              lastAcceptedEventSigRef.current = sig;
              appendConfirmedToken(
                pred.accepted_event.label,
                pred.accepted_event.category,
                pred.confidence !== null ? Math.round(pred.confidence * 100) : Math.round(pred.accepted_event.score * 100)
              );
            }
          }
        },
        onError: (message) => {
          addToast(message, 'error');
        },
      });
      socketRef.current = socket;
      socket.connect({
        mode: recognitionMode,
        showLandmarks: settings.showLandmarks,
        enableHybridTracking: settings.enableHybridTracking,
        source,
        cameraIndex: settings.hostCameraIndex,
        targetFps: effectiveFps,
        backendUrl: settings.backendUrl,
      });

      setCameraState('connected');
      if (settings.autoFullscreenCamera) setIsCameraFullscreen(true);

      if (source === 'browser') {
        if (!captureCanvasRef.current) captureCanvasRef.current = document.createElement('canvas');
        const intervalMs = Math.max(35, Math.round(1000 / effectiveFps));
        framePumpTimerRef.current = window.setInterval(() => {
          if (!socketRef.current?.canSendFrame()) return;
          const activeEl = fullscreenVideoRef.current?.srcObject ? fullscreenVideoRef.current : videoRef.current;
          if (!activeEl || !captureCanvasRef.current) return;
          const frameDataUrl = captureVideoFrameJpeg(
            activeEl,
            captureCanvasRef.current,
            streamProfile.maxWidth,
            streamProfile.jpegQuality
          );
          if (frameDataUrl) socketRef.current.sendFrame(frameDataUrl);
        }, intervalMs);
      }
    },
    [
      stopCamera,
      settings.cameraSource,
      settings.browserDeviceId,
      settings.facingMode,
      settings.resolution,
      settings.hostCameraIndex,
      settings.targetFps,
      settings.showLandmarks,
      settings.enableHybridTracking,
      settings.backendUrl,
      settings.autoFullscreenCamera,
      recognitionMode,
      addToast,
      appendConfirmedToken,
    ]
  );

  // Sync live mode / overlay toggles cleanly to open WebSocket without stopping camera
  useEffect(() => {
    socketRef.current?.updateConfig({
      mode: recognitionMode,
      showLandmarks: settings.showLandmarks,
      enableHybridTracking: settings.enableHybridTracking,
    });
  }, [recognitionMode, settings.showLandmarks, settings.enableHybridTracking]);

  const handleSwitchCameraSource = useCallback(() => {
    const next = settings.cameraSource === 'browser' ? 'host' : 'browser';
    stopCamera();
    setSettings((s) => ({ ...s, cameraSource: next }));
    addToast(
      `Camera source set to ${next === 'browser' ? 'Device Browser Camera' : 'Host PC OpenCV Webcam'}.`,
      'info'
    );
  }, [settings.cameraSource, stopCamera, addToast]);

  const handleFlipBrowserCamera = useCallback(() => {
    const nextFacing = settings.facingMode === 'user' ? 'environment' : 'user';
    setSettings((s) => ({
      ...s,
      facingMode: nextFacing,
      browserDeviceId: '',
      mirrorCamera: nextFacing === 'user',
    }));
    if (cameraState === 'connected' && settings.cameraSource === 'browser') {
      window.setTimeout(() => startCamera('browser'), 60);
    }
  }, [settings.facingMode, settings.cameraSource, cameraState, startCamera]);

  // Sentence Editing Handlers
  const handleCommitSpace = useCallback(() => {
    pushUndo();
    setSentence((prev) => {
      const pending = currentWordLetters.join('');
      if (pending) return prev ? `${prev} ${pending}` : pending;
      return prev ? `${prev} ` : '';
    });
    setCurrentWordLetters([]);
  }, [pushUndo, currentWordLetters]);

  const handleBackspace = useCallback(() => {
    pushUndo();
    if (currentWordLetters.length > 0) {
      setCurrentWordLetters((prev) => prev.slice(0, -1));
    } else if (sentence.length > 0) {
      setSentence((prev) => prev.slice(0, -1));
    }
  }, [pushUndo, currentWordLetters, sentence]);

  const handleClearWord = useCallback(() => {
    if (!currentWordLetters.length) return;
    pushUndo();
    setCurrentWordLetters([]);
  }, [pushUndo, currentWordLetters]);

  const handleClearSentence = useCallback(() => {
    if (!fullComposedText) return;
    pushUndo();
    setSentence('');
    setCurrentWordLetters([]);
    addToast('Sentence cleared.', 'info');
  }, [pushUndo, fullComposedText, addToast]);

  const handleUndo = useCallback(() => {
    setUndoStack((prev) => {
      if (!prev.length) return prev;
      const top = prev[prev.length - 1];
      setSentence(top.sentence);
      setCurrentWordLetters(top.letters);
      return prev.slice(0, -1);
    });
  }, []);

  const handleInsertPunctuation = useCallback(
    (mark: string) => {
      pushUndo();
      setSentence((prev) => {
        const pending = currentWordLetters.join('');
        const combined = [prev, pending].filter(Boolean).join(' ').trimEnd();
        return combined ? `${combined}${mark}` : mark;
      });
      setCurrentWordLetters([]);
    },
    [pushUndo, currentWordLetters]
  );

  const handleManualTextChange = useCallback(
    (nextText: string) => {
      pushUndo();
      setSentence(nextText);
      setCurrentWordLetters([]);
    },
    [pushUndo]
  );

  const handleCopyText = useCallback(
    async (text = fullComposedText) => {
      if (!text.trim()) {
        addToast('Nothing to copy yet.', 'warning');
        return;
      }
      try {
        await navigator.clipboard.writeText(text);
        addToast('Copied sentence to clipboard.', 'success');
      } catch {
        addToast('Clipboard permission unavailable in this browser.', 'warning');
      }
    },
    [fullComposedText, addToast]
  );

  const handleDownloadTxt = useCallback(() => {
    if (!fullComposedText.trim()) return;
    const blob = new Blob([fullComposedText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `handsign-${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }, [fullComposedText]);

  const handleSaveSession = useCallback(
    async (overrideText?: string, overrideMode?: string) => {
      const txt = (overrideText ?? fullComposedText).trim();
      if (!txt) {
        addToast('Cannot save an empty sentence.', 'warning');
        return;
      }
      try {
        const confVals = recentTimeline
          .map((e) => e.confidence)
          .filter((c): c is number => c !== null);
        const avgConf = confVals.length
          ? Math.round(confVals.reduce((a, b) => a + b, 0) / confVals.length)
          : null;
        const res = await recognitionEngine.saveSession(
          {
            mode: overrideMode || recognitionMode,
            text: txt,
            events: recentTimeline.slice(0, 30),
            avg_confidence: avgConf,
          },
          settings.backendUrl
        );
        setSessions((prev) => [res.session, ...prev]);
        setSessionsStats(res.stats);
        addToast('Session saved to history.', 'success');
      } catch (err) {
        addToast(err instanceof Error ? err.message : 'Unable to save session.', 'error');
      }
    },
    [fullComposedText, recognitionMode, recentTimeline, settings.backendUrl, addToast]
  );

  const handleDeleteSession = useCallback(
    async (id: string) => {
      try {
        await recognitionEngine.deleteSession(id, settings.backendUrl);
        setSessions((prev) => prev.filter((s) => s.id !== id));
        setSessionsStats((prev) => ({ ...prev, total_sessions: Math.max(0, prev.total_sessions - 1) }));
        addToast('Session deleted.', 'info');
      } catch (err) {
        addToast(err instanceof Error ? err.message : 'Failed to delete session.', 'error');
      }
    },
    [settings.backendUrl, addToast]
  );

  const handleClearAllSessions = useCallback(async () => {
    try {
      await recognitionEngine.clearSessions(settings.backendUrl);
      setSessions([]);
      setSessionsStats({ total_sessions: 0, total_words: 0, total_events: 0 });
      addToast('All saved sessions cleared.', 'info');
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Failed to clear history.', 'error');
    }
  }, [settings.backendUrl, addToast]);

  // Subscribe to native & web lifecycle events (background/pause/screen lock, foreground, network, Android back)
  useEffect(() => {
    return subscribeAppLifecycle({
      onBackground: () => {
        const wasActive =
          cameraStateRef.current === 'connected' || cameraStateRef.current === 'initializing';
        resumeCameraOnForegroundRef.current = wasActive;
        if (wasActive) {
          stopCamera();
        }
        handleStopSpeech();
      },
      onForeground: () => {
        void loadBackendData();
        if (resumeCameraOnForegroundRef.current) {
          resumeCameraOnForegroundRef.current = false;
          const page = activePageRef.current;
          if (page === 'dashboard' || page === 'translate' || page === 'practice') {
            void startCamera();
          }
        }
      },
      onOffline: () => {
        setBackendError('Device appears offline. Reconnect to the same Wi-Fi network as your laptop.');
      },
      onOnline: () => {
        void loadBackendData();
      },
      onAndroidBack: () => {
        if (commandPaletteOpen) {
          setCommandPaletteOpen(false);
          return true;
        }
        if (quickRefOpen) {
          setQuickRefOpen(false);
          return true;
        }
        if (shortcutsModalOpen) {
          setShortcutsModalOpen(false);
          return true;
        }
        if (themeMenuOpen) {
          setThemeMenuOpen(false);
          return true;
        }
        if (isCameraFullscreen) {
          setIsCameraFullscreen(false);
          return true;
        }
        if (sidebarOpen) {
          setSidebarOpen(false);
          return true;
        }
        const prev = pageHistoryRef.current.pop();
        if (prev && prev !== activePageRef.current) {
          setActivePage(prev);
          return true;
        }
        if (activePageRef.current !== 'dashboard') {
          setActivePage('dashboard');
          return true;
        }
        stopCamera();
        return false;
      },
    });
  }, [
    stopCamera,
    startCamera,
    handleStopSpeech,
    loadBackendData,
    commandPaletteOpen,
    quickRefOpen,
    shortcutsModalOpen,
    themeMenuOpen,
    isCameraFullscreen,
    sidebarOpen,
  ]);

  // Global keyboard shortcuts (paused during active typing)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      const editing = tag === 'input' || tag === 'textarea' || tag === 'select';
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandPaletteOpen((o) => !o);
        return;
      }
      if (e.key === 'Escape') {
        setCommandPaletteOpen(false);
        setQuickRefOpen(false);
        setIsCameraFullscreen(false);
        setShortcutsModalOpen(false);
        setThemeMenuOpen(false);
        return;
      }
      if (editing) return;
      if (e.key.toLowerCase() === 'f' && (activePage === 'translate' || activePage === 'dashboard' || isCameraFullscreen)) {
        e.preventDefault();
        setIsCameraFullscreen((v) => !v);
      } else if (e.code === 'Space' && (activePage === 'translate' || isCameraFullscreen)) {
        e.preventDefault();
        if (cameraState === 'connected') stopCamera();
        else startCamera();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && activePage === 'translate') {
        e.preventDefault();
        handleUndo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activePage, isCameraFullscreen, cameraState, startCamera, stopCamera, handleUndo]);

  const recognitionState: RecognitionState =
    cameraState !== 'connected'
      ? 'DISCONNECTED'
      : latestPrediction?.recognition_state || 'NO_HAND';

  const cameraProps = {
    videoRef,
    cameraState,
    cameraSource: settings.cameraSource,
    socketStatus,
    hostPreviewUrl,
    errorMessage: cameraErrorMsg,
    mirrorCamera: settings.mirrorCamera,
    showLandmarks: settings.showLandmarks,
    showLinks: settings.showHandBodyLinks,
    onStart: () => startCamera(),
    onStop: stopCamera,
    onToggleSource: handleSwitchCameraSource,
    onToggleLandmarks: () => setSettings((s) => ({ ...s, showLandmarks: !s.showLandmarks })),
    onToggleMirror: () => setSettings((s) => ({ ...s, mirrorCamera: !s.mirrorCamera })),
    onFullscreen: () => setIsCameraFullscreen(true),
    onFlipBrowserCamera: handleFlipBrowserCamera,
  };

  const openPracticeWith = (category: RecognitionMode, value: string) => {
    setPracticeTarget({ category, value });
    setPracticeLaunchMode('webcam');
    navigateTo('practice');
    setQuickRefOpen(false);
    setIsCameraFullscreen(false);
    setSidebarOpen(false);
  };

  const navItemClass = (active: boolean) =>
    `w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-xs font-medium hs-press ${
      active ? `${accentSoft} border` : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
    }`;

  const pageTitles: Record<PageId, string> = {
    dashboard: 'Dashboard',
    translate: 'Live Translate Studio',
    alphabet: 'Alphabets (A–Z)',
    numbers: 'Numbers (0–9)',
    gestures: 'Word Mode Vocabulary',
    practice: 'Practice & Media Analyzer',
    history: 'Translation History',
    settings: 'Settings & Connection',
    help: 'Help & Mobile Setup',
  };

  const mobileNavItems: Array<{ id: PageId; label: string; icon: React.ReactNode }> = [
    { id: 'dashboard', label: 'Home', icon: <LayoutDashboard className="w-4 h-4" /> },
    { id: 'translate', label: 'Translate', icon: <Video className="w-4 h-4" /> },
    { id: 'practice', label: 'Practice', icon: <Target className="w-4 h-4" /> },
    { id: 'gestures', label: 'Library', icon: <Sparkles className="w-4 h-4" /> },
    { id: 'settings', label: 'Settings', icon: <Settings className="w-4 h-4" /> },
  ];

  return (
    <div
      className={`min-h-screen flex ${activeTheme.bgPage} ${settings.reducedMotion ? 'reduced-motion' : ''} pt-safe`}
    >
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-xs lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* SIDEBAR (Desktop persistent / Mobile drawer) */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-64 border-r flex flex-col justify-between transition-transform duration-200 lg:sticky lg:top-0 lg:h-screen lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        } ${activeTheme.bgSidebar}`}
      >
        <div className="p-4 space-y-5 overflow-y-auto">
          <div className="flex items-center justify-between">
            <button
              type="button"
              onClick={() => {
                navigateTo('dashboard');
                setSidebarOpen(false);
              }}
              className="flex items-center gap-2.5 text-left"
            >
              <HandSignLogo size={32} accentHex={accent.hexPrimary} darkMode={darkMode} />
              <div>
                <div className="text-sm font-bold tracking-tight">HandSign</div>
                <div className={`text-[10px] font-mono ${activeTheme.textMuted}`}>ISL STUDIO</div>
              </div>
            </button>
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              className={`lg:hidden p-1.5 rounded-lg border ${activeTheme.btnSecondary}`}
              aria-label="Close navigation menu"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <nav className="space-y-1">
            <button type="button" onClick={() => { navigateTo('dashboard'); setSidebarOpen(false); }} className={navItemClass(activePage === 'dashboard')}>
              <span className="flex items-center gap-2.5">
                <LayoutDashboard className="w-4 h-4" style={{ color: activePage === 'dashboard' ? accent.hexPrimary : undefined }} />
                <span>Dashboard</span>
              </span>
            </button>

            <button type="button" onClick={() => { navigateTo('translate'); setSidebarOpen(false); }} className={navItemClass(activePage === 'translate')}>
              <span className="flex items-center gap-2.5">
                <Video className="w-4 h-4" style={{ color: activePage === 'translate' ? accent.hexPrimary : undefined }} />
                <span>Live Translate</span>
              </span>
              {cameraState === 'connected' && <span className="w-2 h-2 rounded-full bg-emerald-500" />}
            </button>

            <button type="button" onClick={() => { navigateTo('practice'); setSidebarOpen(false); }} className={navItemClass(activePage === 'practice')}>
              <span className="flex items-center gap-2.5">
                <Target className="w-4 h-4" style={{ color: activePage === 'practice' ? accent.hexPrimary : undefined }} />
                <span>Practice &amp; Media</span>
              </span>
            </button>

            <div>
              <button
                type="button"
                onClick={() => setSignsMenuOpen((o) => !o)}
                className={navItemClass(activePage === 'alphabet' || activePage === 'numbers')}
              >
                <span className="flex items-center gap-2.5">
                  <Type className="w-4 h-4" style={{ color: activePage === 'alphabet' || activePage === 'numbers' ? accent.hexPrimary : undefined }} />
                  <span>Signs Reference</span>
                </span>
              </button>
              {signsMenuOpen && (
                <div className={`ml-5 pl-3 mt-1 space-y-1 border-l ${activeTheme.borderHairline}`}>
                  <button
                    type="button"
                    onClick={() => { navigateTo('alphabet'); setSidebarOpen(false); }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-md text-xs ${
                      activePage === 'alphabet' ? `${accentSoft} border` : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
                    }`}
                  >
                    <span>Alphabets</span>
                    <span className="font-mono text-[10px]">A–Z</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => { navigateTo('numbers'); setSidebarOpen(false); }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-md text-xs ${
                      activePage === 'numbers' ? `${accentSoft} border` : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
                    }`}
                  >
                    <span>Numbers</span>
                    <span className="font-mono text-[10px]">0–9</span>
                  </button>
                </div>
              )}
            </div>

            <button type="button" onClick={() => { navigateTo('gestures'); setSidebarOpen(false); }} className={navItemClass(activePage === 'gestures')}>
              <span className="flex items-center gap-2.5">
                <Sparkles className="w-4 h-4" style={{ color: activePage === 'gestures' ? accent.hexPrimary : undefined }} />
                <span>Word Vocabulary</span>
              </span>
            </button>

            <button type="button" onClick={() => { navigateTo('history'); setSidebarOpen(false); }} className={navItemClass(activePage === 'history')}>
              <span className="flex items-center gap-2.5">
                <History className="w-4 h-4" style={{ color: activePage === 'history' ? accent.hexPrimary : undefined }} />
                <span>History</span>
              </span>
              <span className="font-mono text-[10px] opacity-70">{sessions.length}</span>
            </button>

            <button type="button" onClick={() => { navigateTo('settings'); setSidebarOpen(false); }} className={navItemClass(activePage === 'settings')}>
              <span className="flex items-center gap-2.5">
                <Settings className="w-4 h-4" style={{ color: activePage === 'settings' ? accent.hexPrimary : undefined }} />
                <span>Settings</span>
              </span>
            </button>

            <button type="button" onClick={() => { navigateTo('help'); setSidebarOpen(false); }} className={navItemClass(activePage === 'help')}>
              <span className="flex items-center gap-2.5">
                <HelpCircle className="w-4 h-4" style={{ color: activePage === 'help' ? accent.hexPrimary : undefined }} />
                <span>Help &amp; Mobile Setup</span>
              </span>
            </button>
          </nav>
        </div>

        {/* Bottom Theme Swatch & Shortcut Link */}
        <div className={`p-3.5 border-t ${activeTheme.borderHairline} space-y-3`}>
          <div className="grid grid-cols-5 gap-1.5">
            {Object.values(STUDIO_THEMES).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setThemeId(t.id)}
                title={t.name}
                className="h-6 rounded-md border flex items-center justify-center hs-press"
                style={{
                  backgroundColor: t.swatch[0],
                  borderColor: themeId === t.id ? accent.hexPrimary : 'rgba(128,128,128,0.28)',
                }}
              >
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: t.swatch[2] }} />
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setShortcutsModalOpen(true)}
            className={`w-full flex items-center justify-center gap-1.5 py-1.5 rounded-lg border text-[11px] ${activeTheme.btnSecondary}`}
          >
            <Keyboard className="w-3.5 h-3.5" /> Shortcuts
          </button>
        </div>
      </aside>

      {/* MAIN CONTENT SHELL */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className={`sticky top-0 z-30 h-14 border-b ${activeTheme.bgSidebar} px-4 lg:px-7 flex items-center justify-between gap-3`}>
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className={`lg:hidden p-2 rounded-lg border ${activeTheme.btnSecondary}`}
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <h1 className="text-sm sm:text-[15px] font-semibold truncate">{pageTitles[activePage]}</h1>
          </div>

          <button
            type="button"
            onClick={() => { setCommandQuery(''); setCommandPaletteOpen(true); }}
            className={`hidden md:flex items-center justify-between gap-4 px-3 py-1.5 rounded-lg border text-xs w-64 lg:w-80 ${activeTheme.bgInset} ${activeTheme.textMuted}`}
          >
            <span className="flex items-center gap-2 truncate">
              <Search className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">Jump to sign, page, or tool...</span>
            </span>
            <kbd className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${activeTheme.bgCard}`}>Ctrl K</kbd>
          </button>

          <div className="flex items-center gap-1.5 relative">
            <button
              type="button"
              onClick={() => setIsCameraFullscreen(true)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium hs-press ${
                cameraState === 'connected' ? accentSoft : activeTheme.btnSecondary
              }`}
              title="Fullscreen Camera (F)"
            >
              <span className={`w-1.5 h-1.5 rounded-full ${cameraState === 'connected' ? 'bg-emerald-500' : 'bg-zinc-500'}`} />
              <Maximize2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Cam</span>
            </button>

            <button
              type="button"
              onClick={() => setQuickRefOpen((o) => !o)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium hs-press ${
                quickRefOpen ? accentSoft : activeTheme.btnSecondary
              }`}
              aria-label="Toggle quick sign reference"
            >
              <BookOpen className="w-3.5 h-3.5" />
            </button>

            <div className="relative">
              <button
                type="button"
                onClick={() => setThemeMenuOpen((o) => !o)}
                className={`p-2 rounded-lg border hs-press ${themeMenuOpen ? accentSoft : activeTheme.btnSecondary}`}
                aria-label="Theme menu"
              >
                <Palette className="w-3.5 h-3.5" />
              </button>
              {themeMenuOpen && (
                <div className={`absolute right-0 mt-2 w-56 rounded-xl border p-3 shadow-2xl z-50 space-y-3 hs-pop ${activeTheme.bgCard}`}>
                  <div className="space-y-1">
                    {Object.values(STUDIO_THEMES).map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => { setThemeId(t.id); setThemeMenuOpen(false); }}
                        className={`w-full flex items-center justify-between px-2 py-1.5 rounded-lg text-xs ${
                          themeId === t.id ? `${accentSoft} border` : activeTheme.hoverRow
                        }`}
                      >
                        <span>{t.name}</span>
                        <span className="w-3 h-3 rounded-full border border-white/20" style={{ backgroundColor: t.swatch[0] }} />
                      </button>
                    ))}
                  </div>
                  <div className="flex flex-wrap gap-1.5 pt-2 border-t border-white/10">
                    {Object.values(ACCENT_INKS).map((ink) => (
                      <button
                        key={ink.id}
                        type="button"
                        onClick={() => setAccentId(ink.id)}
                        className="w-6 h-6 rounded-full border border-white/20"
                        style={{
                          backgroundColor: ink.hexPrimary,
                          boxShadow: accentId === ink.id ? `0 0 0 2px white` : 'none',
                        }}
                        title={ink.name}
                      />
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Desktop Sidecar Starting Banner */}
        {detectPlatform() === 'tauri' &&
          !backendError &&
          (tauriBackend?.phase === 'starting' || tauriBackend?.phase === 'connecting') && (
            <div className="bg-indigo-500/10 border-b border-indigo-500/25 px-4 lg:px-7 py-2.5 flex items-center justify-between gap-2 text-xs text-indigo-300">
              <div className="flex items-center gap-2 min-w-0">
                <RefreshCw className="w-3.5 h-3.5 animate-spin shrink-0" />
                <span className="truncate">{tauriBackend.message}</span>
              </div>
              <span className="text-[10px] font-mono opacity-80 shrink-0">{tauriBackend.mode}</span>
            </div>
          )}

        {/* Backend Offline Banner */}
        {backendError && (
          <div className="bg-amber-500/15 border-b border-amber-500/30 px-4 lg:px-7 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-300">
            <div className="flex items-center gap-2 min-w-0">
              <WifiOff className="w-4 h-4 shrink-0" />
              <span className="truncate">
                {detectPlatform() === 'tauri'
                  ? `Desktop backend issue: ${backendError}`
                  : `Python backend unreachable (${settings.backendUrl || 'same origin'}): ${backendError}`}
              </span>
            </div>
            <div className="flex items-center gap-2">
              {detectPlatform() === 'tauri' && (
                <button
                  type="button"
                  onClick={() => void handleRestartTauriBackend()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-amber-400/40 text-xs font-medium hover:bg-amber-500/20"
                >
                  <RefreshCw className="w-3 h-3" /> Restart Backend
                </button>
              )}
              <button
                type="button"
                onClick={loadBackendData}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-amber-400/40 text-xs font-medium hover:bg-amber-500/20"
              >
                <RefreshCw className="w-3 h-3" /> Retry
              </button>
              {detectPlatform() !== 'tauri' && (
                <button
                  type="button"
                  onClick={() => navigateTo('settings')}
                  className="px-2.5 py-1 rounded border border-amber-400/40 text-xs font-medium hover:bg-amber-500/20"
                >
                  Configure Host
                </button>
              )}
            </div>
          </div>
        )}

        {/* Active Screen Viewport (padded cleanly for mobile bottom nav) */}
        <main className="flex-1 p-4 lg:p-7 pb-24 lg:pb-8 max-w-7xl w-full mx-auto">
          {activePage === 'dashboard' && (
            <DashboardScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              sessions={sessions}
              sessionsStats={sessionsStats}
              masteredAlphabets={masteredAlphabets}
              masteredNumbers={masteredNumbers}
              cameraProps={cameraProps}
              recognitionMode={recognitionMode}
              onModeChange={setRecognitionMode}
              latestPrediction={latestPrediction}
              recognitionState={recognitionState}
              fullComposedText={fullComposedText}
              onNavigate={navigateTo}
              onOpenMediaUpload={() => {
                setPracticeLaunchMode('media');
                navigateTo('practice');
              }}
              onSpeak={() => handleSpeak()}
            />
          )}

          {activePage === 'translate' && (
            <LiveTranslateScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              recognitionMode={recognitionMode}
              onModeChange={setRecognitionMode}
              settings={settings}
              setSettings={setSettings}
              cameraProps={cameraProps}
              latestPrediction={latestPrediction}
              recognitionState={recognitionState}
              recentTimeline={recentTimeline}
              sentenceProps={{
                currentWordLetters,
                sentence,
                fullComposedText,
                isManualEdit,
                setIsManualEdit,
                onManualTextChange: handleManualTextChange,
                onAddSpace: handleCommitSpace,
                onBackspace: handleBackspace,
                onClearWord: handleClearWord,
                onClearSentence: handleClearSentence,
                onUndo: handleUndo,
                undoCount: undoStack.length,
                onInsertPunctuation: handleInsertPunctuation,
                onCopy: () => handleCopyText(),
                onDownload: handleDownloadTxt,
                onSaveSession: () => handleSaveSession(),
                ttsStatus,
                onSpeak: () => handleSpeak(),
                onPauseResume: () => ttsAdapter.togglePauseResume(setTtsStatus),
                onStopSpeech: handleStopSpeech,
                settings,
                setSettings,
                voices,
                hostVoices,
                selectedVoiceURI,
                setSelectedVoiceURI,
                onAcceptCandidate: (candidate) => {
                  appendConfirmedToken(
                    candidate,
                    recognitionMode === 'word' ? 'Gestures' : recognitionMode === 'numbers' ? 'Numbers' : 'Alphabet',
                    latestPrediction?.confidence ? Math.round(latestPrediction.confidence * 100) : null
                  );
                },
              }}
              onResetRecognition={() => {
                socketRef.current?.reset();
                setLatestPrediction(null);
                addToast('Motion & stabilization buffers reset.', 'info');
              }}
              onOpenQuickRef={() => setQuickRefOpen(true)}
              onAppendExternalText={(txt, mode) => {
                pushUndo();
                setSentence((prev) => [prev, txt].filter(Boolean).join(' '));
                navigateTo('translate');
                addToast(`Added ${mode} analysis text to Sentence Builder.`, 'success');
              }}
              addToast={addToast}
            />
          )}

          {activePage === 'alphabet' && (
            <AlphabetScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              mastered={masteredAlphabets}
              onToggleMastered={(l) =>
                setMasteredAlphabets((prev) => (prev.includes(l) ? prev.filter((x) => x !== l) : [...prev, l]))
              }
              onPractice={(l) => openPracticeWith('alphabet', l)}
            />
          )}

          {activePage === 'numbers' && (
            <NumbersScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              mastered={masteredNumbers}
              onToggleMastered={(n) =>
                setMasteredNumbers((prev) => (prev.includes(n) ? prev.filter((x) => x !== n) : [...prev, n]))
              }
              onPractice={(n) => openPracticeWith('numbers', n)}
            />
          )}

          {activePage === 'gestures' && (
            <GestureLibraryScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              onPractice={(w) => openPracticeWith('word', w)}
            />
          )}

          {activePage === 'practice' && (
            <PracticeScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              target={practiceTarget}
              setTarget={setPracticeTarget}
              launchMode={practiceLaunchMode}
              backendUrl={settings.backendUrl}
              cameraProps={{
                videoRef,
                cameraState,
                cameraSource: settings.cameraSource,
                socketStatus,
                hostPreviewUrl,
                errorMessage: cameraErrorMsg,
                mirrorCamera: settings.mirrorCamera,
                showLandmarks: settings.showLandmarks,
                showLinks: settings.showHandBodyLinks,
                onStart: () => startCamera(),
                onStop: stopCamera,
                onToggleSource: handleSwitchCameraSource,
                onToggleLandmarks: () => setSettings((s) => ({ ...s, showLandmarks: !s.showLandmarks })),
                onToggleMirror: () => setSettings((s) => ({ ...s, mirrorCamera: !s.mirrorCamera })),
                onFlipBrowserCamera: handleFlipBrowserCamera,
              }}
              onSyncBackendMode={setRecognitionMode}
              latestPrediction={latestPrediction}
              recognitionState={recognitionState}
              onSpeak={(txt) => handleSpeak(txt)}
              onSaveAttemptHistory={(txt, mode) => handleSaveSession(txt, mode)}
              addToast={addToast}
            />
          )}

          {activePage === 'history' && (
            <HistoryScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              sessions={sessions}
              onDeleteSession={handleDeleteSession}
              onClearAll={handleClearAllSessions}
              onSpeakText={(txt) => handleSpeak(txt)}
              onCopyText={(txt) => handleCopyText(txt)}
            />
          )}

          {activePage === 'settings' && (
            <SettingsScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              themeId={themeId}
              setThemeId={setThemeId}
              accentId={accentId}
              setAccentId={setAccentId}
              settings={settings}
              setSettings={setSettings}
              capabilities={capabilities}
              tauriBackend={tauriBackend}
              onRestartTauriBackend={handleRestartTauriBackend}
              onBackendChanged={loadBackendData}
              canInstallPwa={Boolean(deferredInstallPrompt)}
              onInstallPwa={async () => {
                if (!deferredInstallPrompt) return;
                await deferredInstallPrompt.prompt();
                setDeferredInstallPrompt(null);
              }}
              addToast={addToast}
            />
          )}

          {activePage === 'help' && <HelpScreen theme={activeTheme} accent={accent} padCard={padCard} />}
        </main>

        {/* Mobile Bottom Navigation Bar (44px+ accessible touch targets, safe area) */}
        <nav
          aria-label="Mobile navigation"
          className={`fixed bottom-0 inset-x-0 z-30 lg:hidden border-t ${activeTheme.bgSidebar} px-2 py-1.5 pb-safe grid grid-cols-5 gap-1`}
        >
          {mobileNavItems.map((item) => {
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => navigateTo(item.id)}
                className={`min-h-[44px] flex flex-col items-center justify-center gap-0.5 rounded-xl text-[10px] font-medium hs-press ${
                  active ? accentText : activeTheme.textMuted
                }`}
              >
                {item.icon}
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* FULLSCREEN CAMERA MODAL */}
      {isCameraFullscreen && (
        <div className="fixed inset-0 z-50 bg-black/95 text-white p-3 sm:p-6 flex flex-col gap-4 hs-pop">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <span className={`w-2.5 h-2.5 rounded-full ${cameraState === 'connected' ? 'bg-emerald-500' : 'bg-zinc-500'}`} />
              <span className="text-sm font-semibold">HandSign Fullscreen Studio · {recognitionMode.toUpperCase()}</span>
              <ConfidenceBadge state={cameraState === 'connected' ? recognitionState : 'DISCONNECTED'} compact />
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleSpeak()}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold ${accent.solid}`}
              >
                <Volume2 className="w-3.5 h-3.5" /> Speak Sentence
              </button>
              <button
                type="button"
                onClick={() => setIsCameraFullscreen(false)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-white/20 text-xs hover:bg-white/10"
              >
                <Minimize2 className="w-3.5 h-3.5" /> Exit
              </button>
            </div>
          </div>

          <div className="flex-1 min-h-0 flex items-center justify-center">
            <div className="w-full max-w-4xl">
              <CameraViewfinder
                theme={STUDIO_THEMES.obsidian}
                accent={accent}
                videoRef={fullscreenVideoRef}
                cameraState={cameraState}
                cameraSource={settings.cameraSource}
                socketStatus={socketStatus}
                hostPreviewUrl={hostPreviewUrl}
                errorMessage={cameraErrorMsg}
                mirrorCamera={settings.mirrorCamera}
                showLandmarks={settings.showLandmarks}
                showLinks={settings.showHandBodyLinks}
                latestPrediction={latestPrediction}
                recognitionState={recognitionState}
                onStart={() => startCamera()}
                onStop={stopCamera}
                onToggleSource={handleSwitchCameraSource}
                onToggleLandmarks={() => setSettings((s) => ({ ...s, showLandmarks: !s.showLandmarks }))}
                onToggleMirror={() => setSettings((s) => ({ ...s, mirrorCamera: !s.mirrorCamera }))}
                onFlipBrowserCamera={handleFlipBrowserCamera}
              />
            </div>
          </div>

          <div className="rounded-xl border border-white/15 bg-white/[0.04] px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="truncate font-medium">
              Sentence: {fullComposedText || <span className="text-zinc-400">Waiting for confirmed signs...</span>}
            </div>
            <div className="font-mono text-zinc-300">
              Candidate: {latestPrediction?.candidate || '—'}
              {latestPrediction?.confidence != null ? ` (${Math.round(latestPrediction.confidence * 100)}%)` : ''}
            </div>
          </div>
        </div>
      )}

      {/* QUICK SIGN REFERENCE DRAWER */}
      {quickRefOpen && (
        <div className="fixed inset-0 z-50 bg-black/50 flex justify-end" onClick={() => setQuickRefOpen(false)}>
          <div
            className={`w-full max-w-sm h-full border-l p-4 overflow-y-auto space-y-4 ${activeTheme.bgCard} hs-pop`}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">Quick Sign Lookup</h2>
              <button type="button" onClick={() => setQuickRefOpen(false)} className="p-1 rounded-md opacity-75 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase ${activeTheme.textMuted}`}>Live Word Vocabulary</div>
              <div className="flex flex-wrap gap-1.5">
                {(capabilities?.supported.words || WORD_GESTURE_CATALOG.map((w) => w.name)).map((w) => (
                  <button
                    key={w}
                    type="button"
                    onClick={() => openPracticeWith('word', w)}
                    className={`px-2.5 py-1 rounded-lg border text-xs ${activeTheme.btnSecondary}`}
                  >
                    {w}
                  </button>
                ))}
              </div>
            </div>
            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase ${activeTheme.textMuted}`}>Alphabets</div>
              <div className="grid grid-cols-6 gap-1.5">
                {ALPHABET_DATA.map((a) => (
                  <button
                    key={a.letter}
                    type="button"
                    onClick={() => openPracticeWith('alphabet', a.letter)}
                    className={`py-1.5 rounded-md border text-xs font-mono ${activeTheme.btnSecondary}`}
                  >
                    {a.letter}
                  </button>
                ))}
              </div>
            </div>
            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase ${activeTheme.textMuted}`}>Numbers</div>
              <div className="grid grid-cols-5 gap-1.5">
                {NUMBERS_DATA.map((n) => (
                  <button
                    key={n.num}
                    type="button"
                    onClick={() => openPracticeWith('numbers', n.num)}
                    className={`py-1.5 rounded-md border text-xs font-mono ${activeTheme.btnSecondary}`}
                  >
                    {n.num}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* COMMAND PALETTE (CTRL+K) */}
      {commandPaletteOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-xs flex items-start justify-center pt-16 p-4"
          onClick={() => setCommandPaletteOpen(false)}
        >
          <div className={`w-full max-w-lg rounded-2xl border shadow-2xl overflow-hidden ${activeTheme.bgCard} hs-pop`} onClick={(e) => e.stopPropagation()}>
            <div className={`px-4 py-3 border-b ${activeTheme.borderHairline} flex items-center gap-2.5`}>
              <Command className="w-4 h-4 opacity-60" />
              <input
                type="text"
                autoFocus
                value={commandQuery}
                onChange={(e) => setCommandQuery(e.target.value)}
                placeholder="Search pages, signs, or actions..."
                className="flex-1 bg-transparent text-xs focus:outline-none"
              />
            </div>
            <div className="max-h-72 overflow-y-auto p-2 space-y-1">
              {[
                { label: cameraState === 'connected' ? 'Stop Camera' : 'Start Camera', tag: 'Camera', run: () => (cameraState === 'connected' ? stopCamera() : startCamera()) },
                { label: 'Speak Current Sentence', tag: 'Speech', run: () => handleSpeak() },
                { label: 'Open Live Translate Studio', tag: 'Page', run: () => navigateTo('translate') },
                { label: 'Open Image & Video Analyzer', tag: 'Media', run: () => { setPracticeLaunchMode('media'); navigateTo('practice'); } },
                { label: 'Open Connection & Wi-Fi Setup', tag: 'Settings', run: () => navigateTo('settings') },
                ...ALPHABET_DATA.map((a) => ({ label: `Practice Letter ${a.letter}`, tag: 'A–Z', run: () => openPracticeWith('alphabet', a.letter) })),
                ...(capabilities?.supported.words || []).map((w) => ({ label: `Practice Word: ${w}`, tag: 'Word', run: () => openPracticeWith('word', w) })),
              ]
                .filter((cmd) => cmd.label.toLowerCase().includes(commandQuery.toLowerCase()) || cmd.tag.toLowerCase().includes(commandQuery.toLowerCase()))
                .slice(0, 10)
                .map((cmd, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => { setCommandPaletteOpen(false); cmd.run(); }}
                    className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs text-left ${activeTheme.hoverRow}`}
                  >
                    <span>{cmd.label}</span>
                    <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${activeTheme.bgInset}`}>{cmd.tag}</span>
                  </button>
                ))}
            </div>
          </div>
        </div>
      )}

      {/* SHORTCUTS MODAL */}
      {shortcutsModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-xs flex items-center justify-center p-4" onClick={() => setShortcutsModalOpen(false)}>
          <div className={`w-full max-w-md rounded-2xl border p-5 shadow-2xl space-y-3 ${activeTheme.bgCard} hs-pop`} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold">Keyboard Shortcuts</span>
              <button type="button" onClick={() => setShortcutsModalOpen(false)}><X className="w-4 h-4" /></button>
            </div>
            <div className={`divide-y ${activeTheme.divideHairline} border rounded-xl ${activeTheme.borderHairline} text-xs`}>
              {[
                { key: 'Ctrl + K', desc: 'Command & sign jump menu' },
                { key: 'F', desc: 'Toggle fullscreen camera studio' },
                { key: 'Space', desc: 'Start / Stop camera in Studio' },
                { key: 'Ctrl + Z', desc: 'Undo sentence change' },
                { key: 'Esc', desc: 'Close overlays & fullscreen' },
              ].map((s) => (
                <div key={s.key} className="flex items-center justify-between px-3 py-2">
                  <span>{s.desc}</span>
                  <kbd className={`px-2 py-0.5 rounded font-mono text-[10px] border ${activeTheme.bgInset}`}>{s.key}</kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TOAST STACK */}
      <div
        aria-live="polite"
        className="fixed bottom-16 lg:bottom-4 left-4 sm:left-auto right-4 z-[70] space-y-2 max-w-xs w-auto sm:w-full pointer-events-none"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`pointer-events-auto rounded-xl border px-3.5 py-2.5 shadow-xl text-xs flex items-center gap-2.5 hs-pop ${activeTheme.bgCard}`}
          >
            {t.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
            ) : t.type === 'warning' || t.type === 'error' ? (
              <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
            ) : (
              <Info className="w-4 h-4 shrink-0" style={{ color: accent.hexPrimary }} />
            )}
            <span className="leading-snug">{t.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function App() {
  return (
    <StudioErrorBoundary>
      <HandSignStudioApp />
    </StudioErrorBoundary>
  );
}

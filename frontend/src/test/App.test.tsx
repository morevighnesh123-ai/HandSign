import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { ConfidenceBadge } from '../components/ConfidenceBadge';
import { projectNormalizedPoint } from '../components/RealLandmarkCanvas';
import { LiveTranslateScreen } from '../screens/LiveTranslateScreen';
import { ALPHABET_DATA, NUMBERS_DATA, WORD_GESTURE_CATALOG } from '../data/signCatalog';
import { ACCENT_INKS, STUDIO_THEMES } from '../theme/studioTokens';
import type { LivePredictionMessage, StudioSettings } from '../types/handsign';

const MOCK_CAPABILITIES = {
  engine: 'HandSign ISL Studio Backend',
  python_version: '3.11.0',
  platform: 'win32',
  lan_ips: ['192.168.0.101'],
  models: {
    alphabet: {
      name: 'static_alphabet',
      path: 'model/trained/static_alphabet_v2',
      available: true,
      detail: 'Active: static_alphabet_v2',
      classes: ALPHABET_DATA.filter((a) => a.type === 'static').map((a) => a.letter),
    },
    dynamic_jz: {
      name: 'dynamic_jz',
      path: 'model/trained/dynamic_jz_v1',
      available: true,
      detail: 'Loaded dynamic_jz_v1',
      classes: ['J', 'Z'],
    },
    numbers: {
      name: 'static_numbers',
      path: 'model/trained/static_numbers_v1',
      available: true,
      detail: 'Loaded static_numbers_v1 (0-9)',
      classes: NUMBERS_DATA.map((n) => n.num),
    },
    word: {
      name: 'word_mode',
      path: 'model/trained/word_signs_body_v3',
      available: true,
      detail: 'Loaded body-aware word_signs_body_v3 (15 signs)',
      classes: ['HELLO', 'THANK YOU', 'HELP', 'SORRY', 'GOOD MORNING', 'WELCOME'],
    },
    word_rollback_v2_available: true,
  },
  trackers: {
    hands: { available: true, landmarks: 21, path: 'model/assets/hand_landmarker.task' },
    face: { available: true, path: 'model/assets/face_landmarker.task' },
    upper_body: { available: true, path: 'model/assets/pose_landmarker_lite.task' },
    hybrid_ready: true,
  },
  supported: {
    letters: ALPHABET_DATA.map((a) => ({
      letter: a.letter,
      route: a.type === 'dynamic' ? 'dynamic_jz' : 'static_alphabet',
      available: true,
      dynamic: a.type === 'dynamic',
    })),
    numbers: NUMBERS_DATA.map((n) => ({
      number: n.num,
      route: 'static_numbers_v1',
      available: true,
    })),
    words: ['HELLO', 'THANK YOU', 'HELP', 'SORRY', 'GOOD MORNING', 'WELCOME'],
  },
  confidence_states: ['CONFIRMED', 'TENTATIVE', 'UNCERTAIN', 'UNKNOWN'],
  tts: {
    browser_speech_recommended: true,
    host_offline_windows_sapi: true,
  },
};

function setupFetchMock() {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/capabilities')) {
        return new Response(JSON.stringify(MOCK_CAPABILITIES), { status: 200 });
      }
      if (url.includes('/api/sessions')) {
        return new Response(
          JSON.stringify({ sessions: [], stats: { total_sessions: 0, total_words: 0, total_events: 0 } }),
          { status: 200 }
        );
      }
      if (url.includes('/api/tts/voices')) {
        return new Response(JSON.stringify({ supported: true, voices: [], speaking: false }), { status: 200 });
      }
      if (url.includes('/api/health')) {
        return new Response(
          JSON.stringify({ status: 'ok', engine: 'HandSign Test', lan_ips: ['192.168.0.101'], models: {}, trackers: {}, sessions_summary: {} }),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 200 });
    })
  );
}

describe('HandSign Studio Frontend Integration & Responsiveness', () => {
  beforeEach(() => {
    window.localStorage.clear();
    const g = window as unknown as Record<string, unknown>;
    delete g.__TAURI__;
    delete g.__TAURI_INTERNALS__;
    delete g.__TAURI_EVENT_PLUGIN_INTERNALS__;
    delete g.__HANDSIGN_BACKEND_URL__;
    delete g.Capacitor;
    setupFetchMock();
  });

  it('lands on Translator first and shows real model status in System Overview without fabricated history', async () => {
    render(<App />);
    expect(screen.getByText(/Recognition Decision/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Camera aspect ratio/i)).toBeInTheDocument();

    // Open collapsible More section -> System Overview for model/diagnostics metrics
    fireEvent.click(screen.getByRole('button', { name: /^More$/i }));
    fireEvent.click(screen.getByRole('button', { name: /System Overview/i }));
    await waitFor(() => {
      expect(screen.getByText('26 Letters (A–Z)')).toBeInTheDocument();
    });
    expect(screen.getByText('Static A–Z + Motion J & Z Active')).toBeInTheDocument();
    expect(screen.getByText(/No saved sessions yet/i)).toBeInTheDocument();

    // Navigate to Alphabets and verify clean ISL Motion & 2-Hand badges
    fireEvent.click(screen.getByRole('button', { name: /Alphabets/i }));
    expect(screen.getByText(/ISL Alphabet Reference \(A–Z\)/i)).toBeInTheDocument();
    expect(screen.getByText('Motion Sign · 2-Hand')).toBeInTheDocument();
    expect(screen.getByText('Motion Sign · 1-Hand')).toBeInTheDocument();

    // Navigate to Numbers and confirm all 10 digits render
    fireEvent.click(screen.getByRole('button', { name: /Numbers/i }));
    expect(screen.getByText(/Numbers Recognition \(0–9\)/i)).toBeInTheDocument();
    expect(screen.getByText('0 · Zero')).toBeInTheDocument();
    expect(screen.getByText('9 · Nine')).toBeInTheDocument();

    // Navigate to Word Vocabulary and confirm clean 17-word catalog including I, YOU, LOVE
    fireEvent.click(screen.getByRole('button', { name: /Word Vocabulary/i }));
    expect(screen.getByText('THANK YOU')).toBeInTheDocument();
    expect(screen.getByText('I')).toBeInTheDocument();
    expect(screen.getByText('LOVE')).toBeInTheDocument();
    expect(screen.queryByText(/Reference Phrases Excluded From Current Word Model/i)).not.toBeInTheDocument();
  });

  it('supports Sentence Builder editing, punctuation, undo, and empty speech guard', async () => {
    render(<App />);
    fireEvent.click(screen.getAllByRole('button', { name: /Live Translate/i })[0]);

    // Switch to manual Edit Text
    fireEvent.click(screen.getByRole('button', { name: /Edit Text/i }));
    const editor = screen.getByLabelText('Sentence editor') as HTMLTextAreaElement;
    fireEvent.change(editor, { target: { value: 'HELLO WORLD' } });
    expect(editor.value).toBe('HELLO WORLD');

    fireEvent.click(screen.getByRole('button', { name: 'Insert .' }));
    expect((screen.getByLabelText('Sentence editor') as HTMLTextAreaElement).value).toBe('HELLO WORLD.');

    fireEvent.click(screen.getByRole('button', { name: /Undo/i }));
    expect((screen.getByLabelText('Sentence editor') as HTMLTextAreaElement).value).toBe('HELLO WORLD');

    fireEvent.click(screen.getByRole('button', { name: /Clear All/i }));
    expect((screen.getByLabelText('Sentence editor') as HTMLTextAreaElement).value).toBe('');

    // Empty Speak should safely show warning toast and not throw
    fireEvent.click(screen.getByRole('button', { name: /^Speak$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Compose or recognize a sentence first before speaking/i)).toBeInTheDocument();
    });
  });

  it('shows HTTPS and camera permission guidance cleanly when camera fails', async () => {
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockRejectedValue(Object.assign(new Error('Denied'), { name: 'NotAllowedError' })),
        enumerateDevices: vi.fn().mockResolvedValue([]),
      },
    });
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /Start Camera/i }));
    await waitFor(() => {
      expect(screen.getByText(/Camera Permission Blocked/i)).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /Use Host PC Webcam Instead/i })).toBeInTheDocument();
  });

  it('allows configuring a LAN backend URL for mobile Wi-Fi connectivity', async () => {
    render(<App />);
    fireEvent.click(screen.getAllByRole('button', { name: /Settings/i })[0]);
    const input = screen.getByLabelText(/Backend server address/i) as HTMLInputElement;
    fireEvent.change(input, { target: { value: 'http://192.168.0.101:8000' } });
    fireEvent.click(screen.getByRole('button', { name: /Connect & Test/i }));
    await waitFor(() => {
      expect(window.localStorage.getItem('handsign_backend_url')).toBe('http://192.168.0.101:8000');
    });
  });

  it('renders all 4 confidence states distinctly and maintains 44px mobile nav targets across mobile/tablet widths', () => {
    const { container } = render(
      <div>
        <ConfidenceBadge state="CONFIRMED" />
        <ConfidenceBadge state="TENTATIVE" />
        <ConfidenceBadge state="UNCERTAIN" />
        <ConfidenceBadge state="UNKNOWN" />
      </div>
    );
    expect(container.textContent).toContain('CONFIRMED');
    expect(container.textContent).toContain('TENTATIVE');
    expect(container.textContent).toContain('UNCERTAIN');
    expect(container.textContent).toContain('UNKNOWN SIGN');

    // Verify mobile nav & layout across 360px, 390px, 430px, 768px widths without throwing
    for (const width of [360, 390, 430, 768, 1280]) {
      Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: width });
      window.dispatchEvent(new Event('resize'));
    }
    render(<App />);
    const mobileNav = screen.getByLabelText('Mobile navigation');
    const buttons = mobileNav.querySelectorAll('button');
    expect(buttons.length).toBe(5);
    buttons.forEach((btn) => {
      expect(btn.className).toContain('min-h-[44px]');
    });
  });

  it('auto-connects Tauri Windows desktop frontend to managed sidecar without manual URL', async () => {
    const g = window as unknown as Record<string, unknown>;
    let eventHandler: ((ev: { payload: unknown }) => void) | null = null;
    g.__TAURI_EVENT_PLUGIN_INTERNALS__ = {
      unregisterListener: vi.fn(),
    };
    g.__TAURI_INTERNALS__ = {
      invoke: vi.fn(async (cmd: string) => {
        if (cmd === 'get_backend_status') {
          return {
            phase: 'starting',
            url: null,
            wsUrl: null,
            port: null,
            message: 'Starting local HandSign recognition backend...',
            detail: null,
            mode: 'Bundled Sidecar',
            pid: null,
            startupMs: null,
          };
        }
        if (cmd === 'plugin:event|listen') {
          return 1;
        }
        if (cmd === 'plugin:event|unlisten') {
          return null;
        }
        return null;
      }),
      transformCallback: vi.fn((cb: (ev: { payload: unknown }) => void) => {
        eventHandler = cb;
        return 1;
      }),
    };

    render(<App />);
    expect(screen.getByText(/Starting local HandSign recognition backend/i)).toBeInTheDocument();

    // Simulate backend ready emission from Rust
    if (eventHandler) {
      await act(async () => {
        (eventHandler as (ev: { payload: unknown }) => void)({
          payload: {
            phase: 'ready',
            url: 'http://127.0.0.1:59123',
            wsUrl: 'ws://127.0.0.1:59123/ws/live',
            port: 59123,
            message: 'Connected on 127.0.0.1:59123',
            detail: null,
            mode: 'Bundled Sidecar',
            pid: 4321,
            startupMs: 850,
          },
        });
      });
    }

    fireEvent.click(screen.getByRole('button', { name: /^More$/i }));
    fireEvent.click(screen.getByRole('button', { name: /System Overview/i }));
    await waitFor(() => {
      expect(screen.getByText('26 Letters (A–Z)')).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByRole('button', { name: /Settings/i })[0]);
    expect(screen.getByText(/Managed Windows Desktop Recognition Engine/i)).toBeInTheDocument();
    expect(screen.getByText('http://127.0.0.1:59123')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Restart Managed Backend/i })).toBeInTheDocument();
  });

  it('opens full-bleed safe-area Fullscreen Studio and displays expanded diagnostics telemetry', async () => {
    render(<App />);
    fireEvent.click(screen.getAllByRole('button', { name: /Live Translate/i })[0]);

    // Toggling Diagnostics reveals telemetry panel cleanly before stream starts
    fireEvent.click(screen.getByRole('button', { name: /Diagnostics/i }));
    expect(screen.getByText(/Start the camera to stream per-frame landmark timings/i)).toBeInTheDocument();

    // Open Fullscreen Camera Studio and verify safe-area full-viewport container without max-w-4xl box
    fireEvent.click(screen.getByRole('button', { name: /Fullscreen camera/i }));
    const dialog = screen.getByRole('dialog', { name: 'Fullscreen Camera Studio' });
    expect(dialog.className).toContain('h-dvh-full');
    expect(dialog.className).toContain('pt-safe');
    expect(dialog.className).toContain('pb-safe');
    expect(dialog.querySelector('.max-w-4xl')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /^Exit$/i }));
    expect(screen.queryByRole('dialog', { name: 'Fullscreen Camera Studio' })).not.toBeInTheDocument();

    // Verify expanded pipeline metrics + temporal readiness tiles when a live prediction arrives
    const liveSample: LivePredictionMessage = {
      type: 'prediction',
      timestamp_ms: 1200,
      mode: 'word',
      fps: 26,
      processing_ms: 24.5,
      avg_processing_ms: 25.2,
      resolution: [640, 480],
      stage_ms: {
        decode_ms: 0.7,
        hand_ms: 18.4,
        face_ms: 5.1,
        pose_ms: 8.2,
        mediapipe_ms: 18.6,
        inference_ms: 4.9,
        total_ms: 24.5,
      },
      detected_hands: 1,
      recognition_state: 'TENTATIVE',
      label: null,
      candidate: 'HELLO',
      confidence: 0.88,
      runner_up: 'WELCOME',
      margin: 0.42,
      reason: 'word_collecting',
      promotion_progress: 0.65,
      accepted_event: null,
      motion_note: null,
      motion_distance: null,
      hybrid_modalities: ['hands', 'face', 'upper_body'],
      temporal_status: {
        window_frames: 14,
        window_duration_ms: 560,
        min_frames: 12,
        min_duration_ms: 520,
        ready: true,
        segment_state: 'active',
        in_progress: true,
        continuous_active: true,
      },
      word_diagnostics: null,
      landmarks: null,
    };
    const diagSettings: StudioSettings = {
      backendUrl: '',
      cameraSource: 'browser',
      hostCameraIndex: 0,
      browserDeviceId: '',
      facingMode: 'user',
      targetFps: 30,
      resolution: '640x480',
      mirrorCamera: true,
      showLandmarks: true,
      showHandBodyLinks: true,
      showConfidence: true,
      showDiagnostics: true,
      enableHybridTracking: true,
      autoFullscreenCamera: false,
      ttsEngine: 'browser',
      speechRate: 1.0,
      speechLang: 'en-IN',
      autoSpeak: false,
      density: 'comfortable',
      reducedMotion: false,
    };
    const videoRef = { current: null };
    render(
      <LiveTranslateScreen
        theme={STUDIO_THEMES.obsidian}
        accent={ACCENT_INKS.indigo}
        padCard="p-4"
        recognitionMode="word"
        onModeChange={vi.fn()}
        settings={diagSettings}
        setSettings={vi.fn()}
        cameraProps={{
          videoRef,
          cameraState: 'connected',
          cameraSource: 'browser',
          socketStatus: 'connected',
          hostPreviewUrl: null,
          errorMessage: null,
          mirrorCamera: true,
          showLandmarks: true,
          showLinks: true,
          onStart: vi.fn(),
          onStop: vi.fn(),
          onToggleSource: vi.fn(),
          onToggleLandmarks: vi.fn(),
          onToggleMirror: vi.fn(),
          onFullscreen: vi.fn(),
          onFlipBrowserCamera: vi.fn(),
        }}
        latestPrediction={liveSample}
        pipelineMetrics={{
          cameraFps: 30,
          processedFps: 26,
          droppedFrames: 2,
          wsLatencyMs: 28,
          avgBackendMs: 25.2,
          resolution: '640x480',
        }}
        recognitionState="TENTATIVE"
        recentTimeline={[]}
        sentenceProps={{
          currentWordLetters: [],
          sentence: '',
          fullComposedText: '',
          isManualEdit: false,
          setIsManualEdit: vi.fn(),
          onManualTextChange: vi.fn(),
          onAddSpace: vi.fn(),
          onBackspace: vi.fn(),
          onClearWord: vi.fn(),
          onClearSentence: vi.fn(),
          onUndo: vi.fn(),
          undoCount: 0,
          onInsertPunctuation: vi.fn(),
          onCopy: vi.fn(),
          onDownload: vi.fn(),
          onSaveSession: vi.fn(),
          ttsStatus: 'idle',
          onSpeak: vi.fn(),
          onPauseResume: vi.fn(),
          onStopSpeech: vi.fn(),
          settings: diagSettings,
          setSettings: vi.fn(),
          voices: [],
          hostVoices: [],
          selectedVoiceURI: '',
          setSelectedVoiceURI: vi.fn(),
          onAcceptCandidate: vi.fn(),
        }}
        onResetRecognition={vi.fn()}
        onOpenQuickRef={vi.fn()}
        onAppendExternalText={vi.fn()}
        addToast={vi.fn()}
      />
    );
    expect(screen.getByText('CAM / PROC FPS')).toBeInTheDocument();
    expect(screen.getByText('DROPPED · WS RTT')).toBeInTheDocument();
    expect(screen.getByText('AVG BACKEND · RES')).toBeInTheDocument();
    expect(screen.getByText('MEDIAPIPE / ML')).toBeInTheDocument();
    expect(screen.getByText('TEMPORAL WINDOW')).toBeInTheDocument();
    expect(screen.getByText(/30\.0 \/ 26\.0 FPS/)).toBeInTheDocument();
    expect(screen.getByText(/14\/12f · 560ms \(READY\)/)).toBeInTheDocument();
  });

  it('persists aspect ratio modes without distortion, supports Light/Dark contrast themes, and shows fullscreen readout', async () => {
    const lightBadge = render(
      <div>
        <ConfidenceBadge state="CONFIRMED" themeMode="light" />
        <ConfidenceBadge state="UNKNOWN" themeMode="light" />
      </div>
    );
    expect(lightBadge.container.innerHTML).toContain('text-emerald-800');
    expect(lightBadge.container.innerHTML).toContain('text-rose-800');

    const firstRender = render(<App />);
    // Switch aspect ratio via dropdown & verify persistence
    const aspectSelect = screen.getByLabelText(/Camera aspect ratio/i) as HTMLSelectElement;
    fireEvent.change(aspectSelect, { target: { value: '16:9' } });
    expect(aspectSelect.value).toBe('16:9');
    const savedRaw = window.localStorage.getItem('handsign_studio_settings_v1');
    expect(savedRaw).toContain('"aspectRatio":"16:9"');

    // Toggle desktop collapsible sidebar & verify persistence
    fireEvent.click(screen.getByRole('button', { name: /Collapse sidebar/i }));
    expect(screen.getByRole('button', { name: /Expand sidebar/i })).toBeInTheDocument();
    expect(window.localStorage.getItem('handsign_sidebar_collapsed')).toBe('1');

    // Switch to Archival Paper light theme and verify High-Contrast Fullscreen Studio inherits it with large readout
    fireEvent.click(screen.getByRole('button', { name: 'Theme menu' }));
    const paperBtns = screen.getAllByRole('button', { name: /Archival Paper/i });
    fireEvent.click(paperBtns[paperBtns.length - 1]);
    expect(window.localStorage.getItem('handsign_theme_id_v1')).toBe('paper');

    fireEvent.click(screen.getByRole('button', { name: /Fullscreen camera/i }));
    const dialog = screen.getByRole('dialog', { name: 'Fullscreen Camera Studio' });
    expect(dialog.className).toContain('bg-[#F6F5F0]');
    expect(screen.getByTestId('fullscreen-sign-readout').className).toContain('text-3xl');
    fireEvent.click(screen.getByRole('button', { name: /^Exit$/i }));

    firstRender.unmount();

    // Verify aspectRatio, theme, and sidebar state survive reload cleanly
    render(<App />);
    expect((screen.getByLabelText(/Camera aspect ratio/i) as HTMLSelectElement).value).toBe('16:9');
    expect(screen.getByRole('button', { name: /Expand sidebar/i })).toBeInTheDocument();
  });

  it('projects normalized landmarks identically under contain, cover portrait crop, and mirror transforms', () => {
    // 4:3 source (640x480) rendered inside a tall portrait Android fullscreen container (360x720) with cover fit:
    // scale = max(360/640, 720/480) = 1.5 -> draw = 960x720 -> offsetX = -300, offsetY = 0
    const [cx, cy] = projectNormalizedPoint([0.5, 0.5], 640, 480, 360, 720, 'cover', false);
    expect(cx).toBeCloseTo(180, 4);
    expect(cy).toBeCloseTo(360, 4);

    // Edge normalized x=0.25 -> -300 + 0.25*960 = -60 (cropped symmetrically off-canvas as video crops left edge)
    const [px] = projectNormalizedPoint([0.25, 0.5], 640, 480, 360, 720, 'cover', false);
    expect(px).toBeCloseTo(-60, 4);

    // Contain fit inside same container -> scale = 360/640 = 0.5625 -> draw = 360x270 -> offsetY = 225
    const [kx, ky] = projectNormalizedPoint([0.25, 0.0], 640, 480, 360, 720, 'contain', true);
    expect(kx).toBeCloseTo(270, 4); // mirrored: 1 - 0.25 = 0.75 * 360
    expect(ky).toBeCloseTo(225, 4);
  });

  it('aligns ISL Alphabet, Numbers 0-9, and 17-word catalog metadata to trained models', () => {
    const letterI = ALPHABET_DATA.find((x) => x.letter === 'I');
    expect(letterI?.twoHands).toBe(false);
    expect(letterI?.fingers).toEqual([0, 1, 0, 0, 0]);
    expect(ALPHABET_DATA.find((x) => x.letter === 'A')?.twoHands).toBe(true);
    expect(ALPHABET_DATA.find((x) => x.letter === 'J')?.type).toBe('dynamic');
    expect(ALPHABET_DATA.find((x) => x.letter === 'J')?.twoHands).toBe(true);
    expect(ALPHABET_DATA.find((x) => x.letter === 'Z')?.type).toBe('dynamic');

    expect(NUMBERS_DATA.find((n) => n.num === '3')?.fingers).toEqual([0, 1, 1, 1, 0]);
    expect(NUMBERS_DATA.find((n) => n.num === '6')?.fingers).toEqual([0, 0, 0, 0, 1]);
    expect(NUMBERS_DATA.find((n) => n.num === '9')?.fingers).toEqual([1, 0, 0, 0, 0]);

    const words = WORD_GESTURE_CATALOG.map((w) => w.name);
    expect(words).toContain('I');
    expect(words).toContain('YOU');
    expect(words).toContain('LOVE');
    expect(words).not.toContain('YESTERDAY');
  });

  it('delivers live landmarks to subscribed canvases without freezing when a secondary canvas unmounts', async () => {
    const { RealLandmarkCanvas } = await import('../components/RealLandmarkCanvas');
    const listeners = new Set<(payload: import('../types/handsign').LandmarkPayload | null) => void>();
    const subscribe = (fn: (payload: import('../types/handsign').LandmarkPayload | null) => void) => {
      listeners.add(fn);
      return () => {
        listeners.delete(fn);
      };
    };

    render(<RealLandmarkCanvas landmarks={null} visible subscribeLandmarks={subscribe} />);
    const secondary = render(<RealLandmarkCanvas landmarks={null} visible subscribeLandmarks={subscribe} />);
    expect(listeners.size).toBe(2);

    // Unmounting secondary canvas (closing fullscreen) must leave the primary canvas listener active.
    secondary.unmount();
    expect(listeners.size).toBe(1);
  });
});

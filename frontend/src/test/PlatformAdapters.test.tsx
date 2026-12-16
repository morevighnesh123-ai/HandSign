import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { PreferencesPlugin } from '@capacitor/preferences';
import type { TextToSpeechPlugin } from '@capacitor-community/text-to-speech';
import {
  buildApiUrl,
  buildWsUrl,
  getSavedBackendUrl,
  saveBackendUrlSync,
  validateBackendUrl,
} from '../services/backendConnection';
import { getRecommendedStreamProfile } from '../services/cameraService';
import { LiveRecognitionSocket } from '../services/liveSocket';
import { subscribeAppLifecycle } from '../services/lifecycle';
import {
  detectPlatform,
  getPlatformCapabilities,
  setRuntimeInjectedBackendUrl,
  shouldRegisterServiceWorker,
} from '../services/platform';
import {
  fetchTauriBackendStatus,
  restartTauriBackend,
  subscribeTauriBackendStatus,
} from '../services/tauriBackend';
import {
  recognitionEngine,
  setRecognitionEngineAdapter,
  HttpWebSocketRecognitionAdapter,
} from '../services/recognitionEngine';
import {
  appStorage,
  BrowserLocalStorageAdapter,
  initializePlatformStorage,
  readSyncJson,
  setAppStorageAdapter,
} from '../services/storage';
import {
  setCapacitorTtsPlugin,
  speakSentenceText,
  stopAllSpeech,
} from '../services/ttsService';
import { registerAppServiceWorker } from '../main';

describe('Phase 1 Frontend Platform & Adapter Layer', () => {
  beforeEach(() => {
    window.localStorage.clear();
    const g = window as unknown as Record<string, unknown>;
    delete g.__TAURI__;
    delete g.__TAURI_INTERNALS__;
    delete g.__TAURI_EVENT_PLUGIN_INTERNALS__;
    delete g.__HANDSIGN_BACKEND_URL__;
    delete g.Capacitor;
    setAppStorageAdapter(new BrowserLocalStorageAdapter());
    setRecognitionEngineAdapter(new HttpWebSocketRecognitionAdapter());
  });

  it('detects web, tauri, and capacitor cleanly without user-agent heuristics', () => {
    expect(detectPlatform()).toBe('web');
    const caps = getPlatformCapabilities();
    expect(caps.isNative).toBe(false);
    expect(caps.hasLocalStorage).toBe(true);

    const g = window as unknown as Record<string, unknown>;
    g.__TAURI_INTERNALS__ = {};
    expect(detectPlatform()).toBe('tauri');
    expect(getPlatformCapabilities().isDesktop).toBe(true);
    expect(shouldRegisterServiceWorker()).toBe(false);

    delete g.__TAURI_INTERNALS__;
    g.Capacitor = { isNativePlatform: () => true };
    expect(detectPlatform()).toBe('capacitor');
    expect(getPlatformCapabilities().isMobileNative).toBe(true);
    expect(shouldRegisterServiceWorker()).toBe(false);
  });

  it('guards service-worker registration safely on native Capacitor vs browser', () => {
    const registerSpy = vi.fn().mockResolvedValue({});
    Object.defineProperty(globalThis.navigator, 'serviceWorker', {
      configurable: true,
      value: { register: registerSpy },
    });

    const g = window as unknown as Record<string, unknown>;
    g.Capacitor = { isNativePlatform: () => true };
    registerAppServiceWorker();
    window.dispatchEvent(new Event('load'));
    expect(registerSpy).not.toHaveBeenCalled();
  });

  it('persists settings backward-compatibly through StorageAdapter and handles errors safely', async () => {
    window.localStorage.setItem('handsign_theme_id_v1', 'slate');
    window.localStorage.setItem('handsign_studio_settings_v1', JSON.stringify({ targetFps: 24 }));

    expect(await appStorage.getItem('handsign_theme_id_v1')).toBe('slate');
    expect(readSyncJson('handsign_studio_settings_v1', { targetFps: 18, density: 'comfortable' })).toEqual({
      targetFps: 24,
      density: 'comfortable',
    });

    await appStorage.setJson('custom_key', { ok: true });
    expect(await appStorage.getJson('custom_key', { ok: false })).toEqual({ ok: true });
    await appStorage.removeItem('custom_key');
    expect(await appStorage.getItem('custom_key')).toBeNull();
  });

  it('validates backend URLs, warns on mobile loopback, and converts HTTP/HTTPS to WS/WSS', () => {
    expect(validateBackendUrl('notaurl').ok).toBe(false);
    expect(validateBackendUrl('ftp://192.168.0.101:8000').ok).toBe(false);

    const lan = validateBackendUrl('http://192.168.0.101:8000/', 'capacitor');
    expect(lan.ok).toBe(true);
    expect(lan.normalized).toBe('http://192.168.0.101:8000');
    expect(lan.warning).toBeUndefined();

    const phoneLoopback = validateBackendUrl('http://127.0.0.1:8000', 'capacitor');
    expect(phoneLoopback.ok).toBe(true);
    expect(phoneLoopback.warning).toMatch(/points to the phone itself/i);

    saveBackendUrlSync('https://192.168.0.101:8443/');
    expect(getSavedBackendUrl()).toBe('https://192.168.0.101:8443');
    expect(buildApiUrl('/api/health')).toBe('https://192.168.0.101:8443/api/health');
    expect(buildWsUrl('/ws/live')).toBe('wss://192.168.0.101:8443/ws/live');
    expect(buildWsUrl('/ws/live', 'http://192.168.0.5:8000')).toBe('ws://192.168.0.5:8000/ws/live');

    // Runtime-injected URL takes precedence cleanly (Tauri sidecar / Capacitor host hook).
    const g = window as unknown as Record<string, unknown>;
    g.__HANDSIGN_BACKEND_URL__ = 'http://127.0.0.1:51234/';
    expect(getSavedBackendUrl()).toBe('http://127.0.0.1:51234');
  });

  it('routes recognition calls through swappable RecognitionEngineAdapter', async () => {
    const customHealth = vi.fn().mockResolvedValue({ status: 'ok', engine: 'OfflineMock' });
    class CustomMockAdapter extends HttpWebSocketRecognitionAdapter {
      override checkHealth = customHealth;
    }
    setRecognitionEngineAdapter(new CustomMockAdapter());
    const res = await recognitionEngine.checkHealth();
    expect(customHealth).toHaveBeenCalledTimes(1);
    expect(res.engine).toBe('OfflineMock');
  });

  it('migrates legacy localStorage into Capacitor Preferences without overwriting existing native data', async () => {
    const nativeBacking = new Map<string, string>([
      ['handsign_theme_id_v1', 'espresso'],
      ['handsign_backend_url', 'http://192.168.1.50:8000'],
    ]);
    const fakePreferences = {
      configure: vi.fn(),
      get: vi.fn(async ({ key }: { key: string }) => ({ value: nativeBacking.get(key) ?? null })),
      set: vi.fn(async ({ key, value }: { key: string; value: string }) => {
        nativeBacking.set(key, value);
      }),
      remove: vi.fn(async ({ key }: { key: string }) => {
        nativeBacking.delete(key);
      }),
      clear: vi.fn(async () => nativeBacking.clear()),
      keys: vi.fn(async () => ({ keys: [...nativeBacking.keys()] })),
      migrate: vi.fn(async () => ({ migrated: [], existing: [] })),
      removeOld: vi.fn(),
    } as unknown as PreferencesPlugin;

    // Seed localStorage: one empty/stale conflicting value + one unmigrated key.
    window.localStorage.setItem('handsign_theme_id_v1', '');
    window.localStorage.setItem('handsign_accent_id_v1', 'sage');
    const g = window as unknown as Record<string, unknown>;
    g.Capacitor = { isNativePlatform: () => true };

    const hydrated = await initializePlatformStorage(fakePreferences);
    // Native Preferences value MUST NOT be overwritten by empty localStorage.
    expect(nativeBacking.get('handsign_theme_id_v1')).toBe('espresso');
    expect(hydrated['handsign_backend_url']).toBe('http://192.168.1.50:8000');
    // Unmigrated non-empty localStorage key safely copied to native storage.
    expect(nativeBacking.get('handsign_accent_id_v1')).toBe('sage');
    expect(await appStorage.getItem('handsign_accent_id_v1')).toBe('sage');
  });

  it('uses Capacitor TextToSpeech on Android without triggering browser speechSynthesis twice', async () => {
    const g = window as unknown as Record<string, unknown>;
    g.Capacitor = { isNativePlatform: () => true };
    const browserSpeakSpy = vi.fn();
    Object.defineProperty(window, 'speechSynthesis', {
      configurable: true,
      value: { speak: browserSpeakSpy, cancel: vi.fn(), getVoices: () => [] },
    });

    const speakMock = vi.fn().mockResolvedValue(undefined);
    const stopMock = vi.fn().mockResolvedValue(undefined);
    const fakeTts = {
      speak: speakMock,
      stop: stopMock,
      getSupportedLanguages: vi.fn(),
      getSupportedVoices: vi.fn(async () => ({ voices: [] })),
      isLanguageSupported: vi.fn(),
      openInstall: vi.fn(),
      addListener: vi.fn(),
    } as unknown as TextToSpeechPlugin;
    setCapacitorTtsPlugin(fakeTts);

    const statuses: string[] = [];
    await speakSentenceText('THANK YOU', {
      engine: 'browser',
      rate: 1.0,
      lang: 'en-IN',
      onStatus: (s) => statuses.push(s),
      onError: vi.fn(),
    });
    expect(speakMock).toHaveBeenCalledTimes(1);
    expect(browserSpeakSpy).not.toHaveBeenCalled();

    stopAllSpeech('browser', (s) => statuses.push(s));
    expect(stopMock).toHaveBeenCalled();
  });

  it('invokes lifecycle background/foreground/offline/online callbacks safely', () => {
    const onBackground = vi.fn();
    const onForeground = vi.fn();
    const onOffline = vi.fn();
    const onOnline = vi.fn();
    const unsub = subscribeAppLifecycle({ onBackground, onForeground, onOffline, onOnline });

    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    document.dispatchEvent(new Event('visibilitychange'));
    expect(onBackground).toHaveBeenCalledTimes(1);

    Object.defineProperty(document, 'hidden', { configurable: true, value: false });
    document.dispatchEvent(new Event('visibilitychange'));
    expect(onForeground).toHaveBeenCalledTimes(1);

    window.dispatchEvent(new Event('offline'));
    window.dispatchEvent(new Event('online'));
    expect(onOffline).toHaveBeenCalledTimes(1);
    expect(onOnline).toHaveBeenCalledTimes(1);

    unsub();
  });

  it('ignores stale saved URLs on Tauri desktop and queries/restarts managed backend cleanly', async () => {
    window.localStorage.setItem('handsign_backend_url', 'http://192.168.1.99:8000');
    const g = window as unknown as Record<string, unknown>;
    g.__TAURI_INTERNALS__ = {
      invoke: vi.fn(async (cmd: string) => {
        if (cmd === 'get_backend_status') {
          return {
            phase: 'ready',
            url: 'http://127.0.0.1:55111',
            wsUrl: 'ws://127.0.0.1:55111/ws/live',
            port: 55111,
            message: 'Connected',
            detail: null,
            mode: 'Bundled Sidecar',
            pid: 1234,
            startupMs: 920,
          };
        }
        if (cmd === 'restart_backend') {
          return {
            phase: 'starting',
            url: null,
            wsUrl: null,
            port: null,
            message: 'Starting...',
            detail: null,
            mode: 'Bundled Sidecar',
            pid: null,
            startupMs: null,
          };
        }
        return null;
      }),
    };

    expect(getSavedBackendUrl()).toBe('');
    const snap = await fetchTauriBackendStatus();
    expect(snap?.phase).toBe('ready');
    expect(snap?.port).toBe(55111);
    setRuntimeInjectedBackendUrl(snap?.url ?? null);
    expect(getSavedBackendUrl()).toBe('http://127.0.0.1:55111');
    expect(buildWsUrl('/ws/live')).toBe('ws://127.0.0.1:55111/ws/live');

    const restarted = await restartTauriBackend();
    expect(restarted?.phase).toBe('starting');
    const unlisten = subscribeTauriBackendStatus(() => {});
    unlisten();
  });

  it('uses higher desktop/mobile FPS targets and packs 16-byte HSF2 header on binary WebSocket frames', async () => {
    expect(getRecommendedStreamProfile(false)).toMatchObject({ maxFps: 30, maxWidth: 640 });
    expect(getRecommendedStreamProfile(true)).toMatchObject({ maxFps: 24, maxWidth: 480 });

    const sentPayloads: Array<unknown> = [];
    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      binaryType = 'blob';
      bufferedAmount = 0;
      onopen: (() => void) | null = null;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      send = vi.fn((payload: unknown) => {
        sentPayloads.push(payload);
      });
      close = vi.fn();
      constructor(_url: string) {
        queueMicrotask(() => {
          this.onopen?.();
        });
      }
    }

    vi.stubGlobal('WebSocket', MockWebSocket as unknown as typeof WebSocket);
    try {
      const sock = new LiveRecognitionSocket({
        onStatusChange: vi.fn(),
        onReady: vi.fn(),
        onPrediction: vi.fn(),
        onError: vi.fn(),
      });
      sock.connect({
        mode: 'word',
        showLandmarks: true,
        enableHybridTracking: true,
        source: 'browser',
        cameraIndex: 0,
        targetFps: 30,
        backendUrl: 'http://127.0.0.1:8000',
      });
      await Promise.resolve();

      const fakeJpeg = new Uint8Array([0xff, 0xd8, 0x01, 0x02, 0xff, 0xd9]);
      const fakeBlob = new Blob([fakeJpeg], { type: 'image/jpeg' });
      const ok = await sock.sendBinaryFrame(fakeBlob, { seq: 17, sentMs: 123456.5 });
      expect(ok).toBe(true);

      // First send is config JSON, second is HSF2 header + JPEG bytes
      const binaryBuf = sentPayloads.find((p) => p instanceof ArrayBuffer) as ArrayBuffer | undefined;
      expect(binaryBuf).toBeDefined();
      const view = new DataView(binaryBuf!);
      expect(String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))).toBe('HSF2');
      expect(view.getUint32(4, true)).toBe(17);
      expect(view.getFloat64(8, true)).toBe(123456.5);
      expect(Array.from(new Uint8Array(binaryBuf!, 16))).toEqual(Array.from(fakeJpeg));
      sock.disconnect();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  buildApiUrl,
  buildWsUrl,
  getSavedBackendUrl,
  saveBackendUrlSync,
  validateBackendUrl,
} from '../services/backendConnection';
import {
  detectPlatform,
  getPlatformCapabilities,
  shouldRegisterServiceWorker,
} from '../services/platform';
import {
  recognitionEngine,
  setRecognitionEngineAdapter,
  HttpWebSocketRecognitionAdapter,
} from '../services/recognitionEngine';
import {
  appStorage,
  BrowserLocalStorageAdapter,
  readSyncJson,
  setAppStorageAdapter,
} from '../services/storage';
import { registerAppServiceWorker } from '../main';

describe('Phase 1 Frontend Platform & Adapter Layer', () => {
  beforeEach(() => {
    window.localStorage.clear();
    const g = window as unknown as Record<string, unknown>;
    delete g.__TAURI__;
    delete g.__TAURI_INTERNALS__;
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
});

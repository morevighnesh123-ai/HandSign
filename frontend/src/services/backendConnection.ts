import { detectPlatform, getRuntimeInjectedBackendUrl, type RuntimePlatform } from './platform';
import { appStorage, readSyncStorage } from './storage';

export const BACKEND_URL_STORAGE_KEY = 'handsign_backend_url';

export interface BackendUrlValidation {
  ok: boolean;
  normalized: string;
  error?: string;
  warning?: string;
}

export function normalizeBackendUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, '');
}

export function isLoopbackHost(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  return lower === 'localhost' || lower === '127.0.0.1' || lower === '::1' || lower === '[::1]';
}

export function validateBackendUrl(
  raw: string,
  platform: RuntimePlatform = detectPlatform()
): BackendUrlValidation {
  const normalized = normalizeBackendUrl(raw);
  if (!normalized) {
    if (platform === 'capacitor') {
      return {
        ok: true,
        normalized: '',
        warning:
          'Using default origin. To connect your phone to your computer over Wi-Fi, enter your PC LAN address (for example http://192.168.0.101:8000).',
      };
    }
    return { ok: true, normalized: '' };
  }

  let parsed: URL;
  try {
    parsed = new URL(normalized);
  } catch {
    return {
      ok: false,
      normalized,
      error: 'Enter a valid URL starting with http:// or https:// (or leave blank for same origin).',
    };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return {
      ok: false,
      normalized,
      error: 'Backend URL protocol must be http:// or https://.',
    };
  }

  if (platform === 'capacitor' && isLoopbackHost(parsed.hostname)) {
    return {
      ok: true,
      normalized: parsed.origin,
      warning:
        'Warning: 127.0.0.1 / localhost on a phone points to the phone itself, not your laptop. Enter your laptop Wi-Fi IP instead.',
    };
  }

  return { ok: true, normalized: parsed.origin };
}

export function getSavedBackendUrl(): string {
  const injected = getRuntimeInjectedBackendUrl();
  if (injected) return injected;
  if (detectPlatform() === 'tauri') {
    return '';
  }
  return normalizeBackendUrl(readSyncStorage(BACKEND_URL_STORAGE_KEY) || '');
}

export function saveBackendUrlSync(rawUrl: string): string {
  const normalized = normalizeBackendUrl(rawUrl);
  if (detectPlatform() === 'tauri') {
    return normalized;
  }
  if (typeof window !== 'undefined') {
    try {
      if (normalized) {
        window.localStorage.setItem(BACKEND_URL_STORAGE_KEY, normalized);
      } else {
        window.localStorage.removeItem(BACKEND_URL_STORAGE_KEY);
      }
    } catch {
      // Ignore storage quota errors.
    }
  }
  void (normalized
    ? appStorage.setItem(BACKEND_URL_STORAGE_KEY, normalized)
    : appStorage.removeItem(BACKEND_URL_STORAGE_KEY));
  return normalized;
}

export function resolveBackendUrl(override?: string): string {
  if (override !== undefined) {
    return normalizeBackendUrl(override);
  }
  return getSavedBackendUrl();
}

export function buildApiUrl(path: string, backendOverride?: string): string {
  const base = resolveBackendUrl(backendOverride);
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${base}${cleanPath}`;
}

export function buildWsUrl(path: string, backendOverride?: string): string {
  const base = resolveBackendUrl(backendOverride);
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  if (base) {
    if (base.startsWith('https://')) return `wss://${base.slice(8)}${cleanPath}`;
    if (base.startsWith('http://')) return `ws://${base.slice(7)}${cleanPath}`;
    return `ws://${base}${cleanPath}`;
  }
  if (typeof window === 'undefined') return `ws://127.0.0.1:8000${cleanPath}`;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${cleanPath}`;
}

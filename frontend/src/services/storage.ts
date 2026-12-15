import { Preferences, type PreferencesPlugin } from '@capacitor/preferences';
import { detectPlatform } from './platform';

export interface StorageAdapter {
  getItem(key: string): Promise<string | null>;
  setItem(key: string, value: string): Promise<void>;
  removeItem(key: string): Promise<void>;
  clear(): Promise<void>;
  getJson<T>(key: string, fallback: T): Promise<T>;
  setJson<T>(key: string, value: T): Promise<void>;
}

export const KNOWN_HANDSIGN_STORAGE_KEYS = [
  'handsign_backend_url',
  'handsign_studio_settings_v1',
  'handsign_theme_id_v1',
  'handsign_accent_id_v1',
  'handsign_mastered_alpha',
  'handsign_mastered_nums',
] as const;

/**
 * Synchronous read helper for first-frame theme/settings hydration without UI flash.
 * Ongoing writes and native Capacitor persistence use `appStorage`.
 */
export function readSyncStorage(key: string): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function readSyncJson<T>(key: string, fallback: T): T {
  const raw = readSyncStorage(key);
  if (!raw) return fallback;
  return parseJsonValue(raw, fallback);
}

export function parseJsonValue<T>(raw: string | null, fallback: T): T {
  if (!raw) return fallback;
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(fallback)) {
      return (Array.isArray(parsed) ? parsed : fallback) as unknown as T;
    }
    if (typeof fallback === 'object' && fallback !== null) {
      return { ...fallback, ...parsed };
    }
    return parsed as T;
  } catch {
    return fallback;
  }
}

export class BrowserLocalStorageAdapter implements StorageAdapter {
  async getItem(key: string): Promise<string | null> {
    return readSyncStorage(key);
  }

  async setItem(key: string, value: string): Promise<void> {
    if (typeof window === 'undefined') return;
    try {
      window.localStorage.setItem(key, value);
    } catch {
      // Ignore storage quota / private mode failures safely.
    }
  }

  async removeItem(key: string): Promise<void> {
    if (typeof window === 'undefined') return;
    try {
      window.localStorage.removeItem(key);
    } catch {
      // Ignore storage access failures.
    }
  }

  async clear(): Promise<void> {
    if (typeof window === 'undefined') return;
    try {
      window.localStorage.clear();
    } catch {
      // Ignore storage access failures.
    }
  }

  async getJson<T>(key: string, fallback: T): Promise<T> {
    return readSyncJson(key, fallback);
  }

  async setJson<T>(key: string, value: T): Promise<void> {
    try {
      await this.setItem(key, JSON.stringify(value));
    } catch {
      // Ignore serialization failures.
    }
  }
}

export class CapacitorPreferencesStorageAdapter implements StorageAdapter {
  private plugin: PreferencesPlugin;

  constructor(plugin: PreferencesPlugin = Preferences) {
    this.plugin = plugin;
  }

  async getItem(key: string): Promise<string | null> {
    try {
      const res = await this.plugin.get({ key });
      return res.value ?? null;
    } catch {
      return readSyncStorage(key);
    }
  }

  async setItem(key: string, value: string): Promise<void> {
    try {
      await this.plugin.set({ key, value });
    } catch {
      // Fall back quietly if bridge unavailable in tests.
    }
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(key, value);
      } catch {
        // Ignore secondary WebView mirror error.
      }
    }
  }

  async removeItem(key: string): Promise<void> {
    try {
      await this.plugin.remove({ key });
    } catch {
      // Ignore bridge errors.
    }
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.removeItem(key);
      } catch {
        // Ignore mirror error.
      }
    }
  }

  async clear(): Promise<void> {
    try {
      await this.plugin.clear();
    } catch {
      // Ignore bridge errors.
    }
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.clear();
      } catch {
        // Ignore mirror error.
      }
    }
  }

  async getJson<T>(key: string, fallback: T): Promise<T> {
    const raw = await this.getItem(key);
    return parseJsonValue(raw, fallback);
  }

  async setJson<T>(key: string, value: T): Promise<void> {
    try {
      await this.setItem(key, JSON.stringify(value));
    } catch {
      // Ignore serialization failures.
    }
  }
}

let activeStorage: StorageAdapter = new BrowserLocalStorageAdapter();

export function getAppStorage(): StorageAdapter {
  return activeStorage;
}

export function setAppStorageAdapter(adapter: StorageAdapter): void {
  activeStorage = adapter;
}

/**
 * On Capacitor native platforms, activate native Preferences and safely backfill
 * non-empty legacy localStorage keys WITHOUT overwriting existing native values.
 */
export async function initializePlatformStorage(
  preferencesPlugin: PreferencesPlugin = Preferences,
  keys: readonly string[] = KNOWN_HANDSIGN_STORAGE_KEYS
): Promise<Record<string, string>> {
  const hydrated: Record<string, string> = {};
  if (detectPlatform() === 'capacitor') {
    const nativeAdapter = new CapacitorPreferencesStorageAdapter(preferencesPlugin);
    setAppStorageAdapter(nativeAdapter);
    for (const key of keys) {
      const nativeValue = await nativeAdapter.getItem(key);
      const browserValue = readSyncStorage(key);
      if (nativeValue !== null) {
        hydrated[key] = nativeValue;
        // Keep localStorage aligned with native source of truth when missing/stale.
        if (typeof window !== 'undefined') {
          try {
            window.localStorage.setItem(key, nativeValue);
          } catch {
            // Ignore mirror quota failure.
          }
        }
      } else if (browserValue !== null && browserValue !== '') {
        await nativeAdapter.setItem(key, browserValue);
        hydrated[key] = browserValue;
      }
    }
    return hydrated;
  }

  for (const key of keys) {
    const val = await activeStorage.getItem(key);
    if (val !== null) hydrated[key] = val;
  }
  return hydrated;
}

export const appStorage: StorageAdapter = {
  getItem: (key) => activeStorage.getItem(key),
  setItem: (key, value) => activeStorage.setItem(key, value),
  removeItem: (key) => activeStorage.removeItem(key),
  clear: () => activeStorage.clear(),
  getJson: (key, fallback) => activeStorage.getJson(key, fallback),
  setJson: (key, value) => activeStorage.setJson(key, value),
};

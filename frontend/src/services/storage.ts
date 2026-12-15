export interface StorageAdapter {
  getItem(key: string): Promise<string | null>;
  setItem(key: string, value: string): Promise<void>;
  removeItem(key: string): Promise<void>;
  clear(): Promise<void>;
  getJson<T>(key: string, fallback: T): Promise<T>;
  setJson<T>(key: string, value: T): Promise<void>;
}

/**
 * Synchronous read helper for first-frame theme/settings hydration without UI flash.
 * Ongoing writes and future mobile native plugins use the async `appStorage` adapter.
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

let activeStorage: StorageAdapter = new BrowserLocalStorageAdapter();

export function getAppStorage(): StorageAdapter {
  return activeStorage;
}

export function setAppStorageAdapter(adapter: StorageAdapter): void {
  activeStorage = adapter;
}

export const appStorage: StorageAdapter = {
  getItem: (key) => activeStorage.getItem(key),
  setItem: (key, value) => activeStorage.setItem(key, value),
  removeItem: (key) => activeStorage.removeItem(key),
  clear: () => activeStorage.clear(),
  getJson: (key, fallback) => activeStorage.getJson(key, fallback),
  setJson: (key, value) => activeStorage.setJson(key, value),
};

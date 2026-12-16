import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { detectPlatform } from './platform';

export type TauriBackendPhase = 'starting' | 'connecting' | 'ready' | 'failed' | 'stopped';

export interface TauriBackendStatus {
  phase: TauriBackendPhase;
  url: string | null;
  wsUrl: string | null;
  port: number | null;
  message: string;
  detail: string | null;
  mode: string;
  pid: number | null;
  startupMs: number | null;
}

const BACKEND_STATE_EVENT = 'handsign://backend-state';

export async function fetchTauriBackendStatus(): Promise<TauriBackendStatus | null> {
  if (detectPlatform() !== 'tauri') return null;
  try {
    return await invoke<TauriBackendStatus>('get_backend_status');
  } catch (err) {
    return {
      phase: 'failed',
      url: null,
      wsUrl: null,
      port: null,
      message: 'Unable to query desktop backend manager.',
      detail: err instanceof Error ? err.message : String(err),
      mode: 'unavailable',
      pid: null,
      startupMs: null,
    };
  }
}

export async function restartTauriBackend(): Promise<TauriBackendStatus | null> {
  if (detectPlatform() !== 'tauri') return null;
  try {
    return await invoke<TauriBackendStatus>('restart_backend');
  } catch (err) {
    return {
      phase: 'failed',
      url: null,
      wsUrl: null,
      port: null,
      message: 'Failed to restart HandSign backend.',
      detail: err instanceof Error ? err.message : String(err),
      mode: 'unavailable',
      pid: null,
      startupMs: null,
    };
  }
}

export function subscribeTauriBackendStatus(
  onStatus: (status: TauriBackendStatus) => void
): () => void {
  if (detectPlatform() !== 'tauri') {
    return () => {};
  }
  let disposed = false;
  let unlistenFn: (() => unknown) | null = null;
  void listen<TauriBackendStatus>(BACKEND_STATE_EVENT, (event) => {
    if (!disposed && event.payload) {
      onStatus(event.payload);
    }
  })
    .then((unlisten) => {
      if (disposed) {
        void Promise.resolve(unlisten()).catch(() => {});
      } else {
        unlistenFn = unlisten;
      }
    })
    .catch(() => {
      // Event bridge unavailable in mocked/non-desktop unit tests.
    });

  return () => {
    disposed = true;
    if (unlistenFn) {
      const fn = unlistenFn;
      unlistenFn = null;
      void Promise.resolve(fn()).catch(() => {});
    }
  };
}

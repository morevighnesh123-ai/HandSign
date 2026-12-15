import type {
  CapabilitiesResponse,
  ImageAnalysisResponse,
  RecognitionMode,
  SessionRecord,
  VideoJobStatus,
} from '../types/handsign';

const STORAGE_KEY_BACKEND = 'handsign_backend_url';

/**
 * Resolve the active Python backend base URL.
 * Empty string means same origin (works in Vite dev proxy AND production `--web` serving).
 */
export function getSavedBackendUrl(): string {
  if (typeof window === 'undefined') return '';
  try {
    return (window.localStorage.getItem(STORAGE_KEY_BACKEND) || '').trim().replace(/\/+$/, '');
  } catch {
    return '';
  }
}

export function saveBackendUrl(url: string): string {
  const normalized = url.trim().replace(/\/+$/, '');
  if (typeof window !== 'undefined') {
    try {
      if (normalized) {
        window.localStorage.setItem(STORAGE_KEY_BACKEND, normalized);
      } else {
        window.localStorage.removeItem(STORAGE_KEY_BACKEND);
      }
    } catch {
      // Ignore storage quota errors in hardened private sessions.
    }
  }
  return normalized;
}

export function buildApiUrl(path: string, backendOverride?: string): string {
  const base = (backendOverride !== undefined ? backendOverride : getSavedBackendUrl()).replace(/\/+$/, '');
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${base}${cleanPath}`;
}

export function buildWsUrl(path: string, backendOverride?: string): string {
  const base = (backendOverride !== undefined ? backendOverride : getSavedBackendUrl()).replace(/\/+$/, '');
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

async function fetchJson<T>(url: string, init?: RequestInit, timeoutMs = 15000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      signal: init?.signal || controller.signal,
    });
    const text = await res.text();
    const data = text ? JSON.parse(text) : {};
    if (!res.ok) {
      throw new Error(data?.error || `Request failed with HTTP ${res.status}`);
    }
    return data as T;
  } catch (err) {
    if ((err as Error)?.name === 'AbortError') {
      throw new Error('Backend request timed out. Check network reachability and backend server status.');
    }
    throw err instanceof Error ? err : new Error('Network error reaching HandSign backend.');
  } finally {
    window.clearTimeout(timer);
  }
}

export async function testBackendHealth(backendOverride?: string): Promise<{
  status: string;
  engine: string;
  lan_ips: string[];
  models: Record<string, unknown>;
  trackers: Record<string, unknown>;
  sessions_summary: { total_sessions: number; total_words: number; total_events: number };
}> {
  return fetchJson(buildApiUrl('/api/health', backendOverride), undefined, 6000);
}

export async function fetchCapabilities(backendOverride?: string): Promise<CapabilitiesResponse> {
  return fetchJson<CapabilitiesResponse>(buildApiUrl('/api/capabilities', backendOverride), undefined, 10000);
}

export async function fetchHostCameras(backendOverride?: string): Promise<Array<{
  index: number;
  label: string;
  width: number;
  height: number;
}>> {
  const res = await fetchJson<{ cameras: Array<{ index: number; label: string; width: number; height: number }> }>(
    buildApiUrl('/api/cameras', backendOverride),
    undefined,
    10000
  );
  return res.cameras || [];
}

export async function analyzeImageFile(
  file: File,
  route: 'alphabet' | 'numbers' | 'word' | 'legacy_static',
  renderOverlay = true,
  backendOverride?: string
): Promise<ImageAnalysisResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('route', route);
  form.append('overlay', renderOverlay ? 'true' : 'false');
  return fetchJson<ImageAnalysisResponse>(
    buildApiUrl('/api/analyze/image', backendOverride),
    { method: 'POST', body: form },
    35000
  );
}

export async function startVideoAnalysisJob(
  file: File,
  route: RecognitionMode,
  backendOverride?: string
): Promise<VideoJobStatus> {
  const form = new FormData();
  form.append('file', file);
  form.append('route', route);
  return fetchJson<VideoJobStatus>(
    buildApiUrl('/api/analyze/video', backendOverride),
    { method: 'POST', body: form },
    45000
  );
}

export async function pollVideoAnalysisJob(jobId: string, backendOverride?: string): Promise<VideoJobStatus> {
  return fetchJson<VideoJobStatus>(buildApiUrl(`/api/analyze/video/${jobId}`, backendOverride), undefined, 10000);
}

export async function cancelVideoAnalysisJob(jobId: string, backendOverride?: string): Promise<VideoJobStatus> {
  return fetchJson<VideoJobStatus>(
    buildApiUrl(`/api/analyze/video/${jobId}/cancel`, backendOverride),
    { method: 'POST' },
    8000
  );
}

export async function fetchSessions(backendOverride?: string): Promise<{
  sessions: SessionRecord[];
  stats: { total_sessions: number; total_words: number; total_events: number };
}> {
  return fetchJson(buildApiUrl('/api/sessions', backendOverride));
}

export async function saveSessionRecord(
  payload: {
    mode: string;
    text: string;
    events?: Array<{ label: string; confidence?: number | null; time?: string }>;
    avg_confidence?: number | null;
    duration_sec?: number | null;
  },
  backendOverride?: string
): Promise<{ session: SessionRecord; stats: { total_sessions: number; total_words: number; total_events: number } }> {
  return fetchJson(buildApiUrl('/api/sessions', backendOverride), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function deleteSessionRecord(sessionId: string, backendOverride?: string): Promise<void> {
  await fetchJson(buildApiUrl(`/api/sessions/${sessionId}`, backendOverride), { method: 'DELETE' });
}

export async function clearSessionRecords(backendOverride?: string): Promise<void> {
  await fetchJson(buildApiUrl('/api/sessions', backendOverride), { method: 'DELETE' });
}

export async function fetchHostTtsVoices(backendOverride?: string): Promise<{
  supported: boolean;
  voices: Array<{ name: string; lang: string }>;
  speaking: boolean;
}> {
  return fetchJson(buildApiUrl('/api/tts/voices', backendOverride));
}

export async function speakViaHostWindows(
  text: string,
  rate = 1.0,
  voice?: string,
  backendOverride?: string
): Promise<{ ok: boolean; error?: string }> {
  return fetchJson(buildApiUrl('/api/tts/speak', backendOverride), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, rate, voice: voice || null }),
  });
}

export async function stopHostWindowsSpeech(backendOverride?: string): Promise<void> {
  await fetchJson(buildApiUrl('/api/tts/stop', backendOverride), { method: 'POST' });
}

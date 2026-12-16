import { buildWsUrl } from './backendConnection';
import type { LivePredictionMessage, RecognitionMode } from '../types/handsign';

export type SocketConnectionStatus = 'disconnected' | 'connecting' | 'connected' | 'reconnecting' | 'error';

export interface LiveSocketCallbacks {
  onStatusChange: (status: SocketConnectionStatus, detail?: string) => void;
  onReady?: (payload: { warnings?: string[]; models?: Record<string, boolean> }) => void;
  onPrediction: (prediction: LivePredictionMessage) => void;
  onSlotFree?: () => void;
  onError?: (message: string) => void;
}

/**
 * WebSocket transport with backpressure control (max 1 inference in-flight)
 * and exponential backoff reconnection for desktop & mobile Wi-Fi clients.
 */
export class LiveRecognitionSocket {
  private ws: WebSocket | null = null;
  private closedByUser = false;
  private reconnectAttempts = 0;
  private reconnectTimer: number | null = null;
  private heartbeatTimer: number | null = null;
  private inFlight = false;
  private lastConfig: Record<string, unknown> = {};
  private backendUrl?: string;
  private callbacks: LiveSocketCallbacks;

  constructor(callbacks: LiveSocketCallbacks) {
    this.callbacks = callbacks;
  }

  public connect(opts: {
    mode: RecognitionMode;
    showLandmarks: boolean;
    enableHybridTracking: boolean;
    source?: 'browser' | 'host';
    cameraIndex?: number;
    targetFps?: number;
    backendUrl?: string;
  }): void {
    this.closedByUser = false;
    this.backendUrl = opts.backendUrl;
    this.lastConfig = {
      type: 'config',
      mode: opts.mode,
      show_landmarks: opts.showLandmarks,
      enable_hybrid_tracking: opts.enableHybridTracking,
      source: opts.source || 'browser',
      camera_index: opts.cameraIndex ?? 0,
      target_fps: opts.targetFps ?? 28,
    };
    this.openSocket();
  }

  private openSocket(): void {
    this.clearTimers();
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // Ignore stale close errors.
      }
      this.ws = null;
    }
    this.inFlight = false;
    this.callbacks.onStatusChange(this.reconnectAttempts > 0 ? 'reconnecting' : 'connecting');

    const mode = encodeURIComponent(String(this.lastConfig.mode || 'alphabet'));
    const landmarks = encodeURIComponent(String(this.lastConfig.show_landmarks ?? true));
    const hybrid = encodeURIComponent(String(this.lastConfig.enable_hybrid_tracking ?? false));
    const url = buildWsUrl(`/ws/live?mode=${mode}&landmarks=${landmarks}&hybrid=${hybrid}`, this.backendUrl);

    try {
      const ws = new WebSocket(url);
      this.ws = ws;

      ws.onopen = () => {
        this.reconnectAttempts = 0;
        this.callbacks.onStatusChange('connected');
        if (this.lastConfig.source === 'host') {
          this.sendJson(this.lastConfig);
        }
        this.heartbeatTimer = window.setInterval(() => {
          this.sendJson({ type: 'ping', ts: Date.now() });
        }, 15000);
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(String(event.data));
          if (msg.type === 'prediction') {
            this.inFlight = false;
            this.callbacks.onPrediction(msg as LivePredictionMessage);
            this.callbacks.onSlotFree?.();
          } else if (msg.type === 'ready') {
            this.callbacks.onReady?.(msg);
          } else if (msg.type === 'error') {
            this.inFlight = false;
            this.callbacks.onError?.(msg.error || 'Recognition stream error.');
            this.callbacks.onSlotFree?.();
          }
        } catch {
          this.inFlight = false;
        }
      };

      ws.onerror = () => {
        this.inFlight = false;
        this.callbacks.onStatusChange('error', 'WebSocket transport error reaching backend.');
      };

      ws.onclose = () => {
        this.inFlight = false;
        this.clearHeartbeat();
        if (this.closedByUser) {
          this.callbacks.onStatusChange('disconnected');
          return;
        }
        this.scheduleReconnect();
      };
    } catch (err) {
      this.callbacks.onStatusChange('error', err instanceof Error ? err.message : 'Unable to open WebSocket');
      if (!this.closedByUser) this.scheduleReconnect();
    }
  }

  private scheduleReconnect(): void {
    const delay = Math.min(8000, 750 * Math.pow(1.6, this.reconnectAttempts));
    this.reconnectAttempts += 1;
    this.callbacks.onStatusChange('reconnecting', `Reconnecting to backend (attempt ${this.reconnectAttempts})...`);
    this.reconnectTimer = window.setTimeout(() => {
      if (!this.closedByUser) {
        this.openSocket();
      }
    }, delay);
  }

  public isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  public canSendFrame(): boolean {
    return this.isConnected() && !this.inFlight;
  }

  public sendFrame(dataUrl: string, meta?: { seq?: number; sentMs?: number }): boolean {
    if (!this.canSendFrame()) return false;
    this.inFlight = true;
    return this.sendJson({
      type: 'frame',
      image: dataUrl,
      ...(meta?.seq !== undefined ? { frame_seq: meta.seq } : {}),
      ...(meta?.sentMs !== undefined ? { client_sent_ms: meta.sentMs } : {}),
    });
  }

  public async sendBinaryFrame(blob: Blob, meta?: { seq?: number; sentMs?: number }): Promise<boolean> {
    if (!this.canSendFrame() || !this.ws) return false;
    this.inFlight = true;
    try {
      const jpegBuf =
        typeof blob.arrayBuffer === 'function'
          ? await blob.arrayBuffer()
          : await new Promise<ArrayBuffer>((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () => resolve(reader.result as ArrayBuffer);
              reader.onerror = () => reject(reader.error || new Error('Blob read failed'));
              reader.readAsArrayBuffer(blob);
            });
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        this.inFlight = false;
        return false;
      }
      const header = new ArrayBuffer(16);
      const view = new DataView(header);
      // Magic "HSF2" + uint32 frame_seq + float64 client_sent_ms
      view.setUint8(0, 0x48);
      view.setUint8(1, 0x53);
      view.setUint8(2, 0x46);
      view.setUint8(3, 0x32);
      view.setUint32(4, meta?.seq ?? 0, true);
      view.setFloat64(8, meta?.sentMs ?? performance.now(), true);
      const combined = new Uint8Array(16 + jpegBuf.byteLength);
      combined.set(new Uint8Array(header), 0);
      combined.set(new Uint8Array(jpegBuf), 16);
      this.ws.send(combined.buffer);
      return true;
    } catch {
      this.inFlight = false;
      return false;
    }
  }

  public updateConfig(config: Partial<{
    mode: RecognitionMode;
    showLandmarks: boolean;
    enableHybridTracking: boolean;
    source: 'browser' | 'host';
    cameraIndex: number;
    targetFps: number;
  }>): void {
    const next = {
      ...this.lastConfig,
      type: 'config',
      ...(config.mode !== undefined ? { mode: config.mode } : {}),
      ...(config.showLandmarks !== undefined ? { show_landmarks: config.showLandmarks } : {}),
      ...(config.enableHybridTracking !== undefined ? { enable_hybrid_tracking: config.enableHybridTracking } : {}),
      ...(config.source !== undefined ? { source: config.source } : {}),
      ...(config.cameraIndex !== undefined ? { camera_index: config.cameraIndex } : {}),
      ...(config.targetFps !== undefined ? { target_fps: config.targetFps } : {}),
    };
    this.lastConfig = next;
    this.sendJson(next);
  }

  public stopHostCamera(): void {
    this.sendJson({ type: 'stop_host_camera' });
  }

  public reset(): void {
    this.sendJson({ type: 'reset' });
  }

  public disconnect(): void {
    this.closedByUser = true;
    this.clearTimers();
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // Ignore close failure.
      }
      this.ws = null;
    }
    this.inFlight = false;
    this.callbacks.onStatusChange('disconnected');
  }

  private sendJson(payload: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      this.inFlight = false;
      return false;
    }
  }

  private clearHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private clearTimers(): void {
    this.clearHeartbeat();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }
}

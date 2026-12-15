export interface BrowserCameraDevice {
  deviceId: string;
  label: string;
}

export interface CameraOpenResult {
  ok: boolean;
  stream?: MediaStream;
  errorType?: 'https_required' | 'permission_denied' | 'not_found' | 'unsupported' | 'unknown';
  message?: string;
}

export function isSecureMediaContext(): boolean {
  if (typeof window === 'undefined') return false;
  if (window.isSecureContext) return true;
  const host = window.location.hostname;
  return host === 'localhost' || host === '127.0.0.1';
}

export async function listBrowserCameras(): Promise<BrowserCameraDevice[]> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) {
    return [];
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter((d) => d.kind === 'videoinput')
      .map((d, idx) => ({
        deviceId: d.deviceId,
        label: d.label || `Browser Camera ${idx + 1}`,
      }));
  } catch {
    return [];
  }
}

export function getRecommendedStreamProfile(isMobile: boolean): {
  maxWidth: number;
  jpegQuality: number;
  maxFps: number;
} {
  if (isMobile) {
    return { maxWidth: 480, jpegQuality: 0.65, maxFps: 14 };
  }
  return { maxWidth: 640, jpegQuality: 0.72, maxFps: 24 };
}

export async function openBrowserCamera(opts: {
  deviceId?: string;
  facingMode?: 'user' | 'environment';
  resolution?: '640x480' | '1280x720';
}): Promise<CameraOpenResult> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
    if (!isSecureMediaContext()) {
      return {
        ok: false,
        errorType: 'https_required',
        message:
          'Mobile browsers require HTTPS for device camera access over Wi-Fi. Either open HandSign over HTTPS, use the HandSign Android app, or switch Camera Source to Host PC Webcam.',
      };
    }
    return {
      ok: false,
      errorType: 'unsupported',
      message: 'This runtime does not expose camera capture (getUserMedia). Try Host PC Webcam or an updated browser.',
    };
  }

  const [w, h] = (opts.resolution || '640x480').split('x').map(Number);
  const videoConstraint: MediaTrackConstraints = {
    width: { ideal: w || 640 },
    height: { ideal: h || 480 },
    ...(opts.deviceId ? { deviceId: { exact: opts.deviceId } } : { facingMode: opts.facingMode || 'user' }),
  };

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
    return { ok: true, stream };
  } catch (err) {
    const name = (err as Error)?.name || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      return {
        ok: false,
        errorType: 'permission_denied',
        message:
          'Camera permission was denied. Allow camera access in browser site settings or Android App Permissions (Settings → Apps → HandSign → Permissions → Camera), then tap Retry.',
      };
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return {
        ok: false,
        errorType: 'not_found',
        message: 'No camera device found on this device. Connect a webcam or switch to Host PC Webcam.',
      };
    }
    return {
      ok: false,
      errorType: 'unknown',
      message: (err as Error)?.message || 'Unable to start browser camera.',
    };
  }
}

export function stopMediaStream(stream: MediaStream | null): void {
  if (!stream) return;
  stream.getTracks().forEach((track) => {
    try {
      track.stop();
    } catch {
      // Ignore already-stopped track errors.
    }
  });
}

export function captureVideoFrameJpeg(
  video: HTMLVideoElement,
  scratchCanvas: HTMLCanvasElement,
  maxWidth = 640,
  quality = 0.72
): string | null {
  if (!video || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
    return null;
  }
  const scale = Math.min(1, maxWidth / video.videoWidth);
  const targetW = Math.max(160, Math.round(video.videoWidth * scale));
  const targetH = Math.max(120, Math.round(video.videoHeight * scale));
  if (scratchCanvas.width !== targetW || scratchCanvas.height !== targetH) {
    scratchCanvas.width = targetW;
    scratchCanvas.height = targetH;
  }
  const ctx = scratchCanvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, targetW, targetH);
  return scratchCanvas.toDataURL('image/jpeg', quality);
}

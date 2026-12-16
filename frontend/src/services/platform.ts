export type RuntimePlatform = 'web' | 'tauri' | 'capacitor';

export interface PlatformCapabilities {
  platform: RuntimePlatform;
  isNative: boolean;
  isDesktop: boolean;
  isMobileNative: boolean;
  hasBrowserCamera: boolean;
  hasNativeCameraBridge: boolean;
  hasSpeechSynthesis: boolean;
  hasLocalStorage: boolean;
  supportsServiceWorker: boolean;
  shouldRegisterServiceWorker: boolean;
}

interface GlobalRuntimeBridge {
  __TAURI_INTERNALS__?: unknown;
  __TAURI__?: unknown;
  __HANDSIGN_BACKEND_URL__?: string;
  Capacitor?: {
    isNativePlatform?: () => boolean;
    getPlatform?: () => string;
  };
}

function getRuntimeGlobals(): GlobalRuntimeBridge | undefined {
  if (typeof window === 'undefined') return undefined;
  return window as unknown as GlobalRuntimeBridge;
}

/**
 * Detect whether HandSign is running in standard Web/PWA, Tauri desktop, or Capacitor mobile.
 * Uses official runtime bridge globals instead of brittle User-Agent heuristics.
 */
export function detectPlatform(): RuntimePlatform {
  const globals = getRuntimeGlobals();
  if (!globals) return 'web';
  if (globals.__TAURI_INTERNALS__ !== undefined || globals.__TAURI__ !== undefined) {
    return 'tauri';
  }
  if (typeof globals.Capacitor?.isNativePlatform === 'function') {
    try {
      if (globals.Capacitor.isNativePlatform()) {
        return 'capacitor';
      }
    } catch {
      // Ignore native bridge probing errors.
    }
  }
  return 'web';
}

export function getRuntimeInjectedBackendUrl(): string | null {
  const globals = getRuntimeGlobals();
  const injected = globals?.__HANDSIGN_BACKEND_URL__;
  if (typeof injected === 'string' && injected.trim()) {
    return injected.trim().replace(/\/+$/, '');
  }
  return null;
}

export function setRuntimeInjectedBackendUrl(url: string | null): void {
  const globals = getRuntimeGlobals();
  if (!globals) return;
  const cleaned = typeof url === 'string' ? url.trim().replace(/\/+$/, '') : '';
  if (cleaned) {
    globals.__HANDSIGN_BACKEND_URL__ = cleaned;
  } else {
    delete globals.__HANDSIGN_BACKEND_URL__;
  }
}

function checkLocalStorage(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return typeof window.localStorage?.getItem === 'function';
  } catch {
    return false;
  }
}

export function getPlatformCapabilities(): PlatformCapabilities {
  const platform = detectPlatform();
  const hasNav = typeof navigator !== 'undefined';
  const hasWin = typeof window !== 'undefined';
  const supportsSw = hasNav && 'serviceWorker' in navigator;
  const isProd = typeof import.meta !== 'undefined' && Boolean(import.meta.env?.PROD);

  return {
    platform,
    isNative: platform !== 'web',
    isDesktop: platform === 'tauri',
    isMobileNative: platform === 'capacitor',
    hasBrowserCamera: hasNav && Boolean(navigator.mediaDevices?.getUserMedia),
    hasNativeCameraBridge: false,
    hasSpeechSynthesis: hasWin && 'speechSynthesis' in window,
    hasLocalStorage: checkLocalStorage(),
    supportsServiceWorker: supportsSw,
    // Capacitor apps load bundled assets via custom schemes where SW caches break routing.
    shouldRegisterServiceWorker: platform === 'web' && supportsSw && isProd,
  };
}

export function shouldRegisterServiceWorker(): boolean {
  return getPlatformCapabilities().shouldRegisterServiceWorker;
}

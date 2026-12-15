import { App as CapacitorApp } from '@capacitor/app';
import type { PluginListenerHandle } from '@capacitor/core';
import { detectPlatform } from './platform';

export interface AppLifecycleHandlers {
  onBackground: () => void;
  onForeground: () => void;
  onOnline: () => void;
  onOffline: () => void;
  /** Return `true` if back press was handled inside the app, `false` to minimize Android app. */
  onAndroidBack?: () => boolean;
}

/**
 * Bind cross-platform background/foreground, screen-lock, network, and Android back listeners.
 * Returns a single deterministic cleanup callback.
 */
export function subscribeAppLifecycle(handlers: AppLifecycleHandlers): () => void {
  const handles: PluginListenerHandle[] = [];
  let disposed = false;
  let lastBackgrounded = false;

  const triggerBackground = () => {
    if (lastBackgrounded) return;
    lastBackgrounded = true;
    handlers.onBackground();
  };

  const triggerForeground = () => {
    if (!lastBackgrounded) return;
    lastBackgrounded = false;
    handlers.onForeground();
  };

  const handleVisibility = () => {
    if (typeof document === 'undefined') return;
    if (document.hidden) triggerBackground();
    else triggerForeground();
  };

  const handlePageHide = () => triggerBackground();
  const handleOnline = () => handlers.onOnline();
  const handleOffline = () => handlers.onOffline();

  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', handleVisibility);
  }
  if (typeof window !== 'undefined') {
    window.addEventListener('pagehide', handlePageHide);
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
  }

  if (detectPlatform() === 'capacitor') {
    const attach = async () => {
      try {
        const hPause = await CapacitorApp.addListener('pause', triggerBackground);
        const hResume = await CapacitorApp.addListener('resume', triggerForeground);
        const hState = await CapacitorApp.addListener('appStateChange', ({ isActive }) => {
          if (isActive) triggerForeground();
          else triggerBackground();
        });
        const hBack = await CapacitorApp.addListener('backButton', () => {
          const handled = handlers.onAndroidBack ? handlers.onAndroidBack() : false;
          if (!handled) {
            void CapacitorApp.minimizeApp().catch(() => {});
          }
        });
        if (disposed) {
          void hPause.remove();
          void hResume.remove();
          void hState.remove();
          void hBack.remove();
        } else {
          handles.push(hPause, hResume, hState, hBack);
        }
      } catch {
        // Ignore Capacitor listener errors in non-native environments.
      }
    };
    void attach();
  }

  return () => {
    disposed = true;
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', handleVisibility);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('pagehide', handlePageHide);
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    }
    handles.forEach((h) => {
      void h.remove().catch(() => {});
    });
  };
}

import { getPlatformCapabilities } from './platform';
import {
  getBrowserVoices,
  speakSentenceText,
  stopAllSpeech,
  togglePauseResumeBrowserSpeech,
  type TtsOptions,
  type TtsStatus,
} from './ttsService';
import type { CapabilitiesResponse } from '../types/handsign';

export interface TtsAvailability {
  browserSpeechSupported: boolean;
  hostOfflineSupported: boolean;
  hostEngine: string | null;
}

export function resolveTtsAvailability(capabilities: CapabilitiesResponse | null): TtsAvailability {
  const plat = getPlatformCapabilities();
  const hostInfo = capabilities?.tts.host_offline_tts;
  const hostSupported =
    hostInfo !== undefined
      ? Boolean(hostInfo.supported)
      : Boolean(capabilities?.tts.host_offline_windows_sapi);

  return {
    browserSpeechSupported: plat.hasSpeechSynthesis,
    hostOfflineSupported: hostSupported,
    hostEngine: hostInfo?.engine ?? (capabilities?.tts.host_offline_windows_sapi ? 'windows_sapi' : null),
  };
}

export const ttsAdapter = {
  getBrowserVoices,
  speak: (text: string, opts: TtsOptions): Promise<void> => speakSentenceText(text, opts),
  stop: (engine: 'browser' | 'host_windows', onStatus: (s: TtsStatus) => void, backendUrl?: string): void =>
    stopAllSpeech(engine, onStatus, backendUrl),
  togglePauseResume: (onStatus: (s: TtsStatus) => void): void => togglePauseResumeBrowserSpeech(onStatus),
};

import { speakViaHostWindows, stopHostWindowsSpeech } from './apiClient';

export type TtsStatus = 'idle' | 'playing' | 'paused';

export interface TtsOptions {
  engine: 'browser' | 'host_windows';
  rate: number;
  lang: string;
  voiceURI?: string;
  backendUrl?: string;
  onStatus: (status: TtsStatus) => void;
  onError: (message: string) => void;
}

export function getBrowserVoices(): SpeechSynthesisVoice[] {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return [];
  return window.speechSynthesis.getVoices() || [];
}

export function stopAllSpeech(engine: 'browser' | 'host_windows', onStatus: (s: TtsStatus) => void, backendUrl?: string): void {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore synthesis cancel failures.
    }
  }
  if (engine === 'host_windows') {
    stopHostWindowsSpeech(backendUrl).catch(() => {});
  }
  onStatus('idle');
}

export async function speakSentenceText(text: string, opts: TtsOptions): Promise<void> {
  const cleaned = text.trim();
  if (!cleaned) {
    opts.onError('Compose or recognize a sentence first before speaking.');
    return;
  }

  if (opts.engine === 'host_windows') {
    try {
      opts.onStatus('playing');
      const res = await speakViaHostWindows(cleaned, opts.rate, opts.voiceURI, opts.backendUrl);
      if (!res.ok) {
        opts.onStatus('idle');
        opts.onError(res.error || 'Offline Windows speech failed.');
        return;
      }
      // Subprocess speaks asynchronously on the host; release status after reasonable window.
      window.setTimeout(() => opts.onStatus('idle'), Math.max(1200, cleaned.length * 65));
      return;
    } catch (err) {
      opts.onStatus('idle');
      opts.onError(err instanceof Error ? err.message : 'Host speech service unavailable.');
      return;
    }
  }

  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    opts.onError('Browser Web Speech API is unavailable here. Switch Speech Engine to Host OS Offline Speech in Settings.');
    return;
  }

  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(cleaned);
    utter.rate = opts.rate;
    utter.lang = opts.lang;
    const voices = window.speechSynthesis.getVoices() || [];
    const chosen = voices.find((v) => v.voiceURI === opts.voiceURI) || voices.find((v) => v.lang === opts.lang);
    if (chosen) utter.voice = chosen;
    utter.onstart = () => opts.onStatus('playing');
    utter.onpause = () => opts.onStatus('paused');
    utter.onresume = () => opts.onStatus('playing');
    utter.onend = () => opts.onStatus('idle');
    utter.onerror = () => {
      opts.onStatus('idle');
      opts.onError('Speech playback failed. Try another voice or enable Host Windows SAPI in Settings.');
    };
    window.speechSynthesis.speak(utter);
  } catch {
    opts.onStatus('idle');
    opts.onError('Unable to initialize Web Speech playback.');
  }
}

export function togglePauseResumeBrowserSpeech(onStatus: (s: TtsStatus) => void): void {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  if (window.speechSynthesis.paused) {
    window.speechSynthesis.resume();
    onStatus('playing');
  } else if (window.speechSynthesis.speaking) {
    window.speechSynthesis.pause();
    onStatus('paused');
  }
}

import { TextToSpeech, type TextToSpeechPlugin } from '@capacitor-community/text-to-speech';
import { speakViaHostWindows, stopHostWindowsSpeech } from './apiClient';
import { detectPlatform } from './platform';

export type TtsStatus = 'idle' | 'playing' | 'paused';

export interface TtsVoiceItem {
  voiceURI: string;
  name: string;
  lang: string;
}

export interface TtsOptions {
  engine: 'browser' | 'host_windows';
  rate: number;
  lang: string;
  voiceURI?: string;
  backendUrl?: string;
  onStatus: (status: TtsStatus) => void;
  onError: (message: string) => void;
}

let nativeTtsPlugin: TextToSpeechPlugin = TextToSpeech;

export function setCapacitorTtsPlugin(plugin: TextToSpeechPlugin): void {
  nativeTtsPlugin = plugin;
}

export function getBrowserVoices(): TtsVoiceItem[] {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return [];
  return (window.speechSynthesis.getVoices() || []).map((v) => ({
    voiceURI: v.voiceURI,
    name: v.name,
    lang: v.lang,
  }));
}

export async function listDeviceVoices(): Promise<TtsVoiceItem[]> {
  if (detectPlatform() === 'capacitor') {
    try {
      const res = await nativeTtsPlugin.getSupportedVoices();
      return (res.voices || []).map((v, idx) => ({
        voiceURI: String(idx),
        name: v.name || `Android Voice ${idx + 1}`,
        lang: v.lang || 'en-US',
      }));
    } catch {
      return [];
    }
  }
  return getBrowserVoices();
}

export function stopAllSpeech(
  engine: 'browser' | 'host_windows',
  onStatus: (s: TtsStatus) => void,
  backendUrl?: string
): void {
  if (engine === 'host_windows') {
    stopHostWindowsSpeech(backendUrl).catch(() => {});
    onStatus('idle');
    return;
  }

  if (detectPlatform() === 'capacitor') {
    nativeTtsPlugin.stop().catch(() => {});
    onStatus('idle');
    return;
  }

  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore synthesis cancel failures.
    }
  }
  onStatus('idle');
}

export async function speakSentenceText(text: string, opts: TtsOptions): Promise<void> {
  const cleaned = text.trim();
  if (!cleaned) {
    opts.onError('Compose or recognize a sentence first before speaking.');
    return;
  }

  // Host server speech mode
  if (opts.engine === 'host_windows') {
    try {
      opts.onStatus('playing');
      const res = await speakViaHostWindows(cleaned, opts.rate, opts.voiceURI, opts.backendUrl);
      if (!res.ok) {
        opts.onStatus('idle');
        opts.onError(res.error || 'Offline host speech failed.');
        return;
      }
      window.setTimeout(() => opts.onStatus('idle'), Math.max(1200, cleaned.length * 65));
      return;
    } catch (err) {
      opts.onStatus('idle');
      opts.onError(err instanceof Error ? err.message : 'Host speech service unavailable.');
      return;
    }
  }

  // Native Capacitor Android/iOS TTS plugin (never runs simultaneously with window.speechSynthesis)
  if (detectPlatform() === 'capacitor') {
    try {
      await nativeTtsPlugin.stop().catch(() => {});
      opts.onStatus('playing');
      const parsedIdx = opts.voiceURI !== undefined && /^\d+$/.test(opts.voiceURI) ? Number(opts.voiceURI) : undefined;
      await nativeTtsPlugin.speak({
        text: cleaned,
        lang: opts.lang || 'en-IN',
        rate: opts.rate,
        pitch: 1.0,
        volume: 1.0,
        category: 'ambient',
        ...(parsedIdx !== undefined ? { voice: parsedIdx } : {}),
      });
      opts.onStatus('idle');
    } catch (err) {
      opts.onStatus('idle');
      opts.onError(
        err instanceof Error
          ? `Device TTS failed: ${err.message}`
          : 'Android Text-to-Speech unavailable. Check device TTS engine in Android Settings.'
      );
    }
    return;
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
      opts.onError('Speech playback failed. Try another voice or enable Host OS Offline Speech in Settings.');
    };
    window.speechSynthesis.speak(utter);
  } catch {
    opts.onStatus('idle');
    opts.onError('Unable to initialize Web Speech playback.');
  }
}

export function togglePauseResumeBrowserSpeech(onStatus: (s: TtsStatus) => void): void {
  if (detectPlatform() === 'capacitor') return;
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  if (window.speechSynthesis.paused) {
    window.speechSynthesis.resume();
    onStatus('playing');
  } else if (window.speechSynthesis.speaking) {
    window.speechSynthesis.pause();
    onStatus('paused');
  }
}

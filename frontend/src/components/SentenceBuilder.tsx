import React from 'react';
import {
  Check,
  Copy,
  Delete,
  Download,
  Edit3,
  Pause,
  Play,
  Save,
  Sliders,
  Square,
  Undo2,
  Volume2,
} from 'lucide-react';
import { AudioWaveformDiagramSVG } from './StudioDiagrams';
import type { AccentInk, StudioSettings, StudioTheme } from '../types/handsign';
import type { TtsStatus, TtsVoiceItem } from '../services/ttsService';

export interface SentenceBuilderProps {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  currentWordLetters: string[];
  sentence: string;
  fullComposedText: string;
  isManualEdit: boolean;
  setIsManualEdit: (val: boolean | ((prev: boolean) => boolean)) => void;
  onManualTextChange: (nextText: string) => void;
  onAddSpace: () => void;
  onBackspace: () => void;
  onClearWord: () => void;
  onClearSentence: () => void;
  onUndo: () => void;
  undoCount: number;
  onInsertPunctuation: (mark: string) => void;
  onCopy: () => void;
  onDownload: () => void;
  onSaveSession: () => void;
  ttsStatus: TtsStatus;
  onSpeak: () => void;
  onPauseResume: () => void;
  onStopSpeech: () => void;
  settings: StudioSettings;
  setSettings: React.Dispatch<React.SetStateAction<StudioSettings>>;
  voices: TtsVoiceItem[];
  hostVoices: Array<{ name: string; lang: string }>;
  selectedVoiceURI: string;
  setSelectedVoiceURI: (uri: string) => void;
  tentativeCandidate?: string | null;
  onAcceptTentative?: () => void;
}

export const SentenceBuilder: React.FC<SentenceBuilderProps> = React.memo(({
  theme,
  accent,
  padCard,
  currentWordLetters,
  fullComposedText,
  isManualEdit,
  setIsManualEdit,
  onManualTextChange,
  onAddSpace,
  onBackspace,
  onClearWord,
  onClearSentence,
  onUndo,
  undoCount,
  onInsertPunctuation,
  onCopy,
  onDownload,
  onSaveSession,
  ttsStatus,
  onSpeak,
  onPauseResume,
  onStopSpeech,
  settings,
  setSettings,
  voices,
  hostVoices,
  selectedVoiceURI,
  setSelectedVoiceURI,
  tentativeCandidate,
  onAcceptTentative,
}) => {
  const [showAudioConfig, setShowAudioConfig] = React.useState(false);
  const accentText = theme.mode === 'dark' ? accent.textDark : accent.textLight;
  const accentSoft = theme.mode === 'dark' ? accent.softDark : accent.softLight;

  return (
    <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
      <div className="flex items-center justify-between gap-2">
        <span
          className={`text-[10px] font-mono uppercase tracking-[0.12em] ${theme.textMuted}`}
          style={{ fontFamily: "'JetBrains Mono', monospace" }}
        >
          Word &amp; Sentence Builder
        </span>
        <div className="flex items-center gap-2">
          {tentativeCandidate && onAcceptTentative && (
            <button
              type="button"
              onClick={onAcceptTentative}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md border border-amber-500/40 bg-amber-500/15 text-amber-400 text-[11px] font-medium hs-press"
              title="Accept the tentative prediction manually into the sentence"
            >
              <Check className="w-3 h-3" />
              <span>Accept &ldquo;{tentativeCandidate}&rdquo;</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setIsManualEdit((m) => !m)}
            className={`inline-flex items-center gap-1 text-[11px] font-medium ${accentText}`}
          >
            <Edit3 className="w-3 h-3" />
            <span>{isManualEdit ? 'Done Editing' : 'Edit Text'}</span>
          </button>
        </div>
      </div>

      {/* Active Letter Chain in Alphabet/Numbers */}
      <div className={`p-3 rounded-xl border ${theme.bgInset} space-y-2`}>
        <div className="flex items-center justify-between text-[10px] font-mono uppercase" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
          <span className={theme.textMuted}>Active Word Buffer</span>
          <span className={accentText}>{currentWordLetters.join('') || '—'}</span>
        </div>
        {currentWordLetters.length > 0 ? (
          <div className="flex flex-wrap items-center gap-1">
            {currentWordLetters.map((ch, idx) => (
              <React.Fragment key={idx}>
                <span className={`px-2 py-0.5 rounded border text-xs font-mono font-semibold ${theme.bgCard}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                  {ch}
                </span>
                {idx < currentWordLetters.length - 1 && <span className={`text-[10px] ${theme.textMuted}`}>→</span>}
              </React.Fragment>
            ))}
          </div>
        ) : (
          <div className={`text-[11px] ${theme.textMuted}`}>
            Only CONFIRMED predictions enter automatically (e.g. H → E → L → L → O, then Space or Word Mode).
          </div>
        )}
      </div>

      {/* Editable Sentence Area */}
      {isManualEdit ? (
        <textarea
          aria-label="Sentence editor"
          rows={3}
          value={fullComposedText}
          onChange={(e) => onManualTextChange(e.target.value)}
          placeholder="Type or edit translated sentence before speaking..."
          className={`w-full rounded-xl border p-3 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/40 ${theme.bgInset}`}
        />
      ) : (
        <div
          aria-label="Composed sentence output"
          className={`min-h-[82px] max-h-40 overflow-y-auto rounded-xl border p-3.5 text-sm font-medium leading-relaxed break-words ${theme.bgInset}`}
        >
          {fullComposedText || (
            <span className={`font-normal text-xs ${theme.textMuted}`}>
              Your recognized sentence will build here...
            </span>
          )}
        </div>
      )}

      {/* Editing & Punctuation Controls */}
      <div className="flex flex-wrap items-center gap-1.5">
        <button type="button" onClick={onAddSpace} className={`min-h-[38px] sm:min-h-[34px] px-3 py-1.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}>
          Space
        </button>
        <button type="button" onClick={onBackspace} className={`min-h-[38px] sm:min-h-[34px] inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}>
          <Delete className="w-3.5 h-3.5" /> Backspace
        </button>
        <div className="inline-flex items-center gap-1">
          {['.', ',', '?', '!'].map((mark) => (
            <button
              key={mark}
              type="button"
              onClick={() => onInsertPunctuation(mark)}
              aria-label={`Insert ${mark}`}
              className={`px-2.5 py-1.5 rounded-lg border text-xs font-mono font-semibold hs-press ${theme.btnSecondary}`}
            >
              {mark}
            </button>
          ))}
        </div>
        <button type="button" onClick={onClearWord} className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}>
          Clear Buffer
        </button>
        <button type="button" onClick={onClearSentence} className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}>
          Clear All
        </button>
        <button
          type="button"
          onClick={onUndo}
          disabled={undoCount === 0}
          className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-medium disabled:opacity-40 hs-press ${theme.btnSecondary}`}
        >
          <Undo2 className="w-3.5 h-3.5" /> Undo
        </button>
      </div>

      {/* Text-to-Speech & Export Bar */}
      <div className={`pt-3 border-t ${theme.borderHairline} space-y-3`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onSpeak}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold hs-press ${accent.solid}`}
            >
              <Volume2 className="w-3.5 h-3.5" />
              <span>Speak</span>
            </button>
            <button
              type="button"
              onClick={onStopSpeech}
              disabled={ttsStatus === 'idle'}
              className={`inline-flex items-center gap-1 px-3 py-2 rounded-lg border text-xs font-medium disabled:opacity-40 hs-press ${theme.btnSecondary}`}
              title="Stop Speaking"
            >
              <Square className="w-3.5 h-3.5" />
              <span>Stop Speaking</span>
            </button>
            {ttsStatus !== 'idle' && settings.ttsEngine === 'browser' && (
              <button
                type="button"
                onClick={onPauseResume}
                className={`p-2 rounded-lg border hs-press ${theme.btnSecondary}`}
                title="Pause / Resume Speech"
              >
                {ttsStatus === 'playing' ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              </button>
            )}
            <div className="pl-1 hidden sm:block">
              <AudioWaveformDiagramSVG active={ttsStatus === 'playing'} accentHex={accent.hexPrimary} />
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button type="button" onClick={onCopy} className={`p-2 rounded-lg border hs-press ${theme.btnSecondary}`} title="Copy Text">
              <Copy className="w-3.5 h-3.5" />
            </button>
            <button type="button" onClick={onDownload} className={`p-2 rounded-lg border hs-press ${theme.btnSecondary}`} title="Download .txt">
              <Download className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={onSaveSession}
              className={`inline-flex items-center gap-1 px-2.5 py-2 rounded-lg border text-xs font-medium text-emerald-500 hs-press ${theme.btnSecondary}`}
            >
              <Save className="w-3.5 h-3.5" /> Save
            </button>
            <button
              type="button"
              onClick={() => setShowAudioConfig((a) => !a)}
              className={`p-2 rounded-lg border hs-press ${showAudioConfig ? accentSoft : theme.btnSecondary}`}
              title="Speech Engine & Voice Settings"
            >
              <Sliders className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {showAudioConfig && (
          <div className={`p-3 rounded-xl border ${theme.bgInset} grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs hs-enter`}>
            <div>
              <label className={`block text-[10px] font-mono uppercase mb-1 ${theme.textMuted}`}>TTS Engine</label>
              <select
                value={settings.ttsEngine}
                onChange={(e) =>
                  setSettings((s) => ({ ...s, ttsEngine: e.target.value as 'browser' | 'host_windows' }))
                }
                className={`w-full px-2.5 py-1.5 rounded-lg border text-xs ${theme.bgCard}`}
              >
                <option value="browser">Browser SpeechSynthesis (Local Device)</option>
                <option value="host_windows">Host OS Offline Speech (Server Speakers)</option>
              </select>
            </div>
            <div>
              <label className={`block text-[10px] font-mono uppercase mb-1 ${theme.textMuted}`}>Voice</label>
              <select
                value={selectedVoiceURI}
                onChange={(e) => setSelectedVoiceURI(e.target.value)}
                className={`w-full px-2.5 py-1.5 rounded-lg border text-xs ${theme.bgCard}`}
              >
                <option value="">System Default Voice</option>
                {settings.ttsEngine === 'host_windows'
                  ? hostVoices.map((v) => (
                      <option key={v.name} value={v.name}>
                        {v.name} ({v.lang})
                      </option>
                    ))
                  : voices.slice(0, 24).map((v) => (
                      <option key={v.voiceURI} value={v.voiceURI}>
                        {v.name} ({v.lang})
                      </option>
                    ))}
              </select>
            </div>
            <div>
              <label className={`block text-[10px] font-mono uppercase mb-1 ${theme.textMuted}`}>
                Speed ({settings.speechRate.toFixed(1)}×)
              </label>
              <input
                type="range"
                min={0.6}
                max={1.6}
                step={0.1}
                value={settings.speechRate}
                onChange={(e) => setSettings((s) => ({ ...s, speechRate: Number(e.target.value) }))}
                className="w-full"
                style={{ accentColor: accent.hexPrimary }}
              />
            </div>
            <label className="flex items-center justify-between pt-2 cursor-pointer">
              <span className="text-xs">Auto-speak confirmed signs</span>
              <input
                type="checkbox"
                checked={settings.autoSpeak}
                onChange={(e) => setSettings((s) => ({ ...s, autoSpeak: e.target.checked }))}
                style={{ accentColor: accent.hexPrimary }}
              />
            </label>
          </div>
        )}
      </div>
    </div>
  );
});
SentenceBuilder.displayName = 'SentenceBuilder';

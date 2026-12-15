import React, { useMemo, useState } from 'react';
import { Check, Info, Search, Target } from 'lucide-react';
import { ALPHABET_DATA, NUMBERS_DATA, REFERENCE_ONLY_GESTURES, WORD_GESTURE_CATALOG } from '../data/signCatalog';
import {
  DigitArticulationSketchSVG,
  DotMatrixGlyphSVG,
  DynamicMotionSketchSVG,
  FingerStateStrip,
  GestureTrajectorySVG,
  HandSchematicSVG,
  KinematicPlaneSketchSVG,
} from '../components/StudioDiagrams';
import type { AccentInk, CapabilitiesResponse, StudioTheme } from '../types/handsign';

export function AlphabetScreen({
  theme,
  accent,
  padCard,
  capabilities,
  mastered,
  onToggleMastered,
  onPractice,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  capabilities: CapabilitiesResponse | null;
  mastered: string[];
  onToggleMastered: (letter: string) => void;
  onPractice: (letter: string) => void;
}) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<'all' | 'static' | 'dynamic'>('all');

  const serverLetterMap = useMemo(() => {
    const map = new Map<string, { route: string; available: boolean }>();
    capabilities?.supported.letters.forEach((entry) => map.set(entry.letter, entry));
    return map;
  }, [capabilities]);

  const items = ALPHABET_DATA.filter((item) => {
    const matchType = filter === 'all' || item.type === filter;
    const q = query.trim().toLowerCase();
    const matchQuery = !q || item.letter.toLowerCase().includes(q) || item.tip.toLowerCase().includes(q);
    return matchType && matchQuery;
  });

  const accentSoft = theme.mode === 'dark' ? accent.softDark : accent.softLight;

  return (
    <div className="space-y-6 hs-enter">
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold">ISL Alphabet Reference (A–Z)</h2>
            <p className={`text-xs mt-0.5 ${theme.textMuted}`}>
              24 static poses ({capabilities?.models.alphabet.detail || 'static_alphabet_v2'}) plus dynamic motion recognition for J &amp; Z.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className={`w-3.5 h-3.5 absolute left-2.5 top-2.5 ${theme.textMuted}`} />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search A–Z..."
                className={`pl-8 pr-3 py-1.5 rounded-lg border text-xs w-40 ${theme.bgInset}`}
              />
            </div>
            <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
              {(['all', 'static', 'dynamic'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  className={`px-2.5 py-1 rounded-md text-xs capitalize ${
                    filter === f ? accent.solid : theme.textMuted
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>
        </div>
        <DynamicMotionSketchSVG accentHex={accent.hexPrimary} />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {items.map((item) => {
          const isMastered = mastered.includes(item.letter);
          const srv = serverLetterMap.get(item.letter);
          const routeLabel = srv
            ? srv.available
              ? item.type === 'dynamic'
                ? 'Dynamic v1'
                : 'Static v2'
              : 'Model Missing'
            : item.type === 'dynamic'
            ? 'Motion Tracked'
            : 'Static Pose';

          return (
            <div key={item.letter} className={`rounded-2xl border ${theme.bgCard} p-4 flex flex-col justify-between gap-4`}>
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className={`p-2 rounded-xl border ${theme.bgInset}`}>
                    <DotMatrixGlyphSVG char={item.letter} accentHex={accent.hexPrimary} size={32} />
                  </div>
                  <div>
                    <div className="text-lg font-bold">{item.letter}</div>
                    <span
                      className={`inline-block text-[10px] font-mono px-2 py-0.5 rounded border mt-0.5 ${
                        item.type === 'dynamic' ? accentSoft : theme.bgInset
                      }`}
                    >
                      {routeLabel}
                    </span>
                  </div>
                </div>
                <HandSchematicSVG
                  fingers={item.fingers}
                  curve={item.curve}
                  dynamic={item.type === 'dynamic'}
                  accentHex={accent.hexPrimary}
                  size={54}
                />
              </div>

              <FingerStateStrip fingers={item.fingers} accentHex={accent.hexPrimary} textMuted={theme.textMuted} />
              <p className={`text-xs leading-relaxed ${theme.textMuted}`}>{item.tip}</p>

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => onPractice(item.letter)}
                  className={`flex-1 inline-flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold hs-press ${accent.solid}`}
                >
                  <Target className="w-3.5 h-3.5" /> Practice
                </button>
                <button
                  type="button"
                  onClick={() => onToggleMastered(item.letter)}
                  className={`px-3 py-2 rounded-lg border text-xs font-medium hs-press ${
                    isMastered ? accentSoft : theme.btnSecondary
                  }`}
                >
                  <Check className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function NumbersScreen({
  theme,
  accent,
  padCard,
  capabilities,
  mastered,
  onToggleMastered,
  onPractice,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  capabilities: CapabilitiesResponse | null;
  mastered: string[];
  onToggleMastered: (num: string) => void;
  onPractice: (num: string) => void;
}) {
  const numMap = useMemo(() => {
    const map = new Map<string, { route: string; available: boolean }>();
    capabilities?.supported.numbers.forEach((n) => map.set(n.number, n));
    return map;
  }, [capabilities]);

  const accentSoft = theme.mode === 'dark' ? accent.softDark : accent.softLight;

  return (
    <div className="space-y-6 hs-enter">
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
        <div>
          <h2 className="text-base font-semibold">Numbers Recognition (0–9)</h2>
          <p className={`text-xs mt-0.5 ${theme.textMuted}`}>
            Powered by {capabilities?.models.numbers.detail || 'static_numbers_v1'} with explicit class availability checks.
          </p>
        </div>
        <DigitArticulationSketchSVG accentHex={accent.hexPrimary} />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {NUMBERS_DATA.map((item) => {
          const isMastered = mastered.includes(item.num);
          const srv = numMap.get(item.num);
          const available = srv ? srv.available : true;

          return (
            <div key={item.num} className={`rounded-2xl border ${theme.bgCard} p-4 flex flex-col justify-between gap-4`}>
              <div className="flex items-start justify-between">
                <div className="flex items-center gap-3">
                  <div className={`p-2 rounded-xl border ${theme.bgInset}`}>
                    <DotMatrixGlyphSVG char={item.num} accentHex={accent.hexPrimary} size={32} />
                  </div>
                  <div>
                    <div className="text-lg font-bold">
                      {item.num} · {item.name}
                    </div>
                    <span
                      className={`inline-block text-[10px] font-mono px-2 py-0.5 rounded border mt-0.5 ${
                        available ? 'text-emerald-400 border-emerald-500/30 bg-emerald-500/10' : 'text-amber-400 border-amber-500/30 bg-amber-500/10'
                      }`}
                    >
                      {available ? 'Supported' : 'Model Unavailable'}
                    </span>
                  </div>
                </div>
                <HandSchematicSVG fingers={item.fingers} curve={item.curve} accentHex={accent.hexPrimary} size={52} />
              </div>

              <FingerStateStrip fingers={item.fingers} accentHex={accent.hexPrimary} textMuted={theme.textMuted} />
              <p className={`text-xs leading-relaxed ${theme.textMuted}`}>{item.desc}</p>

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  disabled={!available}
                  onClick={() => onPractice(item.num)}
                  className={`flex-1 inline-flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold disabled:opacity-45 hs-press ${accent.solid}`}
                >
                  <Target className="w-3.5 h-3.5" /> Practice
                </button>
                <button
                  type="button"
                  onClick={() => onToggleMastered(item.num)}
                  className={`px-3 py-2 rounded-lg border text-xs font-medium hs-press ${
                    isMastered ? accentSoft : theme.btnSecondary
                  }`}
                >
                  <Check className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function GestureLibraryScreen({
  theme,
  accent,
  padCard,
  capabilities,
  onPractice,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  capabilities: CapabilitiesResponse | null;
  onPractice: (word: string) => void;
}) {
  const [query, setQuery] = useState('');
  const liveWords = new Set((capabilities?.supported.words || []).map((w) => w.toUpperCase()));

  const supportedCatalog = WORD_GESTURE_CATALOG.filter((g) => {
    const q = query.trim().toLowerCase();
    return !q || g.name.toLowerCase().includes(q) || g.category.toLowerCase().includes(q);
  });

  // Include any extra backend words dynamically so future vocabulary expansions show up automatically.
  const catalogNames = new Set(WORD_GESTURE_CATALOG.map((g) => g.name.toUpperCase()));
  const extraBackendWords = (capabilities?.supported.words || []).filter((w) => !catalogNames.has(w.toUpperCase()));

  return (
    <div className="space-y-6 hs-enter">
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} flex flex-wrap items-center justify-between gap-4`}>
        <div className="space-y-1 max-w-xl">
          <h2 className="text-base font-semibold">Word Mode Vocabulary ({liveWords.size || 15} Live Signs)</h2>
          <p className={`text-xs ${theme.textMuted}`}>
            Real body-aware gestures trained in {capabilities?.models.word.detail || 'word_signs_body_v3'}. Unsupported phrases are marked honestly as reference-only.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <KinematicPlaneSketchSVG accentHex={accent.hexPrimary} />
          <div className="relative">
            <Search className={`w-3.5 h-3.5 absolute left-2.5 top-2.5 ${theme.textMuted}`} />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter vocabulary..."
              className={`pl-8 pr-3 py-1.5 rounded-lg border text-xs w-44 ${theme.bgInset}`}
            />
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {supportedCatalog.map((item) => {
          const isSupported = liveWords.size === 0 || liveWords.has(item.name.toUpperCase());
          return (
            <div key={item.id} className={`rounded-2xl border ${theme.bgCard} p-4 flex flex-col justify-between gap-3`}>
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="text-base font-bold">{item.name}</div>
                  <div className={`text-[11px] mt-0.5 ${theme.textMuted}`}>
                    {item.category} · {item.difficulty}
                  </div>
                </div>
                <GestureTrajectorySVG trajectory={item.trajectory} accentHex={accent.hexPrimary} />
              </div>

              <div className="space-y-1.5 text-xs">
                <p className={theme.textMuted}>{item.movement}</p>
                <div className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-mono ${theme.bgInset}`}>
                  Cues: {item.bodyAwareCue}
                </div>
              </div>

              <div className="flex items-center justify-between pt-1">
                <span
                  className={`text-[10px] font-mono px-2 py-0.5 rounded border ${
                    isSupported
                      ? 'text-emerald-400 border-emerald-500/30 bg-emerald-500/10'
                      : 'text-amber-400 border-amber-500/30 bg-amber-500/10'
                  }`}
                >
                  {isSupported ? 'Live Word Model' : 'Not Loaded'}
                </span>
                <button
                  type="button"
                  disabled={!isSupported}
                  onClick={() => onPractice(item.name)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold disabled:opacity-45 hs-press ${accent.solid}`}
                >
                  <Target className="w-3.5 h-3.5" /> Practice
                </button>
              </div>
            </div>
          );
        })}

        {extraBackendWords.map((word) => (
          <div key={word} className={`rounded-2xl border ${theme.bgCard} p-4 flex flex-col justify-between gap-3`}>
            <div>
              <div className="text-base font-bold">{word}</div>
              <div className={`text-[11px] mt-0.5 ${theme.textMuted}`}>Dynamically loaded from active model</div>
            </div>
            <button
              type="button"
              onClick={() => onPractice(word)}
              className={`inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold hs-press ${accent.solid}`}
            >
              <Target className="w-3.5 h-3.5" /> Practice
            </button>
          </div>
        ))}
      </div>

      {/* Honest Reference-Only Phrases (Excluded from live model) */}
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-3`}>
        <div className="flex items-center gap-2 text-xs font-semibold">
          <Info className="w-4 h-4 text-amber-500" />
          <span>Reference Phrases Excluded From Current Word Model</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {REFERENCE_ONLY_GESTURES.map((ref) => (
            <div key={ref.id} className={`p-3 rounded-xl border ${theme.bgInset} space-y-1`}>
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold">{ref.name}</span>
                <span className="text-[9.5px] font-mono px-1.5 py-0.5 rounded border border-zinc-500/30 text-zinc-400">
                  Reference Only
                </span>
              </div>
              <p className={`text-[11px] ${theme.textMuted}`}>{ref.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

import React, { useState } from 'react';
import {
  AlertTriangle,
  Copy,
  Download,
  History as HistoryIcon,
  Search,
  Trash2,
  Volume2,
} from 'lucide-react';
import type { AccentInk, SessionRecord, StudioTheme } from '../types/handsign';

export function HistoryScreen({
  theme,
  accent,
  padCard,
  sessions,
  onDeleteSession,
  onClearAll,
  onSpeakText,
  onCopyText,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  sessions: SessionRecord[];
  onDeleteSession: (id: string) => void;
  onClearAll: () => void;
  onSpeakText: (text: string) => void;
  onCopyText: (text: string) => void;
}) {
  const [query, setQuery] = useState('');
  const [modeFilter, setModeFilter] = useState('all');
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

  const filtered = sessions.filter((s) => {
    const matchMode = modeFilter === 'all' || s.mode.toLowerCase() === modeFilter;
    const q = query.trim().toLowerCase();
    const matchQuery = !q || s.text.toLowerCase().includes(q) || s.mode.toLowerCase().includes(q);
    return matchMode && matchQuery;
  });

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(filtered, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `handsign-history-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5 hs-enter">
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} flex flex-wrap items-center justify-between gap-3`}>
        <div>
          <h2 className="text-base font-semibold">Saved Translation Sessions</h2>
          <p className={`text-xs mt-0.5 ${theme.textMuted}`}>
            Real saved outputs persisted cleanly on your local HandSign backend. No fabricated logs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className={`w-3.5 h-3.5 absolute left-2.5 top-2.5 ${theme.textMuted}`} />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search sessions..."
              className={`pl-8 pr-3 py-1.5 rounded-lg border text-xs w-44 ${theme.bgInset}`}
            />
          </div>

          <select
            value={modeFilter}
            onChange={(e) => setModeFilter(e.target.value)}
            className={`px-2.5 py-1.5 rounded-lg border text-xs ${theme.bgInset}`}
          >
            <option value="all">All Modes</option>
            <option value="alphabet">Alphabet</option>
            <option value="numbers">Numbers</option>
            <option value="word">Word Mode</option>
          </select>

          <button
            type="button"
            disabled={filtered.length === 0}
            onClick={handleExportJson}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium disabled:opacity-45 hs-press ${theme.btnSecondary}`}
          >
            <Download className="w-3.5 h-3.5" /> Export JSON
          </button>

          {sessions.length > 0 && (
            <button
              type="button"
              onClick={() => setConfirmClearOpen(true)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 text-rose-400 text-xs font-medium hs-press"
            >
              <Trash2 className="w-3.5 h-3.5" /> Clear All
            </button>
          )}
        </div>
      </div>

      {confirmClearOpen && (
        <div className={`rounded-2xl border border-rose-500/40 bg-rose-500/10 p-4 flex flex-wrap items-center justify-between gap-3`}>
          <div className="flex items-center gap-2 text-xs text-rose-300">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>Permanently clear all {sessions.length} saved translation sessions?</span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setConfirmClearOpen(false)}
              className={`px-3 py-1.5 rounded-lg border text-xs ${theme.btnSecondary}`}
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={() => {
                setConfirmClearOpen(false);
                onClearAll();
              }}
              className="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold"
            >
              Confirm Clear
            </button>
          </div>
        </div>
      )}

      {filtered.length === 0 ? (
        <div className={`rounded-2xl border ${theme.bgCard} p-10 text-center space-y-2`}>
          <HistoryIcon className={`w-8 h-8 mx-auto opacity-40 ${theme.textMuted}`} />
          <div className="text-sm font-medium">No Saved Translation Sessions</div>
          <p className={`text-xs max-w-md mx-auto ${theme.textMuted}`}>
            Compose or recognize a sentence in Live Translate Studio and press Save to record real session outputs here.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {filtered.map((sess) => (
            <div key={sess.id} className={`rounded-2xl border ${theme.bgCard} p-4 flex flex-wrap items-center justify-between gap-4`}>
              <div className="space-y-1.5 min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
                  <span className={`px-2 py-0.5 rounded border ${theme.bgInset}`}>{sess.mode.toUpperCase()}</span>
                  <span className={theme.textMuted}>{new Date(sess.created_at).toLocaleString()}</span>
                  <span className={theme.textMuted}>· {sess.words_count} words</span>
                  {sess.avg_confidence !== null && <span className={theme.textMuted}>· {sess.avg_confidence}% avg</span>}
                </div>
                <div className="text-sm font-semibold break-words">{sess.text}</div>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => onSpeakText(sess.text)}
                  className={`p-2 rounded-lg border hs-press ${theme.btnSecondary}`}
                  title="Speak sentence"
                >
                  <Volume2 className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onCopyText(sess.text)}
                  className={`p-2 rounded-lg border hs-press ${theme.btnSecondary}`}
                  title="Copy text"
                >
                  <Copy className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onDeleteSession(sess.id)}
                  className={`p-2 rounded-lg border text-rose-400 hs-press ${theme.btnSecondary}`}
                  title="Delete session"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

import React from 'react';
import { stateBadgeStyle } from '../theme/studioTokens';
import type { RecognitionState } from '../types/handsign';

export function ConfidenceBadge({
  state,
  lifecycleState,
  compact = false,
  themeMode = 'dark',
}: {
  state: RecognitionState;
  lifecycleState?: string;
  compact?: boolean;
  themeMode?: 'dark' | 'light';
}) {
  const isLivePending =
    state !== 'CONFIRMED' &&
    state !== 'NO_HAND' &&
    state !== 'DISCONNECTED' &&
    (lifecycleState === 'SIGNING' || lifecycleState === 'CANDIDATE' || lifecycleState === 'FINALIZING');

  const meta = isLivePending
    ? {
        label: lifecycleState === 'FINALIZING' ? 'FINALIZING' : lifecycleState === 'SIGNING' ? 'SIGNING' : 'CANDIDATE',
        classes:
          themeMode === 'light'
            ? 'bg-zinc-500/15 border-zinc-500/35 text-zinc-700'
            : 'bg-zinc-500/15 border-zinc-400/35 text-zinc-300',
        description: 'Live candidate in progress — lower hand when done to confirm.',
      }
    : stateBadgeStyle(state, themeMode);

  return (
    <span
      title={meta.description}
      className={`inline-flex items-center gap-1.5 rounded-md border font-mono uppercase tracking-wider ${
        compact ? 'px-2 py-0.5 text-[10px]' : 'px-2.5 py-1 text-[10.5px]'
      } ${meta.classes}`}
      style={{ fontFamily: "'JetBrains Mono', monospace" }}
    >
      <span className="w-1.5 h-1.5 rounded-full bg-current" />
      <span>{meta.label}</span>
    </span>
  );
}

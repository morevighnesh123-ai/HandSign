import React from 'react';
import { stateBadgeStyle } from '../theme/studioTokens';
import type { RecognitionState } from '../types/handsign';

export function ConfidenceBadge({
  state,
  compact = false,
  themeMode = 'dark',
}: {
  state: RecognitionState;
  compact?: boolean;
  themeMode?: 'dark' | 'light';
}) {
  const meta = stateBadgeStyle(state, themeMode);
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

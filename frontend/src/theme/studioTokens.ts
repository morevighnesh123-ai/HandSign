import type { AccentId, AccentInk, RecognitionState, StudioTheme, ThemeId } from '../types/handsign';

export const STUDIO_THEMES: Record<ThemeId, StudioTheme> = {
  obsidian: {
    id: 'obsidian',
    name: 'Obsidian Studio',
    mode: 'dark',
    swatch: ['#09090B', '#141418', '#E4E4E7'],
    bgPage: 'bg-[#09090B] text-zinc-100',
    bgSidebar: 'bg-[#0C0C0F] border-white/[0.08]',
    bgCard: 'bg-[#121216] border-white/[0.08]',
    bgInset: 'bg-[#18181D] border-white/[0.08]',
    borderHairline: 'border-white/[0.08]',
    divideHairline: 'divide-white/[0.08]',
    textMuted: 'text-zinc-400',
    btnSecondary: 'bg-white/[0.04] hover:bg-white/[0.09] border-white/[0.1] text-zinc-200',
    hoverRow: 'hover:bg-white/[0.04]',
  },
  slate: {
    id: 'slate',
    name: 'Nordic Slate',
    mode: 'dark',
    swatch: ['#0B111A', '#131C2A', '#E2E8F0'],
    bgPage: 'bg-[#0B111A] text-slate-100',
    bgSidebar: 'bg-[#0E1622] border-slate-400/[0.12]',
    bgCard: 'bg-[#131C2A] border-slate-400/[0.12]',
    bgInset: 'bg-[#192436] border-slate-400/[0.12]',
    borderHairline: 'border-slate-400/[0.12]',
    divideHairline: 'divide-slate-400/[0.12]',
    textMuted: 'text-slate-400',
    btnSecondary: 'bg-slate-400/[0.07] hover:bg-slate-400/[0.14] border-slate-400/[0.15] text-slate-200',
    hoverRow: 'hover:bg-slate-400/[0.06]',
  },
  espresso: {
    id: 'espresso',
    name: 'Espresso Clay',
    mode: 'dark',
    swatch: ['#120F0D', '#1C1714', '#F5EFEA'],
    bgPage: 'bg-[#120F0D] text-stone-100',
    bgSidebar: 'bg-[#161210] border-stone-300/[0.1]',
    bgCard: 'bg-[#1C1714] border-stone-300/[0.1]',
    bgInset: 'bg-[#241E1A] border-stone-300/[0.1]',
    borderHairline: 'border-stone-300/[0.1]',
    divideHairline: 'divide-stone-300/[0.1]',
    textMuted: 'text-stone-400',
    btnSecondary: 'bg-stone-300/[0.06] hover:bg-stone-300/[0.12] border-stone-300/[0.12] text-stone-200',
    hoverRow: 'hover:bg-stone-300/[0.05]',
  },
  paper: {
    id: 'paper',
    name: 'Archival Paper',
    mode: 'light',
    swatch: ['#F6F5F0', '#FFFFFF', '#1C1917'],
    bgPage: 'bg-[#F6F5F0] text-stone-900',
    bgSidebar: 'bg-[#FBFAF7] border-stone-200',
    bgCard: 'bg-white border-stone-200/90 shadow-[0_1px_2px_rgba(0,0,0,0.03)]',
    bgInset: 'bg-[#F5F4EF] border-stone-200',
    borderHairline: 'border-stone-200',
    divideHairline: 'divide-stone-200',
    textMuted: 'text-stone-500',
    btnSecondary: 'bg-stone-100/80 hover:bg-stone-200/70 border-stone-200 text-stone-800',
    hoverRow: 'hover:bg-stone-100/70',
  },
  botanical: {
    id: 'botanical',
    name: 'Botanical Alabaster',
    mode: 'light',
    swatch: ['#F2F5F2', '#FFFFFF', '#16211A'],
    bgPage: 'bg-[#F2F5F2] text-zinc-900',
    bgSidebar: 'bg-[#F8FAF8] border-emerald-950/[0.1]',
    bgCard: 'bg-white border-emerald-950/[0.1] shadow-[0_1px_2px_rgba(0,0,0,0.03)]',
    bgInset: 'bg-[#EFF3EF] border-emerald-950/[0.1]',
    borderHairline: 'border-emerald-950/[0.1]',
    divideHairline: 'divide-emerald-950/[0.1]',
    textMuted: 'text-zinc-500',
    btnSecondary: 'bg-emerald-950/[0.04] hover:bg-emerald-950/[0.09] border-emerald-950/[0.12] text-zinc-800',
    hoverRow: 'hover:bg-emerald-950/[0.04]',
  },
};

export const ACCENT_INKS: Record<AccentId, AccentInk> = {
  indigo: {
    id: 'indigo',
    name: 'Indigo Ink',
    hexPrimary: '#6366F1',
    hexSecondary: '#818CF8',
    solid: 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm',
    softDark: 'bg-indigo-500/15 border-indigo-400/30 text-indigo-300',
    softLight: 'bg-indigo-50 border-indigo-200 text-indigo-700',
    textDark: 'text-indigo-400',
    textLight: 'text-indigo-600',
  },
  terracotta: {
    id: 'terracotta',
    name: 'Terracotta Clay',
    hexPrimary: '#D97757',
    hexSecondary: '#E89174',
    solid: 'bg-[#C86445] hover:bg-[#D97757] text-white shadow-sm',
    softDark: 'bg-[#D97757]/15 border-[#D97757]/35 text-[#F0A48A]',
    softLight: 'bg-[#FDF1EC] border-[#F0C8B8] text-[#B04F33]',
    textDark: 'text-[#E89174]',
    textLight: 'text-[#B85336]',
  },
  sage: {
    id: 'sage',
    name: 'Forest Sage',
    hexPrimary: '#2E9B72',
    hexSecondary: '#52B788',
    solid: 'bg-emerald-700 hover:bg-emerald-600 text-white shadow-sm',
    softDark: 'bg-emerald-500/15 border-emerald-400/30 text-emerald-300',
    softLight: 'bg-emerald-50 border-emerald-200 text-emerald-800',
    textDark: 'text-emerald-400',
    textLight: 'text-emerald-700',
  },
  teal: {
    id: 'teal',
    name: 'Nordic Teal',
    hexPrimary: '#0EA5A4',
    hexSecondary: '#2DD4BF',
    solid: 'bg-teal-600 hover:bg-teal-500 text-white shadow-sm',
    softDark: 'bg-teal-500/15 border-teal-400/30 text-teal-300',
    softLight: 'bg-teal-50 border-teal-200 text-teal-800',
    textDark: 'text-teal-400',
    textLight: 'text-teal-700',
  },
  ochre: {
    id: 'ochre',
    name: 'Warm Ochre',
    hexPrimary: '#D99B26',
    hexSecondary: '#FBBF24',
    solid: 'bg-amber-600 hover:bg-amber-500 text-white shadow-sm',
    softDark: 'bg-amber-500/15 border-amber-400/30 text-amber-300',
    softLight: 'bg-amber-50 border-amber-200 text-amber-800',
    textDark: 'text-amber-400',
    textLight: 'text-amber-700',
  },
};

export function stateBadgeStyle(
  state: RecognitionState,
  mode: 'dark' | 'light' = 'dark'
): {
  label: string;
  classes: string;
  description: string;
} {
  const light = mode === 'light';
  switch (state) {
    case 'CONFIRMED':
      return {
        label: 'CONFIRMED',
        classes: light
          ? 'bg-emerald-500/15 border-emerald-600/35 text-emerald-800'
          : 'bg-emerald-500/15 border-emerald-500/35 text-emerald-400',
        description: 'Stable evidence met the confirmation threshold.',
      };
    case 'TENTATIVE':
      return {
        label: 'TENTATIVE',
        classes: light
          ? 'bg-amber-500/15 border-amber-600/35 text-amber-800'
          : 'bg-amber-500/15 border-amber-500/35 text-amber-400',
        description: 'Closest plausible candidate. Hold steady to confirm or accept manually.',
      };
    case 'UNKNOWN':
      return {
        label: 'UNKNOWN SIGN',
        classes: light
          ? 'bg-rose-500/15 border-rose-600/35 text-rose-800'
          : 'bg-rose-500/15 border-rose-500/35 text-rose-400',
        description: 'Outside trained vocabulary or unrelated movement — rejected safely.',
      };
    case 'UNCERTAIN':
      return {
        label: 'UNCERTAIN',
        classes: light
          ? 'bg-sky-500/15 border-sky-600/35 text-sky-800'
          : 'bg-sky-500/15 border-sky-500/35 text-sky-400',
        description: 'Low confidence or competing candidates — withholding prediction.',
      };
    case 'NO_HAND':
      return {
        label: 'NO HAND',
        classes: light
          ? 'bg-zinc-500/15 border-zinc-500/35 text-zinc-700'
          : 'bg-zinc-500/15 border-zinc-500/30 text-zinc-400',
        description: 'Place your hand cleanly inside the camera zone.',
      };
    default:
      return {
        label: 'DISCONNECTED',
        classes: light
          ? 'bg-zinc-500/15 border-zinc-500/35 text-zinc-700'
          : 'bg-zinc-500/15 border-zinc-500/30 text-zinc-400',
        description: 'Start camera or connect backend to begin.',
      };
  }
}

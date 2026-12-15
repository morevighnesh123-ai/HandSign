import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  Camera,
  CameraOff,
  Hand,
  Play,
  Pause,
  Square,
  RotateCcw,
  RefreshCw,
  Sliders,
  Volume2,
  Copy,
  Download,
  Trash2,
  Undo2,
  Delete,
  Check,
  CheckCircle2,
  AlertTriangle,
  Info,
  Search,
  ChevronRight,
  ChevronDown,
  Menu,
  X,
  Bell,
  Settings,
  HelpCircle,
  History,
  LayoutDashboard,
  Video,
  Hash,
  Type,
  Sparkles,
  Target,
  Save,
  Eye,
  EyeOff,
  Keyboard,
  ArrowRight,
  Upload,
  Film,
  Palette,
  BookOpen,
  Maximize2,
  Minimize2,
  Command,
  Shield,
  Clock,
  FileText,
  Edit3
} from 'lucide-react';

// ============================================================================
// 1. STUDIO DESIGN SYSTEM — 5 CURATED THEMES & 5 ACCENT INKS
// ============================================================================

const STUDIO_THEMES = {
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

const ACCENT_INKS = {
  indigo: {
    id: 'indigo',
    name: 'Indigo Ink',
    hexPrimary: '#6366F1',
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
    solid: 'bg-amber-600 hover:bg-amber-500 text-white shadow-sm',
    softDark: 'bg-amber-500/15 border-amber-400/30 text-amber-300',
    softLight: 'bg-amber-50 border-amber-200 text-amber-800',
    textDark: 'text-amber-400',
    textLight: 'text-amber-700',
  },
};

// ============================================================================
// 2. REALISTIC SAMPLE DATA — ALPHABETS, NUMBERS, GESTURES, VIDEO CLIPS, HISTORY
// ============================================================================

const ALPHABET_DATA = [
  { letter: 'A', name: 'Letter A', type: 'static', status: 'Supported', fingers: [1, 0, 0, 0, 0], curve: false, tip: 'Closed fist with thumb resting neatly along the outer side of the index knuckle.' },
  { letter: 'B', name: 'Letter B', type: 'static', status: 'Supported', fingers: [0, 1, 1, 1, 1], curve: false, tip: 'Four fingers extended straight and held together; thumb folded across the palm.' },
  { letter: 'C', name: 'Letter C', type: 'static', status: 'Supported', fingers: [1, 1, 1, 1, 1], curve: true, tip: 'Curve thumb and all four fingers smoothly into an open C-arc facing sideways.' },
  { letter: 'D', name: 'Letter D', type: 'static', status: 'Supported', fingers: [0, 1, 0, 0, 0], curve: false, tip: 'Index finger extended vertically; thumb touches tips of folded middle, ring, and pinky.' },
  { letter: 'E', name: 'Letter E', type: 'static', status: 'Supported', fingers: [0, 0, 0, 0, 0], curve: true, tip: 'Curl fingertips down toward the upper edge of the tucked thumb.' },
  { letter: 'F', name: 'Letter F', type: 'static', status: 'Supported', fingers: [0, 0, 1, 1, 1], curve: false, tip: 'Index and thumb form a closed ring while middle, ring, and pinky fan upward.' },
  { letter: 'G', name: 'Letter G', type: 'static', status: 'Supported', fingers: [1, 1, 0, 0, 0], curve: false, tip: 'Index and thumb held horizontally parallel, pointing sideways across the torso.' },
  { letter: 'H', name: 'Letter H', type: 'static', status: 'Supported', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Index and middle fingers extended together horizontally; remaining fingers folded.' },
  { letter: 'I', name: 'Letter I', type: 'static', status: 'Supported', fingers: [0, 0, 0, 0, 1], curve: false, tip: 'Raise the pinky finger straight upward while thumb wraps across the folded fingers.' },
  { letter: 'J', name: 'Letter J (Dynamic)', type: 'dynamic', status: 'Motion Tracked', fingers: [0, 0, 0, 0, 1], curve: false, tip: 'Dynamic movement-based sign: start in the I handshape and trace a smooth J-hook with the pinky.' },
  { letter: 'K', name: 'Letter K', type: 'static', status: 'Supported', fingers: [1, 1, 1, 0, 0], curve: false, tip: 'Index and middle form a slight V while thumb presses firmly between their base joints.' },
  { letter: 'L', name: 'Letter L', type: 'static', status: 'Supported', fingers: [1, 1, 0, 0, 0], curve: false, tip: 'Index straight up and thumb extended outward at a crisp 90-degree angle.' },
  { letter: 'M', name: 'Letter M', type: 'static', status: 'Supported', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Tuck thumb beneath the index, middle, and ring fingers folded over it.' },
  { letter: 'N', name: 'Letter N', type: 'static', status: 'Supported', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Tuck thumb beneath the index and middle fingers folded downward.' },
  { letter: 'O', name: 'Letter O', type: 'static', status: 'Supported', fingers: [1, 1, 1, 1, 1], curve: true, tip: 'Touch all four curved fingertips neatly to the tip of the thumb to form an O-loop.' },
  { letter: 'P', name: 'Letter P', type: 'static', status: 'Supported', fingers: [1, 1, 1, 0, 0], curve: false, tip: 'Inverted K handshape angled gently downward with thumb against middle finger.' },
  { letter: 'Q', name: 'Letter Q', type: 'static', status: 'Supported', fingers: [1, 1, 0, 0, 0], curve: false, tip: 'Downward-angled thumb and index pinch oriented toward the floor.' },
  { letter: 'R', name: 'Letter R', type: 'static', status: 'Supported', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Cross middle finger cleanly behind the raised index finger; thumb holds ring and pinky.' },
  { letter: 'S', name: 'Letter S', type: 'static', status: 'Supported', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Compact closed fist with thumb folded across the front of the knuckles.' },
  { letter: 'T', name: 'Letter T', type: 'static', status: 'Supported', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Closed fist with thumb tip peeking cleanly between the index and middle fingers.' },
  { letter: 'U', name: 'Letter U', type: 'static', status: 'Supported', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Index and middle fingers held straight upward and pressed closely together.' },
  { letter: 'V', name: 'Letter V', type: 'static', status: 'Supported', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Index and middle fingers separated cleanly into a vertical V shape.' },
  { letter: 'W', name: 'Letter W', type: 'static', status: 'Supported', fingers: [0, 1, 1, 1, 0], curve: false, tip: 'Index, middle, and ring fingers spread upright; thumb anchors the pinky.' },
  { letter: 'X', name: 'Letter X', type: 'static', status: 'Supported', fingers: [0, 1, 0, 0, 0], curve: true, tip: 'Raise index finger and bend its upper two joints into a tight hook.' },
  { letter: 'Y', name: 'Letter Y', type: 'static', status: 'Supported', fingers: [1, 0, 0, 0, 1], curve: false, tip: 'Extend thumb and pinky outward simultaneously while keeping center three fingers folded.' },
  { letter: 'Z', name: 'Letter Z (Dynamic)', type: 'dynamic', status: 'Motion Tracked', fingers: [0, 1, 0, 0, 0], curve: false, tip: 'Dynamic movement-based sign: extend index finger and trace a crisp 3-stroke Z in mid-air.' },
];

const NUMBERS_DATA = [
  { num: '0', name: 'Zero', status: 'Supported', fingers: [1, 1, 1, 1, 1], curve: true, desc: 'Form a closed circular O by meeting all four curved fingertips with the thumb.' },
  { num: '1', name: 'One', status: 'Supported', fingers: [0, 1, 0, 0, 0], curve: false, desc: 'Extend the index finger straight up; remaining fingers folded with thumb secured.' },
  { num: '2', name: 'Two', status: 'Supported', fingers: [0, 1, 1, 0, 0], curve: false, desc: 'Raise index and middle fingers in a relaxed V facing forward.' },
  { num: '3', name: 'Three', status: 'Supported', fingers: [1, 1, 1, 0, 0], curve: false, desc: 'Extend thumb, index, and middle fingers cleanly while folding ring and pinky.' },
  { num: '4', name: 'Four', status: 'Supported', fingers: [0, 1, 1, 1, 1], curve: false, desc: 'Spread all four fingers upright with the thumb tucked flat across the palm.' },
  { num: '5', name: 'Five', status: 'Supported', fingers: [1, 1, 1, 1, 1], curve: false, desc: 'Open hand fully with all five digits relaxed and evenly separated.' },
  { num: '6', name: 'Six', status: 'Supported', fingers: [0, 1, 1, 1, 0], curve: false, desc: 'Touch the tip of the thumb to the pinky tip while keeping index, middle, and ring raised.' },
  { num: '7', name: 'Seven', status: 'Supported', fingers: [0, 1, 1, 0, 1], curve: false, desc: 'Touch thumb tip to ring finger tip; keep index, middle, and pinky extended.' },
  { num: '8', name: 'Eight', status: 'Supported', fingers: [0, 1, 0, 1, 1], curve: false, desc: 'Touch thumb tip to middle finger tip; keep index, ring, and pinky extended.' },
  { num: '9', name: 'Nine', status: 'Supported', fingers: [0, 0, 1, 1, 1], curve: false, desc: 'Touch thumb tip to index finger tip while extending middle, ring, and pinky.' },
];

const GESTURES_DATA = [
  {
    id: 'g-namaste',
    name: 'Namaste / Hello',
    category: 'Greetings',
    difficulty: 'Beginner',
    status: 'Sample Reference',
    trajectory: 'converge',
    desc: 'Polite everyday greeting placeholder. Verify regional ISL dialect conventions with certified resources.',
    movement: 'Bring both open palms gently together at chest level with a slight steady hold.',
  },
  {
    id: 'g-thankyou',
    name: 'Thank You',
    category: 'Politeness',
    difficulty: 'Beginner',
    status: 'Sample Reference',
    trajectory: 'forward',
    desc: 'Expression of gratitude placeholder for studio interaction and sequence testing.',
    movement: 'Start flat fingertips near the chin and arc forward smoothly away from the face.',
  },
  {
    id: 'g-please',
    name: 'Please',
    category: 'Politeness',
    difficulty: 'Beginner',
    status: 'Sample Reference',
    trajectory: 'circle',
    desc: 'Polite request gesture placeholder.',
    movement: 'Place flat palm against the upper chest and trace one calm clockwise circle.',
  },
  {
    id: 'g-water',
    name: 'Water',
    category: 'Everyday',
    difficulty: 'Beginner',
    status: 'Sample Reference',
    trajectory: 'tap',
    desc: 'Everyday communication placeholder used to request drinking water.',
    movement: 'Perform a short double-tap motion near the lower chin with a cupped or W-shape reference.',
  },
  {
    id: 'g-help',
    name: 'Help',
    category: 'Urgent',
    difficulty: 'Intermediate',
    status: 'Sample Reference',
    trajectory: 'lift',
    desc: 'Assistance request placeholder for two-hand trajectory evaluation.',
    movement: 'Support one closed hand on the opposite flat palm and lift both upward together.',
  },
  {
    id: 'g-yes',
    name: 'Yes',
    category: 'Responses',
    difficulty: 'Beginner',
    status: 'Sample Reference',
    trajectory: 'nod',
    desc: 'Affirmative response placeholder.',
    movement: 'Hold a relaxed fist at shoulder height and nod the wrist gently downward twice.',
  },
  {
    id: 'g-no',
    name: 'No',
    category: 'Responses',
    difficulty: 'Beginner',
    status: 'Sample Reference',
    trajectory: 'sweep',
    desc: 'Negative response placeholder.',
    movement: 'Sweep raised index finger or open hand smoothly side-to-side once in neutral space.',
  },
  {
    id: 'g-sorry',
    name: 'Sorry',
    category: 'Politeness',
    difficulty: 'Intermediate',
    status: 'Sample Reference',
    trajectory: 'circle',
    desc: 'Apology gesture placeholder for studio sequence testing.',
    movement: 'Trace a controlled circular motion over the center of the chest with a closed hand.',
  },
];

const SAMPLE_VIDEO_CLIPS = [
  {
    id: 'clip-hello',
    filename: 'hello_sign_sequence.mp4',
    title: 'Fingerspelled "HELLO" Sequence',
    durationSec: 4.2,
    resolution: '1280×720 · 30 FPS',
    category: 'Alphabet',
    predictedWord: 'HELLO',
    avgScore: 93,
    sequence: [
      { label: 'H', start: '0.4s', end: '1.0s', score: 94 },
      { label: 'E', start: '1.1s', end: '1.7s', score: 91 },
      { label: 'L', start: '1.8s', end: '2.4s', score: 95 },
      { label: 'L', start: '2.5s', end: '3.1s', score: 92 },
      { label: 'O', start: '3.2s', end: '3.9s', score: 94 },
    ],
  },
  {
    id: 'clip-namaste',
    filename: 'namaste_greeting.mp4',
    title: 'Two-Hand Greeting — Namaste',
    durationSec: 2.6,
    resolution: '1920×1080 · 30 FPS',
    category: 'Gestures',
    predictedWord: 'Namaste / Hello',
    avgScore: 95,
    sequence: [
      { label: 'Namaste / Hello', start: '0.5s', end: '2.2s', score: 95 },
    ],
  },
  {
    id: 'clip-thanks',
    filename: 'thank_you_clip.mp4',
    title: 'Polite Phrase — Thank You',
    durationSec: 3.1,
    resolution: '1280×720 · 30 FPS',
    category: 'Gestures',
    predictedWord: 'Thank You',
    avgScore: 91,
    sequence: [
      { label: 'Thank You', start: '0.6s', end: '2.6s', score: 91 },
    ],
  },
  {
    id: 'clip-digits',
    filename: 'digits_2026.mp4',
    title: 'Numeric Sequence "2026"',
    durationSec: 3.8,
    resolution: '1280×720 · 60 FPS',
    category: 'Numbers',
    predictedWord: '2026',
    avgScore: 94,
    sequence: [
      { label: '2', start: '0.3s', end: '1.0s', score: 96 },
      { label: '0', start: '1.1s', end: '1.8s', score: 93 },
      { label: '2', start: '1.9s', end: '2.6s', score: 95 },
      { label: '6', start: '2.7s', end: '3.5s', score: 92 },
    ],
  },
];

const INITIAL_HISTORY = [
  {
    id: 'sess-104',
    date: '2026-12-16 00:52',
    dateKey: '2026-12-16',
    text: 'HELLO NAMASTE',
    signsCount: 6,
    duration: '00:48',
    mode: 'Alphabet',
    source: 'Live Studio',
  },
  {
    id: 'sess-103',
    date: '2026-12-15 21:18',
    dateKey: '2026-12-15',
    text: 'THANK YOU WATER PLEASE',
    signsCount: 3,
    duration: '00:34',
    mode: 'Gestures',
    source: 'Live Studio',
  },
  {
    id: 'sess-102',
    date: '2026-12-15 17:05',
    dateKey: '2026-12-15',
    text: '2026',
    signsCount: 4,
    duration: '00:22',
    mode: 'Numbers',
    source: 'Video Analysis',
  },
  {
    id: 'sess-101',
    date: '2026-12-14 14:40',
    dateKey: '2026-12-14',
    text: 'GOOD MORNING',
    signsCount: 11,
    duration: '01:15',
    mode: 'Alphabet',
    source: 'Live Studio',
  },
];

// 5x7 Pixel / Dot-Matrix Font Map for crisp LED glyph readouts
const DOT_FONT_5X7 = {
  A: ['01110', '10001', '10001', '11111', '10001', '10001', '10001'],
  B: ['11110', '10001', '10001', '11110', '10001', '10001', '11110'],
  C: ['01110', '10001', '10000', '10000', '10000', '10001', '01110'],
  D: ['11100', '10010', '10001', '10001', '10001', '10010', '11100'],
  E: ['11111', '10000', '10000', '11110', '10000', '10000', '11111'],
  F: ['11111', '10000', '10000', '11110', '10000', '10000', '10000'],
  G: ['01110', '10001', '10000', '10111', '10001', '10001', '01110'],
  H: ['10001', '10001', '10001', '11111', '10001', '10001', '10001'],
  I: ['01110', '00100', '00100', '00100', '00100', '00100', '01110'],
  J: ['00111', '00010', '00010', '00010', '10010', '10010', '01100'],
  K: ['10001', '10010', '10100', '11000', '10100', '10010', '10001'],
  L: ['10000', '10000', '10000', '10000', '10000', '10000', '11111'],
  M: ['10001', '11011', '10101', '10101', '10001', '10001', '10001'],
  N: ['10001', '11001', '10101', '10011', '10001', '10001', '10001'],
  O: ['01110', '10001', '10001', '10001', '10001', '10001', '01110'],
  P: ['11110', '10001', '10001', '11110', '10000', '10000', '10000'],
  Q: ['01110', '10001', '10001', '10001', '10101', '10010', '01101'],
  R: ['11110', '10001', '10001', '11110', '10100', '10010', '10001'],
  S: ['01111', '10000', '10000', '01110', '00001', '00001', '11110'],
  T: ['11111', '00100', '00100', '00100', '00100', '00100', '00100'],
  U: ['10001', '10001', '10001', '10001', '10001', '10001', '01110'],
  V: ['10001', '10001', '10001', '10001', '10001', '01010', '00100'],
  W: ['10001', '10001', '10001', '10101', '10101', '11011', '10001'],
  X: ['10001', '10001', '01010', '00100', '01010', '10001', '10001'],
  Y: ['10001', '10001', '01010', '00100', '00100', '00100', '00100'],
  Z: ['11111', '00001', '00010', '00100', '01000', '10000', '11111'],
  '0': ['01110', '10011', '10101', '10101', '11001', '10001', '01110'],
  '1': ['00100', '01100', '00100', '00100', '00100', '00100', '01110'],
  '2': ['01110', '10001', '00001', '00110', '01000', '10000', '11111'],
  '3': ['11110', '00001', '00001', '01110', '00001', '00001', '11110'],
  '4': ['00010', '00110', '01010', '10010', '11111', '00010', '00010'],
  '5': ['11111', '10000', '11110', '00001', '00001', '10001', '01110'],
  '6': ['01110', '10000', '11110', '10001', '10001', '10001', '01110'],
  '7': ['11111', '00001', '00010', '00100', '01000', '01000', '01000'],
  '8': ['01110', '10001', '10001', '01110', '10001', '10001', '01110'],
  '9': ['01110', '10001', '10001', '01111', '00001', '00001', '01110'],
  HAND: ['01010', '01010', '11111', '11111', '11111', '01110', '00100'],
};

// ============================================================================
// 3. BESPOKE ARCHITECTURAL, DRAFTING & DOT-MATRIX DIAGRAMS
// ============================================================================

function HandSignLogo({ size = 30, accentHex = '#6366F1', darkMode = true }) {
  return (
    <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-label="HandSign mark">
      <rect
        x="1"
        y="1"
        width="34"
        height="34"
        rx="9"
        fill={darkMode ? '#141418' : '#FFFFFF'}
        stroke={darkMode ? 'rgba(255,255,255,0.14)' : 'rgba(28,25,23,0.14)'}
        strokeWidth="1.2"
      />
      <path
        d="M11 24.5V16.5C11 15.6 11.7 15 12.5 15C13.3 15 14 15.6 14 16.5V19M14 19V11.5C14 10.7 14.7 10 15.5 10C16.3 10 17 10.7 17 11.5V18.5M17 18.5V10.5C17 9.7 17.7 9 18.5 9C19.3 9 20 9.7 20 10.5V18.5M20 18.5V12.5C20 11.7 20.7 11 21.5 11C22.3 11 23 11.7 23 12.5V21.5C23 24.8 20.4 27 17.2 27H15.8C13.1 27 11 26 11 24.5Z"
        stroke={darkMode ? '#F4F4F5' : '#1C1917'}
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="15.5" cy="10" r="1.5" fill={accentHex} />
      <circle cx="18.5" cy="9" r="1.5" fill={accentHex} />
      <circle cx="21.5" cy="11" r="1.5" fill={accentHex} />
      <circle cx="26.5" cy="10" r="1.8" fill={accentHex} opacity="0.85" />
    </svg>
  );
}

// 5x7 Pixel / Dot-Matrix LED Glyph Renderer
function DotMatrixGlyphSVG({ char = 'H', accentHex = '#6366F1', size = 40 }) {
  const key = char && char.length === 1 && DOT_FONT_5X7[char.toUpperCase()]
    ? char.toUpperCase()
    : 'HAND';
  const grid = DOT_FONT_5X7[key];
  return (
    <svg width={size} height={Math.round(size * 1.28)} viewBox="0 0 38 50" fill="none" aria-hidden="true">
      {grid.map((row, rIdx) =>
        row.split('').map((bit, cIdx) => (
          <circle
            key={`${rIdx}-${cIdx}`}
            cx={5 + cIdx * 7}
            cy={5 + rIdx * 6.5}
            r={bit === '1' ? 2.4 : 1.15}
            fill={bit === '1' ? accentHex : 'currentColor'}
            opacity={bit === '1' ? 1 : 0.14}
          />
        ))
      )}
    </svg>
  );
}

// 20-Dot Precision Confidence Meter
function ConfidenceDotMeterSVG({ value = 0, accentHex = '#6366F1' }) {
  const activeCount = Math.round((Math.max(0, Math.min(100, value)) / 100) * 20);
  return (
    <svg viewBox="0 0 180 12" className="w-full h-3" fill="none" aria-label={`Confidence ${value}%`}>
      {Array.from({ length: 20 }).map((_, i) => (
        <circle
          key={i}
          cx={5 + i * 8.9}
          cy={6}
          r={i < activeCount ? 2.7 : 1.7}
          fill={i < activeCount ? accentHex : 'currentColor'}
          opacity={i < activeCount ? 0.95 : 0.16}
        />
      ))}
    </svg>
  );
}

// Clean Architectural Hand Schematic SVG (for Alphabet, Number & Practice cards)
function HandSchematicSVG({ fingers = [1, 1, 1, 1, 1], curve = false, dynamic = false, accentHex = '#6366F1', size = 64 }) {
  const [thumb, index, middle, ring, pinky] = fingers;
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" fill="none" aria-hidden="true">
      {/* Subtle Drafting Crosshair */}
      <line x1="32" y1="6" x2="32" y2="58" stroke="currentColor" strokeOpacity="0.06" strokeDasharray="2 2" />
      <line x1="8" y1="36" x2="56" y2="36" stroke="currentColor" strokeOpacity="0.06" strokeDasharray="2 2" />

      {/* Palm Base */}
      <rect
        x="20"
        y="31"
        width="24"
        height="22"
        rx="7"
        stroke="currentColor"
        strokeOpacity="0.7"
        strokeWidth="1.6"
        fill="currentColor"
        fillOpacity="0.04"
      />

      {/* Thumb */}
      {thumb ? (
        <path
          d={curve ? 'M20 42 C11 39 11 29 18 25' : 'M20 42 L11 33'}
          stroke={accentHex}
          strokeWidth="2.4"
          strokeLinecap="round"
        />
      ) : (
        <path d="M21 41 L29 39" stroke="currentColor" strokeOpacity="0.4" strokeWidth="2" strokeLinecap="round" />
      )}

      {/* Four Fingers: Index, Middle, Ring, Pinky */}
      {[
        { active: index, x: 24, top: curve ? 17 : 12 },
        { active: middle, x: 30, top: curve ? 15 : 9 },
        { active: ring, x: 36, top: curve ? 16 : 11 },
        { active: pinky, x: 42, top: curve ? 20 : 16 },
      ].map((f, idx) =>
        f.active ? (
          <g key={idx}>
            <path
              d={curve ? `M${f.x} 31 Q${f.x + 2} ${(31 + f.top) / 2} ${f.x - 3} ${f.top}` : `M${f.x} 31 L${f.x} ${f.top}`}
              stroke={accentHex}
              strokeWidth="2.3"
              strokeLinecap="round"
            />
            <circle cx={curve ? f.x - 3 : f.x} cy={f.top} r="1.6" fill={accentHex} />
          </g>
        ) : (
          <circle key={idx} cx={f.x} cy={33.5} r="2.1" stroke="currentColor" strokeOpacity="0.35" strokeWidth="1.4" />
        )
      )}

      {/* Dynamic Motion Arc Indicator for J and Z */}
      {dynamic && (
        <path
          d="M47 16 C55 20 55 32 47 36"
          stroke={accentHex}
          strokeWidth="1.5"
          strokeDasharray="2.5 2.5"
          strokeLinecap="round"
        />
      )}
    </svg>
  );
}

// 5-Digit State Matrix Strip (Thumb → Pinky Extended vs Folded)
function FingerStateStrip({ fingers = [0, 0, 0, 0, 0], accentHex = '#6366F1', textMuted = 'text-zinc-400' }) {
  const labels = ['THB', 'IDX', 'MID', 'RNG', 'PNK'];
  return (
    <div className="grid grid-cols-5 gap-1.5">
      {labels.map((label, i) => {
        const up = Boolean(fingers[i]);
        return (
          <div key={label} className="text-center">
            <div className="h-7 rounded-md border border-current/10 flex items-end justify-center p-1">
              <div
                className="w-full rounded-sm transition-all"
                style={{
                  height: up ? '100%' : '26%',
                  backgroundColor: up ? accentHex : 'currentColor',
                  opacity: up ? 0.9 : 0.18,
                }}
              />
            </div>
            <div className={`text-[9px] font-mono mt-1 ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              {label}
            </div>
          </div>
        );
      })}
    </div>
  );
}

// Simulated 21-Point Hand Landmark Skeleton & Bounding Box (for Optical Viewfinder)
function SimulatedHandSkeleton({ showLandmarks = true, handCount = 1, trackingLost = false, accentHex = '#6366F1' }) {
  const renderSingleHand = (offsetX = 0, mirror = false) => {
    const pts = [
      [110, 185], // 0 Wrist
      [82, 165], [64, 145], [52, 126], [42, 108], // Thumb
      [90, 124], [85, 92], [82, 66], [80, 44],    // Index
      [108, 118], [108, 84], [108, 56], [108, 34], // Middle
      [126, 124], [130, 92], [132, 68], [134, 48], // Ring
      [142, 136], [150, 112], [156, 92], [160, 74], // Pinky
    ].map(([x, y]) => [mirror ? 220 - x + offsetX : x + offsetX, y]);

    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 4],
      [0, 5], [5, 6], [6, 7], [7, 8],
      [0, 9], [9, 10], [10, 11], [11, 12],
      [0, 13], [13, 14], [14, 15], [15, 16],
      [0, 17], [17, 18], [18, 19], [19, 20],
      [5, 9], [9, 13], [13, 17],
    ];

    return (
      <g opacity={trackingLost ? 0.35 : 0.95}>
        <rect
          x={28 + offsetX}
          y="22"
          width="156"
          height="176"
          rx="10"
          stroke={trackingLost ? '#F59E0B' : accentHex}
          strokeWidth="1.25"
          strokeDasharray="5 4"
          fill="none"
          opacity="0.7"
        />
        {showLandmarks && (
          <>
            {edges.map(([a, b], i) => (
              <line
                key={i}
                x1={pts[a][0]}
                y1={pts[a][1]}
                x2={pts[b][0]}
                y2={pts[b][1]}
                stroke={trackingLost ? '#F59E0B' : '#E4E4E7'}
                strokeOpacity="0.6"
                strokeWidth="1.5"
              />
            ))}
            {pts.map(([x, y], idx) => (
              <circle
                key={idx}
                cx={x}
                cy={y}
                r={[4, 8, 12, 16, 20].includes(idx) ? 3.5 : 2.3}
                fill={[4, 8, 12, 16, 20].includes(idx) ? accentHex : '#FFFFFF'}
                stroke="#09090B"
                strokeWidth="0.9"
              />
            ))}
          </>
        )}
      </g>
    );
  };

  return (
    <svg viewBox={handCount === 2 ? '0 0 380 215' : '0 0 220 215'} className="h-44 sm:h-52 w-auto select-none" fill="none">
      {renderSingleHand(0, false)}
      {handCount === 2 && renderSingleHand(160, true)}
    </svg>
  );
}

// Live Recognition Pipeline Schematic Diagram (Dashboard)
function PipelineDiagramSVG({ activeStage = 0, accentHex = '#6366F1' }) {
  const stages = [
    { id: 0, code: '01', title: 'Optical Capture', sub: 'WebRTC / Sim' },
    { id: 1, code: '02', title: '21-Pt Mesh', sub: 'Hand Landmarks' },
    { id: 2, code: '03', title: 'ISL Classifier', sub: 'Static + Motion' },
    { id: 3, code: '04', title: 'Text & Speech', sub: 'Compose + TTS' },
  ];

  return (
    <svg viewBox="0 0 720 96" className="w-full h-auto" fill="none" role="img" aria-label="HandSign Recognition Pipeline">
      {stages.map((st, idx) => {
        const x = 8 + idx * 178;
        const lit = idx <= activeStage;
        return (
          <g key={st.id}>
            <rect
              x={x}
              y="12"
              width="154"
              height="72"
              rx="10"
              stroke={lit ? accentHex : 'currentColor'}
              strokeOpacity={lit ? 0.75 : 0.14}
              strokeWidth={lit ? 1.5 : 1}
              fill={lit ? accentHex : 'currentColor'}
              fillOpacity={lit ? 0.08 : 0.02}
            />
            <text x={x + 14} y="31" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill={lit ? accentHex : 'currentColor'} opacity={lit ? 1 : 0.45}>
              STAGE {st.code}
            </text>
            <text x={x + 14} y="52" fontSize="12.5" fontWeight="600" fontFamily="Plus Jakarta Sans, sans-serif" fill="currentColor" opacity={lit ? 0.96 : 0.55}>
              {st.title}
            </text>
            <text x={x + 14} y="70" fontSize="10" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.5">
              {st.sub}
            </text>
            {idx < stages.length - 1 && (
              <g>
                <line
                  x1={x + 154}
                  y1="48"
                  x2={x + 178}
                  y2="48"
                  stroke={idx < activeStage ? accentHex : 'currentColor'}
                  strokeOpacity={idx < activeStage ? 0.85 : 0.2}
                  strokeWidth="1.5"
                  strokeDasharray={idx < activeStage ? 'none' : '3 3'}
                />
                <circle cx={x + 174} cy="48" r="2.2" fill={idx < activeStage ? accentHex : 'currentColor'} opacity={idx < activeStage ? 1 : 0.25} />
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}

// Interactive 21-Point Hand Topology Blueprint (Dashboard)
function HandTopologyDiagramSVG({ activeChain = 'all', onSelectChain, accentHex = '#6366F1' }) {
  const chains = {
    thumb: [0, 1, 2, 3, 4],
    index: [0, 5, 6, 7, 8],
    middle: [0, 9, 10, 11, 12],
    ring: [0, 13, 14, 15, 16],
    pinky: [0, 17, 18, 19, 20],
  };

  const coords = [
    [130, 182],
    [92, 162], [72, 140], [56, 120], [42, 102],
    [104, 120], [98, 88], [94, 62], [92, 38],
    [126, 114], [126, 80], [126, 52], [126, 26],
    [148, 120], [154, 88], [158, 64], [160, 42],
    [168, 134], [180, 110], [188, 88], [194, 68],
  ];

  const isNodeHighlighted = (idx) => {
    if (activeChain === 'all') return true;
    return chains[activeChain]?.includes(idx);
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1.5">
        {['all', 'thumb', 'index', 'middle', 'ring', 'pinky'].map((ch) => (
          <button
            key={ch}
            onClick={() => onSelectChain(ch)}
            className="px-2 py-1 rounded text-[10px] font-mono uppercase tracking-wider border transition-colors"
            style={{
              fontFamily: "'JetBrains Mono', monospace",
              borderColor: activeChain === ch ? accentHex : 'rgba(128,128,128,0.22)',
              color: activeChain === ch ? accentHex : 'inherit',
              backgroundColor: activeChain === ch ? `${accentHex}18` : 'transparent',
            }}
          >
            {ch}
          </button>
        ))}
      </div>

      <svg viewBox="0 0 250 205" className="w-full max-w-[260px] mx-auto h-auto" fill="none">
        {/* Blueprint Dotted Grid */}
        {Array.from({ length: 12 }).map((_, r) =>
          Array.from({ length: 14 }).map((__, c) => (
            <circle key={`${r}-${c}`} cx={10 + c * 18} cy={10 + r * 18} r="0.8" fill="currentColor" opacity="0.12" />
          ))
        )}

        {/* Palm Bridge */}
        <path d="M104 120 L126 114 L148 120 L168 134" stroke="currentColor" strokeOpacity="0.22" strokeDasharray="3 3" />

        {/* Finger Chains */}
        {Object.entries(chains).map(([name, nodes]) => {
          const active = activeChain === 'all' || activeChain === name;
          return nodes.slice(0, -1).map((fromIdx, i) => {
            const toIdx = nodes[i + 1];
            return (
              <line
                key={`${name}-${i}`}
                x1={coords[fromIdx][0]}
                y1={coords[fromIdx][1]}
                x2={coords[toIdx][0]}
                y2={coords[toIdx][1]}
                stroke={active ? accentHex : 'currentColor'}
                strokeOpacity={active ? 0.85 : 0.14}
                strokeWidth={active ? 2 : 1.2}
              />
            );
          });
        })}

        {/* Joint Landmarks */}
        {coords.map(([x, y], idx) => {
          const lit = isNodeHighlighted(idx);
          const isTip = [4, 8, 12, 16, 20].includes(idx);
          return (
            <g key={idx}>
              <circle
                cx={x}
                cy={y}
                r={isTip ? 4.2 : 2.8}
                fill={lit ? (isTip ? accentHex : 'currentColor') : 'currentColor'}
                fillOpacity={lit ? 0.95 : 0.18}
              />
              {lit && (isTip || idx === 0) && (
                <text
                  x={x + 6}
                  y={y + 3}
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                  fill="currentColor"
                  opacity="0.65"
                >
                  #{idx}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// Dot-Matrix Specimen Atlas (A–Z & 0–9 Mastery Overview)
function DotMatrixAtlasSVG({ masteredAlphabets, masteredNumbers, accentHex = '#6366F1', onJump }) {
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-9 sm:grid-cols-13 gap-1.5">
        {ALPHABET_DATA.map((item) => {
          const mastered = masteredAlphabets.includes(item.letter);
          const isDynamic = item.type === 'dynamic';
          return (
            <button
              key={item.letter}
              onClick={() => onJump('alphabet')}
              title={`${item.letter}${isDynamic ? ' (Dynamic Motion)' : ''}${mastered ? ' — Mastered' : ''}`}
              className="aspect-square rounded-md flex items-center justify-center text-[10.5px] font-mono transition-transform hover:scale-105"
              style={{
                fontFamily: "'JetBrains Mono', monospace",
                border: isDynamic ? `1px dashed ${accentHex}` : `1px solid ${mastered ? accentHex : 'rgba(128,128,128,0.18)'}`,
                backgroundColor: mastered ? `${accentHex}24` : 'transparent',
                color: mastered ? accentHex : 'inherit',
                opacity: mastered ? 1 : 0.65,
              }}
            >
              {item.letter}
            </button>
          );
        })}
      </div>
      <div className="grid grid-cols-10 gap-1.5 pt-1">
        {NUMBERS_DATA.map((item) => {
          const mastered = masteredNumbers.includes(item.num);
          return (
            <button
              key={item.num}
              onClick={() => onJump('numbers')}
              title={`Digit ${item.num}${mastered ? ' — Mastered' : ''}`}
              className="py-1.5 rounded-md flex items-center justify-center text-[10.5px] font-mono transition-transform hover:scale-105"
              style={{
                fontFamily: "'JetBrains Mono', monospace",
                border: `1px solid ${mastered ? accentHex : 'rgba(128,128,128,0.18)'}`,
                backgroundColor: mastered ? `${accentHex}24` : 'transparent',
                color: mastered ? accentHex : 'inherit',
                opacity: mastered ? 1 : 0.65,
              }}
            >
              {item.num}
            </button>
          );
        })}
      </div>
    </div>
  );
}

// Reactive Speech Audio Waveform Diagram
function AudioWaveformDiagramSVG({ active = false, accentHex = '#6366F1' }) {
  const heights = [6, 12, 18, 9, 20, 14, 7, 16, 10, 6];
  return (
    <svg width="56" height="22" viewBox="0 0 56 22" fill="none" aria-hidden="true">
      {heights.map((h, idx) => {
        const barH = active ? h : Math.max(3, Math.round(h * 0.3));
        return (
          <rect
            key={idx}
            x={idx * 5.6}
            y={(22 - barH) / 2}
            width="2.6"
            height={barH}
            rx="1.3"
            fill={active ? accentHex : 'currentColor'}
            opacity={active ? 0.95 : 0.25}
          />
        );
      })}
    </svg>
  );
}

// FIG.03A/03B — Dynamic Motion Drafting Sketch (J & Z)
function DynamicMotionSketchSVG({ accentHex = '#6366F1' }) {
  return (
    <svg viewBox="0 0 520 112" className="w-full h-auto" fill="none" role="img" aria-label="Dynamic motion sketch for J and Z">
      {/* Left Plate: J */}
      <rect x="2" y="4" width="248" height="104" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="16" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.03A · LETTER J (PINKY ARC)
      </text>
      <path d="M98 38 L98 68 C98 86 64 88 58 72" stroke={accentHex} strokeWidth="2.2" strokeLinecap="round" strokeDasharray="4 3" />
      <circle cx="98" cy="38" r="3.5" fill={accentHex} />
      <circle cx="58" cy="72" r="4" stroke={accentHex} strokeWidth="1.8" />
      <text x="122" y="56" fontSize="10.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.72">Downward sweep</text>
      <text x="122" y="72" fontSize="10.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.5">+ inward wrist scoop</text>

      {/* Right Plate: Z */}
      <rect x="270" y="4" width="248" height="104" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="284" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.03B · LETTER Z (3-VECTOR ZIGZAG)
      </text>
      <path d="M300 44 L362 44 L306 84 L368 84" stroke={accentHex} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" strokeDasharray="4 3" />
      <circle cx="300" cy="44" r="3.5" fill={accentHex} />
      <circle cx="368" cy="84" r="4" stroke={accentHex} strokeWidth="1.8" />
      <text x="392" y="56" fontSize="10.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.72">Index-tip 3-stroke</text>
      <text x="392" y="72" fontSize="10.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.5">temporal path</text>
    </svg>
  );
}

// FIG.04A/04B — Digit Articulation Drafting Sketch (Numbers 1–5 vs 6–9)
function DigitArticulationSketchSVG({ accentHex = '#6366F1' }) {
  return (
    <svg viewBox="0 0 520 96" className="w-full h-auto" fill="none" role="img" aria-label="Digit articulation diagram">
      <rect x="2" y="4" width="248" height="88" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="16" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.04A · ADDITIVE EXTENSION (1–5)
      </text>
      {[1, 2, 3, 4, 5].map((n, i) => (
        <g key={n}>
          <rect x={22 + i * 42} y={66 - n * 6} width="24" height={n * 6} rx="3" fill={accentHex} opacity={0.25 + i * 0.16} />
          <text x={30 + i * 42} y="80" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.65">{n}</text>
        </g>
      ))}

      <rect x="270" y="4" width="248" height="88" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="284" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.04B · THUMB-TIP CONTACT (6–9)
      </text>
      {[
        { num: '6', lbl: 'PNK' },
        { num: '7', lbl: 'RNG' },
        { num: '8', lbl: 'MID' },
        { num: '9', lbl: 'IDX' },
      ].map((d, i) => (
        <g key={d.num}>
          <circle cx={308 + i * 54} cy="52" r="14" stroke={accentHex} strokeWidth="1.4" strokeDasharray="2 2" />
          <circle cx={308 + i * 54} cy="52" r="3" fill={accentHex} />
          <text x={304 + i * 54} y="80" fontSize="9" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.65">
            {d.num}:{d.lbl}
          </text>
        </g>
      ))}
    </svg>
  );
}

// Gesture Trajectory Mini-Diagram
function GestureTrajectorySVG({ trajectory = 'forward', accentHex = '#6366F1' }) {
  const paths = {
    converge: 'M12 24 L26 24 M52 24 L38 24',
    forward: 'M16 32 Q32 10 50 22',
    circle: 'M32 12 A12 12 0 1 1 31.9 12',
    tap: 'M20 20 L32 30 L44 20',
    lift: 'M32 36 L32 12 M24 20 L32 12 L40 20',
    nod: 'M24 14 Q38 24 24 34',
    sweep: 'M14 24 C24 14 40 34 50 24',
  };
  return (
    <svg width="64" height="48" viewBox="0 0 64 48" fill="none" aria-hidden="true">
      <circle cx="32" cy="24" r="20" stroke="currentColor" strokeOpacity="0.1" strokeDasharray="2 2" />
      <path d={paths[trajectory] || paths.forward} stroke={accentHex} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="32" cy="24" r="2.2" fill={accentHex} />
    </svg>
  );
}

// FIG.05 — Kinematic Plane Concentric Drafting Sketch (Gesture Library)
function KinematicPlaneSketchSVG({ accentHex = '#6366F1' }) {
  return (
    <svg viewBox="0 0 260 90" className="w-full max-w-[260px] h-auto" fill="none">
      <circle cx="48" cy="45" r="32" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="2 3" />
      <circle cx="48" cy="45" r="18" stroke={accentHex} strokeOpacity="0.6" strokeDasharray="3 2" />
      <circle cx="48" cy="45" r="3.5" fill={accentHex} />
      <text x="96" y="34" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.05 · SIGNING ENVELOPE
      </text>
      <text x="96" y="51" fontSize="10.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.8">
        Inner ring: Neutral torso zone
      </text>
      <text x="96" y="67" fontSize="10.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.55">
        Outer ring: Extended trajectories
      </text>
    </svg>
  );
}

// 18-Bin Keyframe Sampling Dot Matrix (Practice → Video Analysis)
function FrameSamplingDotMatrixSVG({ progress = 0, active = false, accentHex = '#6366F1' }) {
  const filledCols = Math.round((progress / 100) * 18);
  return (
    <svg viewBox="0 0 270 42" className="w-full h-10" fill="none" aria-hidden="true">
      {Array.from({ length: 18 }).map((_, col) => {
        const isLit = col < filledCols;
        const barDots = ((col * 7 + 3) % 4) + 1;
        return Array.from({ length: 4 }).map((__, row) => {
          const dotOn = isLit && 4 - row <= barDots;
          return (
            <circle
              key={`${col}-${row}`}
              cx={8 + col * 15}
              cy={8 + row * 9}
              r={dotOn ? 2.6 : 1.4}
              fill={dotOn ? accentHex : 'currentColor'}
              opacity={dotOn ? 0.95 : active ? 0.18 : 0.1}
            />
          );
        });
      })}
    </svg>
  );
}

// Temporal Sequence Timeline Ruler (Practice → Video Analysis)
function VideoTimelineDiagramSVG({ sequence = [], durationSec = 4, accentHex = '#6366F1' }) {
  if (!sequence.length) return null;
  return (
    <svg viewBox="0 0 560 72" className="w-full h-auto" fill="none">
      <line x1="12" y1="54" x2="548" y2="54" stroke="currentColor" strokeOpacity="0.2" strokeWidth="1.2" />
      {[0, 0.25, 0.5, 0.75, 1].map((p) => (
        <g key={p}>
          <line x1={12 + p * 536} y1="50" x2={12 + p * 536} y2="58" stroke="currentColor" strokeOpacity="0.3" />
          <text x={8 + p * 524} y="69" fontSize="9" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.5">
            {(durationSec * p).toFixed(1)}s
          </text>
        </g>
      ))}
      {sequence.map((seg, idx) => {
        const s = parseFloat(seg.start) || 0;
        const e = parseFloat(seg.end) || durationSec;
        const x1 = 12 + (s / durationSec) * 536;
        const w = Math.max(44, ((e - s) / durationSec) * 536);
        return (
          <g key={idx}>
            <rect
              x={x1}
              y="10"
              width={Math.min(w, 548 - x1)}
              height="34"
              rx="6"
              fill={accentHex}
              fillOpacity="0.16"
              stroke={accentHex}
              strokeOpacity="0.7"
            />
            <text x={x1 + 8} y="25" fontSize="10.5" fontWeight="600" fontFamily="Plus Jakarta Sans, sans-serif" fill="currentColor">
              {seg.label.length > 10 ? `${seg.label.slice(0, 9)}…` : seg.label}
            </text>
            <text x={x1 + 8} y="38" fontSize="8.5" fontFamily="JetBrains Mono, monospace" fill={accentHex}>
              {seg.score}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}

// Optical Sensor Aperture Drafting Preview (Settings → Camera)
function OpticalApertureSketchSVG({ resolution = '1280x720 (HD)', targetFps = 30, accentHex = '#6366F1' }) {
  const isWide = !resolution.includes('640');
  const w = isWide ? 168 : 132;
  const x = (240 - w) / 2;
  return (
    <svg viewBox="0 0 240 120" className="w-full max-w-[260px] h-auto" fill="none">
      <rect x="4" y="4" width="232" height="112" rx="10" stroke="currentColor" strokeOpacity="0.12" strokeDasharray="3 3" />
      <rect x={x} y="20" width={w} height="76" rx="6" stroke={accentHex} strokeWidth="1.6" fill={accentHex} fillOpacity="0.07" />
      <circle cx="120" cy="58" r="14" stroke={accentHex} strokeWidth="1.2" strokeDasharray="3 2" />
      <circle cx="120" cy="58" r="3" fill={accentHex} />
      <text x="14" y="109" fontSize="8.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.6">
        {isWide ? '16:9 WIDE' : '4:3 SD'} · {resolution.split(' ')[0]} · {targetFps} FPS
      </text>
    </svg>
  );
}

// Optimal Camera & Signing Zone Framing Diagram (Help & Support)
function FramingGuideDiagramSVG({ accentHex = '#6366F1' }) {
  return (
    <svg viewBox="0 0 540 160" className="w-full h-auto" fill="none" role="img" aria-label="Optimal camera framing guide">
      <rect x="4" y="4" width="532" height="152" rx="12" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      {/* Camera Viewport Mock */}
      <rect x="24" y="24" width="210" height="112" rx="8" stroke="currentColor" strokeOpacity="0.22" fill="currentColor" fillOpacity="0.03" />
      <rect x="54" y="48" width="150" height="72" rx="6" stroke={accentHex} strokeWidth="1.5" strokeDasharray="4 3" fill={accentHex} fillOpacity="0.07" />
      <circle cx="129" cy="40" r="11" stroke="currentColor" strokeOpacity="0.55" strokeWidth="1.4" />
      <path d="M98 118 C98 84 160 84 160 118" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.4" />
      <text x="64" y="112" fontSize="8.5" fontFamily="JetBrains Mono, monospace" fill={accentHex}>
        OPTIMAL SIGNING ZONE
      </text>
      {/* Checklist Annotations */}
      <text x="260" y="44" fontSize="10" fontFamily="JetBrains Mono, monospace" fill={accentHex}>
        FIG.06 · FRAMING & LIGHTING
      </text>
      <text x="260" y="68" fontSize="11.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.85">
        • Distance: 50–80 cm from lens (chest-to-head visible)
      </text>
      <text x="260" y="92" fontSize="11.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.85">
        • Lighting: Soft front illumination; avoid strong backlight
      </text>
      <text x="260" y="116" fontSize="11.5" fontFamily="Inter, sans-serif" fill="currentColor" opacity="0.85">
        • Background: Calm, contrasting surface behind hands
      </text>
    </svg>
  );
}

// ============================================================================
// 4. ERROR BOUNDARY FOR STABILITY
// ============================================================================

class StudioErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: '' };
  }
  static getDerivedStateFromError(error) {
    return { hasError: true, message: error?.message || 'Unexpected rendering error.' };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#09090B] text-zinc-100 flex items-center justify-center p-6">
          <div className="max-w-md w-full rounded-2xl border border-white/10 bg-[#121216] p-6 space-y-4">
            <div className="flex items-center gap-2 text-amber-400">
              <AlertTriangle className="w-5 h-5" />
              <h2 className="text-sm font-semibold">HandSign Studio Recovery</h2>
            </div>
            <p className="text-xs text-zinc-400 leading-relaxed">{this.state.message}</p>
            <button
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold"
            >
              Reload Workspace
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

// ============================================================================
// 5. MAIN APPLICATION SHELL
// ============================================================================

function HandSignStudioApp() {
  // Navigation & Overlays
  const [activePage, setActivePage] = useState('dashboard');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [signsDropdownOpen, setSignsDropdownOpen] = useState(true);
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [themeMenuOpen, setThemeMenuOpen] = useState(false);
  const [shortcutsModalOpen, setShortcutsModalOpen] = useState(false);
  const [isCameraFullscreen, setIsCameraFullscreen] = useState(false);
  const [quickRefOpen, setQuickRefOpen] = useState(false);
  const [quickRefTab, setQuickRefTab] = useState('Alphabet');
  const [quickRefSearch, setQuickRefSearch] = useState('');
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [commandQuery, setCommandQuery] = useState('');

  // Studio Theme & Accent System
  const [themeId, setThemeId] = useState('obsidian');
  const [accentId, setAccentId] = useState('indigo');
  const [uiDensity, setUiDensity] = useState('comfortable');

  const activeTheme = STUDIO_THEMES[themeId] || STUDIO_THEMES.obsidian;
  const darkMode = activeTheme.mode === 'dark';
  const accent = ACCENT_INKS[accentId] || ACCENT_INKS.indigo;
  const accentSoft = darkMode ? accent.softDark : accent.softLight;
  const accentText = darkMode ? accent.textDark : accent.textLight;
  const padCard = uiDensity === 'compact' ? 'p-4' : 'p-5';

  // Settings
  const [settings, setSettings] = useState({
    cameraDevice: 'Simulated Studio Camera (Default)',
    resolution: '1280x720 (HD)',
    targetFps: 30,
    sensitivity: 75,
    stability: 80,
    showLandmarks: true,
    showConfidence: true,
    speechLang: 'en-IN',
    speechRate: 1.0,
    autoSpeak: false,
    saveHistory: true,
    enableToasts: true,
    autoFullscreenCamera: false,
    mirrorCamera: true,
  });

  // Notifications & Toasts
  const [notifications, setNotifications] = useState([
    { id: 1, title: 'Simulated CV Engine Ready', time: 'Just now', read: false },
    { id: 2, title: 'Tip: Press F anytime for Fullscreen Camera', time: '2m ago', read: false },
  ]);
  const [toasts, setToasts] = useState([]);

  const addToast = useCallback((message, type = 'info') => {
    if (!settings.enableToasts) return;
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-3), { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3400);
  }, [settings.enableToasts]);

  // Camera & Recognition State
  const [cameraSource, setCameraSource] = useState('simulated'); // 'simulated' | 'webcam'
  const [cameraState, setCameraState] = useState('Not Connected'); // Not Connected | Initialising | Connected | Permission Denied | Error
  const [handState, setHandState] = useState('No Hand'); // No Hand | One Hand | Two Hands | Tracking Lost
  const [recognitionState, setRecognitionState] = useState('Disconnected'); // Disconnected | Waiting | Recognising | Hand Detected | Uncertain Gesture | Unsupported Gesture
  const [recognitionMode, setRecognitionMode] = useState('Alphabet'); // Alphabet | Numbers | Gestures
  const [fps, setFps] = useState(0);
  const [latencyMs, setLatencyMs] = useState(0);
  const [currentPrediction, setCurrentPrediction] = useState(null);
  const [cameraSettingsOpen, setCameraSettingsOpen] = useState(false);

  // Word & Sentence Composition State
  const [currentWordLetters, setCurrentWordLetters] = useState([]);
  const [sentence, setSentence] = useState('');
  const [undoStack, setUndoStack] = useState([]);
  const [recentTimeline, setRecentTimeline] = useState([]);
  const [isManualEdit, setIsManualEdit] = useState(false);

  // Text-to-Speech State
  const [voices, setVoices] = useState([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState('');
  const [ttsStatus, setTtsStatus] = useState('idle'); // idle | playing | paused

  // Learning Mastery & History & Practice Target
  const [masteredAlphabets, setMasteredAlphabets] = useState(['A', 'B', 'C', 'E', 'H', 'L', 'O']);
  const [masteredNumbers, setMasteredNumbers] = useState(['0', '1', '2', '3', '5']);
  const [historyList, setHistoryList] = useState(INITIAL_HISTORY);
  const [practiceSessionsCount, setPracticeSessionsCount] = useState(6);
  const [practiceTarget, setPracticeTarget] = useState({ category: 'Alphabet', value: 'H' });
  const [practiceLaunchMode, setPracticeLaunchMode] = useState('webcam');

  // Refs for WebRTC & Sequence Timers
  const videoRef = useRef(null);
  const fullscreenVideoRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const helloTimerRef = useRef(null);

  const fullComposedText = useMemo(() => {
    const word = currentWordLetters.join('');
    if (!sentence && !word) return '';
    if (!sentence) return word;
    if (!word) return sentence;
    return `${sentence} ${word}`;
  }, [sentence, currentWordLetters]);

  const totalTranslations = historyList.length;
  const totalSignsRecognised = useMemo(
    () => historyList.reduce((acc, s) => acc + (s.signsCount || 0), 0) + recentTimeline.length,
    [historyList, recentTimeline]
  );
  const totalWordsFormed = useMemo(
    () =>
      historyList.reduce((acc, s) => acc + (s.text ? s.text.trim().split(/\s+/).length : 0), 0) +
      (fullComposedText ? fullComposedText.trim().split(/\s+/).length : 0),
    [historyList, fullComposedText]
  );

  // Load Browser Speech Synthesis Voices
  useEffect(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const loadVoices = () => {
      const list = window.speechSynthesis.getVoices() || [];
      setVoices(list);
      if (!selectedVoiceURI && list.length > 0) {
        const indian = list.find((v) => v.lang.toLowerCase().includes('en-in')) || list[0];
        if (indian) setSelectedVoiceURI(indian.voiceURI);
      }
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
  }, [selectedVoiceURI]);

  // Keep WebRTC MediaStream synced between inline and fullscreen viewports
  useEffect(() => {
    if (cameraSource === 'webcam' && cameraState === 'Connected' && mediaStreamRef.current) {
      if (isCameraFullscreen && fullscreenVideoRef.current) {
        fullscreenVideoRef.current.srcObject = mediaStreamRef.current;
      } else if (!isCameraFullscreen && videoRef.current) {
        videoRef.current.srcObject = mediaStreamRef.current;
      }
    }
  }, [isCameraFullscreen, cameraState, cameraSource, activePage]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (helloTimerRef.current) clearInterval(helloTimerRef.current);
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((tr) => tr.stop());
      }
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  // Speech Synthesis Handlers
  const stopSpeech = useCallback(() => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setTtsStatus('idle');
  }, []);

  const speakText = useCallback(
    (overrideText) => {
      const textToSpeak = (overrideText ?? fullComposedText).trim();
      if (!textToSpeak) {
        addToast('Nothing to speak yet. Recognise or type signs first.', 'warning');
        return;
      }
      if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
        addToast('Text-to-Speech is not supported in this browser.', 'error');
        return;
      }
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(textToSpeak);
        utter.lang = settings.speechLang;
        utter.rate = settings.speechRate;
        const chosen = voices.find((v) => v.voiceURI === selectedVoiceURI);
        if (chosen) utter.voice = chosen;
        utter.onstart = () => setTtsStatus('playing');
        utter.onend = () => setTtsStatus('idle');
        utter.onerror = () => setTtsStatus('idle');
        window.speechSynthesis.speak(utter);
      } catch {
        setTtsStatus('idle');
        addToast('Unable to start speech playback.', 'error');
      }
    },
    [fullComposedText, settings.speechLang, settings.speechRate, voices, selectedVoiceURI, addToast]
  );

  const pauseResumeSpeech = useCallback(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    if (ttsStatus === 'playing') {
      window.speechSynthesis.pause();
      setTtsStatus('paused');
    } else if (ttsStatus === 'paused') {
      window.speechSynthesis.resume();
      setTtsStatus('playing');
    }
  }, [ttsStatus]);

  // Camera Lifecycle Handlers
  const stopCamera = useCallback(() => {
    if (helloTimerRef.current) {
      clearInterval(helloTimerRef.current);
      helloTimerRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((tr) => tr.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    if (fullscreenVideoRef.current) fullscreenVideoRef.current.srcObject = null;
    setCameraState('Not Connected');
    setHandState('No Hand');
    setRecognitionState('Disconnected');
    setCurrentPrediction(null);
    setFps(0);
    setLatencyMs(0);
  }, []);

  const startCamera = useCallback(
    async (overrideSource) => {
      const source = overrideSource || cameraSource;
      setCameraState('Initialising');
      setRecognitionState('Waiting');

      if (source === 'webcam') {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          setCameraState('Error');
          setRecognitionState('Disconnected');
          addToast('Browser webcam API unavailable. Using Simulated Studio Camera.', 'warning');
          return;
        }
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
          mediaStreamRef.current = stream;
          if (videoRef.current) videoRef.current.srcObject = stream;
          if (fullscreenVideoRef.current) fullscreenVideoRef.current.srcObject = stream;
          setCameraState('Connected');
          setHandState('No Hand');
          setRecognitionState('Waiting');
          setFps(settings.targetFps);
          setLatencyMs(24);
          if (settings.autoFullscreenCamera) setIsCameraFullscreen(true);
          addToast('Webcam preview active (Simulated CV recognition).', 'success');
        } catch {
          setCameraState('Permission Denied');
          setRecognitionState('Disconnected');
          addToast('Camera permission denied or unavailable. Switch to Simulator.', 'warning');
        }
      } else {
        setTimeout(() => {
          setCameraState('Connected');
          setHandState('No Hand');
          setRecognitionState('Waiting');
          setFps(settings.targetFps);
          setLatencyMs(18);
          if (settings.autoFullscreenCamera) setIsCameraFullscreen(true);
          addToast('Studio Simulator connected. Trigger a sign to test.', 'success');
        }, 320);
      }
    },
    [cameraSource, settings.targetFps, settings.autoFullscreenCamera, addToast]
  );

  const switchCameraSource = useCallback(() => {
    const next = cameraSource === 'simulated' ? 'webcam' : 'simulated';
    stopCamera();
    setCameraSource(next);
    setSettings((s) => ({
      ...s,
      cameraDevice: next === 'webcam' ? 'Integrated Webcam (Browser WebRTC)' : 'Simulated Studio Camera (Default)',
    }));
    addToast(`Switched to ${next === 'webcam' ? 'Browser Webcam' : 'Simulated Studio Camera'}.`, 'info');
  }, [cameraSource, stopCamera, addToast]);

  // Text Composition & Undo Helpers
  const pushUndo = useCallback(() => {
    setUndoStack((prev) => [...prev.slice(-19), { sentence, currentWordLetters: [...currentWordLetters] }]);
  }, [sentence, currentWordLetters]);

  const handleUndo = useCallback(() => {
    setUndoStack((prev) => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      setSentence(last.sentence);
      setCurrentWordLetters(last.currentWordLetters);
      return prev.slice(0, -1);
    });
  }, []);

  const commitWordAndSpace = useCallback(() => {
    pushUndo();
    const word = currentWordLetters.join('');
    if (word) {
      setSentence((prev) => (prev ? `${prev} ${word}` : word));
      setCurrentWordLetters([]);
    } else if (sentence && !sentence.endsWith(' ')) {
      setSentence((prev) => `${prev} `);
    }
  }, [pushUndo, currentWordLetters, sentence]);

  const deleteLastChar = useCallback(() => {
    if (currentWordLetters.length === 0 && !sentence) return;
    pushUndo();
    if (currentWordLetters.length > 0) {
      setCurrentWordLetters((prev) => prev.slice(0, -1));
    } else if (sentence.length > 0) {
      setSentence((prev) => prev.slice(0, -1));
    }
  }, [pushUndo, currentWordLetters, sentence]);

  const clearWord = useCallback(() => {
    if (currentWordLetters.length === 0) return;
    pushUndo();
    setCurrentWordLetters([]);
  }, [pushUndo, currentWordLetters]);

  const clearSentence = useCallback(() => {
    if (!sentence && currentWordLetters.length === 0) return;
    pushUndo();
    setSentence('');
    setCurrentWordLetters([]);
  }, [pushUndo, sentence, currentWordLetters]);

  const copyComposedText = useCallback(() => {
    if (!fullComposedText.trim()) {
      addToast('No composed text to copy.', 'warning');
      return;
    }
    try {
      navigator.clipboard.writeText(fullComposedText.trim());
      addToast('Copied translation to clipboard.', 'success');
    } catch {
      addToast('Clipboard unavailable in this preview.', 'warning');
    }
  }, [fullComposedText, addToast]);

  const downloadComposedText = useCallback(() => {
    if (!fullComposedText.trim()) {
      addToast('No composed text to download.', 'warning');
      return;
    }
    const blob = new Blob([fullComposedText.trim()], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `handsign-translation-${Date.now()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
    addToast('Downloaded translation as .txt file.', 'success');
  }, [fullComposedText, addToast]);

  const saveSessionToHistory = useCallback(
    (customPayload) => {
      const text = (customPayload?.text ?? fullComposedText).trim();
      if (!text) {
        addToast('Compose or analyse a sign before saving.', 'warning');
        return;
      }
      if (!settings.saveHistory) {
        addToast('History saving is paused in Settings → Privacy.', 'warning');
        return;
      }
      const now = new Date();
      const pad = (n) => String(n).padStart(2, '0');
      const dateKey = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
      const dateStr = `${dateKey} ${pad(now.getHours())}:${pad(now.getMinutes())}`;
      const entry = {
        id: `sess-${Date.now()}`,
        date: dateStr,
        dateKey,
        text,
        signsCount: customPayload?.signsCount ?? Math.max(1, recentTimeline.length || text.replace(/\s+/g, '').length),
        duration: customPayload?.duration ?? '00:28',
        mode: customPayload?.mode ?? recognitionMode,
        source: customPayload?.source ?? 'Live Studio',
      };
      setHistoryList((prev) => [entry, ...prev]);
      addToast('Saved session to Translation History.', 'success');
    },
    [fullComposedText, settings.saveHistory, recentTimeline.length, recognitionMode, addToast]
  );

  // Trigger Simulated Sign Recognition (Controlled — Never Random)
  const triggerSimulatedPrediction = useCallback(
    (label, category = recognitionMode, confidence = 94) => {
      if (cameraState !== 'Connected') {
        setCameraState('Connected');
        setFps(settings.targetFps);
        setLatencyMs(19);
      }
      const isTwoHand = label === 'Namaste / Hello' || label === 'Help';
      setHandState(isTwoHand ? 'Two Hands' : 'One Hand');
      setRecognitionState('Hand Detected');
      const pred = {
        label,
        category,
        confidence,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      };
      setCurrentPrediction(pred);
      setRecentTimeline((prev) => [pred, ...prev.slice(0, 14)]);

      pushUndo();
      if (category === 'Gestures') {
        const cleanWord = label.split('/')[0].trim().toUpperCase();
        setSentence((prev) => {
          const pending = currentWordLetters.join('');
          const joined = [prev, pending, cleanWord].filter(Boolean).join(' ');
          return joined;
        });
        setCurrentWordLetters([]);
        if (settings.autoSpeak) speakText(cleanWord);
      } else {
        setCurrentWordLetters((prev) => [...prev, label]);
        if (settings.autoSpeak) speakText(label);
      }
    },
    [cameraState, recognitionMode, settings.targetFps, settings.autoSpeak, pushUndo, currentWordLetters, speakText]
  );

  // Demonstrate H → E → L → L → O = HELLO
  const simulateHelloSequence = useCallback(() => {
    if (helloTimerRef.current) clearInterval(helloTimerRef.current);
    setRecognitionMode('Alphabet');
    if (cameraState !== 'Connected') {
      setCameraState('Connected');
      setFps(settings.targetFps);
      setLatencyMs(18);
    }
    const letters = ['H', 'E', 'L', 'L', 'O'];
    let idx = 0;
    setCurrentWordLetters([]);
    helloTimerRef.current = setInterval(() => {
      if (idx >= letters.length) {
        clearInterval(helloTimerRef.current);
        helloTimerRef.current = null;
        return;
      }
      const ch = letters[idx];
      const conf = 92 + (idx % 4);
      setHandState('One Hand');
      setRecognitionState('Hand Detected');
      const pred = {
        label: ch,
        category: 'Alphabet',
        confidence: conf,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      };
      setCurrentPrediction(pred);
      setRecentTimeline((prev) => [pred, ...prev.slice(0, 14)]);
      setCurrentWordLetters((prev) => [...prev, ch]);
      idx += 1;
    }, 460);
  }, [cameraState, settings.targetFps]);

  // Global Keyboard Shortcuts (Safe during text input)
  useEffect(() => {
    const handleKeyDown = (e) => {
      const tag = e.target?.tagName?.toLowerCase();
      const isEditing = tag === 'input' || tag === 'textarea' || tag === 'select' || e.target?.isContentEditable;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandPaletteOpen((o) => !o);
        return;
      }

      if (e.key === 'Escape') {
        if (commandPaletteOpen) setCommandPaletteOpen(false);
        else if (quickRefOpen) setQuickRefOpen(false);
        else if (isCameraFullscreen) setIsCameraFullscreen(false);
        else {
          setShortcutsModalOpen(false);
          setNotificationsOpen(false);
          setThemeMenuOpen(false);
          setCameraSettingsOpen(false);
        }
        return;
      }

      if (isEditing) return;

      if (e.key.toLowerCase() === 'f' && (activePage === 'translate' || activePage === 'dashboard' || isCameraFullscreen)) {
        e.preventDefault();
        setIsCameraFullscreen((prev) => !prev);
        return;
      }

      if (activePage === 'translate' || isCameraFullscreen) {
        if (e.code === 'Space') {
          e.preventDefault();
          if (cameraState === 'Connected') stopCamera();
          else startCamera();
        } else if (e.key === 'Backspace') {
          e.preventDefault();
          deleteLastChar();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
          e.preventDefault();
          handleUndo();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c') {
          const sel = window.getSelection()?.toString();
          if (!sel && fullComposedText) {
            e.preventDefault();
            copyComposedText();
          }
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [
    activePage,
    isCameraFullscreen,
    commandPaletteOpen,
    quickRefOpen,
    cameraState,
    startCamera,
    stopCamera,
    deleteLastChar,
    handleUndo,
    copyComposedText,
    fullComposedText,
  ]);

  const openPracticeWith = (category, value, inputMode = 'webcam') => {
    setPracticeTarget({ category, value });
    setPracticeLaunchMode(inputMode);
    setActivePage('practice');
    setQuickRefOpen(false);
    setIsCameraFullscreen(false);
    addToast(`Loaded "${value}" in Practice Mode.`, 'info');
  };

  const openFullscreenStudio = () => {
    setIsCameraFullscreen(true);
    if (cameraState !== 'Connected') startCamera();
  };

  const pageMeta = {
    dashboard: { title: 'Dashboard' },
    translate: { title: 'Live Translate' },
    alphabet: { title: 'Alphabets (A–Z)' },
    numbers: { title: 'Numbers (0–9)' },
    gestures: { title: 'Gesture Library' },
    practice: { title: 'Practice Mode' },
    history: { title: 'Translation History' },
    settings: { title: 'Settings' },
    help: { title: 'Help & Support' },
  };

  const currentMeta = pageMeta[activePage] || pageMeta.dashboard;
  const camDotColor =
    cameraState === 'Connected'
      ? 'bg-emerald-500'
      : cameraState === 'Initialising'
      ? 'bg-amber-400 animate-pulse'
      : cameraState === 'Permission Denied' || cameraState === 'Error'
      ? 'bg-rose-500'
      : 'bg-zinc-500';

  const sharedTheme = {
    darkMode,
    activeTheme,
    bgCard: activeTheme.bgCard,
    bgInset: activeTheme.bgInset,
    borderHairline: activeTheme.borderHairline,
    divideHairline: activeTheme.divideHairline,
    textMuted: activeTheme.textMuted,
    btnSecondary: activeTheme.btnSecondary,
    padCard,
    accent,
    accentText,
    accentSoft,
  };

  const renderPage = () => {
    switch (activePage) {
      case 'dashboard':
        return (
          <DashboardScreen
            {...sharedTheme}
            totalTranslations={totalTranslations}
            totalSignsRecognised={totalSignsRecognised}
            totalWordsFormed={totalWordsFormed}
            practiceSessionsCount={practiceSessionsCount}
            masteredAlphabets={masteredAlphabets}
            masteredNumbers={masteredNumbers}
            historyList={historyList}
            cameraState={cameraState}
            cameraSource={cameraSource}
            handState={handState}
            recognitionMode={recognitionMode}
            setRecognitionMode={setRecognitionMode}
            fps={fps}
            latencyMs={latencyMs}
            showLandmarks={settings.showLandmarks}
            setShowLandmarks={(v) => setSettings((s) => ({ ...s, showLandmarks: v }))}
            mirrorCamera={settings.mirrorCamera}
            startCamera={startCamera}
            stopCamera={stopCamera}
            switchCameraSource={switchCameraSource}
            videoRef={videoRef}
            currentPrediction={currentPrediction}
            fullComposedText={fullComposedText}
            triggerSimulatedPrediction={triggerSimulatedPrediction}
            simulateHelloSequence={simulateHelloSequence}
            setHandState={setHandState}
            setRecognitionState={setRecognitionState}
            setCurrentPrediction={setCurrentPrediction}
            commitWordAndSpace={commitWordAndSpace}
            deleteLastChar={deleteLastChar}
            copyComposedText={copyComposedText}
            saveSessionToHistory={saveSessionToHistory}
            speakText={speakText}
            stopSpeech={stopSpeech}
            ttsStatus={ttsStatus}
            setIsCameraFullscreen={setIsCameraFullscreen}
            openFullscreenStudio={openFullscreenStudio}
            setQuickRefOpen={setQuickRefOpen}
            onOpenVideoPractice={() => {
              setPracticeLaunchMode('video');
              setActivePage('practice');
            }}
            onNavigate={setActivePage}
          />
        );
      case 'translate':
        return (
          <LiveTranslateScreen
            {...sharedTheme}
            cameraState={cameraState}
            cameraSource={cameraSource}
            handState={handState}
            setHandState={setHandState}
            recognitionState={recognitionState}
            setRecognitionState={setRecognitionState}
            recognitionMode={recognitionMode}
            setRecognitionMode={setRecognitionMode}
            fps={fps}
            latencyMs={latencyMs}
            showLandmarks={settings.showLandmarks}
            setShowLandmarks={(v) => setSettings((s) => ({ ...s, showLandmarks: v }))}
            showConfidence={settings.showConfidence}
            mirrorCamera={settings.mirrorCamera}
            setMirrorCamera={(v) => setSettings((s) => ({ ...s, mirrorCamera: v }))}
            setIsCameraFullscreen={setIsCameraFullscreen}
            setQuickRefOpen={setQuickRefOpen}
            startCamera={startCamera}
            stopCamera={stopCamera}
            switchCameraSource={switchCameraSource}
            cameraSettingsOpen={cameraSettingsOpen}
            setCameraSettingsOpen={setCameraSettingsOpen}
            videoRef={videoRef}
            currentPrediction={currentPrediction}
            setCurrentPrediction={setCurrentPrediction}
            currentWordLetters={currentWordLetters}
            sentence={sentence}
            setSentence={setSentence}
            setCurrentWordLetters={setCurrentWordLetters}
            fullComposedText={fullComposedText}
            isManualEdit={isManualEdit}
            setIsManualEdit={setIsManualEdit}
            commitWordAndSpace={commitWordAndSpace}
            deleteLastChar={deleteLastChar}
            clearWord={clearWord}
            clearSentence={clearSentence}
            handleUndo={handleUndo}
            undoCount={undoStack.length}
            copyComposedText={copyComposedText}
            downloadComposedText={downloadComposedText}
            saveSessionToHistory={saveSessionToHistory}
            recentTimeline={recentTimeline}
            triggerSimulatedPrediction={triggerSimulatedPrediction}
            simulateHelloSequence={simulateHelloSequence}
            setCameraState={setCameraState}
            settings={settings}
            setSettings={setSettings}
            voices={voices}
            selectedVoiceURI={selectedVoiceURI}
            setSelectedVoiceURI={setSelectedVoiceURI}
            ttsStatus={ttsStatus}
            speakText={speakText}
            pauseResumeSpeech={pauseResumeSpeech}
            stopSpeech={stopSpeech}
          />
        );
      case 'alphabet':
        return (
          <AlphabetScreen
            {...sharedTheme}
            mastered={masteredAlphabets}
            onToggleMastered={(letter) =>
              setMasteredAlphabets((prev) =>
                prev.includes(letter) ? prev.filter((l) => l !== letter) : [...prev, letter]
              )
            }
            onPractice={(letter) => openPracticeWith('Alphabet', letter)}
          />
        );
      case 'numbers':
        return (
          <NumbersScreen
            {...sharedTheme}
            mastered={masteredNumbers}
            onToggleMastered={(num) =>
              setMasteredNumbers((prev) =>
                prev.includes(num) ? prev.filter((n) => n !== num) : [...prev, num]
              )
            }
            onPractice={(num) => openPracticeWith('Numbers', num)}
          />
        );
      case 'gestures':
        return (
          <GestureLibraryScreen
            {...sharedTheme}
            onPractice={(name) => openPracticeWith('Gestures', name)}
          />
        );
      case 'practice':
        return (
          <PracticeScreen
            {...sharedTheme}
            target={practiceTarget}
            setTarget={setPracticeTarget}
            launchMode={practiceLaunchMode}
            showLandmarks={settings.showLandmarks}
            speakText={speakText}
            onSaveToHistory={saveSessionToHistory}
            addToast={addToast}
            onSessionComplete={() => setPracticeSessionsCount((c) => c + 1)}
          />
        );
      case 'history':
        return (
          <HistoryScreen
            {...sharedTheme}
            historyList={historyList}
            setHistoryList={setHistoryList}
            speakText={speakText}
            addToast={addToast}
          />
        );
      case 'settings':
        return (
          <SettingsScreen
            {...sharedTheme}
            themeId={themeId}
            setThemeId={setThemeId}
            accentId={accentId}
            setAccentId={setAccentId}
            uiDensity={uiDensity}
            setUiDensity={setUiDensity}
            settings={settings}
            setSettings={setSettings}
            voices={voices}
            selectedVoiceURI={selectedVoiceURI}
            setSelectedVoiceURI={setSelectedVoiceURI}
            speakText={speakText}
            onClearHistory={() => {
              setHistoryList([]);
              addToast('Translation history cleared.', 'info');
            }}
            onOpenShortcuts={() => setShortcutsModalOpen(true)}
            addToast={addToast}
          />
        );
      case 'help':
        return <HelpScreen {...sharedTheme} onNavigate={setActivePage} />;
      default:
        return null;
    }
  };

  const navItemClass = (isActive) =>
    `w-full flex items-center justify-between px-3 py-2 rounded-lg text-[13px] font-medium transition-colors relative ${
      isActive
        ? `${darkMode ? 'bg-white/[0.07] text-white' : 'bg-stone-900/[0.06] text-stone-900'}`
        : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
    }`;

  return (
    <div className={`min-h-screen flex ${activeTheme.bgPage} antialiased transition-colors duration-200`} style={{ fontFamily: "'Inter', system-ui, sans-serif" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700&display=swap');
      `}</style>

      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-40 bg-black/55 backdrop-blur-[2px] lg:hidden" onClick={() => setSidebarOpen(false)} />
      )}

      {/* Persistent Left Sidebar */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-40 h-screen w-60 shrink-0 border-r flex flex-col justify-between transition-transform duration-200 ${activeTheme.bgSidebar} ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        <div className="p-4 space-y-5 overflow-y-auto">
          {/* Brand Header */}
          <div className="flex items-center justify-between px-1">
            <button onClick={() => { setActivePage('dashboard'); setSidebarOpen(false); }} className="flex items-center gap-2.5 text-left">
              <HandSignLogo size={30} accentHex={accent.hexPrimary} darkMode={darkMode} />
              <div>
                <div className="text-[14px] font-bold tracking-[-0.02em] leading-none" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                  HandSign
                </div>
                <div className={`text-[10px] font-mono uppercase tracking-[0.12em] mt-1 ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                  ISL Studio
                </div>
              </div>
            </button>
            <button onClick={() => setSidebarOpen(false)} className="lg:hidden p-1 rounded opacity-70 hover:opacity-100">
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Primary Navigation */}
          <nav className="space-y-1" aria-label="Primary navigation">
            <div className={`px-3 pb-1 text-[10px] font-mono uppercase tracking-[0.12em] ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              Workspace
            </div>

            <button onClick={() => { setActivePage('dashboard'); setSidebarOpen(false); }} className={navItemClass(activePage === 'dashboard')}>
              <span className="flex items-center gap-2.5">
                <LayoutDashboard className="w-4 h-4 shrink-0" style={{ color: activePage === 'dashboard' ? accent.hexPrimary : undefined }} />
                <span>Dashboard</span>
              </span>
            </button>

            <button onClick={() => { setActivePage('translate'); setSidebarOpen(false); }} className={navItemClass(activePage === 'translate')}>
              <span className="flex items-center gap-2.5">
                <Video className="w-4 h-4 shrink-0" style={{ color: activePage === 'translate' ? accent.hexPrimary : undefined }} />
                <span>Live Translate</span>
              </span>
              {cameraState === 'Connected' && <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />}
            </button>

            <button onClick={() => { setActivePage('practice'); setSidebarOpen(false); }} className={navItemClass(activePage === 'practice')}>
              <span className="flex items-center gap-2.5">
                <Target className="w-4 h-4 shrink-0" style={{ color: activePage === 'practice' ? accent.hexPrimary : undefined }} />
                <span>Practice Mode</span>
              </span>
            </button>

            {/* Reference Section with Combined Alphabets & Numbers Dropdown */}
            <div className={`px-3 pt-4 pb-1 text-[10px] font-mono uppercase tracking-[0.12em] ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              Sign Atlas
            </div>

            <div>
              <button
                onClick={() => setSignsDropdownOpen((o) => !o)}
                className={navItemClass(activePage === 'alphabet' || activePage === 'numbers')}
              >
                <span className="flex items-center gap-2.5">
                  <Type
                    className="w-4 h-4 shrink-0"
                    style={{ color: activePage === 'alphabet' || activePage === 'numbers' ? accent.hexPrimary : undefined }}
                  />
                  <span>Alphabets &amp; Numbers</span>
                </span>
                {signsDropdownOpen ? <ChevronDown className="w-3.5 h-3.5 opacity-60" /> : <ChevronRight className="w-3.5 h-3.5 opacity-60" />}
              </button>

              {signsDropdownOpen && (
                <div className={`ml-5 pl-3 mt-1 space-y-0.5 border-l ${activeTheme.borderHairline}`}>
                  <button
                    onClick={() => { setActivePage('alphabet'); setSidebarOpen(false); }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
                      activePage === 'alphabet' ? accentSoft + ' border' : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
                    }`}
                  >
                    <span>Alphabets</span>
                    <span className="font-mono text-[10px] opacity-70" style={{ fontFamily: "'JetBrains Mono', monospace" }}>A–Z</span>
                  </button>
                  <button
                    onClick={() => { setActivePage('numbers'); setSidebarOpen(false); }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
                      activePage === 'numbers' ? accentSoft + ' border' : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
                    }`}
                  >
                    <span>Numbers</span>
                    <span className="font-mono text-[10px] opacity-70" style={{ fontFamily: "'JetBrains Mono', monospace" }}>0–9</span>
                  </button>
                </div>
              )}
            </div>

            <button onClick={() => { setActivePage('gestures'); setSidebarOpen(false); }} className={navItemClass(activePage === 'gestures')}>
              <span className="flex items-center gap-2.5">
                <Sparkles className="w-4 h-4 shrink-0" style={{ color: activePage === 'gestures' ? accent.hexPrimary : undefined }} />
                <span>Gesture Library</span>
              </span>
            </button>

            <div className={`px-3 pt-4 pb-1 text-[10px] font-mono uppercase tracking-[0.12em] ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              Records &amp; System
            </div>

            <button onClick={() => { setActivePage('history'); setSidebarOpen(false); }} className={navItemClass(activePage === 'history')}>
              <span className="flex items-center gap-2.5">
                <History className="w-4 h-4 shrink-0" style={{ color: activePage === 'history' ? accent.hexPrimary : undefined }} />
                <span>Translation History</span>
              </span>
              <span className="font-mono text-[10px] opacity-60" style={{ fontFamily: "'JetBrains Mono', monospace" }}>{historyList.length}</span>
            </button>

            <button onClick={() => { setActivePage('settings'); setSidebarOpen(false); }} className={navItemClass(activePage === 'settings')}>
              <span className="flex items-center gap-2.5">
                <Settings className="w-4 h-4 shrink-0" style={{ color: activePage === 'settings' ? accent.hexPrimary : undefined }} />
                <span>Settings</span>
              </span>
            </button>

            <button onClick={() => { setActivePage('help'); setSidebarOpen(false); }} className={navItemClass(activePage === 'help')}>
              <span className="flex items-center gap-2.5">
                <HelpCircle className="w-4 h-4 shrink-0" style={{ color: activePage === 'help' ? accent.hexPrimary : undefined }} />
                <span>Help &amp; Support</span>
              </span>
            </button>
          </nav>
        </div>

        {/* Bottom Studio Theme Quick Strip & Profile */}
        <div className={`p-3.5 border-t ${activeTheme.borderHairline} space-y-3`}>
          <div>
            <div className={`flex items-center justify-between text-[10px] font-mono uppercase tracking-wider mb-1.5 ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              <span>Studio Theme</span>
              <span>{activeTheme.name.split(' ')[0]}</span>
            </div>
            <div className="grid grid-cols-5 gap-1.5">
              {Object.values(STUDIO_THEMES).map((t) => (
                <button
                  key={t.id}
                  onClick={() => setThemeId(t.id)}
                  title={t.name}
                  className="h-6 rounded-md border flex items-center justify-center transition-transform hover:scale-105"
                  style={{
                    backgroundColor: t.swatch[0],
                    borderColor: themeId === t.id ? accent.hexPrimary : 'rgba(128,128,128,0.28)',
                    boxShadow: themeId === t.id ? `0 0 0 1px ${accent.hexPrimary}` : 'none',
                  }}
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: t.swatch[2] }} />
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 pt-1">
            <div className="flex items-center gap-2.5 min-w-0">
              <div
                className="w-7 h-7 rounded-full flex items-center justify-center text-[11px] font-semibold text-white shrink-0"
                style={{ backgroundColor: accent.hexPrimary }}
              >
                AR
              </div>
              <div className="min-w-0">
                <div className="text-xs font-semibold truncate">Aarav Rao</div>
                <div className={`text-[10px] truncate ${activeTheme.textMuted}`}>Local Workspace</div>
              </div>
            </div>
            <button
              onClick={() => setShortcutsModalOpen(true)}
              className={`p-1.5 rounded-md border ${activeTheme.btnSecondary}`}
              title="Keyboard Shortcuts"
            >
              <Keyboard className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Minimalist Top Bar with Direct Quick-Access Controls */}
        <header className={`sticky top-0 z-30 h-14 border-b ${activeTheme.bgSidebar} px-4 lg:px-8 flex items-center justify-between gap-3`}>
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setSidebarOpen(true)}
              className={`lg:hidden p-1.5 rounded-lg border ${activeTheme.btnSecondary}`}
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <h1 className="text-[15px] font-semibold tracking-[-0.015em] truncate" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
              {currentMeta.title}
            </h1>
          </div>

          {/* Center Quick Jump / Command Bar */}
          <button
            onClick={() => { setCommandQuery(''); setCommandPaletteOpen(true); }}
            className={`hidden md:flex items-center justify-between gap-4 px-3 py-1.5 rounded-lg border text-xs w-64 lg:w-80 transition-colors ${activeTheme.bgInset} ${activeTheme.textMuted} hover:text-current`}
          >
            <span className="flex items-center gap-2 truncate">
              <Search className="w-3.5 h-3.5 opacity-60 shrink-0" />
              <span className="truncate">Jump to sign, action, or tool...</span>
            </span>
            <kbd className={`px-1.5 py-0.5 rounded text-[10px] font-mono border shrink-0 ${activeTheme.bgCard}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              Ctrl K
            </kbd>
          </button>

          {/* Right Header Quick Actions */}
          <div className="flex items-center gap-1.5 sm:gap-2 relative">
            <button
              onClick={openFullscreenStudio}
              className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors ${
                cameraState === 'Connected' ? accentSoft : activeTheme.btnSecondary
              }`}
              title="Open Fullscreen Camera Window (F)"
            >
              <span className={`w-1.5 h-1.5 rounded-full ${camDotColor}`} />
              <Maximize2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Fullscreen Cam</span>
            </button>

            <button
              onClick={() => setQuickRefOpen((o) => !o)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition-colors ${
                quickRefOpen ? accentSoft : activeTheme.btnSecondary
              }`}
              title="Open Quick Sign Reference without leaving this page"
            >
              <BookOpen className="w-3.5 h-3.5" />
              <span className="hidden xl:inline">Quick Signs</span>
            </button>

            {/* Studio Theme & Accent Popover */}
            <div className="relative">
              <button
                onClick={() => { setThemeMenuOpen((o) => !o); setNotificationsOpen(false); }}
                className={`p-1.5 rounded-lg border ${themeMenuOpen ? accentSoft : activeTheme.btnSecondary}`}
                title="Studio Themes & Accent Ink"
              >
                <Palette className="w-4 h-4" />
              </button>

              {themeMenuOpen && (
                <div className={`absolute right-0 mt-2 w-64 rounded-xl border p-3.5 shadow-2xl z-50 space-y-3.5 ${activeTheme.bgCard}`}>
                  <div>
                    <div className={`text-[10px] font-mono uppercase tracking-wider mb-2 ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                      Surface Theme
                    </div>
                    <div className="space-y-1">
                      {Object.values(STUDIO_THEMES).map((t) => (
                        <button
                          key={t.id}
                          onClick={() => setThemeId(t.id)}
                          className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-xs ${
                            themeId === t.id ? accentSoft + ' border' : activeTheme.hoverRow
                          }`}
                        >
                          <span className="flex items-center gap-2">
                            <span className="w-3.5 h-3.5 rounded-full border border-current/20" style={{ backgroundColor: t.swatch[0] }} />
                            <span>{t.name}</span>
                          </span>
                          {themeId === t.id && <Check className="w-3.5 h-3.5" />}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className={`pt-2.5 border-t ${activeTheme.borderHairline}`}>
                    <div className={`text-[10px] font-mono uppercase tracking-wider mb-2 ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                      Accent Ink
                    </div>
                    <div className="flex items-center gap-2">
                      {Object.values(ACCENT_INKS).map((a) => (
                        <button
                          key={a.id}
                          onClick={() => setAccentId(a.id)}
                          title={a.name}
                          className="w-6 h-6 rounded-full flex items-center justify-center transition-transform hover:scale-110"
                          style={{
                            backgroundColor: a.hexPrimary,
                            outline: accentId === a.id ? '2px solid currentColor' : 'none',
                            outlineOffset: '2px',
                          }}
                        />
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Notifications Popover */}
            <div className="relative">
              <button
                onClick={() => { setNotificationsOpen((o) => !o); setThemeMenuOpen(false); }}
                className={`p-1.5 rounded-lg border relative ${notificationsOpen ? accentSoft : activeTheme.btnSecondary}`}
                title="Notifications"
              >
                <Bell className="w-4 h-4" />
                {notifications.some((n) => !n.read) && (
                  <span className="absolute top-1 right-1 w-1.5 h-1.5 rounded-full" style={{ backgroundColor: accent.hexPrimary }} />
                )}
              </button>

              {notificationsOpen && (
                <div className={`absolute right-0 mt-2 w-72 rounded-xl border p-3 shadow-2xl z-50 ${activeTheme.bgCard}`}>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-semibold">Notifications</span>
                    <button
                      onClick={() => setNotifications((prev) => prev.map((n) => ({ ...n, read: true })))}
                      className={`text-[11px] hover:underline ${accentText}`}
                    >
                      Mark read
                    </button>
                  </div>
                  <div className={`divide-y ${activeTheme.divideHairline}`}>
                    {notifications.map((n) => (
                      <div key={n.id} className="py-2 text-xs">
                        <div className="font-medium">{n.title}</div>
                        <div className={`text-[10px] mt-0.5 ${activeTheme.textMuted}`}>{n.time}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 p-5 sm:p-7 lg:p-9 max-w-[1380px] w-full mx-auto">
          {renderPage()}
        </main>
      </div>

      {/* FULLSCREEN CAMERA WINDOW (User-Controlled Optical Studio Overlay) */}
      {isCameraFullscreen && (
        <div className="fixed inset-0 z-50 bg-[#060608] text-zinc-100 flex flex-col">
          {/* Top Control Bar */}
          <div className="px-4 sm:px-6 py-3 border-b border-white/[0.08] bg-black/75 backdrop-blur-md flex flex-wrap items-center justify-between gap-3 z-20">
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-2 mr-1">
                <HandSignLogo size={26} accentHex={accent.hexPrimary} darkMode={true} />
                <span className="text-xs font-semibold hidden sm:inline" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                  Fullscreen Studio
                </span>
              </div>

              {cameraState !== 'Connected' ? (
                <button onClick={() => startCamera()} className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold ${accent.solid}`}>
                  <Camera className="w-3.5 h-3.5" /> Start Camera
                </button>
              ) : (
                <button onClick={stopCamera} className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold">
                  <CameraOff className="w-3.5 h-3.5" /> Stop
                </button>
              )}

              <button
                onClick={switchCameraSource}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-white/10 bg-white/[0.05] hover:bg-white/[0.1] text-xs text-zinc-200"
                title="Switch between Real Webcam and Studio Simulator"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span className="hidden md:inline">{cameraSource === 'webcam' ? 'Webcam' : 'Simulator'}</span>
              </button>

              <button
                onClick={() => setSettings((s) => ({ ...s, showLandmarks: !s.showLandmarks }))}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs ${
                  settings.showLandmarks ? 'border-white/25 bg-white/15 text-white' : 'border-white/10 bg-white/[0.04] text-zinc-400'
                }`}
              >
                {settings.showLandmarks ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                <span className="hidden lg:inline">Landmarks</span>
              </button>

              <button
                onClick={() => setSettings((s) => ({ ...s, mirrorCamera: !s.mirrorCamera }))}
                className={`px-2.5 py-1.5 rounded-lg border text-xs ${
                  settings.mirrorCamera ? 'border-white/25 bg-white/15 text-white' : 'border-white/10 bg-white/[0.04] text-zinc-400'
                }`}
              >
                Mirror
              </button>

              <div className="inline-flex p-0.5 rounded-lg border border-white/10 bg-white/[0.04]">
                {['Alphabet', 'Numbers', 'Gestures'].map((mode) => (
                  <button
                    key={mode}
                    onClick={() => { setRecognitionMode(mode); setCurrentPrediction(null); }}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                      recognitionMode === mode ? accent.solid : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {mode}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex items-center gap-2">
              <span
                className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/[0.05] border border-white/10 text-[10px] font-mono text-zinc-300 tabular-nums"
                style={{ fontFamily: "'JetBrains Mono', monospace" }}
              >
                <span className={`w-1.5 h-1.5 rounded-full ${camDotColor}`} />
                {fps} FPS · {latencyMs}MS · {handState}
              </span>

              <button
                onClick={() => setQuickRefOpen((o) => !o)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-white/12 bg-white/[0.06] hover:bg-white/[0.12] text-xs font-medium text-zinc-100"
              >
                <BookOpen className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Quick Signs</span>
              </button>

              <button
                onClick={() => setIsCameraFullscreen(false)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-white/15 bg-white/10 hover:bg-white/20 text-xs font-semibold text-white"
                title="Exit Fullscreen (Esc)"
              >
                <Minimize2 className="w-3.5 h-3.5" />
                <span>Exit</span>
              </button>
            </div>
          </div>

          {/* Full-Bleed Optical Viewport */}
          <div
            className="flex-1 relative flex items-center justify-center overflow-hidden"
            style={{ backgroundImage: 'radial-gradient(rgba(255,255,255,0.06) 1px, transparent 1px)', backgroundSize: '22px 22px' }}
          >
            <video
              ref={fullscreenVideoRef}
              autoPlay
              playsInline
              muted
              className={`absolute inset-0 w-full h-full object-cover transition-transform ${settings.mirrorCamera ? '-scale-x-100' : ''} ${
                cameraSource === 'webcam' && cameraState === 'Connected' ? 'opacity-100' : 'opacity-0 pointer-events-none'
              }`}
            />

            {/* Corner Framing Guides */}
            <div className="pointer-events-none absolute inset-6 sm:inset-10">
              <div className="absolute top-0 left-0 w-7 h-7 border-t-2 border-l-2 border-white/20 rounded-tl-md" />
              <div className="absolute top-0 right-0 w-7 h-7 border-t-2 border-r-2 border-white/20 rounded-tr-md" />
              <div className="absolute bottom-0 left-0 w-7 h-7 border-b-2 border-l-2 border-white/20 rounded-bl-md" />
              <div className="absolute bottom-0 right-0 w-7 h-7 border-b-2 border-r-2 border-white/20 rounded-br-md" />
            </div>

            {cameraState === 'Not Connected' && (
              <div className="relative z-10 text-center px-6 py-8 rounded-2xl bg-black/65 border border-white/10 backdrop-blur-md max-w-sm">
                <CameraOff className="w-8 h-8 text-zinc-400 mx-auto mb-3" />
                <div className="text-sm font-semibold">Camera Standby</div>
                <p className="text-xs text-zinc-400 mt-1">Click Start Camera or press Space to begin live translation in fullscreen.</p>
                <button onClick={() => startCamera()} className={`mt-4 px-5 py-2.5 rounded-lg text-xs font-semibold ${accent.solid}`}>
                  Start Camera
                </button>
              </div>
            )}

            {cameraState === 'Initialising' && <RefreshCw className="w-7 h-7 text-zinc-300 animate-spin relative z-10" />}

            {cameraState === 'Connected' && handState === 'No Hand' && (
              <div className="relative z-10 text-center px-6 py-4 rounded-xl bg-black/65 border border-white/10 backdrop-blur-md">
                <Hand className="w-6 h-6 text-zinc-300 mx-auto mb-1.5" />
                <div className="text-xs font-semibold">Position Your Hand in Frame</div>
                <div className="text-[11px] text-zinc-400 mt-0.5">Or tap a quick test sign below</div>
              </div>
            )}

            {cameraState === 'Connected' && handState !== 'No Hand' && (
              <div className="relative z-10 scale-110 sm:scale-125">
                <SimulatedHandSkeleton
                  showLandmarks={settings.showLandmarks}
                  handCount={handState === 'Two Hands' ? 2 : 1}
                  trackingLost={handState === 'Tracking Lost'}
                  accentHex={accent.hexPrimary}
                />
              </div>
            )}

            {currentPrediction && handState !== 'No Hand' && (
              <div className="absolute top-5 right-5 z-20 flex items-center gap-3.5 px-4 py-3 rounded-2xl bg-black/80 border border-white/15 backdrop-blur-md shadow-2xl">
                <DotMatrixGlyphSVG char={currentPrediction.label} accentHex={accent.hexPrimary} size={36} />
                <div>
                  <div className="text-[10px] font-mono uppercase text-zinc-400" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                    {currentPrediction.category}
                  </div>
                  <div className="text-2xl font-bold leading-tight" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                    {currentPrediction.label}
                  </div>
                  <div className="text-[11px] font-mono text-emerald-400" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                    {currentPrediction.confidence}% CONF
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Bottom Floating Translation, Speech & Quick-Test Dock */}
          <div className="px-4 sm:px-6 py-3.5 border-t border-white/[0.08] bg-black/85 backdrop-blur-md z-20 space-y-3">
            <div className="flex flex-col lg:flex-row lg:items-center gap-3">
              <div className="flex-1 min-w-0 px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-400" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                    Live Translation
                  </div>
                  <div className="text-sm sm:text-base font-semibold truncate mt-0.5">
                    {fullComposedText || <span className="text-zinc-500 font-normal text-xs">Recognised signs appear here in real time...</span>}
                  </div>
                </div>
                <AudioWaveformDiagramSVG active={ttsStatus === 'playing'} accentHex={accent.hexPrimary} />
              </div>

              <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                <button onClick={commitWordAndSpace} className="px-3 py-2 rounded-lg border border-white/12 bg-white/[0.06] hover:bg-white/[0.12] text-xs font-medium">
                  Space
                </button>
                <button onClick={deleteLastChar} className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-white/12 bg-white/[0.06] hover:bg-white/[0.12] text-xs font-medium">
                  <Delete className="w-3.5 h-3.5" /> Del
                </button>
                <button onClick={handleUndo} disabled={undoStack.length === 0} className="p-2 rounded-lg border border-white/12 bg-white/[0.06] hover:bg-white/[0.12] disabled:opacity-35" title="Undo">
                  <Undo2 className="w-3.5 h-3.5" />
                </button>
                <button onClick={() => (ttsStatus === 'playing' ? stopSpeech() : speakText())} className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}>
                  {ttsStatus === 'playing' ? <Square className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
                  <span>{ttsStatus === 'playing' ? 'Stop' : 'Speak'}</span>
                </button>
                <button onClick={copyComposedText} className="p-2 rounded-lg border border-white/12 bg-white/[0.06] hover:bg-white/[0.12]" title="Copy Text">
                  <Copy className="w-3.5 h-3.5" />
                </button>
                <button onClick={() => saveSessionToHistory()} className="p-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 text-emerald-400 hover:bg-emerald-500/20" title="Save to History">
                  <Save className="w-3.5 h-3.5" />
                </button>
                <button onClick={clearSentence} className="p-2 rounded-lg border border-rose-500/30 bg-rose-500/10 text-rose-400 hover:bg-rose-500/20" title="Clear Sentence">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
              <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-500 shrink-0 mr-1" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                Quick Test:
              </span>
              <button onClick={simulateHelloSequence} className="shrink-0 px-2.5 py-1 rounded-md text-[11px] font-medium border border-indigo-400/30 bg-indigo-500/15 text-indigo-300 hover:bg-indigo-500/25">
                ▶ HELLO
              </button>
              {(recognitionMode === 'Alphabet'
                ? ['A', 'B', 'C', 'H', 'E', 'L', 'O', 'J', 'Z']
                : recognitionMode === 'Numbers'
                ? ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
                : ['Namaste / Hello', 'Thank You', 'Please', 'Water', 'Help', 'Yes', 'No']
              ).map((sign) => (
                <button
                  key={sign}
                  onClick={() => triggerSimulatedPrediction(sign, recognitionMode, 95)}
                  className="shrink-0 px-2.5 py-1 rounded-md text-[11px] font-mono border border-white/10 bg-white/[0.05] hover:bg-white/[0.12] text-zinc-200"
                  style={{ fontFamily: "'JetBrains Mono', monospace" }}
                >
                  {sign}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* QUICK SIGN REFERENCE SLIDE-OVER DRAWER */}
      {quickRefOpen && (
        <div className="fixed inset-0 z-[60] flex justify-end bg-black/45 backdrop-blur-[2px]" onClick={() => setQuickRefOpen(false)}>
          <div className={`w-full max-w-sm h-full border-l shadow-2xl flex flex-col ${activeTheme.bgCard}`} onClick={(e) => e.stopPropagation()}>
            <div className={`px-4 py-3.5 border-b ${activeTheme.borderHairline} flex items-center justify-between`}>
              <div>
                <h2 className="text-sm font-semibold">Quick Sign Reference</h2>
                <p className={`text-[11px] ${activeTheme.textMuted}`}>Look up or test signs without leaving your screen</p>
              </div>
              <button onClick={() => setQuickRefOpen(false)} className="p-1.5 rounded-lg opacity-70 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className={`p-3.5 border-b ${activeTheme.borderHairline} space-y-2.5`}>
              <div className={`grid grid-cols-3 p-0.5 rounded-lg border ${activeTheme.bgInset}`}>
                {['Alphabet', 'Numbers', 'Gestures'].map((tab) => (
                  <button
                    key={tab}
                    onClick={() => setQuickRefTab(tab)}
                    className={`py-1.5 rounded-md text-xs font-medium transition-colors ${quickRefTab === tab ? accent.solid : activeTheme.textMuted}`}
                  >
                    {tab}
                  </button>
                ))}
              </div>
              <div className="relative">
                <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 opacity-50" />
                <input
                  type="text"
                  value={quickRefSearch}
                  onChange={(e) => setQuickRefSearch(e.target.value)}
                  placeholder={`Search ${quickRefTab.toLowerCase()}...`}
                  className={`w-full pl-8 pr-3 py-1.5 rounded-lg border text-xs focus:outline-none ${activeTheme.bgInset}`}
                />
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-3.5 space-y-2.5">
              {quickRefTab === 'Alphabet' &&
                ALPHABET_DATA.filter(
                  (a) =>
                    a.letter.toLowerCase().includes(quickRefSearch.toLowerCase()) ||
                    a.tip.toLowerCase().includes(quickRefSearch.toLowerCase())
                ).map((item) => (
                  <div key={item.letter} className={`p-3 rounded-xl border ${activeTheme.bgInset} flex items-center gap-3`}>
                    <HandSchematicSVG fingers={item.fingers} curve={item.curve} dynamic={item.type === 'dynamic'} accentHex={accent.hexPrimary} size={46} />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-bold text-sm">
                          {item.letter} {item.type === 'dynamic' && <span className={`text-[10px] font-mono ${accentText}`}>(Dynamic)</span>}
                        </span>
                        <div className="flex items-center gap-1">
                          <button
                            onClick={() => { setRecognitionMode('Alphabet'); triggerSimulatedPrediction(item.letter, 'Alphabet', 95); }}
                            className={`px-2 py-0.5 rounded text-[10.5px] font-medium border ${activeTheme.btnSecondary}`}
                          >
                            Test
                          </button>
                          <button onClick={() => openPracticeWith('Alphabet', item.letter)} className={`px-2 py-0.5 rounded text-[10.5px] font-medium ${accent.solid}`}>
                            Practice
                          </button>
                        </div>
                      </div>
                      <p className={`text-[11px] mt-1 leading-snug ${activeTheme.textMuted}`}>{item.tip}</p>
                    </div>
                  </div>
                ))}

              {quickRefTab === 'Numbers' &&
                NUMBERS_DATA.filter(
                  (n) =>
                    n.num.includes(quickRefSearch) ||
                    n.name.toLowerCase().includes(quickRefSearch.toLowerCase())
                ).map((item) => (
                  <div key={item.num} className={`p-3 rounded-xl border ${activeTheme.bgInset} flex items-center gap-3`}>
                    <HandSchematicSVG fingers={item.fingers} curve={item.curve} accentHex={accent.hexPrimary} size={46} />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-bold text-sm">{item.num} · {item.name}</span>
                        <div className="flex items-center gap-1">
                          <button
                            onClick={() => { setRecognitionMode('Numbers'); triggerSimulatedPrediction(item.num, 'Numbers', 95); }}
                            className={`px-2 py-0.5 rounded text-[10.5px] font-medium border ${activeTheme.btnSecondary}`}
                          >
                            Test
                          </button>
                          <button onClick={() => openPracticeWith('Numbers', item.num)} className={`px-2 py-0.5 rounded text-[10.5px] font-medium ${accent.solid}`}>
                            Practice
                          </button>
                        </div>
                      </div>
                      <p className={`text-[11px] mt-1 leading-snug ${activeTheme.textMuted}`}>{item.desc}</p>
                    </div>
                  </div>
                ))}

              {quickRefTab === 'Gestures' &&
                GESTURES_DATA.filter(
                  (g) =>
                    g.name.toLowerCase().includes(quickRefSearch.toLowerCase()) ||
                    g.movement.toLowerCase().includes(quickRefSearch.toLowerCase())
                ).map((g) => (
                  <div key={g.id} className={`p-3 rounded-xl border ${activeTheme.bgInset} space-y-1.5`}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-xs">{g.name}</span>
                      <div className="flex items-center gap-1">
                        <button
                          onClick={() => { setRecognitionMode('Gestures'); triggerSimulatedPrediction(g.name, 'Gestures', 94); }}
                          className={`px-2 py-0.5 rounded text-[10.5px] font-medium border ${activeTheme.btnSecondary}`}
                        >
                          Test
                        </button>
                        <button onClick={() => openPracticeWith('Gestures', g.name)} className={`px-2 py-0.5 rounded text-[10.5px] font-medium ${accent.solid}`}>
                          Practice
                        </button>
                      </div>
                    </div>
                    <p className={`text-[11px] leading-snug ${activeTheme.textMuted}`}>{g.movement}</p>
                  </div>
                ))}
            </div>
          </div>
        </div>
      )}

      {/* QUICK COMMAND & JUMP PALETTE (Ctrl + K) */}
      {commandPaletteOpen && (
        <div className="fixed inset-0 z-[65] bg-black/60 backdrop-blur-sm flex items-start justify-center pt-[12vh] p-4" onClick={() => setCommandPaletteOpen(false)}>
          <div className={`w-full max-w-lg rounded-2xl border shadow-2xl overflow-hidden ${activeTheme.bgCard}`} onClick={(e) => e.stopPropagation()}>
            <div className={`px-4 py-3 border-b ${activeTheme.borderHairline} flex items-center gap-2.5`}>
              <Command className="w-4 h-4 opacity-60 shrink-0" />
              <input
                type="text"
                autoFocus
                value={commandQuery}
                onChange={(e) => setCommandQuery(e.target.value)}
                placeholder="Type an action, page, letter (A–Z), number, or gesture..."
                className="flex-1 bg-transparent text-sm focus:outline-none"
              />
              <kbd className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${activeTheme.bgInset}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                ESC
              </kbd>
            </div>

            <div className="max-h-80 overflow-y-auto p-2 space-y-1">
              {[
                { label: cameraState === 'Connected' ? 'Stop Camera' : 'Start Camera', tag: 'Action', run: () => (cameraState === 'Connected' ? stopCamera() : startCamera()) },
                { label: isCameraFullscreen ? 'Exit Fullscreen Camera' : 'Open Fullscreen Camera Window', tag: 'Action · F', run: () => openFullscreenStudio() },
                { label: 'Open Quick Sign Reference Drawer', tag: 'Tool', run: () => setQuickRefOpen(true) },
                { label: 'Analyze a Recorded Video Clip', tag: 'Practice', run: () => { setPracticeLaunchMode('video'); setActivePage('practice'); } },
                { label: 'Speak Current Translation', tag: 'Speech', run: () => speakText() },
                { label: 'Go to Live Translate Studio', tag: 'Page', run: () => setActivePage('translate') },
                { label: 'Go to Alphabets (A–Z)', tag: 'Page', run: () => setActivePage('alphabet') },
                { label: 'Go to Numbers (0–9)', tag: 'Page', run: () => setActivePage('numbers') },
                { label: 'Go to Gesture Library', tag: 'Page', run: () => setActivePage('gestures') },
                { label: 'Go to Translation History', tag: 'Page', run: () => setActivePage('history') },
                { label: 'Go to Settings & Studio Themes', tag: 'Page', run: () => setActivePage('settings') },
                ...ALPHABET_DATA.map((a) => ({ label: `Practice Letter ${a.letter} (${a.type})`, tag: 'Alphabet', run: () => openPracticeWith('Alphabet', a.letter) })),
                ...NUMBERS_DATA.map((n) => ({ label: `Practice Number ${n.num} (${n.name})`, tag: 'Numbers', run: () => openPracticeWith('Numbers', n.num) })),
                ...GESTURES_DATA.map((g) => ({ label: `Practice Gesture: ${g.name}`, tag: 'Gesture', run: () => openPracticeWith('Gestures', g.name) })),
              ]
                .filter((cmd) => cmd.label.toLowerCase().includes(commandQuery.toLowerCase()) || cmd.tag.toLowerCase().includes(commandQuery.toLowerCase()))
                .slice(0, 10)
                .map((cmd, idx) => (
                  <button
                    key={idx}
                    onClick={() => { setCommandPaletteOpen(false); cmd.run(); }}
                    className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-xs text-left transition-colors ${activeTheme.hoverRow}`}
                  >
                    <span className="font-medium">{cmd.label}</span>
                    <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${activeTheme.bgInset} ${activeTheme.textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                      {cmd.tag}
                    </span>
                  </button>
                ))}
            </div>
          </div>
        </div>
      )}

      {/* KEYBOARD SHORTCUTS MODAL */}
      {shortcutsModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4" onClick={() => setShortcutsModalOpen(false)}>
          <div className={`w-full max-w-md rounded-xl border p-5 shadow-2xl ${activeTheme.bgCard}`} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2">
                <Keyboard className="w-4 h-4 opacity-75" />
                <h2 className="text-sm font-semibold">Keyboard Shortcuts</h2>
              </div>
              <button onClick={() => setShortcutsModalOpen(false)} className="p-1 rounded-md opacity-70 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>
            <p className={`text-xs mb-4 ${activeTheme.textMuted}`}>Shortcuts pause automatically while editing text inputs.</p>
            <div className={`divide-y ${activeTheme.divideHairline} border rounded-lg ${activeTheme.borderHairline}`}>
              {[
                { key: 'Ctrl + K', desc: 'Open Quick Search & Actions' },
                { key: 'F', desc: 'Toggle Fullscreen Camera Window' },
                { key: 'Space', desc: 'Start / Stop camera in Translate or Fullscreen' },
                { key: 'Backspace', desc: 'Delete last character' },
                { key: 'Ctrl + Z', desc: 'Undo last text change' },
                { key: 'Ctrl + C', desc: 'Copy generated text' },
                { key: 'Esc', desc: 'Exit Fullscreen or close active dialog' },
              ].map((s) => (
                <div key={s.key} className="flex items-center justify-between px-3.5 py-2.5 text-xs">
                  <span>{s.desc}</span>
                  <kbd className={`px-2 py-0.5 rounded font-mono text-[11px] border ${activeTheme.bgInset}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                    {s.key}
                  </kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TOAST STACK */}
      <div className="fixed bottom-4 right-4 z-[70] space-y-2 max-w-xs w-full pointer-events-none">
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`pointer-events-auto rounded-xl border px-3.5 py-2.5 shadow-xl text-xs flex items-center gap-2.5 ${activeTheme.bgCard}`}
          >
            {t.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
            ) : t.type === 'warning' || t.type === 'error' ? (
              <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
            ) : (
              <Info className="w-4 h-4 shrink-0" style={{ color: accent.hexPrimary }} />
            )}
            <span className="leading-snug">{t.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ============================================================================
// 6. DASHBOARD SCREEN — ALL-IN-ONE LIVE CAMERA + BESPOKE DIAGRAMS
// ============================================================================

function DashboardScreen({
  darkMode, bgCard, bgInset, borderHairline, divideHairline, textMuted, btnSecondary, padCard,
  accent, accentText, accentSoft,
  totalTranslations, totalSignsRecognised, totalWordsFormed, practiceSessionsCount,
  masteredAlphabets, masteredNumbers, historyList,
  cameraState, cameraSource, handState, recognitionMode, setRecognitionMode,
  fps, latencyMs, showLandmarks, setShowLandmarks, mirrorCamera,
  startCamera, stopCamera, switchCameraSource, videoRef,
  currentPrediction, fullComposedText, triggerSimulatedPrediction, simulateHelloSequence,
  setHandState, setRecognitionState, setCurrentPrediction,
  commitWordAndSpace, deleteLastChar, copyComposedText, saveSessionToHistory,
  speakText, stopSpeech, ttsStatus, setIsCameraFullscreen, openFullscreenStudio,
  setQuickRefOpen, onOpenVideoPractice, onNavigate,
}) {
  const [activeFingerChain, setActiveFingerChain] = useState('all');
  const handCountNum = handState === 'Two Hands' ? 2 : handState === 'One Hand' ? 1 : 0;
  const activePipelineStage = cameraState !== 'Connected' ? 0 : handState === 'No Hand' ? 1 : currentPrediction ? 3 : 2;

  const dashQuickSigns =
    recognitionMode === 'Alphabet'
      ? ['A', 'B', 'H', 'O']
      : recognitionMode === 'Numbers'
      ? ['1', '2', '5', '9']
      : ['Namaste / Hello', 'Thank You', 'Please'];

  return (
    <div className="space-y-6">
      {/* Primary Hero: All-in-One Live Translate Camera */}
      <section className={`rounded-2xl border ${bgCard} overflow-hidden`}>
        <div className={`px-5 py-3.5 border-b ${borderHairline} flex flex-wrap items-center justify-between gap-3`}>
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2">
              <span className={`w-2 h-2 rounded-full ${cameraState === 'Connected' ? 'bg-emerald-500' : 'bg-zinc-500'}`} />
              <h2 className="text-sm font-semibold tracking-[-0.01em]" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                Live Translate Camera
              </h2>
            </div>

            <div className={`hidden sm:inline-flex p-0.5 rounded-lg border ${bgInset}`}>
              {['Alphabet', 'Numbers', 'Gestures'].map((mode) => (
                <button
                  key={mode}
                  onClick={() => { setRecognitionMode(mode); setCurrentPrediction(null); }}
                  className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors ${recognitionMode === mode ? accent.solid : textMuted}`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {cameraState !== 'Connected' ? (
              <button onClick={() => startCamera()} className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}>
                <Camera className="w-3.5 h-3.5" />
                <span>Start Camera</span>
              </button>
            ) : (
              <button onClick={stopCamera} className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold">
                <CameraOff className="w-3.5 h-3.5" />
                <span>Stop Camera</span>
              </button>
            )}

            <button
              onClick={() => setIsCameraFullscreen(true)}
              className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}
              title="Expand to Fullscreen Window (F)"
            >
              <Maximize2 className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Fullscreen</span>
            </button>

            <button onClick={switchCameraSource} className={`p-2 rounded-lg border ${btnSecondary}`} title="Switch camera source">
              <RefreshCw className="w-3.5 h-3.5" />
            </button>

            <button
              onClick={() => setShowLandmarks(!showLandmarks)}
              className={`p-2 rounded-lg border ${showLandmarks ? accentSoft : btnSecondary}`}
              title="Toggle hand landmarks"
            >
              {showLandmarks ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            </button>

            <button onClick={() => onNavigate('translate')} className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}>
              <span>Studio</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className={`grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x ${divideHairline}`}>
          {/* Optical Viewfinder */}
          <div className="lg:col-span-7 p-4 sm:p-5">
            <div
              className="relative rounded-xl overflow-hidden bg-[#070709] border border-white/[0.08] aspect-video flex items-center justify-center"
              style={{ backgroundImage: 'radial-gradient(rgba(255,255,255,0.06) 1px, transparent 1px)', backgroundSize: '18px 18px' }}
            >
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className={`absolute inset-0 w-full h-full object-cover ${mirrorCamera ? '-scale-x-100' : ''} ${
                  cameraSource === 'webcam' && cameraState === 'Connected' ? 'opacity-100' : 'opacity-0 pointer-events-none'
                }`}
              />

              <div
                className="absolute top-3 left-3 right-3 flex items-center justify-between gap-2 z-10 text-[10px] uppercase tracking-[0.08em]"
                style={{ fontFamily: "'JetBrains Mono', monospace" }}
              >
                <span className="px-2.5 py-1 rounded-md bg-black/65 border border-white/10 text-zinc-200 backdrop-blur-sm">
                  {cameraState} · {handState}
                </span>
                <span className="px-2.5 py-1 rounded-md bg-black/65 border border-white/10 text-zinc-300 backdrop-blur-sm tabular-nums">
                  {fps} FPS · {latencyMs}MS
                </span>
              </div>

              <button
                onClick={() => setIsCameraFullscreen(true)}
                className="absolute bottom-3 right-3 z-20 inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-black/70 hover:bg-black/90 border border-white/15 text-[11px] font-medium text-zinc-200 backdrop-blur-sm"
                title="Expand to Fullscreen Window (F)"
              >
                <Maximize2 className="w-3.5 h-3.5" />
                <span>Fullscreen</span>
              </button>

              {cameraState === 'Not Connected' && (
                <div className="relative z-10 text-center px-6">
                  <CameraOff className="w-6 h-6 text-zinc-500 mx-auto mb-2" />
                  <div className="text-zinc-200 font-medium text-xs">Camera Standby</div>
                  <p className="text-zinc-500 text-[11px] mt-1">Click Start Camera to begin live sign translation.</p>
                </div>
              )}

              {cameraState === 'Initialising' && <RefreshCw className="w-5 h-5 text-zinc-300 animate-spin relative z-10" />}

              {cameraState === 'Connected' && handState === 'No Hand' && (
                <div className="relative z-10 text-center px-5 py-3 rounded-lg bg-black/65 backdrop-blur-sm border border-white/10">
                  <Hand className="w-5 h-5 text-zinc-400 mx-auto mb-1" />
                  <div className="text-zinc-200 text-xs font-medium">Awaiting Hand</div>
                </div>
              )}

              {cameraState === 'Connected' && handState !== 'No Hand' && (
                <div className="relative z-10">
                  <SimulatedHandSkeleton
                    showLandmarks={showLandmarks}
                    handCount={handCountNum}
                    trackingLost={handState === 'Tracking Lost'}
                    accentHex={accent.hexPrimary}
                  />
                </div>
              )}
            </div>
          </div>

          {/* All-in-One Live Output, Direct Composer & Speech Controls */}
          <div className="lg:col-span-5 p-5 flex flex-col justify-between gap-4">
            <div className="space-y-3.5">
              <div className="flex items-center justify-between">
                <span className={`text-[10px] font-semibold uppercase tracking-[0.12em] ${textMuted}`}>Live Output · {recognitionMode}</span>
                <button onClick={() => setQuickRefOpen(true)} className={`text-[11px] font-medium hover:underline ${accentText}`}>
                  Quick Signs ↗
                </button>
              </div>

              {currentPrediction && handState !== 'No Hand' ? (
                <div className={`flex items-center gap-4 p-3.5 rounded-xl border ${bgInset}`}>
                  <div className={`px-2.5 py-2 rounded-lg border shrink-0 ${bgCard}`}>
                    <DotMatrixGlyphSVG char={currentPrediction.label} accentHex={accent.hexPrimary} size={36} />
                  </div>
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="text-xl font-bold leading-none truncate" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                      {currentPrediction.label}
                    </div>
                    <div className="text-[11px] font-mono text-emerald-500 tabular-nums" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                      {currentPrediction.confidence}% CONFIDENCE
                    </div>
                  </div>
                </div>
              ) : (
                <div className={`py-6 text-center rounded-xl border border-dashed ${borderHairline}`}>
                  <div className={`text-xs ${textMuted}`}>No active sign detected</div>
                </div>
              )}

              <div className={`p-3.5 rounded-xl border ${bgInset} space-y-2.5`}>
                <div className="flex items-center justify-between">
                  <span className={`text-[10px] uppercase tracking-[0.1em] font-medium ${textMuted}`}>Sentence</span>
                  <AudioWaveformDiagramSVG active={ttsStatus === 'playing'} accentHex={accent.hexPrimary} />
                </div>
                <div className="text-sm font-semibold min-h-[22px] truncate">
                  {fullComposedText || <span className={`font-normal text-xs ${textMuted}`}>Ready to compose...</span>}
                </div>
                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                  <button
                    onClick={() => (ttsStatus === 'playing' ? stopSpeech() : speakText())}
                    className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-[11px] font-semibold ${accent.solid}`}
                  >
                    {ttsStatus === 'playing' ? <Square className="w-3 h-3" /> : <Volume2 className="w-3 h-3" />}
                    <span>{ttsStatus === 'playing' ? 'Stop' : 'Speak'}</span>
                  </button>
                  <button onClick={commitWordAndSpace} className={`px-2 py-1.5 rounded-md border text-[11px] font-medium ${btnSecondary}`}>
                    Space
                  </button>
                  <button onClick={deleteLastChar} className={`px-2 py-1.5 rounded-md border text-[11px] font-medium ${btnSecondary}`}>
                    Del
                  </button>
                  <button onClick={copyComposedText} className={`p-1.5 rounded-md border ${btnSecondary}`} title="Copy">
                    <Copy className="w-3 h-3" />
                  </button>
                  <button onClick={() => saveSessionToHistory()} className={`p-1.5 rounded-md border text-emerald-500 ${btnSecondary}`} title="Save">
                    <Save className="w-3 h-3" />
                  </button>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button onClick={simulateHelloSequence} className={`px-2.5 py-1.5 rounded-md text-[11px] font-medium border ${accentSoft}`}>
                ▶ HELLO
              </button>
              {dashQuickSigns.map((ch) => (
                <button
                  key={ch}
                  onClick={() => triggerSimulatedPrediction(ch, recognitionMode, 94)}
                  className={`px-2.5 py-1.5 rounded-md text-[11px] font-mono border ${btnSecondary}`}
                  style={{ fontFamily: "'JetBrains Mono', monospace" }}
                >
                  {ch}
                </button>
              ))}
              <button
                onClick={() => {
                  setHandState('No Hand');
                  setRecognitionState(cameraState === 'Connected' ? 'Waiting' : 'Disconnected');
                  setCurrentPrediction(null);
                }}
                className={`ml-auto px-2 py-1.5 rounded-md text-[11px] ${textMuted} hover:text-current`}
              >
                Reset
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* One-Click Quick Access Dock */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {[
          { title: 'Fullscreen Camera', desc: 'Distraction-free signing', icon: Maximize2, onClick: openFullscreenStudio },
          { title: 'Quick Sign Guide', desc: 'Slide-over A–Z, 0–9 & gestures', icon: BookOpen, onClick: () => setQuickRefOpen(true) },
          { title: 'Analyze Video Clip', desc: 'Predict signs from recorded media', icon: Film, onClick: onOpenVideoPractice },
          { title: 'Practice Session', desc: 'Guided webcam sign drills', icon: Target, onClick: () => onNavigate('practice') },
        ].map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.title}
              onClick={item.onClick}
              className={`rounded-xl border ${bgCard} px-4 py-3.5 text-left flex items-center gap-3 transition-colors ${
                darkMode ? 'hover:border-white/20' : 'hover:border-stone-400'
              }`}
            >
              <div className={`w-9 h-9 rounded-lg border flex items-center justify-center shrink-0 ${bgInset}`}>
                <Icon className={`w-4 h-4 ${accentText}`} />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-semibold truncate">{item.title}</div>
                <div className={`text-[11px] truncate mt-0.5 ${textMuted}`}>{item.desc}</div>
              </div>
            </button>
          );
        })}
      </section>

      {/* Minimalist 4-Metric Strip */}
      <section className={`rounded-2xl border ${bgCard} grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x ${divideHairline}`}>
        {[
          { label: 'Total Translations', val: totalTranslations },
          { label: 'Signs Recognised', val: totalSignsRecognised },
          { label: 'Words Formed', val: totalWordsFormed },
          { label: 'Practice Sessions', val: practiceSessionsCount },
        ].map((m) => (
          <div key={m.label} className="px-5 py-4">
            <div className={`text-[11px] ${textMuted}`}>{m.label}</div>
            <div className="text-2xl font-bold mt-1 tabular-nums" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
              {m.val}
            </div>
          </div>
        ))}
      </section>

      {/* Live Pipeline Architecture Diagram */}
      <section className={`rounded-2xl border ${bgCard} ${padCard} space-y-3`}>
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-[0.08em]">Recognition Pipeline</h3>
            <p className={`text-[11px] mt-0.5 ${textMuted}`}>Illuminates dynamically as frames move from capture to speech output (simulated CV)</p>
          </div>
          <span className={`text-[10px] font-mono ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
            FIG.01
          </span>
        </div>
        <PipelineDiagramSVG activeStage={activePipelineStage} accentHex={accent.hexPrimary} />
      </section>

      {/* Blueprint + Specimen Atlas + Recent Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Interactive 21-Point Hand Topology */}
        <section className={`lg:col-span-5 rounded-2xl border ${bgCard} ${padCard} space-y-3`}>
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-[0.08em]">21-Point Hand Topology</h3>
              <p className={`text-[11px] mt-0.5 ${textMuted}`}>Select a finger chain to inspect tracked joints</p>
            </div>
            <span className={`text-[10px] font-mono ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              FIG.02
            </span>
          </div>
          <HandTopologyDiagramSVG
            activeChain={activeFingerChain}
            onSelectChain={setActiveFingerChain}
            accentHex={accent.hexPrimary}
          />
        </section>

        {/* Dot-Matrix Mastery Atlas & Recent Sessions */}
        <div className="lg:col-span-7 space-y-5">
          <section className={`rounded-2xl border ${bgCard} ${padCard} space-y-3`}>
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-[0.08em]">Sign Mastery Atlas</h3>
                <p className={`text-[11px] mt-0.5 ${textMuted}`}>
                  {masteredAlphabets.length}/26 letters · {masteredNumbers.length}/10 numbers (dashed = dynamic motion)
                </p>
              </div>
              <button onClick={() => onNavigate('alphabet')} className={`text-xs font-medium hover:underline ${accentText}`}>
                Explore ↗
              </button>
            </div>
            <DotMatrixAtlasSVG
              masteredAlphabets={masteredAlphabets}
              masteredNumbers={masteredNumbers}
              accentHex={accent.hexPrimary}
              onJump={onNavigate}
            />
          </section>

          <section className={`rounded-2xl border ${bgCard} ${padCard} space-y-3`}>
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-[0.08em]">Recent Activity</h3>
              <button onClick={() => onNavigate('history')} className={`text-xs font-medium hover:underline ${accentText}`}>
                View all
              </button>
            </div>
            {historyList.length === 0 ? (
              <div className={`py-6 text-center rounded-xl border border-dashed ${borderHairline}`}>
                <p className={`text-xs ${textMuted}`}>No saved translations yet. Compose a sign above and click Save.</p>
              </div>
            ) : (
              <div className={`divide-y ${divideHairline}`}>
                {historyList.slice(0, 4).map((item) => (
                  <div key={item.id} className="py-2.5 flex items-center justify-between gap-3">
                    <div className="min-w-0">
                      <div className="text-xs font-semibold truncate">{item.text}</div>
                      <div className={`text-[11px] flex items-center gap-2 mt-0.5 ${textMuted}`}>
                        <span>{item.date}</span>
                        <span>·</span>
                        <span>{item.signsCount} signs</span>
                        <span>·</span>
                        <span>{item.source || 'Live Studio'}</span>
                      </div>
                    </div>
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-mono border shrink-0 ${bgInset} ${textMuted}`}
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {item.mode}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// 7. LIVE TRANSLATE SCREEN (PRIMARY TWO-COLUMN STUDIO)
// ============================================================================

function LiveTranslateScreen({
  darkMode, bgCard, bgInset, borderHairline, divideHairline, textMuted, btnSecondary, padCard,
  accent, accentText, accentSoft,
  cameraState, cameraSource, handState, setHandState, recognitionState, setRecognitionState,
  recognitionMode, setRecognitionMode, fps, latencyMs,
  showLandmarks, setShowLandmarks, showConfidence, mirrorCamera, setMirrorCamera,
  setIsCameraFullscreen, setQuickRefOpen,
  startCamera, stopCamera, switchCameraSource, cameraSettingsOpen, setCameraSettingsOpen, videoRef,
  currentPrediction, setCurrentPrediction, currentWordLetters, sentence, setSentence, setCurrentWordLetters,
  fullComposedText, isManualEdit, setIsManualEdit,
  commitWordAndSpace, deleteLastChar, clearWord, clearSentence, handleUndo, undoCount,
  copyComposedText, downloadComposedText, saveSessionToHistory, recentTimeline,
  triggerSimulatedPrediction, simulateHelloSequence, setCameraState,
  settings, setSettings, voices, selectedVoiceURI, setSelectedVoiceURI,
  ttsStatus, speakText, pauseResumeSpeech, stopSpeech,
}) {
  const [showSimTools, setShowSimTools] = useState(false);
  const [showAudioConfig, setShowAudioConfig] = useState(false);

  const handCountNum = handState === 'Two Hands' ? 2 : handState === 'One Hand' ? 1 : 0;

  const quickSigns =
    recognitionMode === 'Alphabet'
      ? ['A', 'B', 'C', 'D', 'E', 'H', 'I', 'J', 'L', 'O', 'Z']
      : recognitionMode === 'Numbers'
      ? ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
      : ['Namaste / Hello', 'Thank You', 'Please', 'Water', 'Help', 'Yes', 'No', 'Sorry'];

  const statusTone =
    recognitionState === 'Hand Detected'
      ? 'text-emerald-500 border-emerald-500/30 bg-emerald-500/10'
      : recognitionState === 'Uncertain Gesture' || recognitionState === 'Unsupported Gesture'
      ? 'text-amber-500 border-amber-500/30 bg-amber-500/10'
      : recognitionState === 'Recognising' || recognitionState === 'Waiting'
      ? `${accentSoft}`
      : `${textMuted} ${bgInset}`;

  return (
    <div className="space-y-5">
      {/* Top Mode & Quick Utility Ribbon */}
      <div className={`rounded-2xl border ${bgCard} px-4 py-3 flex flex-wrap items-center justify-between gap-3`}>
        <div className="flex flex-wrap items-center gap-2">
          <div className={`inline-flex p-0.5 rounded-lg border ${bgInset}`}>
            {['Alphabet', 'Numbers', 'Gestures'].map((mode) => (
              <button
                key={mode}
                onClick={() => {
                  setRecognitionMode(mode);
                  setCurrentPrediction(null);
                }}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                  recognitionMode === mode ? accent.solid : textMuted
                }`}
              >
                {mode}
              </button>
            ))}
          </div>

          <span
            className={`px-2.5 py-1 rounded-md text-[10px] font-mono uppercase border ${statusTone}`}
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {recognitionState}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setQuickRefOpen(true)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium ${btnSecondary}`}
          >
            <BookOpen className="w-3.5 h-3.5" />
            <span>Quick Signs</span>
          </button>
          <button
            onClick={() => setIsCameraFullscreen(true)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium ${btnSecondary}`}
            title="Expand Camera Window (F)"
          >
            <Maximize2 className="w-3.5 h-3.5" />
            <span>Fullscreen</span>
          </button>
        </div>
      </div>

      {/* Main Two-Column Translation Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* LEFT COLUMN — OPTICAL CAMERA WORKSPACE */}
        <section className={`xl:col-span-7 rounded-2xl border ${bgCard} overflow-hidden`}>
          {/* Camera Controls Toolbar */}
          <div className={`px-4 py-3 border-b ${borderHairline} flex flex-wrap items-center justify-between gap-2`}>
            <div className="flex flex-wrap items-center gap-1.5">
              {cameraState !== 'Connected' ? (
                <button
                  onClick={() => startCamera()}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>Start Camera</span>
                </button>
              ) : (
                <button
                  onClick={stopCamera}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold"
                >
                  <CameraOff className="w-3.5 h-3.5" />
                  <span>Stop Camera</span>
                </button>
              )}

              <button
                onClick={switchCameraSource}
                className={`inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}
                title="Switch between Browser Webcam and Studio Simulator"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">{cameraSource === 'webcam' ? 'Webcam' : 'Simulator'}</span>
              </button>

              <button
                onClick={() => setShowLandmarks(!showLandmarks)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg border text-xs font-medium ${
                  showLandmarks ? accentSoft : btnSecondary
                }`}
              >
                {showLandmarks ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                <span className="hidden sm:inline">Landmarks</span>
              </button>

              <button
                onClick={() => setMirrorCamera(!mirrorCamera)}
                className={`px-2.5 py-2 rounded-lg border text-xs font-medium ${mirrorCamera ? accentSoft : btnSecondary}`}
              >
                Mirror
              </button>
            </div>

            <button
              onClick={() => setCameraSettingsOpen(!cameraSettingsOpen)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg border text-xs font-medium ${
                cameraSettingsOpen ? accentSoft : btnSecondary
              }`}
            >
              <Sliders className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Camera Settings</span>
            </button>
          </div>

          {/* Inline Camera Settings Drawer */}
          {cameraSettingsOpen && (
            <div className={`px-4 py-3 border-b ${borderHairline} ${bgInset} grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs`}>
              <div>
                <label className={`block text-[10px] font-mono uppercase mb-1 ${textMuted}`}>Resolution</label>
                <select
                  value={settings.resolution}
                  onChange={(e) => setSettings((s) => ({ ...s, resolution: e.target.value }))}
                  className={`w-full px-2.5 py-1.5 rounded-lg border text-xs ${bgCard}`}
                >
                  <option>640x480 (SD)</option>
                  <option>1280x720 (HD)</option>
                  <option>1920x1080 (Full HD)</option>
                </select>
              </div>
              <div>
                <label className={`block text-[10px] font-mono uppercase mb-1 ${textMuted}`}>Target FPS</label>
                <select
                  value={settings.targetFps}
                  onChange={(e) => setSettings((s) => ({ ...s, targetFps: Number(e.target.value) }))}
                  className={`w-full px-2.5 py-1.5 rounded-lg border text-xs ${bgCard}`}
                >
                  <option value={24}>24 FPS</option>
                  <option value={30}>30 FPS</option>
                  <option value={60}>60 FPS</option>
                </select>
              </div>
              <div>
                <label className={`block text-[10px] font-mono uppercase mb-1 ${textMuted}`}>
                  Sensitivity ({settings.sensitivity}%)
                </label>
                <input
                  type="range"
                  min={40}
                  max={95}
                  value={settings.sensitivity}
                  onChange={(e) => setSettings((s) => ({ ...s, sensitivity: Number(e.target.value) }))}
                  className="w-full accent-indigo-500 mt-1.5"
                />
              </div>
            </div>
          )}

          {/* Viewfinder Viewport */}
          <div className="p-4">
            <div
              className="relative rounded-xl overflow-hidden bg-[#070709] border border-white/[0.08] aspect-video flex items-center justify-center"
              style={{
                backgroundImage: 'radial-gradient(rgba(255,255,255,0.06) 1px, transparent 1px)',
                backgroundSize: '18px 18px',
              }}
            >
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className={`absolute inset-0 w-full h-full object-cover ${mirrorCamera ? '-scale-x-100' : ''} ${
                  cameraSource === 'webcam' && cameraState === 'Connected' ? 'opacity-100' : 'opacity-0 pointer-events-none'
                }`}
              />

              {/* Corner Framing Reticles */}
              <div className="pointer-events-none absolute inset-4">
                <div className="absolute top-0 left-0 w-5 h-5 border-t border-l border-white/25 rounded-tl" />
                <div className="absolute top-0 right-0 w-5 h-5 border-t border-r border-white/25 rounded-tr" />
                <div className="absolute bottom-0 left-0 w-5 h-5 border-b border-l border-white/25 rounded-bl" />
                <div className="absolute bottom-0 right-0 w-5 h-5 border-b border-r border-white/25 rounded-br" />
              </div>

              {/* Top Telemetry HUD */}
              <div
                className="absolute top-3 left-3 right-3 flex items-center justify-between gap-2 z-10 text-[10px] uppercase tracking-[0.08em]"
                style={{ fontFamily: "'JetBrains Mono', monospace" }}
              >
                <span className="px-2.5 py-1 rounded-md bg-black/70 border border-white/10 text-zinc-200 backdrop-blur-sm">
                  {cameraState} · {handState}
                </span>
                <span className="px-2.5 py-1 rounded-md bg-black/70 border border-white/10 text-zinc-300 backdrop-blur-sm tabular-nums">
                  {fps} FPS · {latencyMs}MS · HANDS: {handCountNum}
                </span>
              </div>

              {/* Camera States */}
              {cameraState === 'Not Connected' && (
                <div className="relative z-10 text-center px-6 max-w-xs">
                  <CameraOff className="w-7 h-7 text-zinc-500 mx-auto mb-2.5" />
                  <div className="text-sm font-semibold text-zinc-200">Camera Disconnected</div>
                  <p className="text-xs text-zinc-500 mt-1">Start camera or press Space to activate the optical frame.</p>
                </div>
              )}

              {cameraState === 'Initialising' && (
                <div className="relative z-10 text-center">
                  <RefreshCw className="w-6 h-6 text-zinc-300 animate-spin mx-auto mb-2" />
                  <div className="text-xs text-zinc-300">Initialising optics...</div>
                </div>
              )}

              {(cameraState === 'Permission Denied' || cameraState === 'Error') && (
                <div className="relative z-10 text-center px-6 py-4 rounded-xl bg-black/75 border border-rose-500/30 max-w-xs">
                  <AlertTriangle className="w-6 h-6 text-rose-400 mx-auto mb-2" />
                  <div className="text-xs font-semibold text-rose-300">{cameraState}</div>
                  <p className="text-[11px] text-zinc-400 mt-1">
                    Allow browser camera permissions or switch to the Studio Simulator.
                  </p>
                  <button
                    onClick={() => {
                      setCameraSource('simulated');
                      startCamera('simulated');
                    }}
                    className={`mt-3 px-3 py-1.5 rounded-lg text-[11px] font-semibold ${accent.solid}`}
                  >
                    Use Studio Simulator
                  </button>
                </div>
              )}

              {cameraState === 'Connected' && handState === 'No Hand' && (
                <div className="relative z-10 text-center px-5 py-3.5 rounded-xl bg-black/65 border border-white/10 backdrop-blur-sm">
                  <Hand className="w-6 h-6 text-zinc-300 mx-auto mb-1.5" />
                  <div className="text-xs font-semibold text-zinc-100">No Hand Detected</div>
                  <div className="text-[11px] text-zinc-400 mt-0.5">
                    Show your hand clearly or tap a test sign below.
                  </div>
                </div>
              )}

              {cameraState === 'Connected' && handState !== 'No Hand' && (
                <div className="relative z-10">
                  <SimulatedHandSkeleton
                    showLandmarks={showLandmarks}
                    handCount={handCountNum}
                    trackingLost={handState === 'Tracking Lost'}
                    accentHex={accent.hexPrimary}
                  />
                </div>
              )}

              <div className="absolute bottom-3 left-3 z-10 px-2.5 py-1 rounded bg-black/65 border border-white/10 text-[10px] font-mono text-zinc-400">
                Simulated CV Overlay · Real WebRTC Preview Supported
              </div>
            </div>

            {/* Quick Test Trigger Strip & Collapsible State Simulator */}
            <div className="mt-3.5 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className={`text-[10px] font-mono uppercase tracking-wider ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                  Simulated Recognition Triggers ({recognitionMode})
                </span>
                <button
                  onClick={() => setShowSimTools((s) => !s)}
                  className={`text-[11px] font-medium hover:underline ${accentText}`}
                >
                  {showSimTools ? 'Hide State Controls' : 'Test Edge States'}
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={simulateHelloSequence}
                  className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border ${accentSoft}`}
                >
                  ▶ H→E→L→L→O
                </button>
                {quickSigns.map((sign) => (
                  <button
                    key={sign}
                    onClick={() => triggerSimulatedPrediction(sign, recognitionMode, 94)}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-mono border ${btnSecondary}`}
                    style={{ fontFamily: "'JetBrains Mono', monospace" }}
                  >
                    {sign}
                  </button>
                ))}
              </div>

              {showSimTools && (
                <div className={`p-3 rounded-xl border ${bgInset} flex flex-wrap items-center gap-1.5`}>
                  <span className={`text-[10px] font-mono uppercase mr-1 ${textMuted}`}>Simulate State:</span>
                  {[
                    {
                      label: 'No Hand',
                      run: () => {
                        setHandState('No Hand');
                        setRecognitionState(cameraState === 'Connected' ? 'Waiting' : 'Disconnected');
                        setCurrentPrediction(null);
                      },
                    },
                    {
                      label: 'Tracking Lost',
                      run: () => {
                        setCameraState('Connected');
                        setHandState('Tracking Lost');
                        setRecognitionState('Uncertain Gesture');
                        setCurrentPrediction(null);
                      },
                    },
                    {
                      label: 'Uncertain',
                      run: () => {
                        setCameraState('Connected');
                        setHandState('One Hand');
                        setRecognitionState('Uncertain Gesture');
                        setCurrentPrediction({ label: '?', category: recognitionMode, confidence: 46, time: 'Now' });
                      },
                    },
                    {
                      label: 'Unsupported',
                      run: () => {
                        setCameraState('Connected');
                        setHandState('One Hand');
                        setRecognitionState('Unsupported Gesture');
                        setCurrentPrediction(null);
                      },
                    },
                    {
                      label: 'Two Hands',
                      run: () => triggerSimulatedPrediction('Namaste / Hello', 'Gestures', 95),
                    },
                    {
                      label: 'Permission Denied',
                      run: () => {
                        setCameraState('Permission Denied');
                        setHandState('No Hand');
                        setRecognitionState('Disconnected');
                        setCurrentPrediction(null);
                      },
                    },
                  ].map((st) => (
                    <button
                      key={st.label}
                      onClick={st.run}
                      className={`px-2.5 py-1 rounded-md text-[11px] border ${btnSecondary}`}
                    >
                      {st.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN — PREDICTION, WORD/SENTENCE BUILDER & TEXT-TO-SPEECH */}
        <section className="xl:col-span-5 space-y-5">
          {/* Current Prediction Specimen Card */}
          <div className={`rounded-2xl border ${bgCard} ${padCard} space-y-4`}>
            <div className="flex items-center justify-between">
              <span className={`text-[10px] font-mono uppercase tracking-[0.12em] ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                Current Prediction
              </span>
              <span className={`text-[11px] ${textMuted}`}>{recognitionMode} Mode</span>
            </div>

            {currentPrediction && handState !== 'No Hand' ? (
              <div className="space-y-3.5">
                <div className="flex items-center gap-4">
                  <div className={`p-3 rounded-xl border shrink-0 ${bgInset}`}>
                    <DotMatrixGlyphSVG char={currentPrediction.label} accentHex={accent.hexPrimary} size={46} />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="text-4xl font-bold tracking-tight truncate" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                      {currentPrediction.label}
                    </div>
                    <div className={`text-xs mt-1 flex items-center gap-2 ${textMuted}`}>
                      <span>{currentPrediction.category}</span>
                      <span>·</span>
                      <span>{recognitionState}</span>
                    </div>
                  </div>
                </div>
                {showConfidence && (
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] font-mono" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                      <span className={textMuted}>ESTIMATED CONFIDENCE</span>
                      <span className={currentPrediction.confidence >= 70 ? 'text-emerald-500' : 'text-amber-500'}>
                        {currentPrediction.confidence}%
                      </span>
                    </div>
                    <ConfidenceDotMeterSVG value={currentPrediction.confidence} accentHex={accent.hexPrimary} />
                  </div>
                )}
              </div>
            ) : (
              <div className={`py-8 text-center rounded-xl border border-dashed ${borderHairline}`}>
                <Hand className={`w-6 h-6 mx-auto mb-2 opacity-40 ${textMuted}`} />
                <div className="text-xs font-medium">Awaiting Hand Sign</div>
                <p className={`text-[11px] mt-1 ${textMuted}`}>
                  Predictions appear only when a hand is actively detected in frame.
                </p>
              </div>
            )}
          </div>

          {/* Word & Sentence Builder + Text-to-Speech Studio */}
          <div className={`rounded-2xl border ${bgCard} ${padCard} space-y-4`}>
            <div className="flex items-center justify-between">
              <span className={`text-[10px] font-mono uppercase tracking-[0.12em] ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                Word &amp; Sentence Builder
              </span>
              <button
                onClick={() => setIsManualEdit((m) => !m)}
                className={`inline-flex items-center gap-1 text-[11px] font-medium ${accentText}`}
              >
                <Edit3 className="w-3 h-3" />
                <span>{isManualEdit ? 'Done Editing' : 'Manual Edit'}</span>
              </button>
            </div>

            {/* Active Letter Chain */}
            <div className={`p-3 rounded-xl border ${bgInset} space-y-2`}>
              <div className="flex items-center justify-between text-[10px] font-mono uppercase" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                <span className={textMuted}>Current Word Buffer</span>
                <span className={accentText}>{currentWordLetters.join('') || '—'}</span>
              </div>
              {currentWordLetters.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1">
                  {currentWordLetters.map((ch, idx) => (
                    <React.Fragment key={idx}>
                      <span className={`px-2 py-0.5 rounded border text-xs font-mono font-semibold ${bgCard}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                        {ch}
                      </span>
                      {idx < currentWordLetters.length - 1 && <span className={`text-[10px] ${textMuted}`}>→</span>}
                    </React.Fragment>
                  ))}
                </div>
              ) : (
                <div className={`text-[11px] ${textMuted}`}>Letters combine automatically (e.g., H → E → L → L → O)</div>
              )}
            </div>

            {/* Generated Sentence Box */}
            {isManualEdit ? (
              <textarea
                rows={3}
                value={fullComposedText}
                onChange={(e) => {
                  setSentence(e.target.value);
                  setCurrentWordLetters([]);
                }}
                placeholder="Type or edit translated text..."
                className={`w-full rounded-xl border p-3 text-sm focus:outline-none ${bgInset}`}
              />
            ) : (
              <div className={`min-h-[76px] rounded-xl border p-3.5 text-sm font-medium leading-relaxed ${bgInset}`}>
                {fullComposedText || <span className={`font-normal text-xs ${textMuted}`}>Your translated sentence will build here...</span>}
              </div>
            )}

            {/* Editing Actions */}
            <div className="flex flex-wrap items-center gap-1.5">
              <button onClick={commitWordAndSpace} className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium ${btnSecondary}`}>
                Add Space
              </button>
              <button onClick={deleteLastChar} className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-medium ${btnSecondary}`}>
                <Delete className="w-3.5 h-3.5" /> Delete
              </button>
              <button onClick={clearWord} className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium ${btnSecondary}`}>
                Clear Word
              </button>
              <button onClick={clearSentence} className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium ${btnSecondary}`}>
                Clear All
              </button>
              <button
                onClick={handleUndo}
                disabled={undoCount === 0}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-medium disabled:opacity-40 ${btnSecondary}`}
              >
                <Undo2 className="w-3.5 h-3.5" /> Undo
              </button>
            </div>

            {/* Speech & Export Bar */}
            <div className={`pt-3 border-t ${borderHairline} space-y-3`}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={() => speakText()}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
                  >
                    <Volume2 className="w-3.5 h-3.5" />
                    <span>Speak</span>
                  </button>
                  {ttsStatus !== 'idle' && (
                    <>
                      <button onClick={pauseResumeSpeech} className={`p-2 rounded-lg border ${btnSecondary}`} title="Pause / Resume">
                        {ttsStatus === 'playing' ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                      </button>
                      <button onClick={stopSpeech} className={`p-2 rounded-lg border ${btnSecondary}`} title="Stop Speech">
                        <Square className="w-3.5 h-3.5" />
                      </button>
                    </>
                  )}
                  <div className="pl-1">
                    <AudioWaveformDiagramSVG active={ttsStatus === 'playing'} accentHex={accent.hexPrimary} />
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  <button onClick={copyComposedText} className={`p-2 rounded-lg border ${btnSecondary}`} title="Copy Text">
                    <Copy className="w-3.5 h-3.5" />
                  </button>
                  <button onClick={downloadComposedText} className={`p-2 rounded-lg border ${btnSecondary}`} title="Download .txt">
                    <Download className="w-3.5 h-3.5" />
                  </button>
                  <button
                    onClick={() => saveSessionToHistory()}
                    className={`inline-flex items-center gap-1 px-2.5 py-2 rounded-lg border text-xs font-medium text-emerald-500 ${btnSecondary}`}
                  >
                    <Save className="w-3.5 h-3.5" /> Save
                  </button>
                  <button
                    onClick={() => setShowAudioConfig((a) => !a)}
                    className={`p-2 rounded-lg border ${showAudioConfig ? accentSoft : btnSecondary}`}
                    title="Voice & Speech Options"
                  >
                    <Sliders className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {showAudioConfig && (
                <div className={`p-3 rounded-xl border ${bgInset} grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs`}>
                  <div>
                    <label className={`block text-[10px] font-mono uppercase mb-1 ${textMuted}`}>Language</label>
                    <select
                      value={settings.speechLang}
                      onChange={(e) => setSettings((s) => ({ ...s, speechLang: e.target.value }))}
                      className={`w-full px-2.5 py-1.5 rounded-lg border text-xs ${bgCard}`}
                    >
                      <option value="en-IN">English (India)</option>
                      <option value="hi-IN">Hindi (India)</option>
                      <option value="en-US">English (US)</option>
                      <option value="en-GB">English (UK)</option>
                    </select>
                  </div>
                  <div>
                    <label className={`block text-[10px] font-mono uppercase mb-1 ${textMuted}`}>Voice</label>
                    <select
                      value={selectedVoiceURI}
                      onChange={(e) => setSelectedVoiceURI(e.target.value)}
                      className={`w-full px-2.5 py-1.5 rounded-lg border text-xs ${bgCard}`}
                    >
                      {voices.length === 0 && <option value="">System Default Voice</option>}
                      {voices.slice(0, 20).map((v) => (
                        <option key={v.voiceURI} value={v.voiceURI}>
                          {v.name} ({v.lang})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className={`block text-[10px] font-mono uppercase mb-1 ${textMuted}`}>
                      Speed ({settings.speechRate.toFixed(1)}×)
                    </label>
                    <input
                      type="range"
                      min={0.6}
                      max={1.6}
                      step={0.1}
                      value={settings.speechRate}
                      onChange={(e) => setSettings((s) => ({ ...s, speechRate: Number(e.target.value) }))}
                      className="w-full accent-indigo-500"
                    />
                  </div>
                  <label className="flex items-center justify-between pt-3 cursor-pointer">
                    <span className="text-xs">Auto-speak recognised signs</span>
                    <input
                      type="checkbox"
                      checked={settings.autoSpeak}
                      onChange={(e) => setSettings((s) => ({ ...s, autoSpeak: e.target.checked }))}
                      className="accent-indigo-500"
                    />
                  </label>
                </div>
              )}
            </div>
          </div>

          {/* Recent Recognition Timeline */}
          <div className={`rounded-2xl border ${bgCard} ${padCard} space-y-2.5`}>
            <div className="flex items-center justify-between">
              <span className={`text-[10px] font-mono uppercase tracking-[0.12em] ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                Recent Timeline
              </span>
              <span className={`text-[10px] font-mono ${textMuted}`}>{recentTimeline.length} events</span>
            </div>
            {recentTimeline.length === 0 ? (
              <div className={`text-xs py-3 ${textMuted}`}>No recent events in this session yet.</div>
            ) : (
              <div className="flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
                {recentTimeline.map((item, idx) => (
                  <div
                    key={idx}
                    className={`px-2.5 py-1 rounded-lg border text-xs flex items-center gap-2 ${bgInset}`}
                  >
                    <span className="font-semibold">{item.label}</span>
                    <span className={`text-[10px] font-mono ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                      {item.confidence}% · {item.time}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

// ============================================================================
// 8. ALPHABET RECOGNITION SCREEN (A–Z)
// ============================================================================

function AlphabetScreen({
  bgCard, bgInset, borderHairline, textMuted, btnSecondary, padCard,
  accent, accentText, accentSoft, mastered, onToggleMastered, onPractice,
}) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState('All');
  const [selected, setSelected] = useState(null);

  const filtered = useMemo(() => {
    return ALPHABET_DATA.filter((item) => {
      const matchQuery =
        item.letter.toLowerCase().includes(query.toLowerCase()) ||
        item.tip.toLowerCase().includes(query.toLowerCase());
      if (!matchQuery) return false;
      if (filter === 'Dynamic') return item.type === 'dynamic';
      if (filter === 'Static') return item.type === 'static';
      if (filter === 'Mastered') return mastered.includes(item.letter);
      return true;
    });
  }, [query, filter, mastered]);

  const progressPct = Math.round((mastered.length / ALPHABET_DATA.length) * 100);

  return (
    <div className="space-y-6">
      {/* Header & Drafting Plate */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className={`lg:col-span-5 rounded-2xl border ${bgCard} ${padCard} flex flex-col justify-between gap-4`}>
          <div>
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                English Alphabets (A–Z)
              </h2>
              <span className={`text-xs font-mono ${accentText}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                {mastered.length}/26 ({progressPct}%)
              </span>
            </div>
            <p className={`text-xs mt-1 ${textMuted}`}>
              24 static handshapes plus 2 dynamic motion-tracked letters (J and Z).
            </p>
          </div>
          <div className={`h-2 rounded-full overflow-hidden border ${bgInset}`}>
            <div className="h-full transition-all duration-300" style={{ width: `${progressPct}%`, backgroundColor: accent.hexPrimary }} />
          </div>
        </div>

        <div className={`lg:col-span-7 rounded-2xl border ${bgCard} ${padCard} flex items-center`}>
          <DynamicMotionSketchSVG accentHex={accent.hexPrimary} />
        </div>
      </div>

      {/* Search & Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative flex-1 min-w-[220px] max-w-sm">
          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 opacity-50" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by letter or handshape description..."
            className={`w-full pl-9 pr-3 py-2 rounded-xl border text-xs focus:outline-none ${bgCard}`}
          />
        </div>
        <div className={`inline-flex p-0.5 rounded-xl border ${bgCard}`}>
          {['All', 'Static', 'Dynamic', 'Mastered'].map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${filter === f ? accent.solid : textMuted}`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {/* 26-Letter Grid */}
      {filtered.length === 0 ? (
        <div className={`rounded-2xl border border-dashed ${borderHairline} p-10 text-center`}>
          <p className={`text-xs ${textMuted}`}>No alphabet cards match "{query}".</p>
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3.5">
          {filtered.map((item) => {
            const isMastered = mastered.includes(item.letter);
            return (
              <button
                key={item.letter}
                onClick={() => setSelected(item)}
                className={`rounded-2xl border ${bgCard} p-4 text-left flex flex-col justify-between gap-3 transition-all hover:-translate-y-0.5`}
              >
                <div className="flex items-start justify-between">
                  <span className="text-2xl font-bold leading-none" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                    {item.letter}
                  </span>
                  {item.type === 'dynamic' ? (
                    <span className={`px-1.5 py-0.5 rounded text-[9px] font-mono uppercase border ${accentSoft}`}>
                      Dynamic
                    </span>
                  ) : isMastered ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                  ) : null}
                </div>

                <div className="flex justify-center py-1">
                  <HandSchematicSVG
                    fingers={item.fingers}
                    curve={item.curve}
                    dynamic={item.type === 'dynamic'}
                    accentHex={accent.hexPrimary}
                    size={58}
                  />
                </div>

                <div className="flex items-center justify-between text-[10px]">
                  <span className={textMuted}>{item.status}</span>
                  <ChevronRight className="w-3.5 h-3.5 opacity-40" />
                </div>
              </button>
            );
          })}
        </div>
      )}

      {/* Letter Detail Modal */}
      {selected && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4" onClick={() => setSelected(null)}>
          <div className={`w-full max-w-md rounded-2xl border p-6 shadow-2xl space-y-5 ${bgCard}`} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="text-lg font-bold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                    {selected.name}
                  </h3>
                  {selected.type === 'dynamic' && (
                    <span className={`px-2 py-0.5 rounded text-[10px] font-mono border ${accentSoft}`}>
                      Movement-Based
                    </span>
                  )}
                </div>
                <p className={`text-xs mt-0.5 ${textMuted}`}>Status: {selected.status}</p>
              </div>
              <button onClick={() => setSelected(null)} className="p-1.5 rounded-lg opacity-70 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className={`p-5 rounded-xl border ${bgInset} flex items-center justify-around gap-4`}>
              <HandSchematicSVG
                fingers={selected.fingers}
                curve={selected.curve}
                dynamic={selected.type === 'dynamic'}
                accentHex={accent.hexPrimary}
                size={92}
              />
              <DotMatrixGlyphSVG char={selected.letter} accentHex={accent.hexPrimary} size={52} />
            </div>

            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase tracking-wider ${textMuted}`}>5-Digit Articulation</div>
              <FingerStateStrip fingers={selected.fingers} accentHex={accent.hexPrimary} textMuted={textMuted} />
            </div>

            <p className={`text-xs leading-relaxed ${textMuted}`}>{selected.tip}</p>

            <div className="flex items-center justify-between gap-2 pt-2">
              <button
                onClick={() => onToggleMastered(selected.letter)}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}
              >
                <Check className="w-3.5 h-3.5" />
                <span>{mastered.includes(selected.letter) ? 'Marked Learned' : 'Mark Learned'}</span>
              </button>
              <button
                onClick={() => {
                  const ch = selected.letter;
                  setSelected(null);
                  onPractice(ch);
                }}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
              >
                <Target className="w-3.5 h-3.5" />
                <span>Practice This Letter</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 9. NUMBER RECOGNITION SCREEN (0–9)
// ============================================================================

function NumbersScreen({
  bgCard, bgInset, textMuted, btnSecondary, padCard,
  accent, accentText, mastered, onToggleMastered, onPractice,
}) {
  const [selected, setSelected] = useState(null);
  const progressPct = Math.round((mastered.length / NUMBERS_DATA.length) * 100);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className={`lg:col-span-5 rounded-2xl border ${bgCard} ${padCard} flex flex-col justify-between gap-4`}>
          <div>
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                Numbers (0–9)
              </h2>
              <span className={`text-xs font-mono ${accentText}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                {mastered.length}/10 ({progressPct}%)
              </span>
            </div>
            <p className={`text-xs mt-1 ${textMuted}`}>
              Single-hand numeric signs using additive finger counts (1–5) and thumb contact (6–9).
            </p>
          </div>
          <div className={`h-2 rounded-full overflow-hidden border ${bgInset}`}>
            <div className="h-full transition-all duration-300" style={{ width: `${progressPct}%`, backgroundColor: accent.hexPrimary }} />
          </div>
        </div>

        <div className={`lg:col-span-7 rounded-2xl border ${bgCard} ${padCard} flex items-center`}>
          <DigitArticulationSketchSVG accentHex={accent.hexPrimary} />
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-4">
        {NUMBERS_DATA.map((item) => {
          const isMastered = mastered.includes(item.num);
          return (
            <button
              key={item.num}
              onClick={() => setSelected(item)}
              className={`rounded-2xl border ${bgCard} p-4 text-left flex flex-col justify-between gap-3 transition-all hover:-translate-y-0.5`}
            >
              <div className="flex items-start justify-between">
                <div>
                  <span className="text-2xl font-bold leading-none" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                    {item.num}
                  </span>
                  <div className={`text-[11px] mt-0.5 ${textMuted}`}>{item.name}</div>
                </div>
                {isMastered && <CheckCircle2 className="w-4 h-4 text-emerald-500" />}
              </div>

              <div className="flex justify-center py-1">
                <HandSchematicSVG fingers={item.fingers} curve={item.curve} accentHex={accent.hexPrimary} size={62} />
              </div>

              <p className={`text-[11px] line-clamp-2 leading-snug ${textMuted}`}>{item.desc}</p>
            </button>
          );
        })}
      </div>

      {selected && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4" onClick={() => setSelected(null)}>
          <div className={`w-full max-w-md rounded-2xl border p-6 shadow-2xl space-y-5 ${bgCard}`} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-start justify-between">
              <div>
                <h3 className="text-lg font-bold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                  Number {selected.num} — {selected.name}
                </h3>
                <p className={`text-xs mt-0.5 ${textMuted}`}>Recognition Status: {selected.status}</p>
              </div>
              <button onClick={() => setSelected(null)} className="p-1.5 rounded-lg opacity-70 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className={`p-5 rounded-xl border ${bgInset} flex items-center justify-around gap-4`}>
              <HandSchematicSVG fingers={selected.fingers} curve={selected.curve} accentHex={accent.hexPrimary} size={92} />
              <DotMatrixGlyphSVG char={selected.num} accentHex={accent.hexPrimary} size={52} />
            </div>

            <FingerStateStrip fingers={selected.fingers} accentHex={accent.hexPrimary} textMuted={textMuted} />
            <p className={`text-xs leading-relaxed ${textMuted}`}>{selected.desc}</p>

            <div className="flex items-center justify-between gap-2 pt-2">
              <button
                onClick={() => onToggleMastered(selected.num)}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}
              >
                <Check className="w-3.5 h-3.5" />
                <span>{mastered.includes(selected.num) ? 'Marked Learned' : 'Mark Learned'}</span>
              </button>
              <button
                onClick={() => {
                  const val = selected.num;
                  setSelected(null);
                  onPractice(val);
                }}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
              >
                <Target className="w-3.5 h-3.5" />
                <span>Practice Number {selected.num}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 10. DYNAMIC GESTURE LIBRARY SCREEN
// ============================================================================

function GestureLibraryScreen({
  bgCard, bgInset, borderHairline, textMuted, btnSecondary, padCard,
  accent, accentSoft, onPractice,
}) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('All');
  const [difficulty, setDifficulty] = useState('All');
  const [selected, setSelected] = useState(null);

  const categories = ['All', 'Greetings', 'Politeness', 'Everyday', 'Responses', 'Urgent'];

  const filtered = useMemo(() => {
    return GESTURES_DATA.filter((g) => {
      const q = query.toLowerCase();
      const matchQ =
        g.name.toLowerCase().includes(q) ||
        g.desc.toLowerCase().includes(q) ||
        g.movement.toLowerCase().includes(q);
      const matchCat = category === 'All' || g.category === category;
      const matchDiff = difficulty === 'All' || g.difficulty === difficulty;
      return matchQ && matchCat && matchDiff;
    });
  }, [query, category, difficulty]);

  return (
    <div className="space-y-6">
      <div className={`rounded-2xl border ${bgCard} ${padCard} flex flex-col md:flex-row md:items-center justify-between gap-4`}>
        <div className="space-y-1 max-w-xl">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
              Dynamic Gesture Library
            </h2>
            <span className={`px-2 py-0.5 rounded text-[10px] font-mono border ${accentSoft}`}>
              Sample References
            </span>
          </div>
          <p className={`text-xs leading-relaxed ${textMuted}`}>
            Entries below use labelled sample movement placeholders for prototype workflows until verified against official Indian Sign Language corpus references.
          </p>
        </div>
        <KinematicPlaneSketchSVG accentHex={accent.hexPrimary} />
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative flex-1 min-w-[220px] max-w-sm">
          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 opacity-50" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search gestures or movement..."
            className={`w-full pl-9 pr-3 py-2 rounded-xl border text-xs focus:outline-none ${bgCard}`}
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className={`inline-flex flex-wrap p-0.5 rounded-xl border ${bgCard}`}>
            {categories.map((c) => (
              <button
                key={c}
                onClick={() => setCategory(c)}
                className={`px-2.5 py-1.5 rounded-lg text-xs font-medium ${category === c ? accent.solid : textMuted}`}
              >
                {c}
              </button>
            ))}
          </div>

          <select
            value={difficulty}
            onChange={(e) => setDifficulty(e.target.value)}
            className={`px-3 py-2 rounded-xl border text-xs ${bgCard}`}
          >
            <option value="All">All Levels</option>
            <option value="Beginner">Beginner</option>
            <option value="Intermediate">Intermediate</option>
          </select>
        </div>
      </div>

      {/* Gesture Cards */}
      {filtered.length === 0 ? (
        <div className={`rounded-2xl border border-dashed ${borderHairline} p-10 text-center`}>
          <p className={`text-xs ${textMuted}`}>No gestures match your current filters.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {filtered.map((g) => (
            <button
              key={g.id}
              onClick={() => setSelected(g)}
              className={`rounded-2xl border ${bgCard} p-4 text-left flex flex-col justify-between gap-3 transition-all hover:-translate-y-0.5`}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-sm font-semibold">{g.name}</div>
                  <div className={`text-[11px] mt-0.5 ${textMuted}`}>
                    {g.category} · {g.difficulty}
                  </div>
                </div>
                <GestureTrajectorySVG trajectory={g.trajectory} accentHex={accent.hexPrimary} />
              </div>
              <p className={`text-xs leading-relaxed line-clamp-2 ${textMuted}`}>{g.movement}</p>
              <div className="flex items-center justify-between pt-1">
                <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${bgInset} ${textMuted}`}>
                  {g.status}
                </span>
                <ChevronRight className="w-3.5 h-3.5 opacity-45" />
              </div>
            </button>
          ))}
        </div>
      )}

      {/* Gesture Detail Modal */}
      {selected && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4" onClick={() => setSelected(null)}>
          <div className={`w-full max-w-md rounded-2xl border p-6 shadow-2xl space-y-4 ${bgCard}`} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-start justify-between">
              <div>
                <h3 className="text-lg font-bold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                  {selected.name}
                </h3>
                <p className={`text-xs mt-0.5 ${textMuted}`}>
                  {selected.category} · {selected.difficulty} · {selected.status}
                </p>
              </div>
              <button onClick={() => setSelected(null)} className="p-1.5 rounded-lg opacity-70 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className={`p-5 rounded-xl border ${bgInset} flex items-center justify-center`}>
              <GestureTrajectorySVG trajectory={selected.trajectory} accentHex={accent.hexPrimary} />
            </div>

            <div className="space-y-2 text-xs">
              <div>
                <span className="font-semibold">Required Movement: </span>
                <span className={textMuted}>{selected.movement}</span>
              </div>
              <div>
                <span className="font-semibold">Notes: </span>
                <span className={textMuted}>{selected.desc}</span>
              </div>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button onClick={() => setSelected(null)} className={`px-3.5 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}>
                Close
              </button>
              <button
                onClick={() => {
                  const name = selected.name;
                  setSelected(null);
                  onPractice(name);
                }}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
              >
                <Target className="w-3.5 h-3.5" />
                <span>Practice Gesture</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 11. PRACTICE MODE — LIVE WEBCAM & MEDIA / VIDEO ANALYSIS
// ============================================================================

function PracticeScreen({
  bgCard, bgInset, borderHairline, textMuted, btnSecondary, padCard,
  accent, accentText, accentSoft,
  target, setTarget, launchMode = 'webcam', showLandmarks, speakText,
  onSaveToHistory, addToast, onSessionComplete,
}) {
  const [inputMode, setInputMode] = useState(launchMode || 'webcam'); // 'webcam' | 'video'

  // Live Webcam Practice State
  const [practiceActive, setPracticeActive] = useState(false);
  const [attemptResult, setAttemptResult] = useState(null); // { predicted, score, isMatch }
  const [attempts, setAttempts] = useState(0);
  const [correctCount, setCorrectCount] = useState(0);

  // Media / Video Analysis State
  const [selectedClip, setSelectedClip] = useState(SAMPLE_VIDEO_CLIPS[0]);
  const [uploadedFileMeta, setUploadedFileMeta] = useState(null);
  const [uploadedVideoURL, setUploadedVideoURL] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState(0);
  const [analysisResult, setAnalysisResult] = useState(null);

  const fileInputRef = useRef(null);
  const analyzeTimerRef = useRef(null);

  useEffect(() => {
    if (launchMode) setInputMode(launchMode);
  }, [launchMode]);

  useEffect(() => {
    return () => {
      if (analyzeTimerRef.current) clearInterval(analyzeTimerRef.current);
      if (uploadedVideoURL) URL.revokeObjectURL(uploadedVideoURL);
    };
  }, [uploadedVideoURL]);

  const optionsByCategory = useMemo(() => {
    if (target.category === 'Alphabet') return ALPHABET_DATA.map((a) => a.letter);
    if (target.category === 'Numbers') return NUMBERS_DATA.map((n) => n.num);
    return GESTURES_DATA.map((g) => g.name);
  }, [target.category]);

  const targetMeta = useMemo(() => {
    if (target.category === 'Alphabet') return ALPHABET_DATA.find((a) => a.letter === target.value) || ALPHABET_DATA[0];
    if (target.category === 'Numbers') return NUMBERS_DATA.find((n) => n.num === target.value) || NUMBERS_DATA[0];
    return GESTURES_DATA.find((g) => g.name === target.value) || GESTURES_DATA[0];
  }, [target]);

  const runSimulatedWebcamAttempt = (forceMatch) => {
    setPracticeActive(true);
    const list = optionsByCategory;
    const alt = list[(list.indexOf(target.value) + 2) % list.length];
    const predicted = forceMatch ? target.value : alt;
    const score = forceMatch ? 91 + (attempts % 7) : 54 + (attempts % 14);
    const isMatch = predicted === target.value;
    setAttemptResult({ predicted, score, isMatch });
    setAttempts((a) => a + 1);
    if (isMatch) setCorrectCount((c) => c + 1);
  };

  const handleNextSign = () => {
    const idx = optionsByCategory.indexOf(target.value);
    const nextVal = optionsByCategory[(idx + 1) % optionsByCategory.length];
    setTarget({ category: target.category, value: nextVal });
    setAttemptResult(null);
  };

  const handleEndSession = () => {
    setPracticeActive(false);
    setAttemptResult(null);
    if (attempts > 0) {
      onSessionComplete();
      addToast(`Practice session ended (${correctCount}/${attempts} matched).`, 'success');
    }
    setAttempts(0);
    setCorrectCount(0);
  };

  const handleVideoFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (uploadedVideoURL) URL.revokeObjectURL(uploadedVideoURL);
    const url = URL.createObjectURL(file);
    setUploadedVideoURL(url);
    setUploadedFileMeta({
      filename: file.name,
      sizeMB: (file.size / (1024 * 1024)).toFixed(2),
      type: file.type || 'video/mp4',
    });
    setSelectedClip(null);
    setAnalysisResult(null);
    setAnalysisProgress(0);
    addToast(`Loaded "${file.name}" for simulated sequence analysis.`, 'info');
  };

  const runVideoAnalysis = () => {
    if (analyzeTimerRef.current) clearInterval(analyzeTimerRef.current);
    setIsAnalyzing(true);
    setAnalysisProgress(0);
    setAnalysisResult(null);

    let p = 0;
    analyzeTimerRef.current = setInterval(() => {
      p += 14;
      if (p >= 100) {
        clearInterval(analyzeTimerRef.current);
        analyzeTimerRef.current = null;
        setAnalysisProgress(100);
        setIsAnalyzing(false);

        if (selectedClip) {
          setAnalysisResult({
            filename: selectedClip.filename,
            category: selectedClip.category,
            predictedWord: selectedClip.predictedWord,
            avgScore: selectedClip.avgScore,
            durationSec: selectedClip.durationSec,
            sequence: selectedClip.sequence,
          });
        } else if (uploadedFileMeta) {
          // Deterministic simulated analysis derived cleanly from filename / current target
          const nameLower = uploadedFileMeta.filename.toLowerCase();
          const matchedSample =
            SAMPLE_VIDEO_CLIPS.find((c) => nameLower.includes(c.predictedWord.toLowerCase().split(' ')[0])) ||
            null;
          if (matchedSample) {
            setAnalysisResult({
              filename: uploadedFileMeta.filename,
              category: matchedSample.category,
              predictedWord: matchedSample.predictedWord,
              avgScore: matchedSample.avgScore,
              durationSec: matchedSample.durationSec,
              sequence: matchedSample.sequence,
            });
          } else {
            const seq =
              target.category === 'Alphabet'
                ? [
                    { label: target.value, start: '0.4s', end: '1.2s', score: 92 },
                    { label: 'I', start: '1.4s', end: '2.1s', score: 89 },
                  ]
                : [{ label: target.value, start: '0.5s', end: '2.2s', score: 91 }];
            setAnalysisResult({
              filename: uploadedFileMeta.filename,
              category: target.category,
              predictedWord: seq.map((s) => s.label).join(target.category === 'Gestures' ? ' ' : ''),
              avgScore: 91,
              durationSec: 2.8,
              sequence: seq,
            });
          }
        }
        onSessionComplete();
        addToast('Simulated video analysis complete.', 'success');
      } else {
        setAnalysisProgress(p);
      }
    }, 180);
  };

  return (
    <div className="space-y-6">
      {/* Mode Switcher Header */}
      <div className={`rounded-2xl border ${bgCard} px-5 py-3.5 flex flex-wrap items-center justify-between gap-3`}>
        <div className={`inline-flex p-0.5 rounded-xl border ${bgInset}`}>
          <button
            onClick={() => setInputMode('webcam')}
            className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
              inputMode === 'webcam' ? accent.solid : textMuted
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            <span>Live Webcam Practice</span>
          </button>
          <button
            onClick={() => setInputMode('video')}
            className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
              inputMode === 'video' ? accent.solid : textMuted
            }`}
          >
            <Film className="w-3.5 h-3.5" />
            <span>Media / Video Analysis</span>
          </button>
        </div>

        <span className={`text-[11px] ${textMuted}`}>
          Practice scores &amp; video predictions are simulated estimates, not guaranteed CV accuracy.
        </span>
      </div>

      {/* MODE A: LIVE WEBCAM PRACTICE */}
      {inputMode === 'webcam' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left: Target Sign Selector & Reference */}
          <div className={`lg:col-span-5 rounded-2xl border ${bgCard} ${padCard} space-y-5`}>
            <div className="space-y-3">
              <div className={`text-[10px] font-mono uppercase tracking-wider ${textMuted}`}>Select Target Sign</div>
              <div className={`grid grid-cols-3 p-0.5 rounded-xl border ${bgInset}`}>
                {['Alphabet', 'Numbers', 'Gestures'].map((cat) => (
                  <button
                    key={cat}
                    onClick={() => {
                      const first = cat === 'Alphabet' ? 'A' : cat === 'Numbers' ? '0' : GESTURES_DATA[0].name;
                      setTarget({ category: cat, value: first });
                      setAttemptResult(null);
                    }}
                    className={`py-1.5 rounded-lg text-xs font-medium ${target.category === cat ? accent.solid : textMuted}`}
                  >
                    {cat}
                  </button>
                ))}
              </div>

              <select
                value={target.value}
                onChange={(e) => {
                  setTarget({ category: target.category, value: e.target.value });
                  setAttemptResult(null);
                }}
                className={`w-full px-3 py-2 rounded-xl border text-xs font-medium ${bgInset}`}
              >
                {optionsByCategory.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>

            <div className={`p-6 rounded-xl border ${bgInset} flex flex-col items-center text-center gap-3`}>
              <span className={`text-[10px] font-mono uppercase tracking-wider ${accentText}`}>Target Reference</span>
              <div className="text-3xl font-bold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                {target.value}
              </div>
              {target.category === 'Gestures' ? (
                <GestureTrajectorySVG trajectory={targetMeta.trajectory} accentHex={accent.hexPrimary} />
              ) : (
                <HandSchematicSVG
                  fingers={targetMeta.fingers}
                  curve={targetMeta.curve}
                  dynamic={targetMeta.type === 'dynamic'}
                  accentHex={accent.hexPrimary}
                  size={84}
                />
              )}
              <p className={`text-xs leading-relaxed ${textMuted}`}>
                {targetMeta.tip || targetMeta.desc || targetMeta.movement}
              </p>
            </div>

            <div className={`p-3.5 rounded-xl border ${bgInset} flex items-center justify-between text-xs`}>
              <span className={textMuted}>Session Progress</span>
              <span className="font-mono font-semibold" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                {correctCount} / {attempts} matched
              </span>
            </div>
          </div>

          {/* Right: Practice Viewport & Feedback */}
          <div className={`lg:col-span-7 rounded-2xl border ${bgCard} ${padCard} space-y-4`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold">Practice Optical Feed</div>
              <div className="flex items-center gap-2">
                {!practiceActive ? (
                  <button
                    onClick={() => setPracticeActive(true)}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
                  >
                    <Camera className="w-3.5 h-3.5" /> Start Webcam Practice
                  </button>
                ) : (
                  <button
                    onClick={handleEndSession}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border text-xs font-medium text-rose-400 ${btnSecondary}`}
                  >
                    <Square className="w-3.5 h-3.5" /> End Session
                  </button>
                )}
              </div>
            </div>

            <div
              className="relative rounded-xl overflow-hidden bg-[#070709] border border-white/[0.08] aspect-video flex items-center justify-center"
              style={{ backgroundImage: 'radial-gradient(rgba(255,255,255,0.06) 1px, transparent 1px)', backgroundSize: '18px 18px' }}
            >
              {!practiceActive ? (
                <div className="text-center px-6">
                  <Target className="w-7 h-7 text-zinc-500 mx-auto mb-2" />
                  <div className="text-xs font-semibold text-zinc-200">Ready to Practice "{target.value}"</div>
                  <p className="text-[11px] text-zinc-500 mt-1">Start Webcam Practice and evaluate your sign below.</p>
                </div>
              ) : (
                <SimulatedHandSkeleton showLandmarks={showLandmarks} handCount={1} accentHex={accent.hexPrimary} />
              )}
            </div>

            {/* Simulated Evaluation Controls */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => runSimulatedWebcamAttempt(true)}
                className={`px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
              >
                Simulate Correct Sign
              </button>
              <button
                onClick={() => runSimulatedWebcamAttempt(false)}
                className={`px-3.5 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}
              >
                Simulate Mismatch
              </button>
              <button
                onClick={() => setAttemptResult(null)}
                className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}
              >
                <RotateCcw className="w-3.5 h-3.5" /> Retry
              </button>
              <button
                onClick={handleNextSign}
                className={`ml-auto inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border text-xs font-medium ${btnSecondary}`}
              >
                <span>Next Sign</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>

            {/* Prediction Comparison Card */}
            {attemptResult && (
              <div
                className={`p-4 rounded-xl border flex flex-wrap items-center justify-between gap-4 ${
                  attemptResult.isMatch
                    ? 'border-emerald-500/35 bg-emerald-500/10'
                    : 'border-amber-500/35 bg-amber-500/10'
                }`}
              >
                <div className="flex items-center gap-3">
                  {attemptResult.isMatch ? (
                    <CheckCircle2 className="w-5 h-5 text-emerald-500 shrink-0" />
                  ) : (
                    <AlertTriangle className="w-5 h-5 text-amber-500 shrink-0" />
                  )}
                  <div>
                    <div className="text-xs font-semibold">
                      {attemptResult.isMatch ? 'Matched Target Sign' : 'Different Handshape Detected'}
                    </div>
                    <div className={`text-[11px] mt-0.5 ${textMuted}`}>
                      Target: <strong>{target.value}</strong> · Predicted: <strong>{attemptResult.predicted}</strong>
                    </div>
                  </div>
                </div>
                <div className="text-right font-mono" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                  <div className="text-lg font-bold">{attemptResult.score}%</div>
                  <div className={`text-[10px] ${textMuted}`}>EST. SCORE</div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* MODE B: MEDIA / VIDEO ANALYSIS */}
      {inputMode === 'video' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left: Upload or Pick Sample Clip */}
          <div className={`lg:col-span-5 rounded-2xl border ${bgCard} ${padCard} space-y-5`}>
            <div>
              <h3 className="text-sm font-semibold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                Upload Video or Pick Sample Clip
              </h3>
              <p className={`text-xs mt-1 ${textMuted}`}>
                Analyse a recorded ISL clip to predict individual signs or full word sequences.
              </p>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              onChange={handleVideoFileUpload}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              className={`w-full p-5 rounded-xl border border-dashed ${borderHairline} hover:border-current/40 text-center space-y-2 transition-colors ${bgInset}`}
            >
              <Upload className={`w-5 h-5 mx-auto ${accentText}`} />
              <div className="text-xs font-semibold">
                {uploadedFileMeta ? uploadedFileMeta.filename : 'Select Local Video (.mp4, .webm, .mov)'}
              </div>
              <div className={`text-[11px] ${textMuted}`}>
                {uploadedFileMeta
                  ? `${uploadedFileMeta.sizeMB} MB · Ready for simulated analysis`
                  : 'Processed locally in browser preview'}
              </div>
            </button>

            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase tracking-wider ${textMuted}`}>Built-in Sample Clips</div>
              <div className="space-y-2">
                {SAMPLE_VIDEO_CLIPS.map((clip) => {
                  const active = selectedClip?.id === clip.id;
                  return (
                    <button
                      key={clip.id}
                      onClick={() => {
                        setSelectedClip(clip);
                        setUploadedFileMeta(null);
                        setAnalysisResult(null);
                        setAnalysisProgress(0);
                      }}
                      className={`w-full p-3 rounded-xl border text-left flex items-center justify-between gap-3 transition-colors ${
                        active ? accentSoft : bgInset
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-semibold truncate">{clip.title}</div>
                        <div className={`text-[10px] font-mono mt-0.5 ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                          {clip.filename} · {clip.durationSec}s
                        </div>
                      </div>
                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${bgCard}`}>
                        {clip.category}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Right: Video Preview, Sampling Matrix & Sequence Results */}
          <div className={`lg:col-span-7 rounded-2xl border ${bgCard} ${padCard} space-y-5`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold">
                  {selectedClip ? selectedClip.title : uploadedFileMeta?.filename || 'No Clip Selected'}
                </div>
                <div className={`text-[11px] ${textMuted}`}>
                  {selectedClip ? selectedClip.resolution : 'Uploaded local media'}
                </div>
              </div>
              <button
                onClick={runVideoAnalysis}
                disabled={isAnalyzing || (!selectedClip && !uploadedFileMeta)}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold disabled:opacity-50 ${accent.solid}`}
              >
                {isAnalyzing ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                <span>{isAnalyzing ? `Analysing ${analysisProgress}%` : 'Analyse Video'}</span>
              </button>
            </div>

            {/* Video Player / Simulated Clip Stage */}
            <div className="rounded-xl overflow-hidden bg-[#070709] border border-white/[0.08] aspect-video flex items-center justify-center relative">
              {uploadedVideoURL && !selectedClip ? (
                <video src={uploadedVideoURL} controls className="w-full h-full object-contain" />
              ) : (
                <div className="text-center px-6 space-y-2">
                  <Film className="w-8 h-8 text-zinc-400 mx-auto" />
                  <div className="text-xs font-semibold text-zinc-200">{selectedClip?.filename}</div>
                  <p className="text-[11px] text-zinc-500">
                    Click Analyse Video to run simulated temporal keyframe sampling.
                  </p>
                </div>
              )}
            </div>

            {/* 18-Bin Frame Sampling Dot Matrix */}
            <div className={`p-3.5 rounded-xl border ${bgInset} space-y-2`}>
              <div className="flex items-center justify-between text-[10px] font-mono uppercase" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                <span className={textMuted}>Keyframe Sampling Matrix (18 Bins)</span>
                <span className={accentText}>{analysisProgress}%</span>
              </div>
              <FrameSamplingDotMatrixSVG progress={analysisProgress} active={isAnalyzing} accentHex={accent.hexPrimary} />
            </div>

            {/* Predicted Word & Temporal Sequence Output */}
            {analysisResult && (
              <div className={`p-4 rounded-xl border ${bgInset} space-y-4`}>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className={`text-[10px] font-mono uppercase tracking-wider ${accentText}`}>
                      Predicted Sign / Sequence (Simulated)
                    </div>
                    <div className="text-2xl font-bold mt-1" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
                      {analysisResult.predictedWord}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      onClick={() => speakText(analysisResult.predictedWord)}
                      className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold ${accent.solid}`}
                    >
                      <Volume2 className="w-3.5 h-3.5" /> Speak
                    </button>
                    <button
                      onClick={() => {
                        navigator.clipboard?.writeText(analysisResult.predictedWord);
                        addToast('Copied predicted sequence.', 'success');
                      }}
                      className={`p-1.5 rounded-lg border ${btnSecondary}`}
                      title="Copy"
                    >
                      <Copy className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() =>
                        onSaveToHistory({
                          text: analysisResult.predictedWord,
                          signsCount: analysisResult.sequence.length,
                          duration: `00:0${Math.round(analysisResult.durationSec)}`,
                          mode: analysisResult.category,
                          source: 'Video Analysis',
                        })
                      }
                      className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-medium text-emerald-500 ${btnSecondary}`}
                    >
                      <Save className="w-3.5 h-3.5" /> Save
                    </button>
                  </div>
                </div>

                <VideoTimelineDiagramSVG
                  sequence={analysisResult.sequence}
                  durationSec={analysisResult.durationSec}
                  accentHex={accent.hexPrimary}
                />

                <div className="flex flex-wrap gap-1.5">
                  {analysisResult.sequence.map((seg, i) => (
                    <span
                      key={i}
                      className={`px-2.5 py-1 rounded-lg border text-[11px] font-mono ${bgCard}`}
                      style={{ fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      {seg.label} ({seg.start}–{seg.end} · {seg.score}%)
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 12. TRANSLATION HISTORY SCREEN
// ============================================================================

function HistoryScreen({
  bgCard, bgInset, borderHairline, divideHairline, textMuted, btnSecondary, padCard,
  accent, historyList, setHistoryList, speakText, addToast,
}) {
  const [query, setQuery] = useState('');
  const [modeFilter, setModeFilter] = useState('All');
  const [dateFilter, setDateFilter] = useState('All');
  const [confirmClear, setConfirmClear] = useState(false);
  const [detail, setDetail] = useState(null);

  const uniqueDates = useMemo(() => ['All', ...Array.from(new Set(historyList.map((h) => h.dateKey)))], [historyList]);

  const filtered = useMemo(() => {
    return historyList.filter((item) => {
      const matchQ =
        item.text.toLowerCase().includes(query.toLowerCase()) ||
        item.date.toLowerCase().includes(query.toLowerCase());
      const matchMode = modeFilter === 'All' || item.mode === modeFilter;
      const matchDate = dateFilter === 'All' || item.dateKey === dateFilter;
      return matchQ && matchMode && matchDate;
    });
  }, [historyList, query, modeFilter, dateFilter]);

  const exportHistoryJSON = () => {
    if (historyList.length === 0) {
      addToast('No history records to export.', 'warning');
      return;
    }
    const blob = new Blob([JSON.stringify(historyList, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `handsign-history-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    addToast('Exported translation history as JSON.', 'success');
  };

  return (
    <div className="space-y-5">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[240px]">
          <div className="relative flex-1 max-w-xs">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 opacity-50" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search recognised text..."
              className={`w-full pl-9 pr-3 py-2 rounded-xl border text-xs focus:outline-none ${bgCard}`}
            />
          </div>

          <select value={modeFilter} onChange={(e) => setModeFilter(e.target.value)} className={`px-3 py-2 rounded-xl border text-xs ${bgCard}`}>
            <option value="All">All Modes</option>
            <option value="Alphabet">Alphabet</option>
            <option value="Numbers">Numbers</option>
            <option value="Gestures">Gestures</option>
          </select>

          <select value={dateFilter} onChange={(e) => setDateFilter(e.target.value)} className={`px-3 py-2 rounded-xl border text-xs ${bgCard}`}>
            {uniqueDates.map((d) => (
              <option key={d} value={d}>
                {d === 'All' ? 'All Dates' : d}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2">
          <button onClick={exportHistoryJSON} className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-medium ${btnSecondary}`}>
            <Download className="w-3.5 h-3.5" /> Export JSON
          </button>
          {!confirmClear ? (
            <button
              onClick={() => setConfirmClear(true)}
              disabled={historyList.length === 0}
              className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-medium text-rose-400 disabled:opacity-40 ${btnSecondary}`}
            >
              <Trash2 className="w-3.5 h-3.5" /> Clear All
            </button>
          ) : (
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => {
                  setHistoryList([]);
                  setConfirmClear(false);
                  addToast('Translation history cleared.', 'info');
                }}
                className="px-3 py-2 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold"
              >
                Confirm Clear
              </button>
              <button onClick={() => setConfirmClear(false)} className={`px-2.5 py-2 rounded-xl border text-xs ${btnSecondary}`}>
                Cancel
              </button>
            </div>
          )}
        </div>
      </div>

      {/* History List */}
      <div className={`rounded-2xl border ${bgCard} overflow-hidden`}>
        {historyList.length === 0 ? (
          <div className="p-12 text-center space-y-2">
            <History className={`w-7 h-7 mx-auto opacity-40 ${textMuted}`} />
            <div className="text-sm font-semibold">No Translation History</div>
            <p className={`text-xs ${textMuted}`}>Save sessions from Live Translate or Video Analysis to see them here.</p>
          </div>
        ) : filtered.length === 0 ? (
          <div className="p-10 text-center">
            <p className={`text-xs ${textMuted}`}>No sessions match your search or filters.</p>
          </div>
        ) : (
          <div className={`divide-y ${divideHairline}`}>
            {filtered.map((item) => (
              <div key={item.id} className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <button onClick={() => setDetail(item)} className="text-left min-w-0 flex-1">
                  <div className="text-sm font-semibold truncate">{item.text}</div>
                  <div className={`text-[11px] flex flex-wrap items-center gap-2 mt-1 ${textMuted}`}>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="w-3 h-3" /> {item.date}
                    </span>
                    <span>·</span>
                    <span>{item.signsCount} signs</span>
                    <span>·</span>
                    <span>{item.duration}</span>
                    <span>·</span>
                    <span>{item.mode}</span>
                    {item.source && (
                      <>
                        <span>·</span>
                        <span>{item.source}</span>
                      </>
                    )}
                  </div>
                </button>

                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    onClick={() => speakText(item.text)}
                    className={`p-2 rounded-lg border ${btnSecondary}`}
                    title="Speak"
                  >
                    <Volume2 className="w-3.5 h-3.5" />
                  </button>
                  <button
                    onClick={() => {
                      navigator.clipboard?.writeText(item.text);
                      addToast('Copied session text.', 'success');
                    }}
                    className={`p-2 rounded-lg border ${btnSecondary}`}
                    title="Copy"
                  >
                    <Copy className="w-3.5 h-3.5" />
                  </button>
                  <button
                    onClick={() => {
                      setHistoryList((prev) => prev.filter((x) => x.id !== item.id));
                      addToast('Deleted session.', 'info');
                    }}
                    className={`p-2 rounded-lg border text-rose-400 ${btnSecondary}`}
                    title="Delete"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Session Detail Modal */}
      {detail && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4" onClick={() => setDetail(null)}>
          <div className={`w-full max-w-md rounded-2xl border p-6 shadow-2xl space-y-4 ${bgCard}`} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">Session Details</h3>
              <button onClick={() => setDetail(null)} className="p-1 rounded-lg opacity-70 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className={`p-4 rounded-xl border ${bgInset} text-sm font-semibold`}>{detail.text}</div>
            <div className={`grid grid-cols-2 gap-3 text-xs border-t pt-3 ${borderHairline}`}>
              <div>
                <div className={textMuted}>Timestamp</div>
                <div className="font-medium mt-0.5">{detail.date}</div>
              </div>
              <div>
                <div className={textMuted}>Mode &amp; Source</div>
                <div className="font-medium mt-0.5">{detail.mode} · {detail.source || 'Live Studio'}</div>
              </div>
              <div>
                <div className={textMuted}>Signs Count</div>
                <div className="font-medium mt-0.5">{detail.signsCount}</div>
              </div>
              <div>
                <div className={textMuted}>Duration</div>
                <div className="font-medium mt-0.5">{detail.duration}</div>
              </div>
            </div>
            <div className="flex justify-end gap-2">
              <button onClick={() => speakText(detail.text)} className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}>
                <Volume2 className="w-3.5 h-3.5" /> Speak
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 13. SETTINGS SCREEN (6 ORGANISED SECTIONS)
// ============================================================================

function SettingsScreen({
  bgCard, bgInset, borderHairline, textMuted, btnSecondary, padCard,
  accent, accentSoft, themeId, setThemeId, accentId, setAccentId,
  uiDensity, setUiDensity, settings, setSettings,
  voices, selectedVoiceURI, setSelectedVoiceURI, speakText,
  onClearHistory, onOpenShortcuts, addToast,
}) {
  const [section, setSection] = useState('Camera');
  const [confirmClear, setConfirmClear] = useState(false);

  const sections = ['Camera', 'Recognition', 'Speech', 'Appearance', 'Privacy', 'General'];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Section Tabs */}
      <div className={`lg:col-span-3 rounded-2xl border ${bgCard} p-2 flex lg:flex-col gap-1 overflow-x-auto`}>
        {sections.map((sec) => (
          <button
            key={sec}
            onClick={() => setSection(sec)}
            className={`px-3.5 py-2 rounded-xl text-xs font-medium text-left shrink-0 transition-colors ${
              section === sec ? accent.solid : textMuted
            }`}
          >
            {sec}
          </button>
        ))}
      </div>

      {/* Section Content */}
      <div className={`lg:col-span-9 rounded-2xl border ${bgCard} ${padCard} space-y-5`}>
        <h2 className="text-sm font-semibold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
          {section} Settings
        </h2>

        {section === 'Camera' && (
          <div className="grid grid-cols-1 md:grid-cols-12 gap-5 items-start">
            <div className="md:col-span-7 space-y-4 text-xs">
              <div>
                <label className={`block mb-1.5 ${textMuted}`}>Camera Device</label>
                <select
                  value={settings.cameraDevice}
                  onChange={(e) => setSettings((s) => ({ ...s, cameraDevice: e.target.value }))}
                  className={`w-full px-3 py-2 rounded-xl border ${bgInset}`}
                >
                  <option>Simulated Studio Camera (Default)</option>
                  <option>Integrated Webcam (Browser WebRTC)</option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className={`block mb-1.5 ${textMuted}`}>Resolution</label>
                  <select
                    value={settings.resolution}
                    onChange={(e) => setSettings((s) => ({ ...s, resolution: e.target.value }))}
                    className={`w-full px-3 py-2 rounded-xl border ${bgInset}`}
                  >
                    <option>640x480 (SD)</option>
                    <option>1280x720 (HD)</option>
                    <option>1920x1080 (Full HD)</option>
                  </select>
                </div>
                <div>
                  <label className={`block mb-1.5 ${textMuted}`}>Target FPS</label>
                  <select
                    value={settings.targetFps}
                    onChange={(e) => setSettings((s) => ({ ...s, targetFps: Number(e.target.value) }))}
                    className={`w-full px-3 py-2 rounded-xl border ${bgInset}`}
                  >
                    <option value={24}>24 FPS</option>
                    <option value={30}>30 FPS</option>
                    <option value={60}>60 FPS</option>
                  </select>
                </div>
              </div>
              <label className="flex items-center justify-between pt-1 cursor-pointer">
                <span>Mirror Camera Preview Horizontally</span>
                <input
                  type="checkbox"
                  checked={settings.mirrorCamera}
                  onChange={(e) => setSettings((s) => ({ ...s, mirrorCamera: e.target.checked }))}
                  className="accent-indigo-500"
                />
              </label>
              <label className="flex items-center justify-between cursor-pointer">
                <span>Open Fullscreen Window Automatically on Start</span>
                <input
                  type="checkbox"
                  checked={settings.autoFullscreenCamera}
                  onChange={(e) => setSettings((s) => ({ ...s, autoFullscreenCamera: e.target.checked }))}
                  className="accent-indigo-500"
                />
              </label>
            </div>
            <div className={`md:col-span-5 p-4 rounded-xl border ${bgInset} flex flex-col items-center gap-2`}>
              <span className={`text-[10px] font-mono uppercase ${textMuted}`}>Optical Aperture Preview</span>
              <OpticalApertureSketchSVG resolution={settings.resolution} targetFps={settings.targetFps} accentHex={accent.hexPrimary} />
            </div>
          </div>
        )}

        {section === 'Recognition' && (
          <div className="space-y-4 text-xs max-w-lg">
            <div>
              <div className="flex justify-between mb-1">
                <span>Hand Detection Sensitivity</span>
                <span className="font-mono">{settings.sensitivity}%</span>
              </div>
              <input
                type="range"
                min={40}
                max={95}
                value={settings.sensitivity}
                onChange={(e) => setSettings((s) => ({ ...s, sensitivity: Number(e.target.value) }))}
                className="w-full accent-indigo-500"
              />
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <span>Prediction Stability Window</span>
                <span className="font-mono">{settings.stability}%</span>
              </div>
              <input
                type="range"
                min={40}
                max={95}
                value={settings.stability}
                onChange={(e) => setSettings((s) => ({ ...s, stability: Number(e.target.value) }))}
                className="w-full accent-indigo-500"
              />
            </div>
            <label className="flex items-center justify-between cursor-pointer pt-1">
              <span>Show 21-Point Hand Landmarks Overlay</span>
              <input
                type="checkbox"
                checked={settings.showLandmarks}
                onChange={(e) => setSettings((s) => ({ ...s, showLandmarks: e.target.checked }))}
                className="accent-indigo-500"
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <span>Display Confidence Meters on Predictions</span>
              <input
                type="checkbox"
                checked={settings.showConfidence}
                onChange={(e) => setSettings((s) => ({ ...s, showConfidence: e.target.checked }))}
                className="accent-indigo-500"
              />
            </label>
          </div>
        )}

        {section === 'Speech' && (
          <div className="space-y-4 text-xs max-w-lg">
            <div>
              <label className={`block mb-1.5 ${textMuted}`}>Speech Language</label>
              <select
                value={settings.speechLang}
                onChange={(e) => setSettings((s) => ({ ...s, speechLang: e.target.value }))}
                className={`w-full px-3 py-2 rounded-xl border ${bgInset}`}
              >
                <option value="en-IN">English (India)</option>
                <option value="hi-IN">Hindi (India)</option>
                <option value="en-US">English (US)</option>
                <option value="en-GB">English (UK)</option>
              </select>
            </div>
            <div>
              <label className={`block mb-1.5 ${textMuted}`}>Available Voice</label>
              <select
                value={selectedVoiceURI}
                onChange={(e) => setSelectedVoiceURI(e.target.value)}
                className={`w-full px-3 py-2 rounded-xl border ${bgInset}`}
              >
                {voices.length === 0 && <option value="">System Default Voice</option>}
                {voices.slice(0, 25).map((v) => (
                  <option key={v.voiceURI} value={v.voiceURI}>
                    {v.name} ({v.lang})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <span>Speech Speed</span>
                <span className="font-mono">{settings.speechRate.toFixed(1)}×</span>
              </div>
              <input
                type="range"
                min={0.6}
                max={1.6}
                step={0.1}
                value={settings.speechRate}
                onChange={(e) => setSettings((s) => ({ ...s, speechRate: Number(e.target.value) }))}
                className="w-full accent-indigo-500"
              />
            </div>
            <label className="flex items-center justify-between cursor-pointer">
              <span>Auto-Speak Newly Recognised Signs</span>
              <input
                type="checkbox"
                checked={settings.autoSpeak}
                onChange={(e) => setSettings((s) => ({ ...s, autoSpeak: e.target.checked }))}
                className="accent-indigo-500"
              />
            </label>
            <button
              onClick={() => speakText('Namaste. HandSign voice playback is ready.')}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
            >
              <Volume2 className="w-3.5 h-3.5" /> Test Voice Playback
            </button>
          </div>
        )}

        {section === 'Appearance' && (
          <div className="space-y-5 text-xs">
            <div>
              <div className={`mb-2 ${textMuted}`}>Studio Surface Theme</div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                {Object.values(STUDIO_THEMES).map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setThemeId(t.id)}
                    className={`p-3 rounded-xl border text-left flex items-center justify-between ${
                      themeId === t.id ? accentSoft : bgInset
                    }`}
                  >
                    <span className="flex items-center gap-2.5">
                      <span className="w-5 h-5 rounded-full border border-current/25" style={{ backgroundColor: t.swatch[0] }} />
                      <span className="font-medium">{t.name}</span>
                    </span>
                    {themeId === t.id && <Check className="w-3.5 h-3.5" />}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className={`mb-2 ${textMuted}`}>Accent Ink</div>
              <div className="flex flex-wrap gap-2">
                {Object.values(ACCENT_INKS).map((a) => (
                  <button
                    key={a.id}
                    onClick={() => setAccentId(a.id)}
                    className={`px-3 py-2 rounded-xl border flex items-center gap-2 ${
                      accentId === a.id ? accentSoft : bgInset
                    }`}
                  >
                    <span className="w-3 h-3 rounded-full" style={{ backgroundColor: a.hexPrimary }} />
                    <span>{a.name}</span>
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className={`mb-2 ${textMuted}`}>UI Density</div>
              <div className={`inline-flex p-0.5 rounded-xl border ${bgInset}`}>
                {['comfortable', 'compact'].map((d) => (
                  <button
                    key={d}
                    onClick={() => setUiDensity(d)}
                    className={`px-3.5 py-1.5 rounded-lg capitalize font-medium ${uiDensity === d ? accent.solid : textMuted}`}
                  >
                    {d}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {section === 'Privacy' && (
          <div className="space-y-4 text-xs max-w-lg">
            <div className={`p-3.5 rounded-xl border ${bgInset} flex items-start gap-2.5`}>
              <Shield className="w-4 h-4 text-emerald-500 shrink-0 mt-0.5" />
              <p className={`leading-relaxed ${textMuted}`}>
                Camera frames remain local inside your browser session. No video or landmark stream is uploaded externally.
              </p>
            </div>
            <label className="flex items-center justify-between cursor-pointer">
              <span>Save Translation Sessions Locally</span>
              <input
                type="checkbox"
                checked={settings.saveHistory}
                onChange={(e) => setSettings((s) => ({ ...s, saveHistory: e.target.checked }))}
                className="accent-indigo-500"
              />
            </label>
            <div className={`pt-3 border-t ${borderHairline} flex items-center justify-between`}>
              <span className={textMuted}>Remove all saved translation sessions</span>
              {!confirmClear ? (
                <button onClick={() => setConfirmClear(true)} className={`px-3 py-1.5 rounded-lg border text-rose-400 ${btnSecondary}`}>
                  Clear History
                </button>
              ) : (
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={() => {
                      onClearHistory();
                      setConfirmClear(false);
                    }}
                    className="px-3 py-1.5 rounded-lg bg-rose-600 text-white font-semibold"
                  >
                    Confirm
                  </button>
                  <button onClick={() => setConfirmClear(false)} className={`px-2.5 py-1.5 rounded-lg border ${btnSecondary}`}>
                    Cancel
                  </button>
                </div>
              )}
            </div>
          </div>
        )}

        {section === 'General' && (
          <div className="space-y-4 text-xs max-w-lg">
            <label className="flex items-center justify-between cursor-pointer">
              <span>Show In-App Toast Notifications</span>
              <input
                type="checkbox"
                checked={settings.enableToasts}
                onChange={(e) => setSettings((s) => ({ ...s, enableToasts: e.target.checked }))}
                className="accent-indigo-500"
              />
            </label>
            <div className="flex items-center justify-between">
              <span>Keyboard Shortcuts Reference</span>
              <button onClick={onOpenShortcuts} className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${btnSecondary}`}>
                <Keyboard className="w-3.5 h-3.5" /> View Shortcuts
              </button>
            </div>
            <div className={`pt-3 border-t ${borderHairline} flex items-center justify-between ${textMuted}`}>
              <span>Application Version</span>
              <span className="font-mono">HandSign ISL Studio v2.4</span>
            </div>
            <button
              onClick={() => addToast('Workspace preferences saved.', 'success')}
              className={`px-4 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
            >
              Save Preferences
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

// ============================================================================
// 14. HELP & SUPPORT SCREEN
// ============================================================================

function HelpScreen({ bgCard, bgInset, borderHairline, textMuted, btnSecondary, padCard, accent, onNavigate }) {
  const [openFaq, setOpenFaq] = useState(0);

  const troubleshooting = [
    { title: 'Camera Not Detected', fix: 'Verify browser permissions, close other apps using the webcam, or switch to the built-in Studio Simulator.' },
    { title: 'Hand Not Detected', fix: 'Keep your hand inside the central chest-to-shoulder framing zone with calm front lighting.' },
    { title: 'Incorrect Prediction', fix: 'Pause briefly between signs so fingers clearly separate, and verify whether Alphabet, Numbers, or Gestures mode is active.' },
    { title: 'No Prediction Appearing', fix: 'Confirm camera status is Connected. HandSign intentionally stays blank rather than outputting random guesses.' },
    { title: 'Low FPS Performance', fix: 'Lower target resolution to 640×480 (SD) in Settings → Camera for smoother frame rates on older hardware.' },
    { title: 'Recognition Instability', fix: 'Increase the Prediction Stability slider in Settings → Recognition and avoid strong backlight behind your hands.' },
  ];

  const faqs = [
    {
      q: 'Is HandSign running real computer vision in this browser preview?',
      a: 'The interface supports real WebRTC webcam previews and native browser Text-to-Speech, while hand-sign classification uses controlled simulated predictions so you can test every workflow transparently.',
    },
    {
      q: 'How do I expand the camera to fullscreen?',
      a: 'Press the F key on Dashboard or Live Translate, or click the Fullscreen Cam button in the top navigation bar. Press Escape anytime to exit.',
    },
    {
      q: 'Why are letters J and Z marked as dynamic?',
      a: 'Unlike the 24 static alphabet handshapes, J and Z rely on sequential pinky and index movement paths that require temporal tracking.',
    },
  ];

  return (
    <div className="space-y-6">
      {/* Framing Guide Diagram */}
      <section className={`rounded-2xl border ${bgCard} ${padCard} space-y-4`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold" style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}>
              Getting Started &amp; Camera Setup
            </h2>
            <p className={`text-xs mt-0.5 ${textMuted}`}>
              Optimal distance, framing envelope, and lighting guidance for clear hand signing.
            </p>
          </div>
          <div className="flex gap-2">
            <button onClick={() => onNavigate('translate')} className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${accent.solid}`}>
              Open Live Translate
            </button>
            <button onClick={() => onNavigate('gestures')} className={`px-3 py-1.5 rounded-lg border text-xs font-medium ${btnSecondary}`}>
              Supported Gestures
            </button>
          </div>
        </div>
        <FramingGuideDiagramSVG accentHex={accent.hexPrimary} />
      </section>

      {/* Troubleshooting Grid */}
      <section className="space-y-3">
        <h3 className="text-xs font-semibold uppercase tracking-[0.08em]">Recognition Troubleshooting</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {troubleshooting.map((item) => (
            <div key={item.title} className={`rounded-2xl border ${bgCard} p-4 space-y-1.5`}>
              <div className="text-xs font-semibold">{item.title}</div>
              <p className={`text-xs leading-relaxed ${textMuted}`}>{item.fix}</p>
            </div>
          ))}
        </div>
      </section>

      {/* FAQs & About */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section className={`lg:col-span-7 rounded-2xl border ${bgCard} ${padCard} space-y-3`}>
          <h3 className="text-xs font-semibold uppercase tracking-[0.08em]">Frequently Asked Questions</h3>
          <div className="space-y-2">
            {faqs.map((faq, idx) => (
              <div key={idx} className={`rounded-xl border ${bgInset} overflow-hidden`}>
                <button
                  onClick={() => setOpenFaq(openFaq === idx ? -1 : idx)}
                  className="w-full px-4 py-3 text-left flex items-center justify-between gap-2 text-xs font-semibold"
                >
                  <span>{faq.q}</span>
                  <ChevronDown className={`w-3.5 h-3.5 transition-transform ${openFaq === idx ? 'rotate-180' : ''}`} />
                </button>
                {openFaq === idx && (
                  <div className={`px-4 pb-3 text-xs leading-relaxed border-t pt-2.5 ${borderHairline} ${textMuted}`}>
                    {faq.a}
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>

        <section className={`lg:col-span-5 rounded-2xl border ${bgCard} ${padCard} space-y-3`}>
          <h3 className="text-xs font-semibold uppercase tracking-[0.08em]">About HandSign</h3>
          <p className={`text-xs leading-relaxed ${textMuted}`}>
            HandSign is a modern Indian Sign Language studio workspace designed to translate hand signs into readable text and natural voice output, with modular architecture ready for real computer-vision and sequence-recognition models.
          </p>
          <div className={`p-3 rounded-xl border ${bgInset} text-[11px] font-mono space-y-1 ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
            <div>BUILD · HandSign ISL Studio v2.4</div>
            <div>MODE · Simulated CV + WebRTC Preview + Web Speech</div>
          </div>
        </section>
      </div>
    </div>
  );
}

// ============================================================================
// 15. DEFAULT EXPORT
// ============================================================================

export default function App() {
  return (
    <StudioErrorBoundary>
      <HandSignStudioApp />
    </StudioErrorBoundary>
  );
}
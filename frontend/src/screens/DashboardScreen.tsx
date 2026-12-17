import React, { useState } from 'react';
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  History,
  Image as ImageIcon,
  ShieldCheck,
  Video,
  Volume2,
} from 'lucide-react';
import { CameraViewfinder } from '../components/CameraViewfinder';
import { ConfidenceBadge } from '../components/ConfidenceBadge';
import {
  ConfidenceDotMeterSVG,
  DotMatrixAtlasSVG,
  DotMatrixGlyphSVG,
  HandTopologyDiagramSVG,
  PipelineDiagramSVG,
} from '../components/StudioDiagrams';
import type {
  AccentInk,
  CameraAspectRatio,
  CameraConnectionState,
  CameraSourceMode,
  CapabilitiesResponse,
  LandmarkPayload,
  LivePredictionMessage,
  PageId,
  RecognitionMode,
  RecognitionState,
  RuntimePipelineMetrics,
  SessionRecord,
  StudioTheme,
} from '../types/handsign';
import type { SocketConnectionStatus } from '../services/liveSocket';

export function DashboardScreen({
  theme,
  accent,
  padCard,
  capabilities,
  sessions,
  sessionsStats,
  masteredAlphabets,
  masteredNumbers,
  cameraProps,
  recognitionMode,
  onModeChange,
  latestPrediction,
  pipelineMetrics,
  recognitionState,
  fullComposedText,
  onNavigate,
  onOpenMediaUpload,
  onSpeak,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  capabilities: CapabilitiesResponse | null;
  sessions: SessionRecord[];
  sessionsStats: { total_sessions: number; total_words: number; total_events: number };
  masteredAlphabets: string[];
  masteredNumbers: string[];
  cameraProps: {
    videoRef: React.RefObject<HTMLVideoElement | null>;
    cameraState: CameraConnectionState;
    cameraSource: CameraSourceMode;
    socketStatus: SocketConnectionStatus;
    hostPreviewUrl: string | null;
    errorMessage: string | null;
    mirrorCamera: boolean;
    showLandmarks: boolean;
    showLinks: boolean;
    landmarkSubRef?: React.MutableRefObject<((payload: LandmarkPayload | null) => void) | null>;
    subscribeLandmarks?: (listener: (payload: LandmarkPayload | null) => void) => () => void;
    onStart: () => void;
    onStop: () => void;
    onToggleSource: () => void;
    onToggleLandmarks: () => void;
    onToggleMirror: () => void;
    onFullscreen: () => void;
    onFlipBrowserCamera: () => void;
    aspectRatio?: CameraAspectRatio;
    onChangeAspectRatio?: (ratio: CameraAspectRatio) => void;
  };
  recognitionMode: RecognitionMode;
  onModeChange: (m: RecognitionMode) => void;
  latestPrediction: LivePredictionMessage | null;
  pipelineMetrics?: RuntimePipelineMetrics;
  recognitionState: RecognitionState;
  fullComposedText: string;
  onNavigate: (page: PageId) => void;
  onOpenMediaUpload: () => void;
  onSpeak: () => void;
}) {
  const [activeFingerChain, setActiveFingerChain] = useState('all');
  const accentText = theme.mode === 'dark' ? accent.textDark : accent.textLight;

  const camConnected = cameraProps.cameraState === 'connected';
  const activePipelineStage = !camConnected
    ? 0
    : (latestPrediction?.detected_hands ?? 0) === 0
    ? 1
    : recognitionState === 'CONFIRMED'
    ? 3
    : 2;

  const models = capabilities?.models;
  const displayLabel = latestPrediction?.label || latestPrediction?.candidate;
  const lifecycle = latestPrediction?.lifecycle_state || '';
  const isConfirmedCompleted = camConnected && recognitionState === 'CONFIRMED' && Boolean(displayLabel);
  const isLivePending =
    camConnected &&
    recognitionState !== 'CONFIRMED' &&
    recognitionState !== 'UNKNOWN' &&
    recognitionState !== 'NO_HAND' &&
    (lifecycle === 'SIGNING' || lifecycle === 'CANDIDATE' || lifecycle === 'FINALIZING');
  const confPct = latestPrediction?.confidence != null ? Math.round(latestPrediction.confidence * 100) : null;

  return (
    <div className="space-y-6 hs-enter">
      {/* Hero Live Workspace Card */}
      <section className={`rounded-2xl border ${theme.bgCard} overflow-hidden`}>
        <div className={`px-5 py-3.5 border-b ${theme.borderHairline} flex flex-wrap items-center justify-between gap-3`}>
          <div className="flex items-center gap-3">
            <span className={`w-2 h-2 rounded-full ${camConnected ? 'bg-emerald-500' : 'bg-zinc-500'}`} />
            <h2 className="text-sm font-semibold">Live ISL Recognition Overview</h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
              {(['alphabet', 'numbers', 'word'] as RecognitionMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => onModeChange(mode)}
                  className={`px-2.5 py-1 rounded-md text-[11px] font-medium capitalize transition-colors ${
                    recognitionMode === mode ? accent.solid : theme.textMuted
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => onNavigate('translate')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}
            >
              <span>Full Studio</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className={`grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x ${theme.divideHairline}`}>
          <div className="lg:col-span-7 p-4 sm:p-5">
            <CameraViewfinder
              theme={theme}
              accent={accent}
              {...cameraProps}
              latestPrediction={latestPrediction}
              pipelineMetrics={pipelineMetrics}
              recognitionState={recognitionState}
              compactToolbar
            />
          </div>

          <div className="lg:col-span-5 p-4 sm:p-5 flex flex-col justify-between gap-4">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className={`text-[10px] font-mono uppercase tracking-[0.12em] ${theme.textMuted}`}>
                  Live Decision Output
                </span>
                <ConfidenceBadge
                  state={camConnected ? recognitionState : 'DISCONNECTED'}
                  lifecycleState={latestPrediction?.lifecycle_state}
                  themeMode={theme.mode}
                  compact
                />
              </div>

              <div
                className={`p-4 rounded-xl border ${theme.bgInset} ${
                  isConfirmedCompleted ? 'border-emerald-500/45' : ''
                } flex items-center gap-4 min-h-[92px]`}
              >
                <div className={`p-2.5 rounded-lg border shrink-0 ${theme.bgCard}`}>
                  <DotMatrixGlyphSVG
                    char={displayLabel || ''}
                    accentHex={isConfirmedCompleted ? '#10B981' : isLivePending ? '#9CA3AF' : accent.hexPrimary}
                    size={38}
                  />
                </div>
                <div className="min-w-0 flex-1">
                  <div
                    className={`text-2xl sm:text-3xl font-bold truncate ${
                      isConfirmedCompleted
                        ? 'text-emerald-400'
                        : isLivePending
                        ? 'text-zinc-400'
                        : ''
                    }`}
                  >
                    {displayLabel || 'Awaiting Sign'}
                  </div>
                  <div className={`text-[11px] mt-0.5 truncate ${isConfirmedCompleted ? 'text-emerald-400' : theme.textMuted}`}>
                    {isConfirmedCompleted
                      ? 'Completed & confirmed'
                      : isLivePending
                      ? 'Live candidate — lower hand to confirm'
                      : latestPrediction?.reason || 'Start webcam or switch to Live Studio'}
                  </div>
                </div>
              </div>

              {confPct !== null && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className={theme.textMuted}>SCORE</span>
                    <span>{confPct}%</span>
                  </div>
                  <ConfidenceDotMeterSVG value={confPct} accentHex={accent.hexPrimary} />
                </div>
              )}
            </div>

            <div className={`p-3.5 rounded-xl border ${theme.bgInset} space-y-2`}>
              <div className="flex items-center justify-between">
                <span className={`text-[10px] font-mono uppercase ${theme.textMuted}`}>Sentence Draft</span>
                <button
                  type="button"
                  onClick={onSpeak}
                  className={`inline-flex items-center gap-1 text-[11px] font-medium ${accentText}`}
                >
                  <Volume2 className="w-3.5 h-3.5" /> Speak
                </button>
              </div>
              <div className="text-xs font-medium min-h-[36px] break-words">
                {fullComposedText || (
                  <span className={`font-normal ${theme.textMuted}`}>
                    Confirmed signs automatically build here...
                  </span>
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => onNavigate('translate')}
                className={`px-3 py-2.5 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 hs-press ${accent.solid}`}
              >
                <Video className="w-3.5 h-3.5" /> Live Studio
              </button>
              <button
                type="button"
                onClick={onOpenMediaUpload}
                className={`px-3 py-2.5 rounded-xl border text-xs font-medium flex items-center justify-center gap-1.5 hs-press ${theme.btnSecondary}`}
              >
                <ImageIcon className="w-3.5 h-3.5" /> Analyze Media
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Real Backend Model & Session Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-2`}>
          <div className="flex items-center justify-between text-xs">
            <span className={theme.textMuted}>Alphabet &amp; Motion</span>
            <Cpu className={`w-4 h-4 ${accentText}`} />
          </div>
          <div className="text-lg font-bold">
            {models?.alphabet.available ? '26 Letters (A–Z)' : 'Unavailable'}
          </div>
          <div className={`text-[11px] ${theme.textMuted}`}>
            {models?.dynamic_jz.available ? 'Static A–Z + Motion J & Z Active' : 'Motion J & Z missing'}
          </div>
        </div>

        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-2`}>
          <div className="flex items-center justify-between text-xs">
            <span className={theme.textMuted}>Numbers</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-500" />
          </div>
          <div className="text-lg font-bold">
            {models?.numbers.available ? `${models.numbers.classes.length} Digits (0–9)` : 'Fallback'}
          </div>
          <div className={`text-[11px] truncate ${theme.textMuted}`}>
            {models?.numbers.available ? 'Live Webcam & Media Ready' : 'Unavailable'}
          </div>
        </div>

        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-2`}>
          <div className="flex items-center justify-between text-xs">
            <span className={theme.textMuted}>Word Vocabulary</span>
            <ShieldCheck className="w-4 h-4 text-sky-400" />
          </div>
          <div className="text-lg font-bold">
            {models?.word.available ? `${models.word.classes.length} ISL Words` : 'Unavailable'}
          </div>
          <div className={`text-[11px] truncate ${theme.textMuted}`}>
            {capabilities?.trackers.hybrid_ready ? 'Hand, Face & Body Tracking Active' : 'Check trackers'}
          </div>
        </div>

        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-2`}>
          <div className="flex items-center justify-between text-xs">
            <span className={theme.textMuted}>Saved Sessions</span>
            <History className={`w-4 h-4 ${accentText}`} />
          </div>
          <div className="text-lg font-bold">{sessionsStats.total_sessions}</div>
          <div className={`text-[11px] ${theme.textMuted}`}>
            {sessionsStats.total_words} words saved · {sessions.length > 0 ? 'Persisted locally' : 'No saved sessions yet'}
          </div>
        </div>
      </section>

      {/* Architectural SVG Diagrams Row */}
      <section className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className={`w-4 h-4 ${accentText}`} />
            <h3 className="text-sm font-semibold">Hybrid Recognition Pipeline</h3>
          </div>
          <span className={`text-[11px] font-mono ${theme.textMuted}`}>STAGE 0{activePipelineStage + 1}/04</span>
        </div>
        <PipelineDiagramSVG activeStage={activePipelineStage} accentHex={accent.hexPrimary} />
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className={`lg:col-span-5 rounded-2xl border ${theme.bgCard} ${padCard} space-y-3`}>
          <h3 className="text-sm font-semibold">21-Point Hand Landmark Topology</h3>
          <HandTopologyDiagramSVG
            activeChain={activeFingerChain}
            onSelectChain={setActiveFingerChain}
            accentHex={accent.hexPrimary}
          />
        </div>
        <div className={`lg:col-span-7 rounded-2xl border ${theme.bgCard} ${padCard} space-y-3`}>
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">Practice Coverage Atlas (A–Z &amp; 0–9)</h3>
            <span className={`text-xs ${theme.textMuted}`}>
              {masteredAlphabets.length}/26 Letters · {masteredNumbers.length}/10 Digits
            </span>
          </div>
          <DotMatrixAtlasSVG
            masteredAlphabets={masteredAlphabets}
            masteredNumbers={masteredNumbers}
            accentHex={accent.hexPrimary}
            onJump={onNavigate}
          />
        </div>
      </section>
    </div>
  );
}

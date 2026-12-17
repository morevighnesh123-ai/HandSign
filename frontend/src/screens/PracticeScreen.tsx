import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  ChevronRight,
  Film,
  Target,
  Volume2,
} from 'lucide-react';
import { CameraViewfinder } from '../components/CameraViewfinder';
import { ConfidenceBadge } from '../components/ConfidenceBadge';
import { MediaAnalyzerPanel } from '../components/MediaAnalyzerPanel';
import {
  DotMatrixGlyphSVG,
  FingerStateStrip,
  GestureTrajectorySVG,
  HandSchematicSVG,
} from '../components/StudioDiagrams';
import { ALPHABET_DATA, NUMBERS_DATA, WORD_GESTURE_CATALOG } from '../data/signCatalog';
import type {
  AccentInk,
  CameraAspectRatio,
  CameraConnectionState,
  CameraSourceMode,
  CapabilitiesResponse,
  LandmarkPayload,
  LivePredictionMessage,
  RecognitionMode,
  RecognitionState,
  RuntimePipelineMetrics,
  StudioTheme,
} from '../types/handsign';
import type { SocketConnectionStatus } from '../services/liveSocket';

export function PracticeScreen({
  theme,
  accent,
  padCard,
  capabilities,
  target,
  setTarget,
  launchMode = 'webcam',
  backendUrl = '',
  cameraProps,
  onSyncBackendMode,
  latestPrediction,
  recognitionState,
  onSpeak,
  onSaveAttemptHistory,
  addToast,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  capabilities: CapabilitiesResponse | null;
  target: { category: RecognitionMode; value: string };
  setTarget: (t: { category: RecognitionMode; value: string }) => void;
  launchMode?: 'webcam' | 'media';
  backendUrl?: string;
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
    pipelineMetrics?: RuntimePipelineMetrics;
    onStart: () => void;
    onStop: () => void;
    onToggleSource: () => void;
    onToggleLandmarks: () => void;
    onToggleMirror: () => void;
    onFlipBrowserCamera: () => void;
    aspectRatio?: CameraAspectRatio;
    onChangeAspectRatio?: (ratio: CameraAspectRatio) => void;
  };
  onSyncBackendMode: (m: RecognitionMode) => void;
  latestPrediction: LivePredictionMessage | null;
  recognitionState: RecognitionState;
  onSpeak: (text: string) => void;
  onSaveAttemptHistory: (text: string, mode: string) => void;
  addToast: (msg: string, type?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  const [inputTab, setInputTab] = useState<'webcam' | 'media'>(launchMode);
  const [attempts, setAttempts] = useState(0);
  const [matchedCount, setMatchedCount] = useState(0);
  const [lastMatch, setLastMatch] = useState<{ label: string; score: number | null; matched: boolean } | null>(null);
  const scoredEventRef = useRef<string | null>(null);

  useEffect(() => {
    setInputTab(launchMode);
  }, [launchMode]);

  useEffect(() => {
    onSyncBackendMode(target.category);
  }, [target.category, onSyncBackendMode]);

  // Evaluate REAL confirmed events from the camera stream against the active practice target.
  useEffect(() => {
    const ev = latestPrediction?.accepted_event;
    if (!ev || inputTab !== 'webcam' || cameraProps.cameraState !== 'connected') return;
    const sig = `${ev.label}:${ev.start_ms}`;
    if (scoredEventRef.current === sig) return;
    scoredEventRef.current = sig;

    const cleanLabel = ev.label.trim().toUpperCase();
    const cleanTarget = target.value.trim().toUpperCase();
    const isMatch = cleanLabel === cleanTarget;
    setAttempts((a) => a + 1);
    if (isMatch) {
      setMatchedCount((m) => m + 1);
      addToast(`Matched "${target.value}" cleanly!`, 'success');
    }
    setLastMatch({
      label: ev.label,
      score: Math.round(ev.score * 100),
      matched: isMatch,
    });
  }, [latestPrediction, inputTab, cameraProps.cameraState, target.value, addToast]);

  const options = useMemo(() => {
    if (target.category === 'alphabet') return ALPHABET_DATA.map((a) => a.letter);
    if (target.category === 'numbers') return NUMBERS_DATA.map((n) => n.num);
    const liveWords = capabilities?.supported.words;
    return liveWords && liveWords.length > 0 ? liveWords : WORD_GESTURE_CATALOG.map((w) => w.name);
  }, [target.category, capabilities]);

  const alphaMeta = target.category === 'alphabet' ? ALPHABET_DATA.find((a) => a.letter === target.value) : null;
  const numMeta = target.category === 'numbers' ? NUMBERS_DATA.find((n) => n.num === target.value) : null;
  const wordMeta =
    target.category === 'word'
      ? WORD_GESTURE_CATALOG.find((w) => w.name.toUpperCase() === target.value.toUpperCase())
      : null;

  const handleNextTarget = () => {
    const idx = options.findIndex((o) => o.toUpperCase() === target.value.toUpperCase());
    const nextVal = options[(idx + 1) % options.length] || options[0];
    setTarget({ category: target.category, value: nextVal });
    setLastMatch(null);
  };

  return (
    <div className="space-y-5 hs-enter">
      {/* Input Tab Ribbon */}
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} flex flex-wrap items-center justify-between gap-3`}>
        <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
          <button
            type="button"
            onClick={() => setInputTab('webcam')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium hs-press ${
              inputTab === 'webcam' ? accent.solid : theme.textMuted
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            <span>Live Webcam Practice</span>
          </button>
          <button
            type="button"
            onClick={() => setInputTab('media')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium hs-press ${
              inputTab === 'media' ? accent.solid : theme.textMuted
            }`}
          >
            <Film className="w-3.5 h-3.5" />
            <span>Image / Video Analyzer</span>
          </button>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono">
          <span className={`px-2.5 py-1 rounded-md border ${theme.bgInset}`}>
            Session Score: {matchedCount}/{attempts}
          </span>
        </div>
      </div>

      {inputTab === 'media' ? (
        <MediaAnalyzerPanel
          theme={theme}
          accent={accent}
          padCard={padCard}
          backendUrl={backendUrl}
          defaultRoute={target.category}
          onAppendResult={(text, mode) => onSaveAttemptHistory(text, mode)}
          addToast={addToast}
        />
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left: Practice Target Prompt Card */}
          <div className={`lg:col-span-5 rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
            <div className="flex items-center justify-between">
              <span className={`text-[10px] font-mono uppercase tracking-[0.12em] ${theme.textMuted}`}>
                Target Sign
              </span>
              <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
                {(['alphabet', 'numbers', 'word'] as RecognitionMode[]).map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => {
                      const nextList =
                        cat === 'alphabet'
                          ? ALPHABET_DATA.map((a) => a.letter)
                          : cat === 'numbers'
                          ? NUMBERS_DATA.map((n) => n.num)
                          : capabilities?.supported.words?.length
                          ? capabilities.supported.words
                          : WORD_GESTURE_CATALOG.map((w) => w.name);
                      setTarget({ category: cat, value: nextList[0] });
                      setLastMatch(null);
                    }}
                    className={`px-2 py-1 rounded text-[10.5px] capitalize ${
                      target.category === cat ? accent.solid : theme.textMuted
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            <div className={`p-4 rounded-xl border ${theme.bgInset} flex items-center justify-between gap-4`}>
              <div className="flex items-center gap-3.5 min-w-0">
                <div className={`p-2.5 rounded-xl border shrink-0 ${theme.bgCard}`}>
                  <DotMatrixGlyphSVG char={target.value} accentHex={accent.hexPrimary} size={36} />
                </div>
                <div className="min-w-0">
                  <div className="text-2xl font-bold truncate">{target.value}</div>
                  <div className={`text-[11px] capitalize ${theme.textMuted}`}>{target.category} Practice</div>
                </div>
              </div>
              {alphaMeta && (
                <HandSchematicSVG
                  fingers={alphaMeta.fingers}
                  secondaryFingers={alphaMeta.secondaryFingers}
                  twoHands={alphaMeta.twoHands}
                  touching={alphaMeta.touching}
                  curve={alphaMeta.curve}
                  dynamic={alphaMeta.type === 'dynamic'}
                  accentHex={accent.hexPrimary}
                  size={52}
                />
              )}
              {numMeta && (
                <HandSchematicSVG fingers={numMeta.fingers} curve={numMeta.curve} accentHex={accent.hexPrimary} size={56} />
              )}
              {wordMeta && <GestureTrajectorySVG trajectory={wordMeta.trajectory} accentHex={accent.hexPrimary} />}
            </div>

            {(alphaMeta || numMeta) && (
              <FingerStateStrip
                fingers={(alphaMeta || numMeta)!.fingers}
                accentHex={accent.hexPrimary}
                textMuted={theme.textMuted}
              />
            )}

            <p className={`text-xs leading-relaxed ${theme.textMuted}`}>
              {alphaMeta?.tip || numMeta?.desc || wordMeta?.movement || 'Perform this sign clearly in the camera zone.'}
            </p>

            <div className="flex flex-wrap items-center gap-2">
              <select
                value={target.value}
                onChange={(e) => {
                  setTarget({ category: target.category, value: e.target.value });
                  setLastMatch(null);
                }}
                className={`flex-1 px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
              >
                {options.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => onSpeak(target.value)}
                className={`p-2 rounded-lg border hs-press ${theme.btnSecondary}`}
                title="Hear target pronunciation"
              >
                <Volume2 className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={handleNextTarget}
                className={`inline-flex items-center gap-1 px-3 py-2 rounded-lg text-xs font-semibold hs-press ${accent.solid}`}
              >
                <span>Next</span>
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Right: Real Live Camera Feedback */}
          <div className={`lg:col-span-7 rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
            <CameraViewfinder
              theme={theme}
              accent={accent}
              {...cameraProps}
              latestPrediction={latestPrediction}
              recognitionState={recognitionState}
            />

            <div className={`p-4 rounded-xl border ${theme.bgInset} flex flex-wrap items-center justify-between gap-3`}>
              <div className="flex items-center gap-2.5">
                <Target className="w-4 h-4" style={{ color: accent.hexPrimary }} />
                <div>
                  <div className="text-xs font-semibold">
                    {lastMatch
                      ? lastMatch.matched
                        ? `Target "${target.value}" Verified`
                        : `Recognized "${lastMatch.label}" instead of "${target.value}"`
                      : `Live candidate: ${latestPrediction?.candidate || '—'}`}
                  </div>
                  <div className={`text-[11px] ${theme.textMuted}`}>
                    {lastMatch?.score !== null && lastMatch?.score !== undefined
                      ? `Confirmed event score: ${lastMatch.score}%`
                      : latestPrediction?.reason || 'Start webcam to test with live MediaPipe evaluation'}
                  </div>
                </div>
              </div>
              <div className="flex items-center gap-2">
                {lastMatch?.matched && <CheckCircle2 className="w-5 h-5 text-emerald-500" />}
                <ConfidenceBadge
                  state={cameraProps.cameraState === 'connected' ? recognitionState : 'DISCONNECTED'}
                  themeMode={theme.mode}
                  compact
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

import React from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Maximize2,
  RefreshCw,
  ShieldAlert,
  Wifi,
} from 'lucide-react';
import { RealLandmarkCanvas } from './RealLandmarkCanvas';
import { ConfidenceBadge } from './ConfidenceBadge';
import type {
  AccentInk,
  CameraAspectRatio,
  CameraConnectionState,
  CameraSourceMode,
  LandmarkPayload,
  LivePredictionMessage,
  RecognitionState,
  RuntimePipelineMetrics,
  StudioTheme,
} from '../types/handsign';
import type { SocketConnectionStatus } from '../services/liveSocket';

export interface CameraViewfinderProps {
  theme: StudioTheme;
  accent: AccentInk;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  cameraState: CameraConnectionState;
  cameraSource: CameraSourceMode;
  socketStatus: SocketConnectionStatus;
  hostPreviewUrl: string | null;
  errorMessage: string | null;
  mirrorCamera: boolean;
  showLandmarks: boolean;
  showLinks: boolean;
  latestPrediction: LivePredictionMessage | null;
  pipelineMetrics?: RuntimePipelineMetrics;
  landmarkSubRef?: React.MutableRefObject<((payload: LandmarkPayload | null) => void) | null>;
  subscribeLandmarks?: (listener: (payload: LandmarkPayload | null) => void) => () => void;
  recognitionState: RecognitionState;
  onStart: () => void;
  onStop: () => void;
  onToggleSource: () => void;
  onToggleLandmarks: () => void;
  onToggleMirror: () => void;
  onFullscreen?: () => void;
  onFlipBrowserCamera?: () => void;
  aspectRatio?: CameraAspectRatio;
  onChangeAspectRatio?: (ratio: CameraAspectRatio) => void;
  compactToolbar?: boolean;
  fillContainer?: boolean;
}

const ASPECT_OPTIONS: Array<{ id: CameraAspectRatio; label: string }> = [
  { id: 'auto', label: 'Auto' },
  { id: '16:9', label: '16:9' },
  { id: '4:3', label: '4:3' },
  { id: '1:1', label: '1:1' },
];

export const CameraViewfinder: React.FC<CameraViewfinderProps> = ({
  theme,
  accent,
  videoRef,
  cameraState,
  cameraSource,
  socketStatus,
  hostPreviewUrl,
  errorMessage,
  mirrorCamera,
  showLandmarks,
  showLinks,
  latestPrediction,
  pipelineMetrics,
  landmarkSubRef,
  subscribeLandmarks,
  recognitionState,
  onStart,
  onStop,
  onToggleSource,
  onToggleLandmarks,
  onToggleMirror,
  onFullscreen,
  onFlipBrowserCamera,
  aspectRatio = 'auto',
  onChangeAspectRatio,
  compactToolbar = false,
  fillContainer = false,
}) => {
  const accentSoft = theme.mode === 'dark' ? accent.softDark : accent.softLight;
  const isConnected = cameraState === 'connected';
  const handsCount = latestPrediction?.detected_hands ?? 0;
  const modalities = latestPrediction?.hybrid_modalities ?? [];
  const displayedFps =
    pipelineMetrics && pipelineMetrics.processedFps > 0
      ? pipelineMetrics.processedFps
      : latestPrediction?.fps ?? null;

  const isCustomAspect = aspectRatio !== 'auto';
  const effectiveFitMode: 'cover' | 'contain' = fillContainer || isCustomAspect ? 'cover' : 'contain';
  const fitClass = effectiveFitMode === 'cover' ? 'object-cover' : 'object-contain';
  const sourceWidth = videoRef.current?.videoWidth || latestPrediction?.resolution?.[0] || 640;
  const sourceHeight = videoRef.current?.videoHeight || latestPrediction?.resolution?.[1] || 480;
  const aspectClass =
    aspectRatio === '16:9'
      ? 'aspect-video'
      : aspectRatio === '4:3'
      ? 'aspect-[4/3]'
      : aspectRatio === '1:1'
      ? 'aspect-square'
      : fillContainer
      ? 'w-full h-full'
      : 'aspect-[4/3] sm:aspect-video';

  return (
    <div className={fillContainer ? 'flex-1 min-h-0 w-full h-full flex flex-col gap-2.5' : 'space-y-3'}>
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-1.5">
          {!isConnected ? (
            <button
              type="button"
              onClick={onStart}
              className={`min-h-[40px] sm:min-h-[34px] inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold hs-press ${accent.solid}`}
            >
              <Camera className="w-3.5 h-3.5" />
              <span>{cameraState === 'initializing' ? 'Starting...' : 'Start Camera'}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onStop}
              className="min-h-[40px] sm:min-h-[34px] inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold hs-press"
            >
              <CameraOff className="w-3.5 h-3.5" />
              <span>Stop Camera</span>
            </button>
          )}

          <button
            type="button"
            onClick={onToggleSource}
            className={`inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}
            title="Switch between Browser Device Camera and Host PC Webcam"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{cameraSource === 'browser' ? 'Device Cam' : 'Host Cam'}</span>
          </button>

          {cameraSource === 'browser' && onFlipBrowserCamera && (
            <button
              type="button"
              onClick={onFlipBrowserCamera}
              className={`p-2 rounded-lg border text-xs hs-press ${theme.btnSecondary}`}
              title="Flip Front / Rear Camera (Mobile)"
              aria-label="Flip Front or Rear Camera"
            >
              <FlipHorizontal2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleLandmarks}
            className={`inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg border text-xs font-medium hs-press ${
              showLandmarks ? accentSoft : theme.btnSecondary
            }`}
            title="Toggle landmark overlay (tracking remains active)"
            aria-label="Toggle landmark overlay"
          >
            {showLandmarks ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            {!compactToolbar && <span className="hidden md:inline">Landmarks</span>}
          </button>

          <button
            type="button"
            onClick={onToggleMirror}
            className={`px-2.5 py-2 rounded-lg border text-xs font-medium hs-press ${
              mirrorCamera ? accentSoft : theme.btnSecondary
            }`}
            title="Mirror preview horizontally"
          >
            Mirror
          </button>

          {onChangeAspectRatio && (
            <label className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-lg border text-[11px] font-mono ${theme.bgInset}`}>
              <span className={`hidden sm:inline ${theme.textMuted}`}>Ratio</span>
              <select
                aria-label="Camera aspect ratio"
                value={aspectRatio}
                onChange={(e) => onChangeAspectRatio(e.target.value as CameraAspectRatio)}
                className="bg-transparent outline-none cursor-pointer font-mono text-[11px]"
              >
                {ASPECT_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id} className="bg-zinc-900 text-zinc-100">
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>
          )}

          {onFullscreen && (
            <button
              type="button"
              onClick={onFullscreen}
              className={`p-2 rounded-lg border hs-press ${theme.btnSecondary}`}
              title="Expand Camera Window (F)"
              aria-label="Fullscreen camera"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Viewfinder Surface */}
      <div
        className={`relative rounded-xl overflow-hidden bg-[#070709] border border-white/[0.08] flex items-center justify-center ${
          fillContainer ? 'flex-1 min-h-0 w-full h-full' : `${aspectClass} min-h-[210px] w-full`
        }`}
        style={{ backgroundImage: 'radial-gradient(rgba(255,255,255,0.06) 1px, transparent 1px)', backgroundSize: '18px 18px' }}
      >
        <div
          className={`relative flex items-center justify-center overflow-hidden ${
            fillContainer && isCustomAspect
              ? `${aspectClass} h-full max-w-full max-h-full w-auto mx-auto rounded-lg`
              : 'w-full h-full'
          }`}
        >
          {cameraSource === 'browser' ? (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`w-full h-full ${fitClass} ${isConnected ? 'opacity-100' : 'opacity-0'} ${
                mirrorCamera ? 'scale-x-[-1]' : ''
              }`}
            />
          ) : hostPreviewUrl && isConnected ? (
            <img
              src={hostPreviewUrl}
              alt="Host PC Webcam stream"
              className={`w-full h-full ${fitClass} ${mirrorCamera ? 'scale-x-[-1]' : ''}`}
            />
          ) : null}

          {isConnected && (
            <RealLandmarkCanvas
              landmarks={latestPrediction?.landmarks || null}
              visible={showLandmarks}
              showLinks={showLinks}
              mirrored={mirrorCamera}
              accentHex={accent.hexPrimary}
              frameWidth={sourceWidth}
              frameHeight={sourceHeight}
              fitMode={effectiveFitMode}
              landmarkSubRef={landmarkSubRef}
              subscribeLandmarks={subscribeLandmarks}
            />
          )}
        </div>

        {/* Top Telemetry HUD */}
        <div className="absolute top-2.5 left-2.5 right-2.5 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="px-2 py-0.5 rounded-md bg-black/65 border border-white/10 text-[10px] font-mono text-zinc-200 flex items-center gap-1.5 backdrop-blur-sm">
              <Wifi className={`w-3 h-3 ${socketStatus === 'connected' ? 'text-emerald-400' : 'text-amber-400'}`} />
              <span>{socketStatus.toUpperCase()}</span>
            </span>
            {isConnected && (
              <span className="px-2 py-0.5 rounded-md bg-black/65 border border-white/10 text-[10px] font-mono text-zinc-300 backdrop-blur-sm">
                {handsCount} {handsCount === 1 ? 'HAND' : 'HANDS'}
                {modalities.length > 0 ? ` · ${modalities.join('+')}` : ''}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {isConnected && (
              <span className="px-2 py-0.5 rounded-md bg-black/65 border border-white/10 text-[10px] font-mono text-zinc-300 backdrop-blur-sm">
                {displayedFps != null ? displayedFps.toFixed(0) : '—'} FPS · {latestPrediction?.processing_ms?.toFixed(0) || '—'} ms
              </span>
            )}
            <ConfidenceBadge
              state={isConnected ? recognitionState : 'DISCONNECTED'}
              lifecycleState={latestPrediction?.lifecycle_state}
              compact
            />
          </div>
        </div>

        {/* Empty / Error / Permission Instructions Overlay */}
        {!isConnected && (
          <div className="absolute inset-0 flex items-center justify-center p-5 text-center">
            {cameraState === 'permission_denied' || cameraState === 'https_required' || cameraState === 'error' ? (
              <div className="max-w-md rounded-xl border border-amber-500/35 bg-black/80 p-4 space-y-2.5 backdrop-blur-sm">
                <div className="flex items-center justify-center gap-2 text-amber-400 text-xs font-semibold">
                  {cameraState === 'https_required' ? <ShieldAlert className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
                  <span>
                    {cameraState === 'https_required'
                      ? 'HTTPS Required for Phone Browser Camera'
                      : cameraState === 'permission_denied'
                      ? 'Camera Permission Blocked'
                      : 'Camera Connection Issue'}
                  </span>
                </div>
                <p className="text-[11px] text-zinc-300 leading-relaxed">{errorMessage}</p>
                <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={onStart}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${accent.solid}`}
                  >
                    Retry
                  </button>
                  {cameraSource === 'browser' && (
                    <button
                      type="button"
                      onClick={() => {
                        onToggleSource();
                      }}
                      className="px-3 py-1.5 rounded-lg border border-white/20 text-zinc-200 hover:bg-white/10 text-xs font-medium"
                    >
                      Use Host PC Webcam Instead
                    </button>
                  )}
                </div>
              </div>
            ) : (
              <div className="space-y-2 max-w-xs">
                <Camera className="w-8 h-8 mx-auto text-zinc-400" />
                <div className="text-xs font-semibold text-zinc-100">
                  {cameraState === 'initializing'
                    ? 'Connecting to camera and Python backend...'
                    : `Ready · ${cameraSource === 'browser' ? 'Device Browser Camera' : 'Host PC Webcam'}`}
                </div>
                <p className="text-[11px] text-zinc-400">
                  Press Start Camera to begin live MediaPipe tracking. Chest-to-head framing improves Word Mode.
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

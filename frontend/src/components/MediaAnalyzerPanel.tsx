import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Film,
  Image as ImageIcon,
  Play,
  RefreshCw,
  Square,
  Upload,
} from 'lucide-react';
import {
  analyzeImageFile,
  cancelVideoAnalysisJob,
  pollVideoAnalysisJob,
  startVideoAnalysisJob,
} from '../services/apiClient';
import { ConfidenceBadge } from './ConfidenceBadge';
import { ConfidenceDotMeterSVG } from './StudioDiagrams';
import type {
  AccentInk,
  ImageAnalysisResponse,
  RecognitionMode,
  StudioTheme,
  VideoJobStatus,
} from '../types/handsign';

export function MediaAnalyzerPanel({
  theme,
  accent,
  padCard,
  backendUrl,
  defaultRoute = 'alphabet',
  onAppendResult,
  addToast,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  backendUrl: string;
  defaultRoute?: RecognitionMode;
  onAppendResult?: (text: string, mode: string) => void;
  addToast: (msg: string, type?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  const [mediaKind, setMediaKind] = useState<'image' | 'video'>('video');
  const [route, setRoute] = useState<RecognitionMode>(defaultRoute);

  // Image analysis state
  const [imgFile, setImgFile] = useState<File | null>(null);
  const [imgPreviewUrl, setImgPreviewUrl] = useState<string>('');
  const [imgLoading, setImgLoading] = useState(false);
  const [imgResult, setImgResult] = useState<ImageAnalysisResponse | null>(null);

  // Video analysis state
  const [vidFile, setVidFile] = useState<File | null>(null);
  const [vidPreviewUrl, setVidPreviewUrl] = useState<string>('');
  const [vidJob, setVidJob] = useState<VideoJobStatus | null>(null);

  const imgInputRef = useRef<HTMLInputElement | null>(null);
  const vidInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
      if (imgPreviewUrl) URL.revokeObjectURL(imgPreviewUrl);
      if (vidPreviewUrl) URL.revokeObjectURL(vidPreviewUrl);
    };
  }, [imgPreviewUrl, vidPreviewUrl]);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const handleImagePick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (imgPreviewUrl) URL.revokeObjectURL(imgPreviewUrl);
    setImgPreviewUrl(URL.createObjectURL(file));
    setImgFile(file);
    setImgResult(null);
  };

  const handleVideoPick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopPolling();
    if (vidPreviewUrl) URL.revokeObjectURL(vidPreviewUrl);
    setVidPreviewUrl(URL.createObjectURL(file));
    setVidFile(file);
    setVidJob(null);
  };

  const runImageAnalysis = async () => {
    if (!imgFile) return;
    setImgLoading(true);
    setImgResult(null);
    try {
      const targetRoute = route === 'word' ? 'alphabet' : route;
      const res = await analyzeImageFile(imgFile, targetRoute, true, backendUrl);
      setImgResult(res);
      if (!res.ok) {
        addToast(res.error || 'Image analysis notice.', 'warning');
      } else {
        addToast(`Image analyzed (${res.decision?.state || 'complete'}).`, 'success');
      }
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Image analysis failed.', 'error');
    } finally {
      setImgLoading(false);
    }
  };

  const runVideoAnalysis = async () => {
    if (!vidFile) return;
    stopPolling();
    try {
      const initial = await startVideoAnalysisJob(vidFile, route, backendUrl);
      setVidJob(initial);
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const next = await pollVideoAnalysisJob(initial.job_id, backendUrl);
          setVidJob(next);
          if (['completed', 'cancelled', 'error'].includes(next.status)) {
            stopPolling();
            if (next.status === 'completed') {
              addToast('Video analysis finished.', 'success');
            } else if (next.status === 'error') {
              addToast(next.error || 'Video processing error.', 'error');
            }
          }
        } catch (err) {
          stopPolling();
          addToast(err instanceof Error ? err.message : 'Lost connection while polling video job.', 'error');
        }
      }, 450);
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Unable to start video analysis.', 'error');
    }
  };

  const handleCancelVideo = async () => {
    if (!vidJob) return;
    try {
      const cancelled = await cancelVideoAnalysisJob(vidJob.job_id, backendUrl);
      setVidJob(cancelled);
      addToast('Cancellation requested.', 'info');
    } catch {
      // Ignore cancel failure.
    }
  };

  const isRunningVideo = vidJob?.status === 'queued' || vidJob?.status === 'running' || vidJob?.status === 'cancelling';
  const accentText = theme.mode === 'dark' ? accent.textDark : accent.textLight;

  return (
    <div className="space-y-5 hs-enter">
      {/* Top Bar: Image vs Video & Recognition Route */}
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} flex flex-wrap items-center justify-between gap-3`}>
        <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
          <button
            type="button"
            onClick={() => setMediaKind('image')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium hs-press ${
              mediaKind === 'image' ? accent.solid : theme.textMuted
            }`}
          >
            <ImageIcon className="w-3.5 h-3.5" />
            <span>Static Image</span>
          </button>
          <button
            type="button"
            onClick={() => setMediaKind('video')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium hs-press ${
              mediaKind === 'video' ? accent.solid : theme.textMuted
            }`}
          >
            <Film className="w-3.5 h-3.5" />
            <span>Temporal Video</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className={`text-[11px] ${theme.textMuted}`}>Route:</span>
          <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
            {(['alphabet', 'numbers', 'word'] as RecognitionMode[]).map((r) => {
              const disabled = mediaKind === 'image' && r === 'word';
              return (
                <button
                  key={r}
                  type="button"
                  disabled={disabled}
                  onClick={() => setRoute(r)}
                  title={disabled ? 'Word gestures require temporal video frames' : `Use ${r} model`}
                  className={`px-2.5 py-1 rounded-md text-[11px] font-medium capitalize disabled:opacity-40 ${
                    route === r ? accent.solid : theme.textMuted
                  }`}
                >
                  {r === 'word' ? 'Word' : r}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {mediaKind === 'image' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className={`lg:col-span-5 rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
            <div>
              <h3 className="text-sm font-semibold">Upload Image for Static Hybrid Analysis</h3>
              <p className={`text-xs mt-1 ${theme.textMuted}`}>
                Detects hand, face, and upper-body landmarks on a single image. Dynamic J/Z and temporal Word signs require Video Analysis.
              </p>
            </div>
            <input ref={imgInputRef} type="file" accept="image/*" onChange={handleImagePick} className="hidden" />
            <button
              type="button"
              onClick={() => imgInputRef.current?.click()}
              className={`w-full p-5 rounded-xl border border-dashed ${theme.borderHairline} hover:border-current/40 text-center space-y-2 ${theme.bgInset}`}
            >
              <Upload className={`w-5 h-5 mx-auto ${accentText}`} />
              <div className="text-xs font-semibold truncate">{imgFile ? imgFile.name : 'Choose Image (.jpg, .png, .webp)'}</div>
              <div className={`text-[11px] ${theme.textMuted}`}>Processed locally by HandSign Python engine</div>
            </button>
            <button
              type="button"
              onClick={runImageAnalysis}
              disabled={!imgFile || imgLoading}
              className={`w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-xs font-semibold disabled:opacity-50 hs-press ${accent.solid}`}
            >
              {imgLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              <span>{imgLoading ? 'Running Holistic Detection...' : 'Analyze Image'}</span>
            </button>
          </div>

          <div className={`lg:col-span-7 rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
            <div className="rounded-xl overflow-hidden bg-[#070709] border border-white/[0.08] aspect-video flex items-center justify-center">
              {imgResult?.overlay_image ? (
                <img src={imgResult.overlay_image} alt="Landmark overlay preview" className="w-full h-full object-contain" />
              ) : imgPreviewUrl ? (
                <img src={imgPreviewUrl} alt="Uploaded preview" className="w-full h-full object-contain" />
              ) : (
                <div className="text-xs text-zinc-400">Upload a JPG or PNG image to inspect detected landmarks and prediction.</div>
              )}
            </div>

            {imgResult && imgResult.decision && (
              <div className={`p-4 rounded-xl border ${theme.bgInset} space-y-3`}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-3">
                    <ConfidenceBadge state={imgResult.decision.state} />
                    <span className="text-2xl font-bold">
                      {imgResult.decision.display_label || imgResult.decision.candidate || 'No Label'}
                    </span>
                  </div>
                  {imgResult.decision.label && onAppendResult && (
                    <button
                      type="button"
                      onClick={() => onAppendResult(imgResult.decision!.label!, route)}
                      className={`px-3 py-1.5 rounded-lg border text-xs font-medium ${theme.btnSecondary}`}
                    >
                      Add to Sentence
                    </button>
                  )}
                </div>

                {imgResult.decision.confidence !== null && (
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] font-mono">
                      <span className={theme.textMuted}>SCORE ({imgResult.decision.reason})</span>
                      <span>{Math.round(imgResult.decision.confidence * 100)}%</span>
                    </div>
                    <ConfidenceDotMeterSVG value={imgResult.decision.confidence * 100} accentHex={accent.hexPrimary} />
                  </div>
                )}

                <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                  <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>Hands: {imgResult.detected_hands}</span>
                  <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>Face: {imgResult.face_detected ? 'Yes' : 'No'}</span>
                  <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>Body: {imgResult.body_detected ? 'Yes' : 'No'}</span>
                  {imgResult.timing_ms && (
                    <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>
                      {imgResult.timing_ms.total.toFixed(0)} ms
                    </span>
                  )}
                </div>

                {imgResult.context_limitations && imgResult.context_limitations.length > 0 && (
                  <div className={`text-[11px] space-y-1 pt-1 ${theme.textMuted}`}>
                    {imgResult.context_limitations.map((note, idx) => (
                      <div key={idx} className="flex items-start gap-1.5">
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-500 shrink-0 mt-0.5" />
                        <span>{note}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className={`lg:col-span-5 rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
            <div>
              <h3 className="text-sm font-semibold">Upload Recorded Video Clip</h3>
              <p className={`text-xs mt-1 ${theme.textMuted}`}>
                Runs frame-by-frame streaming analysis via PyAV/OpenCV with temporal stabilization, dynamic J/Z tracking, and Body-Aware Word Mode.
              </p>
            </div>
            <input ref={vidInputRef} type="file" accept="video/*" onChange={handleVideoPick} className="hidden" />
            <button
              type="button"
              onClick={() => vidInputRef.current?.click()}
              className={`w-full p-5 rounded-xl border border-dashed ${theme.borderHairline} hover:border-current/40 text-center space-y-2 ${theme.bgInset}`}
            >
              <Upload className={`w-5 h-5 mx-auto ${accentText}`} />
              <div className="text-xs font-semibold truncate">{vidFile ? vidFile.name : 'Choose Video (.mp4, .mov, .webm)'}</div>
              <div className={`text-[11px] ${theme.textMuted}`}>
                {vidFile ? `${(vidFile.size / (1024 * 1024)).toFixed(2)} MB` : 'Streamed without loading full file into RAM'}
              </div>
            </button>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={runVideoAnalysis}
                disabled={!vidFile || isRunningVideo}
                className={`flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-xs font-semibold disabled:opacity-50 hs-press ${accent.solid}`}
              >
                {isRunningVideo ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                <span>{isRunningVideo ? `Analyzing ${vidJob?.progress_pct ?? 0}%` : 'Analyze Video'}</span>
              </button>
              {isRunningVideo && (
                <button
                  type="button"
                  onClick={handleCancelVideo}
                  className={`px-3 py-2.5 rounded-lg border text-xs font-medium ${theme.btnSecondary}`}
                >
                  <Square className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>

          <div className={`lg:col-span-7 rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
            <div className="rounded-xl overflow-hidden bg-[#070709] border border-white/[0.08] aspect-video flex items-center justify-center">
              {vidPreviewUrl ? (
                <video src={vidPreviewUrl} controls className="w-full h-full object-contain" />
              ) : (
                <div className="text-xs text-zinc-400">Select a local video clip to run temporal sign detection.</div>
              )}
            </div>

            {vidJob && (
              <div className={`p-4 rounded-xl border ${theme.bgInset} space-y-3`}>
                <div className="flex items-center justify-between text-xs font-mono">
                  <span>Status: {vidJob.status.toUpperCase()}</span>
                  <span>
                    {vidJob.processed_frames}
                    {vidJob.total_frames ? ` / ${vidJob.total_frames}` : ''} frames ({vidJob.progress_pct}%)
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-black/30 overflow-hidden">
                  <div
                    className="h-full transition-all duration-200"
                    style={{ width: `${vidJob.progress_pct}%`, backgroundColor: accent.hexPrimary }}
                  />
                </div>

                {vidJob.result && (
                  <div className="space-y-3 pt-1">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <div className={`text-[10px] font-mono uppercase ${theme.textMuted}`}>Confirmed Sequence</div>
                        <div className="text-sm font-bold mt-0.5">
                          {vidJob.result.confirmed_sequence.length > 0
                            ? vidJob.result.confirmed_sequence.join(route === 'word' ? ' ' : '')
                            : 'No confirmed signs detected'}
                        </div>
                      </div>
                      {vidJob.result.confirmed_sequence.length > 0 && onAppendResult && (
                        <button
                          type="button"
                          onClick={() =>
                            onAppendResult(
                              vidJob.result!.confirmed_sequence.join(route === 'word' ? ' ' : ''),
                              route
                            )
                          }
                          className={`px-3 py-1.5 rounded-lg border text-xs font-medium ${theme.btnSecondary}`}
                        >
                          Send to Sentence
                        </button>
                      )}
                    </div>

                    <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                      <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>
                        Hands frames: {vidJob.result.frames_with_hands}
                      </span>
                      <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>
                        Body frames: {vidJob.result.frames_with_body}
                      </span>
                      <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>
                        Face frames: {vidJob.result.frames_with_face}
                      </span>
                      <span className={`px-2 py-0.5 rounded border ${theme.bgCard}`}>
                        Avg: {vidJob.result.avg_frame_ms} ms/frame
                      </span>
                    </div>

                    {vidJob.result.events.length > 0 && (
                      <div className="space-y-1.5 max-h-44 overflow-y-auto">
                        {vidJob.result.events.map((ev, i) => (
                          <div
                            key={i}
                            className={`px-2.5 py-2 rounded-lg border text-xs flex flex-wrap items-center justify-between gap-2 ${theme.bgCard}`}
                          >
                            <div className="flex items-center gap-2">
                              <ConfidenceBadge state={ev.state} compact />
                              <span className="font-semibold">{ev.label || ev.candidate || '—'}</span>
                            </div>
                            <span className={`text-[10.5px] font-mono ${theme.textMuted}`}>
                              {(ev.start_ms / 1000).toFixed(2)}s–{(ev.end_ms / 1000).toFixed(2)}s
                              {ev.confidence !== null ? ` · ${Math.round(ev.confidence * 100)}%` : ''}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

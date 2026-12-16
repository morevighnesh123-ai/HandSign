import React, { useEffect, useState } from 'react';
import {
  Camera,
  Check,
  Cpu,
  Download,
  Eye,
  Palette,
  RefreshCw,
  Server,
  Smartphone,
  Volume2,
  Wifi,
} from 'lucide-react';
import { OpticalApertureSketchSVG } from '../components/StudioDiagrams';
import { ACCENT_INKS, STUDIO_THEMES } from '../theme/studioTokens';
import {
  getSavedBackendUrl,
  isLoopbackHost,
  saveBackendUrlSync,
  validateBackendUrl,
} from '../services/backendConnection';
import { listBrowserCameras, type BrowserCameraDevice } from '../services/cameraService';
import { detectPlatform } from '../services/platform';
import { recognitionEngine } from '../services/recognitionEngine';
import type { TauriBackendStatus } from '../services/tauriBackend';
import type {
  AccentId,
  AccentInk,
  CameraAspectRatio,
  CapabilitiesResponse,
  StudioSettings,
  StudioTheme,
  ThemeId,
} from '../types/handsign';

export function SettingsScreen({
  theme,
  accent,
  padCard,
  themeId,
  setThemeId,
  accentId,
  setAccentId,
  settings,
  setSettings,
  capabilities,
  tauriBackend,
  onRestartTauriBackend,
  onBackendChanged,
  onInstallPwa,
  canInstallPwa,
  addToast,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  themeId: ThemeId;
  setThemeId: (t: ThemeId) => void;
  accentId: AccentId;
  setAccentId: (a: AccentId) => void;
  settings: StudioSettings;
  setSettings: React.Dispatch<React.SetStateAction<StudioSettings>>;
  capabilities: CapabilitiesResponse | null;
  tauriBackend?: TauriBackendStatus | null;
  onRestartTauriBackend?: () => void;
  onBackendChanged: () => void;
  onInstallPwa: () => void;
  canInstallPwa: boolean;
  addToast: (msg: string, type?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  const [section, setSection] = useState<'Connection' | 'Camera' | 'Recognition' | 'Speech' | 'Appearance'>('Connection');
  const [urlDraft, setUrlDraft] = useState(settings.backendUrl);
  const [testingConn, setTestingConn] = useState(false);
  const [connStatus, setConnStatus] = useState<string | null>(null);
  const [browserCams, setBrowserCams] = useState<BrowserCameraDevice[]>([]);
  const [hostCams, setHostCams] = useState<Array<{ index: number; label: string; width: number; height: number }>>([]);
  const [probingCams, setProbingCams] = useState(false);

  useEffect(() => {
    setUrlDraft(settings.backendUrl);
  }, [settings.backendUrl]);

  useEffect(() => {
    listBrowserCameras().then(setBrowserCams).catch(() => {});
  }, []);

  const handleTestAndSaveBackend = async (nextUrl: string) => {
    setTestingConn(true);
    setConnStatus(null);
    const validation = validateBackendUrl(nextUrl);
    if (!validation.ok) {
      setTestingConn(false);
      setConnStatus(`Invalid URL: ${validation.error}`);
      addToast(validation.error || 'Invalid backend URL.', 'error');
      return;
    }
    const clean = saveBackendUrlSync(validation.normalized);
    setUrlDraft(clean);
    setSettings((s) => ({ ...s, backendUrl: clean }));
    if (validation.warning) {
      addToast(validation.warning, 'warning');
    }
    try {
      const t0 = performance.now();
      const health = await recognitionEngine.checkHealth(clean);
      const rtt = Math.round(performance.now() - t0);
      const caps = await recognitionEngine.getCapabilities(clean);
      const capSummary = `${caps.supported.letters.length} letters · ${caps.supported.numbers.length} digits · ${caps.supported.words.length} words`;
      setConnStatus(`Connected (${health.engine}) · ${rtt} ms RTT · ${capSummary} · Platform: ${detectPlatform()}`);
      addToast(`Connected in ${rtt} ms (${capSummary}).`, 'success');
      onBackendChanged();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to connect';
      setConnStatus(`Failed: ${msg}`);
      addToast(msg, 'error');
    } finally {
      setTestingConn(false);
    }
  };

  const handleProbeHostCameras = async () => {
    setProbingCams(true);
    try {
      const cams = await recognitionEngine.getHostCameras(settings.backendUrl);
      setHostCams(cams);
      addToast(`Found ${cams.length} host camera(s).`, 'info');
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Failed to probe host cameras.', 'error');
    } finally {
      setProbingCams(false);
    }
  };

  const sections: Array<{ id: typeof section; icon: React.ReactNode }> = [
    { id: 'Connection', icon: <Server className="w-3.5 h-3.5" /> },
    { id: 'Camera', icon: <Camera className="w-3.5 h-3.5" /> },
    { id: 'Recognition', icon: <Cpu className="w-3.5 h-3.5" /> },
    { id: 'Speech', icon: <Volume2 className="w-3.5 h-3.5" /> },
    { id: 'Appearance', icon: <Palette className="w-3.5 h-3.5" /> },
  ];

  const accentSoft = theme.mode === 'dark' ? accent.softDark : accent.softLight;

  return (
    <div className="space-y-5 hs-enter">
      {/* Section Tabs */}
      <div className={`rounded-2xl border ${theme.bgCard} p-2 flex flex-wrap gap-1.5`}>
        {sections.map((s) => (
          <button
            key={s.id}
            type="button"
            onClick={() => setSection(s.id)}
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium hs-press ${
              section === s.id ? accent.solid : `${theme.textMuted} ${theme.hoverRow}`
            }`}
          >
            {s.icon}
            <span>{s.id}</span>
          </button>
        ))}
      </div>

      {section === 'Connection' && (
        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-5`}>
          {detectPlatform() === 'tauri' ? (
            <div className="space-y-4">
              <div className="space-y-1">
                <h3 className="text-sm font-semibold">Managed Windows Desktop Recognition Engine</h3>
                <p className={`text-xs ${theme.textMuted}`}>
                  HandSign automatically launches and monitors its private loopback Python backend when the desktop app starts and stops it when you exit.
                </p>
              </div>
              <div className={`p-3.5 rounded-xl border ${theme.bgInset} grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs`}>
                <div>
                  <div className={`text-[10px] font-mono ${theme.textMuted}`}>STATUS</div>
                  <div className="font-semibold capitalize mt-0.5">{tauriBackend?.phase || 'starting'}</div>
                </div>
                <div>
                  <div className={`text-[10px] font-mono ${theme.textMuted}`}>LOOPBACK ADDRESS</div>
                  <div className="font-mono text-[11px] mt-0.5 truncate">
                    {tauriBackend?.url || settings.backendUrl || 'Assigning local port...'}
                  </div>
                </div>
                <div>
                  <div className={`text-[10px] font-mono ${theme.textMuted}`}>RUNTIME MODE</div>
                  <div className="font-semibold mt-0.5">
                    {tauriBackend?.mode || 'Bundled Sidecar'}
                    {tauriBackend?.startupMs != null ? ` (${tauriBackend.startupMs} ms)` : ''}
                  </div>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => handleTestAndSaveBackend(tauriBackend?.url || settings.backendUrl)}
                  disabled={testingConn || !(tauriBackend?.url || settings.backendUrl)}
                  className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold disabled:opacity-50 hs-press ${accent.solid}`}
                >
                  <Wifi className={`w-3.5 h-3.5 ${testingConn ? 'animate-spin' : ''}`} />
                  <span>{testingConn ? 'Checking...' : 'Test Health'}</span>
                </button>
                {onRestartTauriBackend && (
                  <button
                    type="button"
                    onClick={onRestartTauriBackend}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    <span>Restart Managed Backend</span>
                  </button>
                )}
              </div>
              {connStatus && (
                <div
                  className={`text-xs font-mono pt-1 ${
                    connStatus.startsWith('Failed:') || connStatus.startsWith('Invalid URL:')
                      ? 'text-rose-400'
                      : 'text-emerald-400'
                  }`}
                >
                  {connStatus}
                </div>
              )}
            </div>
          ) : (
            <>
              <div className="space-y-1">
                <h3 className="text-sm font-semibold">Python Recognition Server &amp; Mobile Wi-Fi Link</h3>
                <p className={`text-xs ${theme.textMuted}`}>
                  On Android, enter your Windows laptop&apos;s Wi-Fi address (for example <code className="px-1 py-0.5 rounded bg-black/20">http://192.168.1.100:8000</code>). Leave empty for same-origin web browsers.
                </p>
              </div>

              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                  <span className={theme.textMuted}>SAVED BACKEND ADDRESS</span>
                  <span className="truncate max-w-full">
                    {settings.backendUrl || getSavedBackendUrl() || 'Same origin (Web)'}
                  </span>
                </div>
                <div className="flex flex-wrap gap-2">
                  <input
                    type="url"
                    aria-label="Backend server address"
                    value={urlDraft}
                    onChange={(e) => setUrlDraft(e.target.value)}
                    placeholder={
                      detectPlatform() === 'capacitor'
                        ? 'http://192.168.1.100:8000'
                        : 'Same origin (or http://192.168.0.101:8000)'
                    }
                    className={`flex-1 min-w-[200px] px-3 py-2.5 rounded-lg border text-xs font-mono ${theme.bgInset}`}
                  />
                  <button
                    type="button"
                    onClick={() => handleTestAndSaveBackend(urlDraft)}
                    disabled={testingConn}
                    className={`inline-flex items-center gap-1.5 px-4 py-2.5 rounded-lg text-xs font-semibold hs-press ${accent.solid}`}
                  >
                    <Wifi className={`w-3.5 h-3.5 ${testingConn ? 'animate-spin' : ''}`} />
                    <span>{testingConn ? 'Connecting...' : 'Connect & Test'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleTestAndSaveBackend(settings.backendUrl || urlDraft)}
                    disabled={testingConn}
                    className={`inline-flex items-center gap-1.5 px-3 py-2.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    <span>Reconnect</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleTestAndSaveBackend('')}
                    className={`px-3 py-2.5 rounded-lg border text-xs font-medium ${theme.btnSecondary}`}
                  >
                    Reset
                  </button>
                </div>

                {detectPlatform() === 'capacitor' &&
                  (!urlDraft.trim() ||
                    (() => {
                      try {
                        return isLoopbackHost(new URL(urlDraft.trim()).hostname);
                      } catch {
                        return false;
                      }
                    })()) && (
                    <div className="text-[11px] text-amber-400 bg-amber-500/10 border border-amber-500/30 rounded-lg px-3 py-2">
                      On Android, <code className="font-mono">localhost</code> / <code className="font-mono">127.0.0.1</code> points to the phone itself, not your Windows laptop. Enter your laptop&apos;s Wi-Fi IPv4 address.
                    </div>
                  )}

                {connStatus && (
                  <div
                    className={`text-xs font-mono pt-1 ${
                      connStatus.startsWith('Failed:') || connStatus.startsWith('Invalid URL:')
                        ? 'text-rose-400'
                        : 'text-emerald-400'
                    }`}
                  >
                    {connStatus}
                  </div>
                )}
              </div>
            </>
          )}

          {capabilities && (
            <div className={`p-3.5 rounded-xl border ${theme.bgInset} space-y-2`}>
              <div className="text-[10.5px] font-mono uppercase text-emerald-400">
                Verified Backend Capabilities ({capabilities.engine})
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs">
                <div className={`p-2 rounded-lg border ${theme.bgCard}`}>
                  <div className={`text-[10px] font-mono ${theme.textMuted}`}>ALPHABET + J/Z</div>
                  <div className="font-semibold mt-0.5">
                    {capabilities.supported.letters.filter((l) => l.available).length}/26 Ready
                  </div>
                </div>
                <div className={`p-2 rounded-lg border ${theme.bgCard}`}>
                  <div className={`text-[10px] font-mono ${theme.textMuted}`}>NUMBERS</div>
                  <div className="font-semibold mt-0.5">
                    {capabilities.supported.numbers.filter((n) => n.available).length}/10 Ready
                  </div>
                </div>
                <div className={`p-2 rounded-lg border ${theme.bgCard}`}>
                  <div className={`text-[10px] font-mono ${theme.textMuted}`}>WORD MODE</div>
                  <div className="font-semibold mt-0.5">{capabilities.supported.words.length} Live Signs</div>
                </div>
              </div>
            </div>
          )}

          {capabilities?.lan_ips && capabilities.lan_ips.length > 0 && (
            <div className={`p-3.5 rounded-xl border ${theme.bgInset} space-y-2`}>
              <div className="flex items-center gap-2 text-xs font-semibold">
                <Smartphone className="w-4 h-4" style={{ color: accent.hexPrimary }} />
                <span>Open on Phone (Same Wi-Fi)</span>
              </div>
              <p className={`text-[11px] ${theme.textMuted}`}>
                Start the server with <code className="px-1 py-0.5 rounded bg-black/20">python main.py --web --host 0.0.0.0 --port 8000</code> and open:
              </p>
              <div className="flex flex-wrap gap-2">
                {capabilities.lan_ips.map((ip) => (
                  <code key={ip} className={`px-2.5 py-1 rounded border text-xs font-mono ${theme.bgCard}`}>
                    http://{ip}:8000
                  </code>
                ))}
              </div>
            </div>
          )}

          {canInstallPwa && (
            <div className={`p-3.5 rounded-xl border ${theme.bgInset} flex flex-wrap items-center justify-between gap-3`}>
              <div>
                <div className="text-xs font-semibold">Install HandSign App (PWA)</div>
                <div className={`text-[11px] ${theme.textMuted}`}>
                  Install to desktop or phone home screen for standalone app launch.
                </div>
              </div>
              <button
                type="button"
                onClick={onInstallPwa}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${accent.solid}`}
              >
                <Download className="w-3.5 h-3.5" /> Install App
              </button>
            </div>
          )}
        </div>
      )}

      {section === 'Camera' && (
        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} grid grid-cols-1 md:grid-cols-12 gap-5`}>
          <div className="md:col-span-7 space-y-4">
            <div>
              <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>Camera Source</label>
              <select
                value={settings.cameraSource}
                onChange={(e) =>
                  setSettings((s) => ({ ...s, cameraSource: e.target.value as 'browser' | 'host' }))
                }
                className={`w-full px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
              >
                <option value="browser">Browser / Phone Camera (WebRTC getUserMedia)</option>
                <option value="host">Host PC OpenCV Webcam (Streamed from Python server)</option>
              </select>
            </div>

            {settings.cameraSource === 'browser' ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>
                    Preferred Camera Device
                  </label>
                  <select
                    value={settings.browserDeviceId}
                    onChange={(e) => setSettings((s) => ({ ...s, browserDeviceId: e.target.value }))}
                    className={`w-full px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
                  >
                    <option value="">Auto ({settings.facingMode === 'user' ? 'Front' : 'Rear'})</option>
                    {browserCams.map((cam) => (
                      <option key={cam.deviceId} value={cam.deviceId}>
                        {cam.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>
                    Mobile Facing Mode
                  </label>
                  <select
                    value={settings.facingMode}
                    onChange={(e) =>
                      setSettings((s) => ({ ...s, facingMode: e.target.value as 'user' | 'environment' }))
                    }
                    className={`w-full px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
                  >
                    <option value="user">Front / Selfie</option>
                    <option value="environment">Rear / Environment</option>
                  </select>
                </div>
              </div>
            ) : (
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <label className={`text-[11px] font-mono uppercase ${theme.textMuted}`}>Host Webcam Index</label>
                  <button
                    type="button"
                    onClick={handleProbeHostCameras}
                    disabled={probingCams}
                    className={`inline-flex items-center gap-1 text-[11px] ${theme.btnSecondary} px-2.5 py-1 rounded border`}
                  >
                    <RefreshCw className={`w-3 h-3 ${probingCams ? 'animate-spin' : ''}`} /> Probe Host Webcams
                  </button>
                </div>
                <select
                  value={settings.hostCameraIndex}
                  onChange={(e) => setSettings((s) => ({ ...s, hostCameraIndex: Number(e.target.value) }))}
                  className={`w-full px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
                >
                  {hostCams.length === 0 ? (
                    <>
                      <option value={0}>Host Camera 0 (Default)</option>
                      <option value={1}>Host Camera 1</option>
                    </>
                  ) : (
                    hostCams.map((cam) => (
                      <option key={cam.index} value={cam.index}>
                        {cam.label}
                      </option>
                    ))
                  )}
                </select>
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>Resolution</label>
                <select
                  value={settings.resolution}
                  onChange={(e) =>
                    setSettings((s) => ({ ...s, resolution: e.target.value as '640x480' | '1280x720' }))
                  }
                  className={`w-full px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
                >
                  <option value="640x480">640×480 (Optimal Latency)</option>
                  <option value="1280x720">1280×720 (HD Wide)</option>
                </select>
              </div>
              <div>
                <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>
                  Aspect Ratio
                </label>
                <select
                  aria-label="Camera aspect ratio setting"
                  value={settings.aspectRatio || 'auto'}
                  onChange={(e) =>
                    setSettings((s) => ({ ...s, aspectRatio: e.target.value as CameraAspectRatio }))
                  }
                  className={`w-full px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
                >
                  <option value="auto">Auto (Native Camera)</option>
                  <option value="16:9">16:9 (Widescreen)</option>
                  <option value="4:3">4:3 (Standard)</option>
                  <option value="1:1">1:1 (Square)</option>
                </select>
              </div>
              <div>
                <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>
                  Target Analysis Rate ({settings.targetFps} FPS)
                </label>
                <input
                  type="range"
                  min={8}
                  max={30}
                  step={1}
                  value={settings.targetFps}
                  onChange={(e) => setSettings((s) => ({ ...s, targetFps: Number(e.target.value) }))}
                  className="w-full"
                  style={{ accentColor: accent.hexPrimary }}
                />
                <div className={`text-[10px] mt-1 ${theme.textMuted}`}>
                  Recommended: {detectPlatform() === 'capacitor' ? '20–24 FPS on Android' : '24–30 FPS on Desktop'} (adaptive backpressure prevents queue lag).
                </div>
              </div>
            </div>

            <div className="space-y-2.5 pt-2">
              {[
                { key: 'mirrorCamera', label: 'Mirror camera preview horizontally' },
                { key: 'showLandmarks', label: 'Display MediaPipe landmark skeleton overlay' },
                { key: 'showHandBodyLinks', label: 'Draw hand-to-chin / hand-to-chest links in Word Mode' },
                { key: 'autoFullscreenCamera', label: 'Expand camera to Fullscreen when started' },
              ].map((row) => (
                <label key={row.key} className="flex items-center justify-between cursor-pointer text-xs">
                  <span>{row.label}</span>
                  <input
                    type="checkbox"
                    checked={Boolean(settings[row.key as keyof StudioSettings])}
                    onChange={(e) => setSettings((s) => ({ ...s, [row.key]: e.target.checked }))}
                    style={{ accentColor: accent.hexPrimary }}
                  />
                </label>
              ))}
            </div>
          </div>

          <div className={`md:col-span-5 p-4 rounded-xl border ${theme.bgInset} flex flex-col items-center justify-center space-y-2`}>
            <OpticalApertureSketchSVG
              resolution={settings.resolution}
              targetFps={settings.targetFps}
              accentHex={accent.hexPrimary}
            />
          </div>
        </div>
      )}

      {section === 'Recognition' && (
        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
          <h3 className="text-sm font-semibold">Recognition Telemetry &amp; Display Preferences</h3>
          <div className="space-y-3 text-xs">
            <label className="flex items-center justify-between cursor-pointer">
              <div>
                <div className="font-medium">Show Classifier Score Meter</div>
                <div className={`text-[11px] ${theme.textMuted}`}>
                  Displays real backend confidence scores alongside top-two runner-up comparisons.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.showConfidence}
                onChange={(e) => setSettings((s) => ({ ...s, showConfidence: e.target.checked }))}
                style={{ accentColor: accent.hexPrimary }}
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <div>
                <div className="font-medium">Show Live Engine Diagnostics Drawer</div>
                <div className={`text-[11px] ${theme.textMuted}`}>
                  Inspect stage latency (hands/face/pose), segmentation boundary, and rejection reasons.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.showDiagnostics}
                onChange={(e) => setSettings((s) => ({ ...s, showDiagnostics: e.target.checked }))}
                style={{ accentColor: accent.hexPrimary }}
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <div>
                <div className="font-medium">Track Face &amp; Pose during Alphabet / Numbers</div>
                <div className={`text-[11px] ${theme.textMuted}`}>
                  Word Mode always tracks upper body &amp; face; leave off for Alphabet to maximize FPS.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.enableHybridTracking}
                onChange={(e) => setSettings((s) => ({ ...s, enableHybridTracking: e.target.checked }))}
                style={{ accentColor: accent.hexPrimary }}
              />
            </label>
          </div>
        </div>
      )}

      {section === 'Speech' && (
        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
          <h3 className="text-sm font-semibold">Text-to-Speech Configuration</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div>
              <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>TTS Engine</label>
              <select
                value={settings.ttsEngine}
                onChange={(e) =>
                  setSettings((s) => ({ ...s, ttsEngine: e.target.value as 'browser' | 'host_windows' }))
                }
                className={`w-full px-3 py-2 rounded-lg border text-xs ${theme.bgInset}`}
              >
                <option value="browser">Browser SpeechSynthesis (Works on Mobile &amp; Desktop)</option>
                <option value="host_windows">Host OS Offline Speech (Windows SAPI / macOS say / Linux)</option>
              </select>
            </div>
            <div>
              <label className={`block text-[11px] font-mono uppercase mb-1.5 ${theme.textMuted}`}>
                Rate ({settings.speechRate.toFixed(1)}×)
              </label>
              <input
                type="range"
                min={0.6}
                max={1.6}
                step={0.1}
                value={settings.speechRate}
                onChange={(e) => setSettings((s) => ({ ...s, speechRate: Number(e.target.value) }))}
                className="w-full"
                style={{ accentColor: accent.hexPrimary }}
              />
            </div>
          </div>
          <label className="flex items-center justify-between cursor-pointer text-xs pt-2">
            <span>Auto-speak each newly confirmed sign immediately</span>
            <input
              type="checkbox"
              checked={settings.autoSpeak}
              onChange={(e) => setSettings((s) => ({ ...s, autoSpeak: e.target.checked }))}
              style={{ accentColor: accent.hexPrimary }}
            />
          </label>
        </div>
      )}

      {section === 'Appearance' && (
        <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-6`}>
          <div>
            <h3 className="text-sm font-semibold mb-3">Surface Theme</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
              {Object.values(STUDIO_THEMES).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setThemeId(t.id)}
                  className={`p-3 rounded-xl border text-left space-y-2 hs-press ${
                    themeId === t.id ? `${accentSoft}` : theme.bgInset
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex gap-1">
                      {t.swatch.map((hex, i) => (
                        <span key={i} className="w-3.5 h-3.5 rounded-full border border-white/15" style={{ backgroundColor: hex }} />
                      ))}
                    </div>
                    {themeId === t.id && <Check className="w-3.5 h-3.5" />}
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <div className="text-xs font-semibold truncate">{t.name}</div>
                    <span className={`text-[9px] font-mono uppercase px-1.5 py-0.5 rounded border ${theme.bgCard} ${theme.textMuted}`}>
                      {t.mode === 'light' ? 'Light' : 'Dark'}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div>
            <h3 className="text-sm font-semibold mb-3">Accent Ink</h3>
            <div className="flex flex-wrap gap-2">
              {Object.values(ACCENT_INKS).map((ink) => (
                <button
                  key={ink.id}
                  type="button"
                  onClick={() => setAccentId(ink.id)}
                  className={`inline-flex items-center gap-2 px-3 py-2 rounded-xl border text-xs font-medium hs-press ${
                    accentId === ink.id ? accentSoft : theme.bgInset
                  }`}
                >
                  <span className="w-3 h-3 rounded-full" style={{ backgroundColor: ink.hexPrimary }} />
                  <span>{ink.name}</span>
                </button>
              ))}
            </div>
          </div>

          <label className="flex items-center justify-between cursor-pointer text-xs pt-2">
            <span className="inline-flex items-center gap-2">
              <Eye className="w-3.5 h-3.5" /> Reduce animations &amp; motion transitions
            </span>
            <input
              type="checkbox"
              checked={settings.reducedMotion}
              onChange={(e) => setSettings((s) => ({ ...s, reducedMotion: e.target.checked }))}
              style={{ accentColor: accent.hexPrimary }}
            />
          </label>
        </div>
      )}
    </div>
  );
}

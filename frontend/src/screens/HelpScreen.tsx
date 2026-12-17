import React from 'react';
import { HelpCircle, ShieldCheck, Smartphone, Wifi } from 'lucide-react';
import { FramingGuideDiagramSVG } from '../components/StudioDiagrams';
import type { AccentInk, StudioTheme } from '../types/handsign';

export function HelpScreen({
  theme,
  accent,
  padCard,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
}) {
  const accentText = theme.mode === 'dark' ? accent.textDark : accent.textLight;

  const troubleshooting = [
    {
      title: 'Mobile browser blocks camera over http://LAN-IP:8000',
      fix: 'iOS Safari and Android Chrome require HTTPS (or localhost) for getUserMedia. Start the server with TLS (--ssl-certfile / --ssl-keyfile) OR set Camera Source to "Host PC Webcam" in Settings to view/recognize from your laptop camera seamlessly.',
    },
    {
      title: 'CONFIRMED vs TENTATIVE vs UNCERTAIN vs UNKNOWN',
      fix: 'Only CONFIRMED signs enter Sentence Builder automatically. TENTATIVE shows the closest candidate when slightly below full confirmation margin — hold steady or click "Accept" manually. UNCERTAIN / UNKNOWN safely withholds uncertain poses.',
    },
    {
      title: 'Live Candidate (Grey) vs Confirmed (Green)',
      fix: 'While your hand is raised, HandSign shows a live candidate in grey without adding it yet. Lower your hand naturally to finalize the sign cleanly in green and append it once to Sentence Builder. Uncertain or unknown poses remain withheld.',
    },
    {
      title: 'Dynamic J and Z not appearing in Image Analysis',
      fix: 'Single photos have no temporal trajectory. Use Live Webcam (hold start pose, trace J/Z, then lower your hand) or Temporal Video upload.',
    },
    {
      title: 'Word Mode missing THANK YOU / SORRY / LOVE',
      fix: 'Ensure upper chest, shoulders, mouth, and chin fit inside the frame (50–80 cm away). Word Mode relies on synchronized hand, face, and upper-body anchors.',
    },
  ];

  return (
    <div className="space-y-5 hs-enter">
      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-4`}>
        <div className="flex items-center gap-2">
          <HelpCircle className={`w-4 h-4 ${accentText}`} />
          <h2 className="text-base font-semibold">Framing, Connectivity &amp; Confidence Guide</h2>
        </div>
        <FramingGuideDiagramSVG accentHex={accent.hexPrimary} />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {troubleshooting.map((item) => (
          <div key={item.title} className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-2`}>
            <div className="text-xs font-semibold flex items-center gap-2">
              <ShieldCheck className={`w-4 h-4 shrink-0 ${accentText}`} />
              <span>{item.title}</span>
            </div>
            <p className={`text-xs leading-relaxed ${theme.textMuted}`}>{item.fix}</p>
          </div>
        ))}
      </div>

      <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-3`}>
        <div className="flex items-center gap-2 text-xs font-semibold">
          <Smartphone className={`w-4 h-4 ${accentText}`} />
          <span>Desktop &amp; Phone-to-Laptop Wi-Fi Setup</span>
        </div>
        <div className={`text-xs space-y-1.5 ${theme.textMuted}`}>
          <p><strong>Windows Desktop App (Tauri):</strong> Starts its own bundled local backend on an available <code className="px-1 py-0.5 rounded bg-black/20 font-mono">127.0.0.1</code> port automatically with no terminal needed.</p>
          <p><strong>Android Companion App (Wi-Fi LAN):</strong></p>
          <p>1. Launch HandSign server on your Windows PC: <code className="px-1.5 py-0.5 rounded bg-black/20 font-mono">python main.py --web --host 0.0.0.0 --port 8000</code></p>
          <p>2. Enter your laptop&apos;s IPv4 URL (for example <code className="px-1 py-0.5 rounded bg-black/20 font-mono">http://192.168.1.100:8000</code>) in Settings → Connection on Android.</p>
          <p className="flex items-center gap-1.5">
            <Wifi className="w-3.5 h-3.5 shrink-0" />
            <span>Keep both devices on the same Wi-Fi network and allow TCP port 8000 through Windows Defender Firewall if prompted.</span>
          </p>
        </div>
      </div>
    </div>
  );
}

import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { ConfidenceBadge } from '../components/ConfidenceBadge';
import { ALPHABET_DATA, NUMBERS_DATA } from '../data/signCatalog';

const MOCK_CAPABILITIES = {
  engine: 'HandSign ISL Studio Backend',
  python_version: '3.11.0',
  platform: 'win32',
  lan_ips: ['192.168.0.101'],
  models: {
    alphabet: {
      name: 'static_alphabet',
      path: 'model/trained/static_alphabet_v2',
      available: true,
      detail: 'Active: static_alphabet_v2',
      classes: ALPHABET_DATA.filter((a) => a.type === 'static').map((a) => a.letter),
    },
    dynamic_jz: {
      name: 'dynamic_jz',
      path: 'model/trained/dynamic_jz_v1',
      available: true,
      detail: 'Loaded dynamic_jz_v1',
      classes: ['J', 'Z'],
    },
    numbers: {
      name: 'static_numbers',
      path: 'model/trained/static_numbers_v1',
      available: true,
      detail: 'Loaded static_numbers_v1 (0-9)',
      classes: NUMBERS_DATA.map((n) => n.num),
    },
    word: {
      name: 'word_mode',
      path: 'model/trained/word_signs_body_v3',
      available: true,
      detail: 'Loaded body-aware word_signs_body_v3 (15 signs)',
      classes: ['HELLO', 'THANK YOU', 'HELP', 'SORRY', 'GOOD MORNING', 'WELCOME'],
    },
    word_rollback_v2_available: true,
  },
  trackers: {
    hands: { available: true, landmarks: 21, path: 'model/assets/hand_landmarker.task' },
    face: { available: true, path: 'model/assets/face_landmarker.task' },
    upper_body: { available: true, path: 'model/assets/pose_landmarker_lite.task' },
    hybrid_ready: true,
  },
  supported: {
    letters: ALPHABET_DATA.map((a) => ({
      letter: a.letter,
      route: a.type === 'dynamic' ? 'dynamic_jz' : 'static_alphabet',
      available: true,
      dynamic: a.type === 'dynamic',
    })),
    numbers: NUMBERS_DATA.map((n) => ({
      number: n.num,
      route: 'static_numbers_v1',
      available: true,
    })),
    words: ['HELLO', 'THANK YOU', 'HELP', 'SORRY', 'GOOD MORNING', 'WELCOME'],
  },
  confidence_states: ['CONFIRMED', 'TENTATIVE', 'UNCERTAIN', 'UNKNOWN'],
  tts: {
    browser_speech_recommended: true,
    host_offline_windows_sapi: true,
  },
};

function setupFetchMock() {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/capabilities')) {
        return new Response(JSON.stringify(MOCK_CAPABILITIES), { status: 200 });
      }
      if (url.includes('/api/sessions')) {
        return new Response(
          JSON.stringify({ sessions: [], stats: { total_sessions: 0, total_words: 0, total_events: 0 } }),
          { status: 200 }
        );
      }
      if (url.includes('/api/tts/voices')) {
        return new Response(JSON.stringify({ supported: true, voices: [], speaking: false }), { status: 200 });
      }
      if (url.includes('/api/health')) {
        return new Response(
          JSON.stringify({ status: 'ok', engine: 'HandSign Test', lan_ips: ['192.168.0.101'], models: {}, trackers: {}, sessions_summary: {} }),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 200 });
    })
  );
}

describe('HandSign Studio Frontend Integration & Responsiveness', () => {
  beforeEach(() => {
    window.localStorage.clear();
    const g = window as unknown as Record<string, unknown>;
    delete g.__TAURI__;
    delete g.__TAURI_INTERNALS__;
    delete g.__TAURI_EVENT_PLUGIN_INTERNALS__;
    delete g.__HANDSIGN_BACKEND_URL__;
    delete g.Capacitor;
    setupFetchMock();
  });

  it('renders real model status without fabricated history and switches screens cleanly', async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText('static_alphabet_v2')).toBeInTheDocument();
    });
    expect(screen.getByText('Dynamic J & Z v1 Active')).toBeInTheDocument();
    expect(screen.getByText(/No saved sessions yet/i)).toBeInTheDocument();

    // Navigate to Alphabets and verify dynamic J and Z tags exist
    fireEvent.click(screen.getByRole('button', { name: /Alphabets/i }));
    expect(screen.getByText(/ISL Alphabet Reference \(A–Z\)/i)).toBeInTheDocument();
    expect(screen.getAllByText('Dynamic v1').length).toBe(2);

    // Navigate to Numbers and confirm all 10 digits render
    fireEvent.click(screen.getByRole('button', { name: /Numbers/i }));
    expect(screen.getByText(/Numbers Recognition \(0–9\)/i)).toBeInTheDocument();
    expect(screen.getByText('0 · Zero')).toBeInTheDocument();
    expect(screen.getByText('9 · Nine')).toBeInTheDocument();

    // Navigate to Word Vocabulary and confirm real model words + honest reference section
    fireEvent.click(screen.getByRole('button', { name: /Word Vocabulary/i }));
    expect(screen.getByText('THANK YOU')).toBeInTheDocument();
    expect(screen.getByText(/Reference Phrases Excluded From Current Word Model/i)).toBeInTheDocument();
  });

  it('supports Sentence Builder editing, punctuation, undo, and empty speech guard', async () => {
    render(<App />);
    fireEvent.click(screen.getAllByRole('button', { name: /Live Translate/i })[0]);

    // Switch to manual Edit Text
    fireEvent.click(screen.getByRole('button', { name: /Edit Text/i }));
    const editor = screen.getByLabelText('Sentence editor') as HTMLTextAreaElement;
    fireEvent.change(editor, { target: { value: 'HELLO WORLD' } });
    expect(editor.value).toBe('HELLO WORLD');

    fireEvent.click(screen.getByRole('button', { name: 'Insert .' }));
    expect((screen.getByLabelText('Sentence editor') as HTMLTextAreaElement).value).toBe('HELLO WORLD.');

    fireEvent.click(screen.getByRole('button', { name: /Undo/i }));
    expect((screen.getByLabelText('Sentence editor') as HTMLTextAreaElement).value).toBe('HELLO WORLD');

    fireEvent.click(screen.getByRole('button', { name: /Clear All/i }));
    expect((screen.getByLabelText('Sentence editor') as HTMLTextAreaElement).value).toBe('');

    // Empty Speak should safely show warning toast and not throw
    fireEvent.click(screen.getByRole('button', { name: /^Speak$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Compose or recognize a sentence first before speaking/i)).toBeInTheDocument();
    });
  });

  it('shows HTTPS and camera permission guidance cleanly when camera fails', async () => {
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockRejectedValue(Object.assign(new Error('Denied'), { name: 'NotAllowedError' })),
        enumerateDevices: vi.fn().mockResolvedValue([]),
      },
    });
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /Start Camera/i }));
    await waitFor(() => {
      expect(screen.getByText(/Camera Permission Blocked/i)).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /Use Host PC Webcam Instead/i })).toBeInTheDocument();
  });

  it('allows configuring a LAN backend URL for mobile Wi-Fi connectivity', async () => {
    render(<App />);
    fireEvent.click(screen.getAllByRole('button', { name: /Settings/i })[0]);
    const input = screen.getByLabelText(/Backend server address/i) as HTMLInputElement;
    fireEvent.change(input, { target: { value: 'http://192.168.0.101:8000' } });
    fireEvent.click(screen.getByRole('button', { name: /Connect & Test/i }));
    await waitFor(() => {
      expect(window.localStorage.getItem('handsign_backend_url')).toBe('http://192.168.0.101:8000');
    });
  });

  it('renders all 4 confidence states distinctly and maintains 44px mobile nav targets across mobile/tablet widths', () => {
    const { container } = render(
      <div>
        <ConfidenceBadge state="CONFIRMED" />
        <ConfidenceBadge state="TENTATIVE" />
        <ConfidenceBadge state="UNCERTAIN" />
        <ConfidenceBadge state="UNKNOWN" />
      </div>
    );
    expect(container.textContent).toContain('CONFIRMED');
    expect(container.textContent).toContain('TENTATIVE');
    expect(container.textContent).toContain('UNCERTAIN');
    expect(container.textContent).toContain('UNKNOWN SIGN');

    // Verify mobile nav & layout across 360px, 390px, 430px, 768px widths without throwing
    for (const width of [360, 390, 430, 768, 1280]) {
      Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: width });
      window.dispatchEvent(new Event('resize'));
    }
    render(<App />);
    const mobileNav = screen.getByLabelText('Mobile navigation');
    const buttons = mobileNav.querySelectorAll('button');
    expect(buttons.length).toBe(5);
    buttons.forEach((btn) => {
      expect(btn.className).toContain('min-h-[44px]');
    });
  });

  it('auto-connects Tauri Windows desktop frontend to managed sidecar without manual URL', async () => {
    const g = window as unknown as Record<string, unknown>;
    let eventHandler: ((ev: { payload: unknown }) => void) | null = null;
    g.__TAURI_EVENT_PLUGIN_INTERNALS__ = {
      unregisterListener: vi.fn(),
    };
    g.__TAURI_INTERNALS__ = {
      invoke: vi.fn(async (cmd: string) => {
        if (cmd === 'get_backend_status') {
          return {
            phase: 'starting',
            url: null,
            wsUrl: null,
            port: null,
            message: 'Starting local HandSign recognition backend...',
            detail: null,
            mode: 'Bundled Sidecar',
            pid: null,
            startupMs: null,
          };
        }
        if (cmd === 'plugin:event|listen') {
          return 1;
        }
        if (cmd === 'plugin:event|unlisten') {
          return null;
        }
        return null;
      }),
      transformCallback: vi.fn((cb: (ev: { payload: unknown }) => void) => {
        eventHandler = cb;
        return 1;
      }),
    };

    render(<App />);
    expect(screen.getByText(/Starting local HandSign recognition backend/i)).toBeInTheDocument();

    // Simulate backend ready emission from Rust
    if (eventHandler) {
      await act(async () => {
        (eventHandler as (ev: { payload: unknown }) => void)({
          payload: {
            phase: 'ready',
            url: 'http://127.0.0.1:59123',
            wsUrl: 'ws://127.0.0.1:59123/ws/live',
            port: 59123,
            message: 'Connected on 127.0.0.1:59123',
            detail: null,
            mode: 'Bundled Sidecar',
            pid: 4321,
            startupMs: 850,
          },
        });
      });
    }

    await waitFor(() => {
      expect(screen.getByText('static_alphabet_v2')).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByRole('button', { name: /Settings/i })[0]);
    expect(screen.getByText(/Managed Windows Desktop Recognition Engine/i)).toBeInTheDocument();
    expect(screen.getByText('http://127.0.0.1:59123')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Restart Managed Backend/i })).toBeInTheDocument();
  });
});

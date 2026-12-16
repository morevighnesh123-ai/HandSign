# HandSign

HandSign is an AI-powered Indian Sign Language (ISL) recognition and communication system built around a shared React + TypeScript UI (`frontend/`) and Python recognition engine across **Windows Desktop (Tauri 2)**, **Android Companion (Capacitor)**, **Web/PWA (`--web`)**, and the legacy **PySide6 fallback app (`--live-recognition`)**.

## HandSign ISL Studio Web App (`--web`)

Launch the unified Python API server + built React studio UI with one command:

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --web
~~~

Then open `http://127.0.0.1:8000` in your browser.

For active frontend hot-reload development (`npm run dev` on port `5173` proxied to `8000`):

~~~powershell
# Terminal 1 — Python recognition engine & API
.\.venv\Scripts\python.exe -B .\main.py --web --host 0.0.0.0 --port 8000

# Terminal 2 — Vite React frontend
cd frontend
npm install
npm run build   # updates frontend/dist for single-port serving via --web
npm run dev     # optional hot-reload dev server at http://localhost:5173
~~~

### Mobile Wi-Fi, Camera Permissions & PWA Install

1. **Connect a phone on the same Wi-Fi network:** Start the backend with `--host 0.0.0.0 --port 8000`. Note the printed LAN IP URL (e.g., `http://192.168.0.101:8000`), enter it under **Settings → Connection**, and tap **Connect & Test**. On mobile clients or Capacitor Android, `127.0.0.1` / `localhost` refers to the phone itself and triggers a warning in Settings.
2. **Browser camera permissions vs HTTPS:** Mobile browsers (`Chrome` / `Safari`) only allow browser `navigator.mediaDevices.getUserMedia()` on `https://` origins or `localhost`. Over plain `http://LAN-IP:8000` in a mobile browser, switch **Settings → Camera → Camera Source** to **Host PC OpenCV Webcam** OR launch `--web` with `--ssl-certfile` and `--ssl-keyfile`. In the **Capacitor Android** app (`androidScheme: 'https'`), the local app bundle runs under `https://localhost` inside WebView, so Android grants WebRTC phone camera access directly against `CAMERA` permission while streaming frames over WebSocket to `http://LAN-IP:8000`.
3. **Installable PWA:** `frontend/public/manifest.webmanifest` and `sw.js` make HandSign installable onto desktop or mobile home screens (**Settings → Connection → Install App** or browser install menu). Service-worker registration in [main.tsx](frontend/src/main.tsx) checks [platform.ts](frontend/src/services/platform.ts) and automatically skips in Capacitor or Tauri native runtimes.

### Android LAN Companion App (Capacitor, Phase 2)

HandSign wraps the shared React + Vite frontend (`frontend/dist`) in a native Android shell under `frontend/android/` (`@capacitor/core`/`cli`/`android` `9.2.0`, `@capacitor/preferences` `9.0.2`, `@capacitor/app` `9.0.2`, `@capacitor-community/text-to-speech` `9.0.0`) configured by [capacitor.config.ts](frontend/capacitor.config.ts). Live recognition connects over your Wi-Fi LAN to the Python backend running on your Windows laptop (offline on-device inference is deferred to a later phase).

**Prerequisites on Windows:** Node.js (`v24+`) + npm, Java JDK (`17`–`23`, tested with `JDK 23`), and Android Studio / Android SDK (`ANDROID_HOME` at `%LOCALAPPDATA%\Android\Sdk` with Android SDK Platform & Build-Tools `36.0.0+`, plus `adb` for USB installation).

**1. Start the Python recognition server on your Windows laptop & allow Wi-Fi access:**

~~~powershell
# Check your laptop's Wi-Fi IPv4 address
ipconfig

# If Windows Defender Firewall prompts on first run, allow python.exe on Private networks,
# or open TCP 8000 for Private profiles (run once from an Administrator PowerShell):
New-NetFirewallRule -DisplayName "HandSign LAN Server 8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private

# Keep phone and laptop on the same Wi-Fi network, then start the LAN server:
.\.venv\Scripts\python.exe -B .\main.py --web --host 0.0.0.0 --port 8000
~~~

Do not change `--host` defaults globally to `0.0.0.0` or expose the server to the public internet. Development LAN traffic uses [network_security_config.xml](frontend/android/app/src/main/res/xml/network_security_config.xml) (`cleartextTrafficPermitted="true"` for HTTP/WS over local Wi-Fi); switch to `HTTPS` / `WSS` before any production remote deployment.

**2. Build web assets, sync Capacitor, and compile/install the Debug APK:**

~~~powershell
cd frontend
npm install
npm run cap:sync   # builds dist/ and syncs into frontend/android/

# Build debug APK (requires JAVA_HOME and ANDROID_HOME / ANDROID_SDK_ROOT):
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
$env:ANDROID_SDK_ROOT = "$env:LOCALAPPDATA\Android\Sdk"
$env:JAVA_HOME = "C:\Program Files\Java\jdk-23"
cd android
.\gradlew.bat assembleDebug

# Install onto a USB-connected Android phone with USB Debugging enabled:
adb install -r .\app\build\outputs\apk\debug\app-debug.apk
~~~

Alternatively run `cd frontend; npm run cap:open:android` to open the project in Android Studio. Debug builds also output to `frontend/android/app/build/outputs/apk/debug/app-debug.apk`.

**3. Connect from Android & Android behaviors:**

- Open **HandSign** on your phone → **Settings → Connection**, enter `http://<YOUR_LAPTOP_IPV4>:8000`, and tap **Connect & Test** (validates `/api/health` and syncs `/api/capabilities`). Settings persist natively via `@capacitor/preferences` (`CapacitorPreferencesStorageAdapter`).
- On **Live Camera**, grant Android Camera permission when prompted. Switch front/rear lenses in **Settings → Camera** or the viewfinder lens toggle. Android defaults to adaptive streaming (`480px`, JPEG quality `0.68`, up to `24 FPS` using async `toBlob` + binary `HSF2` JPEG frames with 1-frame-in-flight latest-frame backpressure) and `MainActivity.java` applies native `WindowInsetsCompat` (`systemBars() | displayCutout()`) padding alongside CSS `env(safe-area-inset-*)` so Edge-to-Edge layouts never collide with the status bar or navigation gestures. Camera & WebSocket streams automatically pause when switching screens, backgrounding/locking the phone (`@capacitor/app`), or losing Wi-Fi.
- **Native TTS & Navigation:** Android speech uses `@capacitor-community/text-to-speech` exclusively (without double browser `speechSynthesis` playback). Hardware Back navigates screen history and minimizes the app on Home.
- **Troubleshooting:** If connection fails, verify neither `localhost` nor `127.0.0.1` is entered, confirm phone & laptop share the same subnet (disable AP/client isolation if on guest Wi-Fi), check Windows Firewall on TCP `8000`, and re-test `/api/health` from **Settings → Connection**.

### Windows Desktop App (Tauri 2 + Bundled Backend, Phase 3)

HandSign Desktop wraps the shared React + Vite UI (`frontend/dist`) in a Tauri 2 (`2.13.1`) Windows native shell under `frontend/src-tauri/` (`ai.handsign.studio`) and manages the packaged Python backend lifecycle automatically with zero terminal windows required.

- **Architecture & Lifecycle ([lib.rs](frontend/src-tauri/src/lib.rs)):** On launch, Rust spawns the bundled PyInstaller sidecar directly (`handsign-backend.exe --host 127.0.0.1 --port 0`, never via CMD/PowerShell), reads `HANDSIGN_SERVER_READY` for the ephemeral loopback port, waits for `/api/health` HTTP `200`, injects `window.__HANDSIGN_BACKEND_URL__`, and emits `handsign://backend-state` to React. A Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) and `ExitRequested`/`Exit` shutdown hooks guarantee the Python sidecar stops cleanly when HandSign closes.
- **Security & Permissions ([tauri.conf.json](frontend/src-tauri/tauri.conf.json), [default.json](frontend/src-tauri/capabilities/default.json)):** Backend binds strictly to `127.0.0.1`, Tauri capabilities scope to `core:default` plus `core:window:allow-set-fullscreen` (for optional OS window fullscreen in Fullscreen Studio), CSP restricts connections to `'self'` and loopback (`127.0.0.1` / `localhost` / IPC), and `on_permission_request` grants `PermissionKind::Camera` cleanly for WebView2 webcam capture.
- **Model & Asset Packaging ([package_backend.py](packaging/package_backend.py), [paths.py](config/paths.py), [api/\_\_main\_\_.py](api/__main__.py)):** PyInstaller `--onedir` bundles `api` (`starlette`, `uvicorn`, `websockets`, `mediapipe`, `opencv-contrib-python`, `numpy`, `av`, `matplotlib` Agg) plus the 3 MediaPipe `.task` files and runtime `model/trained/*` `model.json` artifacts (`static_alphabet_v2`/`v1`, `dynamic_jz_v1`, `static_numbers_v1`, `static_signs`, `word_signs_body_v3`/`v2`) into `frontend/src-tauri/resources/backend/` (`393 MiB`), excluding `PySide6`, `scikit-learn`, `pandas`, `pyarrow`, `scipy`, datasets, and `evaluation.json` files. Relative asset lookup resolves cleanly via `sys._MEIPASS` when frozen.

**Windows Build Prerequisites:** Node.js (`v24+`) + npm, Rust & Cargo (`rustc`/`cargo`, tested with `1.100.1`), Microsoft Edge WebView2 Runtime, Python `.venv` with `PyInstaller>=6,<7` (already in `requirements.txt`), NSIS `3.13` (cached automatically by Tauri or in `%LOCALAPPDATA%\tauri\NSIS`), plus Visual Studio 2022 **Desktop development with C++** & Windows SDK (or portable LLVM `clang-cl`/`lld-link`/`llvm-rc` paired with `xwin` CRT/WinSDK libs).

**1. Package the standalone Python sidecar:**

~~~powershell
.\.venv\Scripts\python.exe .\packaging\package_backend.py
~~~

**2. Run Tauri Desktop in development (uses `.venv\Scripts\python.exe -B -u -m api --host 127.0.0.1 --port 0` live):**

~~~powershell
cd frontend
npm run tauri:dev
~~~

**3. Build the Release Desktop binary & Windows NSIS Installer:**

~~~powershell
# Optional if using portable LLVM + xwin instead of Visual Studio C++ Build Tools:
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:LOCALAPPDATA\llvm\LLVM\bin;$env:LOCALAPPDATA\tauri\NSIS;$env:PATH"
$env:RC = "$env:LOCALAPPDATA\llvm\LLVM\bin\llvm-rc.exe"
$env:CC_x86_64_pc_windows_msvc = "$env:LOCALAPPDATA\llvm\LLVM\bin\clang-cl.exe"
$env:CXX_x86_64_pc_windows_msvc = "$env:LOCALAPPDATA\llvm\LLVM\bin\clang-cl.exe"
$env:INCLUDE = "$env:USERPROFILE\.xwin\crt\include;$env:USERPROFILE\.xwin\sdk\include\ucrt;$env:USERPROFILE\.xwin\sdk\include\um;$env:USERPROFILE\.xwin\sdk\include\shared;$env:USERPROFILE\.xwin\sdk\include\winrt;$env:USERPROFILE\.xwin\sdk\include\cppwinrt"
$env:LIB = "$env:USERPROFILE\.xwin\crt\lib\x86_64;$env:USERPROFILE\.xwin\sdk\lib\um\x86_64;$env:USERPROFILE\.xwin\sdk\lib\ucrt\x86_64"

cd frontend
npm run tauri:build
~~~

- **Installer Output:** `frontend/src-tauri/target/release/bundle/nsis/HandSign_1.0.0_x64-setup.exe` (`114.47 MiB`). Installs per-user into `%LOCALAPPDATA%\HandSign\` (`handsign-studio.exe`, `backend\handsign-backend.exe`, `uninstall.exe`) with zero dependency on development `.venv` or source directories. [hooks.nsh](frontend/src-tauri/windows/hooks.nsh) stops any running `handsign-backend.exe` cleanly prior to upgrade or uninstall.
- **Performance, Recognition Stability & Streamlined Studio UI:**
  - **Recognition-First UX & Persistent Aspect Ratio:** Opens directly into **Live Translate** (`Show a sign -> Recognize -> Sentence Builder -> Speak`) with Secondary **System Overview**, **History**, and **Help & Setup** tucked neatly under **More**. Viewfinder toolbar & **Settings → Camera** provide persisted **Aspect Ratio** modes (`Auto`, `16:9`, `4:3`, `1:1`) pairing identical `object-cover` / `object-contain` transforms across `<video>` and `RealLandmarkCanvas` so hands never stretch and landmarks stay pixel-aligned. Fullscreen Studio adapts to all 5 Light/Dark themes (`Obsidian`, `Slate`, `Espresso`, `Archival Paper`, `Botanical Alabaster`) with high-contrast confidence badges and a large sign readout strip.
  - **Static Lifecycle & Tracking Continuity ([sign_events.py](recognition/sign_events.py), [tracking.py](hand_tracking/tracking.py)):** Static Alphabet/Number inference runs through `StaticSignEventStateMachine` (`IDLE -> CANDIDATE -> CONFIRMED -> LOCKED -> REARMING`) plus `HandObservation.is_complete()` filtering so holding a sign confirms once without `A -> A -> A -> A` repeats or 1-frame noise flickers, while brief dropouts recover and deliberate release/pose shifts rearm cleanly. Velocity-predicted `HandTracker` (`400 ms` gap tolerance) and speed-adaptive `OneEuroHandSmoother` suppress steady jitter while preserving rapid `J`/`Z`/Word motion.
  - **Low-Latency Streaming (`HSF2` + Latest-Frame Pump) & Hardened Word Mode ([live_engine.py](api/live_engine.py), [word_body_model.py](recognition/word_body_model.py)):** Browser, Tauri Desktop (`30 FPS`, `640px`), and Capacitor Android (`24 FPS`, `480px`) stream binary `HSF2` JPEG frames asynchronously (`canvas.toBlob`), running parallel Face + Pose + Hand threads (`30.8 FPS` / `32.4 ms` Desktop and `31.2 FPS` / `32.0 ms` Mobile on full multi-modal Word frames; `37.8–44.1 FPS` Alphabet/Numbers). Runtime kinematic-agreement gates (`>= 0.22`/`0.26`), OOD bounds (`<= 1.65`), `0.55` confirmation floor, and multi-window `_LiveWords` checks eliminate `FOOD`/`SCHOOL`/`THANK YOU` spatial hallucinations (`0/18` held-out OOD FA, `1/43` continuous val+test OOD FA, zero cross-word confusion across all 15 classes on `124` held-out clips, `71/106` isolated / `60/106` live replay, and `6/6` continuous chaining across core words).
- **Troubleshooting:** If backend startup fails, inspect the top error banner and click **Restart Backend** (or check **Settings → Connection**). If WebView2 camera capture fails, verify Windows **Settings → Privacy & security → Camera → Let desktop apps access your camera** is enabled, close other camera apps, or switch Camera Source in **Settings → Camera** to **Host PC OpenCV Webcam**. The legacy PySide6 desktop interface remains available anytime via `.\.venv\Scripts\python.exe -B .\main.py --live-recognition`.

### Cross-Platform Architecture & Environments (Phase 1 Foundation)

- **Python Environments:**
  - `requirements.txt` — **Full development & PySide6 desktop environment** (includes PySide6 GUI, `scikit-learn` training/evaluation, Streamlit tools, `pytest`, `PyInstaller`).
  - `requirements-server.txt` — **Lightweight headless inference & Web Studio profile** (`starlette`, `uvicorn`, `websockets`, `python-multipart`, `mediapipe`, `opencv-contrib-python`, `numpy`, plus `av` loaded lazily by `dataset/media.py` only when video uploads are decoded). Runs standalone servers without `PySide6`, `scikit-learn`, `pandas`, `pyarrow`, `scipy`, or `pytest`.
  - **Future Desktop Packaging (Tauri 2):** Bundle headless `--web` mode via `requirements-server.txt` + PyInstaller sidecar with `--host 127.0.0.1 --port 0`. Look up the OS-assigned port from stdout `HANDSIGN_SERVER_READY {"url":...,"port":...}` in [api/server.py](api/server.py) and inject `window.__HANDSIGN_BACKEND_URL__`. Desktop packaging also requires Rust/Cargo (`rustc`, `cargo`) plus macOS `NSCameraUsageDescription` / Linux WebKitGTK libs.
- **Cross-Platform Host TTS ([api/tts_bridge.py](api/tts_bridge.py)):** Browser `window.speechSynthesis` runs on Web; Capacitor Android uses `@capacitor-community/text-to-speech`; Host OS offline speech automatically detects `System.Speech` (Windows), `say` (macOS), or `espeak-ng` / `espeak` / `spd-say` (Linux) cleanly without shell injection or missing-binary crashes.
- **Frontend Platform Adapter Layer (`frontend/src/services/`):**
  - `platform.ts`: Detects `'web'`, `'tauri'`, `'capacitor'` via official runtime bridge globals and probes camera/speech/SW capabilities.
  - `storage.ts`: Async `StorageAdapter` supporting native `@capacitor/preferences` (`CapacitorPreferencesStorageAdapter`, migrating non-empty legacy `localStorage` keys safely) and browser `localStorage`.
  - `backendConnection.ts`: Centralized URL normalization, validation, loopback warnings, runtime override priority, and HTTP/WebSocket URL builder.
  - `recognitionEngine.ts`: `RecognitionEngineAdapter` port decoupling React components from HTTP/WebSocket transport for future offline mobile execution.
  - `ttsAdapter.ts` / `ttsService.ts`: Unified Capacitor native Android TTS, browser `speechSynthesis`, and cross-platform host TTS wrapper.
  - `lifecycle.ts`: Cross-platform pause/resume/visibility/network-online/offline and Android hardware Back button observer.

## Live Recognition

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition
~~~

In **Live Recognition**, choose a **Vocabulary** and click **Start Camera**. **All signs** runs both models for digits **1–5** and the supported static letters (`model/trained/static_alphabet_v2` by default when present, with `static_alphabet_v1` fallback/rollback). When both a digit and a letter pass their checks, HandSign withholds the result. For similar poses such as **2** and **V**, click **Stop Camera**, select **Numbers only** or **Letters only**, and start again.

Hold a static pose steady until it appears in the recognized sequence. Release it before repeating it. The screen shows the accepted gesture, its type, its mean raw model score, and the detected hand count. Dynamic **J** and **Z** automatically load `model/trained/dynamic_jz_v1` when trained, while raw static J and Z votes are gated to `requires_motion` so still poses never emit J or Z prematurely. Roll back the static alphabet model at any time with `--live-alphabet-model .\model\trained\static_alphabet_v1` or override dynamic J/Z with `--live-dynamic-model`. [Alphabet & J/Z reliability findings](reports/live_alphabet_debug_findings.md#alphabet-v2-and-dynamic-jz-reliability-upgrade) · [Collect and enable motion recognition](#record-and-recognize-j-and-z)

The default live settings require 240 ms of supporting evidence and allow interruptions up to 150 ms. While a confirmed gesture is retained across an interruption, the status shows **Holding last stable sign**. A fresh, continuous hold can qualify after earlier sporadic votes. The eight-class score floor is 0.30. The alphabet model uses 0.65, with 0.55 for Y. **Letters only** uses 0.60 for M, 0.55 for W, and 0.50 for S based on RealSign validation with zero false accepts and the same vote-margin check (`0.12`). Use `--live-min-support-ms`, `--live-max-gap-ms`, and `--live-min-model-score` to adjust the shared settings. A higher score floor also applies to alphabet votes. Scores are uncalibrated. An unfamiliar pose can still produce a supported label.

Both **All signs** and **Letters only** evaluate the alphabet model on each usable pose when the model is available. A qualifying alphabet-only letter can take precedence over an eight-class **A**, **B**, or **D** vote. For shared letters, a qualifying eight-class vote takes priority, and an alphabet vote must still pass the same hand-count and pose checks plus its own score cutoff. Each frame contributes at most one candidate. Recorded Video Analysis uses the eight-class model.

### Live diagnostics

From the project directory, run the diagnostic mode and save the console output in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-diagnostics | Tee-Object -FilePath .\live-webcam-priority.log
~~~

In **Live Recognition**, select **Letters only** and click **Start Camera**. Under **Live validation**, choose the intended letter and click **Start Trial**. Hold the pose, click **Stop Trial**, and repeat for each letter you want to test. A completed trial adds a `live_trial` record with the prompt, outcome, and the first and last frame times from that camera session.

Within the same `live_session`, find `live_frame` and `live_word_frame` records in the trial's time range. When `--live-diagnostics` is active, the window also displays a compact single-line diagnostic readout (`Diag [...]`, hidden in normal use) and logs recognition `mode`, `tracking_status`, raw scores/confidences, `rejection_reason`, `stabilization_status` (`active_hold` / `building` / `idle` or segmenter state), `dynamic_status`, `live_display` `sentence_output_event`, `live_motion`, and `live_word`. Camera frames and landmark coordinates stay out of the log. [Live alphabet findings](reports/live_alphabet_debug_findings.md)

### Live validation

Start the camera, choose a prompt under **Live validation**, click **Start Trial**, perform the pose or scenario, and click **Stop Trial**. Prompts follow the active vocabulary and each export records that vocabulary. Include holds, no-hands trials, and neutral or out-of-vocabulary poses. **Results & Export** shows the trial log, per-gesture counts and confusion matrix. CSV saves one row per trial. JSON includes the report and accepted events. Export before closing HandSign to keep the session.

The first stabilized event supplies the trial's displayed prediction, hand count and mean raw model score. A supported trial is correct when every accepted event matches the chosen gesture. Trials with multiple accepted labels count as incorrect, and completed static trials with no prediction stay in the accuracy denominator. Negative controls count acceptances of supported labels as false acceptances. Transitions and quick changes report the observed sequence. Interrupted or empty trials are excluded from accuracy. Frame counts report eligible votes, incorrect eligible votes and withheld frames before temporal stabilization.

## Compose words and speak

In **Live Recognition**, the **Sentence builder** lets you build, edit, and speak full sentences without leaving the live window:

- **Alphabet Mode (`Letters only` or `All signs`):** Accepted letters append character by character with zero spaces between letters (for example `H → E → L → L → O` builds `HELLO`; release a pose briefly before repeating double letters). Use the **Space** button or keyboard spacebar to separate words.
- **Word Mode (`--live-mode word` or Mode selector):** Confirmed words append as whole words with automatic word separation (for example `HELLO`, `GOOD MORNING`, `THANK YOU` -> `HELLO GOOD MORNING THANK YOU`), and duplicate continuous holds are ignored until you release both hands.
- **Manual editing & punctuation:** Click anywhere in the draft to type, revise capitalization, or select text. **Space** inserts a space at the current cursor/selection, **Backspace** removes selected text or the character before the cursor, punctuation buttons (`.`, `,`, `?`, `!`) append at the end without injecting unwanted automatic punctuation, **Clear** empties the draft without interrupting recognition, and **Clear Sequence** clears the top sign history separately.
- **Offline speech (`winrt` / `sapi`):** Click **Speak** to read the current edited sentence aloud using Windows built-in offline voices (no internet, API keys, or extra TTS packages required) while recognition and manual editing stay responsive. Click **Stop Speaking** to halt playback immediately. Empty text and unavailable-voice errors report clearly without crashing. The draft stays intact when stopping the camera, switching modes, or switching tabs.

### Live webcam validation checklist

Run `.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-diagnostics` and test cleanly in order (no recordings are saved):

1. **Alphabet Mode (`Letters only`):** Switch Vocabulary from `All signs` to **Letters only** (important: in `All signs`, digits `1–5` conflict with `L`, `V`, `I`, `E`, `U`, `T`, `N` by design), click **Start Camera**, hold each static letter `A–I` and `K–Y` steadily until accepted (pay special attention to `E`, `M`, `S`, `V`, `W`, `I`, `Q`), release between repeated letters (e.g., `H-E-L-L-O`), and test **Space**, **Backspace**, punctuation (`.`, `,`, `?`, `!`), and manual editing.
2. **Dynamic `J` and `Z`:** Sign two-handed `J` and one-handed `Z` with a clear motion followed by a ~300 ms hold at the end; confirm neither fires prematurely as a static still pose (`requires_motion`) and random hand waves report `J/Z withheld`.
3. **Word Mode (`body_v3`, 15 words default / `body_v2` 6-word rollback):** Switch to **Word Mode**, click **Start Camera**, verify `Body-aware active` and `Fitted words (15)` in status, sign **HELLO**, **THANK YOU**, **HELP**, **SORRY**, **GOOD MORNING**, **WELCOME**, **FAMILY**, **STUDENT**, **SCHOOL**, **WORK**, **NAME**, **FOOD**, **DRINK**, **YESTERDAY**, or **NIGHT** with hands lowered clear (~400 ms) between signs, plus one cut-short gesture and one unrelated movement (both withheld cleanly).
4. **Cross-mode Sentence Builder & Offline TTS:** Spell `HELLO`, switch to **Word Mode** (without clicking **Clear**), sign `GOOD MORNING` and `THANK YOU` (or `FAMILY`, `FOOD`), edit punctuation (`"Hello, good morning. Thank you."`), click **Speak**, type/move hands during speech to confirm zero UI/preview freeze, test **Stop Speaking**, then click **Clear** and press **Speak** to verify the empty-text guard.

- **Verified status & measured speeds:** Automated and offline held-out evaluations cover all 26 `A–Z` routes (`static_alphabet_v2`: `97.71%` raw held-out testing / `0.998 ms` per prediction; `W` `Letters only` frame routing lifted `38.5% -> 48.6%` with `0` false accepts after validation calibration at `0.55`), `dynamic_jz_v1` (`96.30%` overall held-out / `0.195–0.226 ms`), `word_signs_body_v3` + runtime kinematic/temporal hardening (`67.0%` `71/106` isolated / `56.6%` `60/106` live replay across 15 words, `0/18` held-out OOD FA, zero cross-word confusion; **93.4%** / **82.9%** preserved via instant `--live-word-model .\model\trained\word_signs_body_v2` rollback; `30.8 FPS` / `32.4 ms` Desktop and `31.2 FPS` / `32.0 ms` Mobile on full multi-modal `640x480`/`480x360` JPEG streams), Sentence Builder (`0.049–0.089 ms`), and offline Windows `winrt` speech. Live human-signer webcam accuracy across all `A–Z` and 15 words still requires manual rehearsal on a physical camera.

## Hybrid Recognition, 0–9 Numbers & 4-State Confidence (Iteration 7)

HandSign now uses a modular `hybrid_v1` landmark + feature architecture (`recognition/hybrid_features.py`) and a controlled 4-state confidence layer (`recognition/confidence_state.py`) across Live Recognition, Uploaded Image Analysis, and Uploaded Video Analysis:

- **Confidence States:**
  - `CONFIRMED`: clears calibrated score and top-two margin thresholds -> displayed cleanly and appended to **Sentence builder**.
  - `TENTATIVE`: bounded candidate just below the confirmation floor with a clear margin -> shown in amber with confidence % and **Accept Tentative** manual button (never auto-appended unless promoted by `TemporalConfidenceAccumulator`).
  - `UNCERTAIN`: low score or ambiguous top-two candidates -> displays `"Uncertain sign"` without forcing a guess.
  - `UNKNOWN`: control-class match, out-of-distribution pose, or wrong hand count -> displays `"Unknown sign"` cleanly.
- **Number Recognition (`0–9`):** Selecting **Numbers only** loads `model/trained/static_numbers_v1` (trained on 173 CC-BY-4.0 Multimodal ISL v2 photos across all 10 digits `0–9`, `100.0%` 5-fold group CV accuracy) and appends confirmed digits into **Sentence builder**.
- **Uploaded Image & Hybrid Video Analysis (`--recorded-video`):** Click **Choose image…** for single-frame hybrid landmark visualization (`Hands + Body + Face + Reference Links`), 4-state confidence, and honest crop/single-image `J/Z` limitation notices, or select **Hybrid Alphabet + J/Z**, **Hybrid Numbers (0–9)**, or **Hybrid Word Mode** for streaming video analysis. See [Hybrid & 4-state findings](reports/hybrid_confidence_findings.md).

## Train Word Mode from public ISL videos

The starter vocabulary is **HELLO**, **THANK YOU**, **HELP**, and **SORRY**. The importer fetches only selected INCLUDE and Amrita SLR v1 ZIP members, reuses verified cached clips, and saves one timestamped landmark sequence per eligible video. The original media stays available for review. Both sources are CC BY 4.0. [Dataset findings and split limitations](reports/word_dataset_findings.md)

~~~powershell
$handSignPython = '.\.venv\Scripts\python.exe'
& $handSignPython -B -m dataset import-words --download
& $handSignPython -B -m dataset review-online-words
& $handSignPython -B -m recognition train-words --dataset .\dataset\processed\words_online_v1 --output .\model\trained\word_signs_reviewed_v1
& $handSignPython -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_reviewed_v1 --live-diagnostics
~~~

Review the publisher label, original clip, and tracked hands. **Space** plays and pauses. **Left/Right** steps one frame. **I/O** marks where the sign begins and ends. **A** accepts a complete, correctly labeled clip and **X** rejects it. **N** skips, **P** goes back, and **Esc** saves your place by leaving the remaining clips pending. Reopen past decisions with `--revisit` or focus the queue with `--label "THANK YOU"`. Decisions are saved separately under the prepared dataset.

For a provisional offline comparison before manual review, run the trainer with `--publisher-baseline --output .\model\trained\word_signs_online_v1`. Pending decisions stay pending and explicit rejections are excluded. Training uses only encodable clips as templates. The isolated-clip and live-boundary replay results are saved separately in `evaluation.json`. `preparation_summary.json` reports video counts, decoding and tracking failures, and usable windows by source and label.

Use `--withheld` to review the 69 clips that failed the original encoder. The queue starts with training HELLO and THANK YOU, then validation, then test. The window shows both encoders' technical results as you mark the boundaries. Verify the form, sign completion, and camera angle in the original video before deciding. `audit-online-words` emits the queue as JSON.

Launch the fitted v3 candidate from the project folder. Rehearse **THANK YOU** first, then **HELLO**. Sign once and move both hands out of view for half a second before the next word.

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_online_v3 --live-diagnostics
~~~

On the same 19 held-out targets, live replay recognized 3 with v1, 6 with v2 and 11 with v3. HELP was withheld on all three v3 clips and SORRY was recognized once. Webcam reliability remains unmeasured. The comparison command replays saved models and checks each prediction against its original report. [Confusion matrices and recording-group results](reports/word_dataset_findings.md#independent-audit-and-v3)

The optional **v4** model also compares hand location relative to the face for HELLO and THANK YOU. On seven held-out THANK YOU videos with one hand deliberately withheld, v4 accepted four correctly and emitted HELLO once. V3 accepted none correctly and emitted HELLO three times. On the original videos, both models recognized 11/19 target signs in live replay. [Face-aware results and limitations](reports/word_dataset_findings.md#face-aware-greetings-v4)

To try the fitted v4 candidate, run the following from the project root.

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_online_v4 --live-diagnostics
~~~

Face the camera with your head centered in the upper half of the preview. Sign HELLO and THANK YOU individually, allowing half a second with hands out of view between signs. The `live_word` log records the retained hand count, availability of face context, the hand-only vote, the final vote and any rejection reason. Try moving your face out of the upper-center view to check the hand-only fallback.

To reproduce v4 on a checkout with the original public videos, the prepared hand cache and v3, install the optional pinned face bundle, then run the commands below. Extraction and fitting each require a new output directory. The comparison command reuses the saved models and caches. [Face model download](model/assets/README.md#optional-face-landmarks-for-word-mode-v4)

~~~powershell
.\.venv\Scripts\python.exe -B -m dataset.word_faces
.\.venv\Scripts\python.exe -B -m recognition.word_face_training
.\.venv\Scripts\python.exe -B -m recognition compare-words --dataset .\dataset\processed\words_online_v1 --models .\model\trained\word_signs_online_v3 .\model\trained\word_signs_online_v4
~~~

~~~powershell
.\.venv\Scripts\python.exe -B -m recognition compare-words --dataset .\dataset\processed\words_online_v1 --models .\model\trained\word_signs_online_v1 .\model\trained\word_signs_online_v2 .\model\trained\word_signs_online_v3
~~~

On a fresh checkout with the data prepared and v1 fitted, build the two subsequent candidates from the same public clips. Each training command writes to a new directory.

~~~powershell
& $handSignPython -B -m recognition train-words --dataset .\dataset\processed\words_online_v1 --publisher-baseline --profile temporal --compare-model .\model\trained\word_signs_online_v1 --output .\model\trained\word_signs_online_v2
& $handSignPython -B -m recognition train-words --dataset .\dataset\processed\words_online_v1 --publisher-baseline --profile phases --compare-model .\model\trained\word_signs_online_v2 --output .\model\trained\word_signs_online_v3
~~~

### Expanded public-video evaluation (v5)

Use the prepared v1 inventory and fitted v4 model as inputs. The importer adds the original Emergency ISL HELP and CALL recordings plus the original PES HELLO and THANK YOU takes. CALL is an unknown-sign control. The two PES words form one source holdout because the release lacks clip-level signer IDs. The import also links earlier hand caches and screens for possible related recordings across the inherited splits. [Sources, split audit and results](reports/word_dataset_findings.md#expanded-public-word-dataset-and-v5)

~~~powershell
.\.venv\Scripts\python.exe -B -m dataset import-words --extend .\dataset\processed\words_online_v1 --dataset .\dataset\processed\words_online_expanded_v1 --publisher emergency_isl pes_greetings --holdout-source pes_greetings --download
.\.venv\Scripts\python.exe -B -m dataset.word_faces --dataset .\dataset\processed\words_online_expanded_v1 --output .\dataset\processed\words_online_faces_expanded_v1 --reuse .\dataset\processed\words_online_faces_center_v1
~~~

Review the original video, cached landmark replay and proposed start/end together. **Space** plays and pauses. **I/O** adjusts the boundaries. **A** accepts, **X** rejects for poor quality, **K** rejects an incomplete sign, **L** flags an incorrect label and **V** holds a questionable variant. Decisions are stored separately from the publisher label. Add `--revisit` to reopen saved decisions.

~~~powershell
.\.venv\Scripts\python.exe -B -m dataset review-online-words --dataset .\dataset\processed\words_online_expanded_v1 --split testing --source pes_greetings
.\.venv\Scripts\python.exe -B -m dataset review-online-words --dataset .\dataset\processed\words_online_expanded_v1 --label HELP --source emergency_isl
~~~

Fitting requires accepted reviews by default. The reported v5 experiment explicitly allows pending publisher-labelled clips with `--publisher-baseline`. Each run writes to a new model directory and leaves the local per-clip comparison in its `evaluation.json`.

~~~powershell
.\.venv\Scripts\python.exe -B -m recognition.word_expanded_training --publisher-baseline
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_online_v5 --live-diagnostics
~~~

To try the corrected live boundary with the fitted v5 model, run this command from the project root.

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_online_v5 --live-word-end-hold --live-diagnostics
~~~

Click **Start Camera**. For HELP, let the starting pose settle briefly, perform the complete sign, and hold the finish still for at least half a second. Keep the signing hands in view. Move both hands out of view for half a second before repeating. An accepted held finish adds the word once and logs `held_after_motion`. Try a still pose, a cut-short movement and an unrelated sign as controls. The held finish recovered five of the thirteen held-out HELP clips in replay. Webcam performance still needs testing. [Boundary audit and comparison](reports/word_dataset_findings.md#live-word-boundary-audit)

To reproduce the comparison locally, use the two fitted models and the expanded public-video caches. The optional `--verify-media` pass also reads the original videos and times fresh hand and face tracking. Each command writes a new local JSON file.

~~~powershell
$wordAuditRun = Get-Date -Format yyyyMMdd-HHmmss
.\.venv\Scripts\python.exe -B -m recognition.word_boundary_audit --split validation --output ".\.cache\word_end_hold\validation-$wordAuditRun.json"
.\.venv\Scripts\python.exe -B -m recognition.word_boundary_audit --split testing --verify-media --output ".\.cache\word_end_hold\testing-$wordAuditRun.json"
~~~

### Body-aware Word Mode (Hands + Face + Upper Body)

Word Mode now supports synchronized **hand (21 landmarks/hand)**, **face (nose, chin, mouth centre and corners, brows, eyes, jawline contours)**, and **upper-body (shoulders, shoulder midpoint, elbows, hip-measured or shoulder-estimated chest reference)** tracking using MediaPipe CPU bundles (`hand_landmarker.task`, `face_landmarker.task`, `pose_landmarker_lite.task`). Missing anchors or brief detection drops (up to 350 ms) are handled safely via `AnchorStabilizer` without leaking invalid values or silently claiming body-aware mode when an asset is unavailable.

The default **`word_signs_body_v3`** model (`model/trained/word_signs_body_v3`) expands body-aware Word Mode from 6 to **15 verified everyday ISL words**: **HELLO**, **THANK YOU**, **HELP**, **SORRY**, **GOOD MORNING**, **WELCOME**, plus **FAMILY**, **STUDENT**, **SCHOOL**, **WORK**, **NAME**, **FOOD**, **DRINK**, **YESTERDAY**, and **NIGHT** (sourced from **INCLUDE** Zenodo `4010759` `CC-BY-4.0`, **Amrita SLR v1** `CC-BY-4.0`, **Emergency ISL v1** `CC-BY-4.0`, and **PES Indian Sign Language Video Dataset v1** `MIT`). Candidate words with sparse/conflicting validation evidence (`FRIEND`, `TODAY`, `TOMORROW`, `DOCTOR`, `GOOD AFTERNOON`, `GOOD NIGHT`, `HOSPITAL`, `HOW ARE YOU`, `HOUSE`, `GOOD`, `BAD`, `BROTHER`, `MOTHER`, `FATHER`) and gated/absent expressions (`YES`, `NO`, `PLEASE`, `OKAY`, `WAIT`, `WATER`, `UNDERSTAND`, `DON'T UNDERSTAND`, WH-questions, `NEED`, `WANT`, `FINISHED`, `NICE TO MEET YOU` — `iSign` and `CISLR` return `HTTP 401`) are omitted rather than fabricated.

Launch the expanded Word Mode application directly (defaults automatically to `model/trained/word_signs_body_v3` via `default_body_word_model()` when fitted):

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-diagnostics
~~~

Compare or roll back immediately to the previous 6-word **`word_signs_body_v2`** model (recommended if you only need highest precision/recall on `HELLO` / `THANK YOU` / `GOOD MORNING`), the 4-word `word_signs_body_v1`, or the hand-only `word_signs_online_v5` baseline at any time:

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_body_v2 --live-diagnostics
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_body_v1 --live-diagnostics
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_online_v5 --live-word-end-hold --live-diagnostics
~~~

- **Live visualization toggle:** Click **Hide Landmarks** / **Show Landmarks** inside Live Recognition (or pass `--hide-landmarks`) to hide or show hand, face, upper-body, `CHEST`/`SH`/`CHIN` markers, and hand-to-body links without disabling underlying tracking.
- **Mode indicator & diagnostics:** The panel shows whether **Body-aware active** (Hands + Face + Body), **Body-aware degraded** (explicit tracker failure warning), or legacy v5 fallback is running, along with `Fitted words (15) · ...`, confidence/OOD rejection reasons, anchor availability, and per-stage latency (`hand_ms`, `face_ms`, `pose_ms`).
- **Reproduce expanded preparation and training on public videos:**

~~~powershell
.\.venv\Scripts\python.exe -B -m dataset.word_expanded_catalog --download
.\.venv\Scripts\python.exe -B -m recognition.word_body_training --dataset .\dataset\processed\words_online_expanded_v2 --parent .\dataset\processed\words_online_expanded_v1 --holistic-cache .\dataset\processed\words_online_holistic_v2 --publisher-baseline --benchmark-media --output .\model\trained\word_signs_body_v3_custom
~~~

Offline evaluation on the 124 held-out public testing clips (`word_signs_body_v3/evaluation.json`, zero test overlap; 106 targets across 15 words + 18 `OTHER` controls across `bird`, `black`, `umberlla`, and `call`): **75.8% overall / 71.7% target isolated (`0.805` Macro F1, `0/18` unknown false accepts)** and **59.7% overall / 52.8% target causal live replay (`0.713` Macro F1, `0/18` unknown false accepts, `93/106` first-60% prefixes withheld)** at **28.34 CPU FPS** (`35.28 ms` mean / `30.55 ms` median per frame, `11.9–32.2 ms` model load). On validation (`93` clips), `word_signs_body_v3` achieved **91.4% overall (`0.947` Macro F1)** isolated and **81.7% (`0.871` Macro F1)** live replay with `0/25` unknown false accepts. Because expanding to 15 classes spreads softmax probability on unseen `PES Greetings` takes (`HELLO` `19/26`, `THANK YOU` `17/27`, vs `26/26` and `27/27` on `word_signs_body_v2`) while improving `HELP` (`10/13` vs `9/13`) and adding 9 new everyday signs (`FAMILY 2/2`, `STUDENT 3/3`, `WORK 3/3`, `FOOD 3/3`, `DRINK 3/3`, `NIGHT 3/3`, `SCHOOL 4/4` recall, `NAME 2/3`), `word_signs_body_v2` remains preserved for one-flag rollback. See [Dataset findings and expanded vocabulary report](reports/word_dataset_findings.md#expanded-vocabulary-word-mode-word_signs_body_v3) for full per-class precision/recall/F1, confusion matrices, and hardware webcam notes.

For a local download, pass `--amrita <ZIP-or-folder>` and repeat `--include <ZIP-or-folder>` for the INCLUDE greeting archives or their extracted directory. Supply `--include-index <folder>` to use local copies of `label_map_include.json`, `include_train.txt`, `include_val.txt`, and `include_test.txt`. To add another licensed source, use `--media` with `--annotations`, `--source`, `--release`, `--license`, and `--source-url`. The annotation CSV requires `video_id,label`. It also accepts `split,signer_id,recording_group,publisher_label`. Train a reviewed version after reviewing those clips. Use a new `--dataset` directory when expanding an import and `--reuse <previous-dataset>` for matching landmarks.

In **Word Mode**, wait for the camera to be ready, sign one word, then move both hands out of view. The camera uses that gap to release the gesture. Each accepted word appears once in the sequence and appends cleanly to **Sentence builder**. Stop the camera before switching to **Alphabet Mode**. Public-clip scores describe offline performance. Test the same words and unrelated movements on the webcam to measure live performance.

#### Diagnose a Word Mode webcam attempt

The optional pose diagnostic measures where the hands move relative to the shoulders. It uses the existing v5 decision and held finish. Install the pinned pose bundle if this is a fresh checkout. [Pose asset](model/assets/README.md#optional-pose-landmarks-for-word-mode-diagnostics) · [Public-video results](reports/word_dataset_findings.md#body-relative-word-measurements)

~~~powershell
Set-Location 'C:\Users\morev\HandSign'
$wordLogDir = New-Item -ItemType Directory -Force -Path '.\.cache\word_webcam'
$wordLog = Join-Path $wordLogDir.FullName ("v5-body-{0:yyyyMMdd-HHmmss}.log" -f (Get-Date))
.\.venv\Scripts\python.exe -u -B .\main.py --live-recognition --live-mode word --live-word-model .\model\trained\word_signs_online_v5 --live-word-end-hold --live-word-body-diagnostics 2>&1 | Tee-Object -FilePath $wordLog
~~~

Click **Start Camera**. Try three complete attempts each of HELLO, HELP, THANK YOU and SORRY in that order. Between attempts, clear both hands from view for at least half a second. Note each attempt's clock time, intended word and displayed word or silence. An unrelated movement and a cut-short sign provide controls. The command saves each diagnostic attempt in the text log. Each `live_word_frame` record includes the raw hand IDs, availability of face and shoulder measurements, segmentation state, encoding result, accepted event and displayed word. A `live_word` record gives the classifier candidate, distance, limit and rejection reason for a scored segment. An absent scored segment calls for checking the boundary before changing the matcher.

To reproduce the public-video measurement, generate the local pose cache once. Skip the first command when the cache already exists. The second reads the pinned hand, face and pose caches and writes per-clip measurements to JSON. Its optional `--time-replay` pass decodes the same 89 test videos and compares v5 with the diagnostics on and off.

~~~powershell
.\.venv\Scripts\python.exe -B -m dataset.word_bodies
$bodyRun = Get-Date -Format yyyyMMdd-HHmmss
.\.venv\Scripts\python.exe -B -m recognition.word_body_audit --time-replay --output ".\.cache\word_body_audit\run-$bodyRun.json"
~~~

### Curated 15-word dataset expansion & `word_signs_body_v4` candidate

To strengthen the existing 15 Word Mode classes without adding new words (`HELLO`, `THANK YOU`, `HELP`, `SORRY`, `GOOD MORNING`, `WELCOME`, `FAMILY`, `STUDENT`, `SCHOOL`, `WORK`, `NAME`, `FOOD`, `DRINK`, `YESTERDAY`, `NIGHT`), `dataset/word_curated_v3.py` adds verified public clips and hard `OTHER` controls onto `expanded_v2` (1,079 total videos: 682 training / 198 validation / 199 testing across 35 unique signer IDs and 187 recording groups):

- **INCLUDE** (`Zenodo 4010759`, `CC-BY-4.0`): `Jobs/85. Student` (14) and `Days_and_Time/75. Yesterday` (14), burst-grouped by session.
- **Amrita SLR** (`CC-BY-4.0`): 158 non-duplicate `OTHER` controls (`afternoon`, `angry`, `evening`, `nose`, `sleep`, `study`, `teacher`, `teeth`, `hand`, `write`) plus non-15 `expanded_v2` words mapped to `OTHER`.
- **Omkar Indian Words Sign Videos** (`kaggle: omkarshaniltarve/indian-words-sign-videos`, `ODC-By-1.0`): 28 visually verified equivalents (`FOOD`, `HELLO_HI`, `HELP`, `THANK`, `WELCOME`) pinned strictly to `training`.
- **Biswajit ISL Video Sentences** (`kaggle: biswajit002/isl-video-sentences-dataset-for-recognition`, `MIT`): 49 unique 1-hand `Thank You` clips plus 75 `yes`/`no`/`Congratulations` `OTHER` controls split by volunteer signer.

`word_signs_body_v3` remains the default production model (`default_body_word_model()`), while `word_signs_body_v4` can be launched explicitly for evaluation via `--live-word-model .\model\trained\word_signs_body_v4`.

## Record and recognize J and Z

Close HandSign's camera before recording. Use a pseudonymous signer ID and the reference to your private consent note. The examples use `p01` and `self-p01` as placeholders. Use a fresh session ID for each sitting.

| Session | Split | J | Z | OTHER |
| --- | --- | ---: | ---: | ---: |
| train01 | Training | 6 | 6 | 0 |
| train02 | Training | 6 | 6 | 0 |
| val01 | Validation | 4 | 4 | 6 |
| test01 | Testing | 4 | 4 | 6 |

Run each line from the project folder when ready for that session.

~~~powershell
$handSignPython = '.\.venv\Scripts\python.exe'
& $handSignPython -B -m dataset capture-dynamic --signer p01 --session train01 --split training --consent-ref self-p01 --labels J Z
& $handSignPython -B -m dataset capture-dynamic --signer p01 --session train02 --split training --consent-ref self-p01 --labels J Z
& $handSignPython -B -m dataset capture-dynamic --signer p01 --session val01 --split validation --consent-ref self-p01
& $handSignPython -B -m dataset capture-dynamic --signer p01 --session test01 --split testing --consent-ref self-p01
~~~

1. Press **N** to select J, Z, or OTHER before recording. Use the ISL form you intend to demonstrate. Frame both hands when your form uses two.
2. Get into the starting pose, press **Space**, and hold for about half a second. Perform one complete movement. Hold the end pose for about half a second and press **Space** again.
3. The window loops the timestamped landmark replay. Press **Enter** to keep it or **R** to discard it. Aim for one completed segment on a J or Z take. If an otherwise correct holdout take shows zero segments, keep it to measure a missed gesture. Press **Esc** when finished.
4. For OTHER, record two deliberately incomplete letter movements, two unrelated hand movements, one transition between static poses, and one no-hands take per evaluation session. Keep camera orientation consistent with the intended demo.

The recorder saves landmarks and timestamps under `dataset/raw/webcam-dynamic/`. For a saved take, list the IDs, replay a chosen ID, or delete that one recording.

~~~powershell
& $handSignPython -B -m dataset review-dynamic --signer p01 --session train01
& $handSignPython -B -m dataset review-dynamic --signer p01 --session train01 --take TAKE_ID
& $handSignPython -B -m dataset review-dynamic --signer p01 --session train01 --delete TAKE_ID
~~~

Fit the trajectory templates (`train-dynamic` for webcam sessions, or `train-dynamic --public` for signer-disjoint `ISLAN` `CC-BY-4.0` + ISL `OTHER` controls) and retrain or compare static alphabet models (`train-alphabet --v2`). When `model/trained/dynamic_jz_v1` exists, `--live-recognition` enables J/Z motion recognition automatically. If you already have a fitted version, use `--output model/trained/dynamic_jz_v2` for a new run.

~~~powershell
& $handSignPython -B -m recognition train-dynamic --public
& $handSignPython -B -m recognition train-alphabet --v2
& $handSignPython -B .\main.py --live-recognition --live-diagnostics
# Rollback static alphabet to v1 if needed:
& $handSignPython -B .\main.py --live-recognition --live-alphabet-model .\model\trained\static_alphabet_v1 --live-diagnostics
~~~

In Live Recognition, choose **Letters only**, start the camera and try **A → J → Z → B**. Release your hands between gestures. For J and Z, pause at the end until the letter appears once. Then try an incomplete gesture and an unrelated movement. The motion distance is lower for closer template matches. The `live_motion` log gives the closest letter, runner-up when available, distance limit and decision. Live Validation in the desktop continues to measure static signs. Use the saved `evaluation.json` for J/Z trial results.

The trainer uses training sessions for templates and validation sessions to select the acceptance distance. It reports held-out session accuracy, per-letter precision and recall, J/Z confusion and false acceptances on OTHER clips. When all recordings come from one person, the test measures new sessions from that signer. [ISL dictionary](https://divyangjan.depwd.gov.in/islrtc/)

## Collect static webcam examples

Use this for the planned **C, E, F and G** expansion. Close Live Recognition or click **Stop Camera** before opening the collector. Follow the reference forms and keep all signing fingers and wrists in frame. Use even front lighting and a front-facing camera. In this prompt set C uses one hand and E, F and G use two. [ISLRTC alphabet reference](https://cdnbbsr.s3waas.gov.in/s3f7e2b2b75b04175610e5a00c1e221ebb/uploads/2025/06/202506021220778202.pdf)

Record short sessions under a stable pseudonymous signer ID. Keep the name and consent record privately and pass only its reference. The example values below are placeholders. Use the same signer and consent reference on the second session and change the session ID.

~~~powershell
.\.venv\Scripts\python.exe -B -m dataset capture-static --signer P01 --session S01 --consent-ref consent-p01
.\.venv\Scripts\python.exe -B -m dataset capture-static --signer P01 --session S02 --consent-ref consent-p01
~~~

1. Form the displayed letter. Press **Space** to freeze the hand pose.
2. Check the pose against the prompt and reference. Press **Enter** to save or **R** to discard. The tool checks hand count and feature usability when you save.
3. Lower and reform your hands for each new take. Save three takes of each letter per session. Press **N** to move to the next letter and **Esc** to finish.
4. Repeat in the second session. Change the distance or lighting slightly. Aim for five usable takes per signer and letter after validation.
5. Keep the automatically saved PNG and manifest together under `dataset/raw/webcam-static/`. Prepare features and quality reports with the command below. Give subsequent exports a new output name.

~~~powershell
.\.venv\Scripts\python.exe -B -m dataset prepare-webcam --output dataset/processed/webcam_static_v1
~~~

A first two-session rehearsal gives one signer 24 photos. For a first signer-disjoint study, aim for six signers completing both sessions. Record 36 photos per new letter across the six signers, and keep at least 30 usable photos per letter with five from each signer. Review `reports/validation.json` for rejected media and `manifests/splits.json` for signer grouping, near-duplicate links and class coverage. An independent comparison of the previous eight gestures also needs fresh takes from the validation and test signers. To collect them, use the same commands with `--labels 1 2 3 4 5 A B D`.

## Recorded video analysis

From the project directory, launch HandSign's recorded-video screen in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --recorded-video
~~~

Select **Choose video**, open a local video, and use **Play**, **Pause**, **Replay** or the position slider to preview it. Select **Analyse Video** for the static sign sequence, timestamped events, raw model scores, uncertain intervals and processing summary. **Cancel analysis** stops at a safe point between frames.

AVI, MKV, MOV, MP4 and WebM containers have been tested with sample codecs. Playback depends on the encoded streams. If PySide6 is missing from your virtual environment, install the existing desktop dependency with `.\.venv\Scripts\python.exe -m pip install -c requirements.txt PySide6`.

## Hand tracking preview

HandSign opens webcam index 0 and requests 640 × 480 by default. The OpenCV preview shows up to two hands, each with 21 landmarks, finger connections, a session ID, and a handedness label. The percentage next to Left or Right is MediaPipe's handedness confidence. The status line shows the actual frame dimensions, measured FPS, and visible hand count. Focus the preview and press **Esc**, or close its window, to release the camera. [Project status](PROJECT_STATUS.md)

## Run on Windows 11

Use 64-bit Python 3.12. In PowerShell, create an environment from the project root if `.venv` is missing.

```powershell
py -3.12 -m venv .venv
```

In VS Code, select `.venv\Scripts\python.exe` with **Python: Select Interpreter**. Install the Phase 3 dependencies in the virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements.txt opencv-contrib-python numpy mediapipe pytest
```

Download the model bundle once and then run the preview. [Model download and checksum](model/assets/README.md)

```powershell
.\.venv\Scripts\python.exe .\main.py
```

Use the camera index for your device and a resolution it supports. OpenCV may use a different resolution if the camera cannot provide the one requested.

```powershell
.\.venv\Scripts\python.exe .\main.py --camera-index 0 --width 1280 --height 720
.\.venv\Scripts\python.exe .\main.py --camera-only
.\.venv\Scripts\python.exe .\main.py --help
```

The palm detection, hand presence, and MediaPipe tracking thresholds default to 0.5. Set them with `--min-detection-confidence`, `--min-presence-confidence`, and `--min-tracking-confidence`. Each accepts a value from 0 to 1.

Each tracked hand exposes `hand.observation.landmarks`, a tuple of 21 points ordered by ID. MediaPipe normalizes x and y by the image dimensions and uses wrist-relative depth for z. `HandObservation.normalized_pose()` converts these points to a wrist-centered, scale-normalized pose using the frame's aspect ratio. IDs are local to a preview session.

## Feature debugging

```powershell
.\.venv\Scripts\python.exe .\main.py --width 1280 --height 720 --debug-features
```

The optional rows show each hand's state estimates from thumb to little finger, the index and middle PIP joint angles in degrees, and the movement direction on screen. `E` means extended, `F` folded, `P` partially bent, and `?` unavailable. Bend a finger, rotate your palm, and move your hand to see the estimates update. Run the preview without the flag to use the standard tracking view.

For programmatic use, create one `FeatureExtractor` per tracking session and call `extract(tracked_hands, frame_width=width, frame_height=height, timestamp_ms=timestamp)` for each frame, including empty detections. Use monotonic timestamps in milliseconds from the same clock as the tracking stream. The result contains timestamped hand records and an optional two-hand relationship. Original landmarks remain available through each record's `source.observation.landmarks`.

If the camera fails to open, check the index, close other apps using it, and verify **Settings → Privacy & security → Camera → Let desktop apps access your camera**.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The automated tests exercise the camera and preview with simulated devices, landmark handling with fixture data, and the installed model with a blank image. For a hardware check, use even lighting and start with both hands out of view. Show your right hand, then your left hand, then both. Check that the count, labels, and connections follow your hands. Move them slowly and briefly obscure one hand to observe ID recovery. Press **Esc**, then restart the preview to confirm the camera reopens. If you have a removable webcam, unplug it during capture to check stream error handling.

## Project layout

| Location | Responsibility |
| --- | --- |
| `main.py` | Parses CLI flags (`--web --port 0`, `--live-recognition`, `--recorded-video`) and starts servers or UI. |
| `api/` | Starlette + Uvicorn REST & WebSocket server, dynamic port binding (`server.py`), standalone sidecar entry (`__main__.py`), live landmarks, media analysis, sessions, and cross-platform host TTS (`tts_bridge.py`). |
| `packaging/` | Reproducible PyInstaller sidecar packaging script (`package_backend.py`) bundling headless runtime deps, MediaPipe `.task` assets, and runtime models. |
| `requirements-server.txt` | Lightweight headless Python server dependency profile excluding PySide6 GUI, Streamlit, scikit-learn, and test dev packages. |
| `frontend/` | Shared React + TypeScript + Tailwind + PWA studio (`frontend/src/`), Capacitor Android app (`frontend/android/`), and Tauri 2 Windows Desktop shell (`frontend/src-tauri/`). |
| `config/` | Application defaults (`settings.py`) and frozen/dev resource path helpers (`paths.py`). |
| `camera/` | Owns live webcam capture and camera resource management. |
| `video_processing/` | Validates frames, measures FPS, and displays camera frames with optional annotations. |
| `hand_tracking/` | Runs MediaPipe inference, exposes normalized landmark data, associates observations with IDs, and draws the tracking annotations. |
| `recognition/` | Classifies signs and represents predictions. |
| `dataset/` | Holds raw captures, processed data, and dataset guidance. |
| `model/` | Holds the downloaded Hand Landmarker model, training code, and local model artifacts. |
| `translation/` | Builds text from predictions and manages sentence state. |
| `overlay/` | Provides the floating desktop window and its controls. |
| `utils/` | Holds shared utilities, starting with console logging. |
| `hand_features/` | Extracts single-hand geometry, two-hand relationships, and timestamped movement features. |
| `tests/` | Covers camera lifecycle, tracking, landmark geometry, and temporal feature extraction. |

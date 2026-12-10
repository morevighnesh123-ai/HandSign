# HandSign future vision

HandSign is intended to become a multimodal accessibility and communication application grounded in Indian Sign Language (ISL). A person should eventually be able to bring signs into HandSign from a camera, a video file, or an authorized screen or call source, then read the result or hear it spoken. A separate path will take speech or typed text and present an ISL rendering through diagrams or an animated signing avatar.

Phase 5.2 remains next on the existing roadmap. The dataset vocabularies, signer split, preprocessing design, and review criteria stay in the dataset strategy. [Dataset strategy](DATASET_STRATEGY.md)

## What the current architecture supports

| Existing component | What it does today | How it fits the future |
| --- | --- | --- |
| `camera/webcam.py` | Opens an indexed local camera, reads OpenCV frames, and owns camera cleanup. | Keep it as the laptop and USB webcam implementation. Wrap it at the source boundary when another input joins the application. |
| `video_processing/frames.py` and `processor.py` | Validate frame arrays and run an OpenCV preview loop. The loop currently reads directly from `Webcam` and calls an optional annotation callback. | Reuse frame validation. Extract headless session orchestration from the preview only when a second runtime adapter needs it. |
| `hand_tracking/detector.py` and `hand_features/` | The detector tracks hands from timestamped frames. The feature extractor turns tracked hands, dimensions, and timestamps into geometry and motion records. | Reuse these in the ordered frame pipeline. Keep detection and temporal state local to each source session. |
| `main.py`, `recognition/`, `translation/`, and `overlay/` | The CLI connects capture, tracking, and the OpenCV debug view. Recognition, translation, and the desktop overlay are future module boundaries. | The application will connect source and output adapters. Recognition belongs behind a feature-based interface, and rendering belongs in the client. |

## Shared video pipeline

```mermaid
flowchart LR
    Sources["Webcam, file, screen, or call adapter"] --> Frames["Ordered frames with source timestamps"]
    Frames --> Tracking["Hand tracking and feature extraction"]
    Tracking --> Recognition["ISL recognition"]
    Recognition --> Text["Text assembly"]
    Text --> Outputs["Desktop overlay, Android view, export, or speech"]
    Frames --> Preparation["Offline dataset preparation"]
```

- **Frame contract.** Supply a decoded BGR image and the observation time in milliseconds. Use the actual frame dimensions and establish rotation and mirroring before extracting landmarks. Carry a session identifier and clock provenance at the stream level. Use a monotonic capture clock for a live source and presentation times for decoded video. Handle missing, duplicate, or backward timestamps explicitly. Record dropped-frame gaps instead of silently substituting a fixed interval.
- **Processing session.** Own the detector, temporal feature history, and eventual recognizer for one ordered stream. Reset state at clip boundaries, source changes, and seeks or discontinuities. Let each adapter report its own end conditions, such as file end, camera disconnect, and capture permission loss. Keep preview drawing downstream so overlays never become part of the model input.
- **Recognition contract.** Consume Phase 4 feature records or sequences and return versioned, serializable results with a model revision, session and time range, candidate ISL labels, confidence or abstention, and provisional or final status. Body or facial cues may warrant an additional feature stream in later vocabulary work. Keep camera indexes, filenames, UI objects, and provider credentials outside the recognition interface.
- **Desktop and Android clients.** Share the behavioral contract and event schema. A desktop client can invoke local recognition. An Android client can use native capture with a suitable on-device model or an explicitly enabled service. Choose model packaging and any network transport after testing device resources and latency.

## Input roadmap

### Cameras

Support the laptop webcam and external USB webcams through the existing camera path wherever the operating system exposes compatible devices. Let users choose a camera and see whether it is active or disconnected. A future Android client should let users switch between front and rear cameras. For use with Windows, first assess phone-as-webcam modes exposed by the OS. A dedicated device bridge is a separate option if the supported camera modes are insufficient. [Android CameraX camera selection](https://developer.android.com/reference/androidx/camera/core/CameraSelector)

### Uploaded video

Plan a file adapter for **MP4, MOV, AVI, and WebM**. These are containers, so actual support depends on the encoded streams and the shipped decoder. Validate the file and report unsupported codecs or unreadable segments. Decode incrementally, preserve presentation timestamps, and run the same tracking, features, and recognition throughout the clip. Return readable, timestamped text.

For long videos, use a bounded decoded-frame queue, progress and cancellation, and incremental result writing. Limit live latency by dropping stale frames when a live stream falls behind and exposing the time gap to the temporal pipeline. For uploaded files, let processing run at its own pace and record decode gaps explicitly so long exports can be audited against the source timeline.

### Screen and video calls

| Candidate | What to investigate |
| --- | --- |
| **Windows desktop and selected regions** | Prototype Windows Graphics Capture with the system display or window picker. A region adapter can crop the user-selected area before recognition. Test per-monitor DPI, changing window size, capture revocation, protected content, and keeping the HandSign overlay out of its own input. [Windows screen capture documentation](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) |
| **Browser tab or screen sharing** | Compare a browser-provided screen picker with an extension limited to a user-selected tab. Chrome's tab capture starts when the user invokes the extension on the active tab. Verify browser support and the lifecycle of the selected stream. [W3C Screen Capture](https://www.w3.org/TR/screen-capture/) · [Chrome tab capture API](https://developer.chrome.com/docs/extensions/reference/api/tabCapture) |
| **Supported video-call integrations** | Evaluate only documented platform interfaces. Zoom Realtime Media Streams is one candidate with host and admin controls. A provider pilot needs to verify supported clients, app scopes, host and participant consent, permitted media and retention, and whether a single signer can be selected reliably. [Zoom RTMS](https://developers.zoom.us/docs/rtms/) · [Zoom host and admin controls](https://developers.zoom.us/docs/rtms/meetings/ux-host-admin-tools-ctrls/) |

Keep capture explicit and visible, with a clear stop control. Respect operating-system and provider restrictions. If permission is revoked or an app blocks capture, stop that stream and surface the status. Keep raw screen and call frames local and ephemeral by default. Any recording, export, or transfer needs its own visible user choice and applicable consent. The eventual overlay subscribes to the translation stream and can show live text above an authorized screen or call.

## Interpretation and output roadmap

- **Sign-to-text.** Begin with isolated static ISL labels, then support dynamic clips. Convert accepted labels into readable text, keep uncertain results visible as such, and separate provisional from finalized captions. Continuous signing and sentence formation need their own sequence data, evaluation, and language work.
- **Text-to-audio.** Feed finalized text to a speech output adapter. Offer an offline TTS option and an optional online provider. Make voice and speaking controls part of settings. An online TTS provider receives only the text the user elects to speak.
- **Voice-to-sign.** Keep this as an independent path from microphone or typed text through speech recognition, transcript processing, ISL translation, and sign rendering. Show verified sign diagrams first and develop an animated avatar after the language and motion assets have been validated with Deaf ISL users. Include non-manual cues where the language requires them.
- **Desktop application.** Provide a movable, resizable, always-on-top overlay with live captions and speech controls. The main window should handle camera choice, file upload and progress, screen capture selection and status, text and audio outputs, and settings. Treat the UI as an event subscriber so a headless job can run the same vision and recognition stages.

## Architectural recommendation before Phase 5.2

**Keep the application code as it is for Phase 5.2.** The useful decision now is to align dataset preparation with the frame contract above. The offline importer can consume ordered decoded BGR frames with source timestamps and reuse the existing hand detector and feature extractor per sample. Record timestamp provenance and keep that path independent of the OpenCV preview and prospective recognition interfaces. [Phase 5.1 preprocessing design](DATASET_STRATEGY.md#phase-4-preprocessing-interface)

When the first additional runtime input is ready, extract a small headless processing session and place the existing webcam behind a source adapter. Add recognition and output contracts when tested implementations need them. This keeps Phase 5.2 focused on the dataset roadmap and gives future inputs a common path once there are two real consumers to validate it against.

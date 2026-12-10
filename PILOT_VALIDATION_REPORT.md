# HandSign Phase 5.2.3 · Pilot recording and annotation validation

Technical verification was completed on 4 December 2026. The human recording rehearsal is pending. The source media replayed for this phase came from the existing licensed Phase 5.2 pilot, which has zero verified signers and no reviewed signing intervals or active-hand annotations. [Data sources and terms](DATASET_PREPROCESSING.md) · [Dataset quality review](DATASET_QUALITY_REVIEW.md)

## A. Technically validated workflows

| Protocol step | Available workflow and verification |
| --- | --- |
| Camera setup and framing | HandSign provides a webcam preview with configurable camera and dimensions, optional landmark and feature overlays, and ESC shutdown. Use an external recorder to save original video with source timestamps. Close the preview before handing the camera to the recorder. The recorder's output and camera handoff are part of the human rehearsal. |
| Link signer, session and take | The pilot CLI reads the three pseudonymous CSV ledgers from the recording protocol. It checks required evidence references, dates, active permission for the selected take, links across the ledgers, recording and view consistency, and media SHA-256. The coordinator verifies the real identity, permission scopes and withdrawals in the restricted store. |
| Replay a static or dynamic take | The pilot CLI uses the Phase 5.2 importer, Phase 3 detector, and Phase 4 feature extractor. It writes frame index, relative PTS, original PTS and time base, frame end when declared by the source, and clip-local tracks with landmark coordinates. It records whether each track produced usable features or temporal features, and binds the replay to the selected take and exact media. |
| Check a selected static frame | The operator supplies the reviewed representative frame index and number of required hands. The checker reports detected and usable hands using Phase 4 feature validity. The reviewer checks that the tracks are the intended hands and the selected frame shows the required pose. |
| Check a dynamic annotation | The validator checks the versioned sidecar against the take and replay. Automated cases cover malformed JSON, missing records and provenance, invalid timestamps, overlapping roles or track bindings, track changes, uncertain frames, and reviewer fields. The output reports technical quality and the recorded review state separately. |

### HELLO and timestamp coverage

A signing interval is half-open. Its start must match a decoded frame PTS. Its end must match a decoded frame PTS or the final frame end computed from the source's declared duration. Role spans must be ordered and disjoint, with continuous active roles for an approved annotation. Bind human hand IDs to tracks from the exact replay, using visual confirmation across changes. A frame with the active hand and an extra resting hand can pass. A resting-hand-only observation, absent binding, unreliable active landmarks, or a relevant occlusion or uncertainty mask counts against coverage.

The checker divides usable active-hand frames by all decoded frames inside the signing interval. It also measures uncovered PTS time using the source frame duration, clipped by the next frame PTS and by role, binding, or quality boundaries. Missing duration contributes no verified time. Inspect a high frame ratio alongside a long timestamp gap. The technical target retains at least **90%** usable active-hand frames and at most **150 ms** uncovered in any distinguishing span. The validator also requires usable evidence in each distinguishing span and both required hands on its decoded two-active-hand frames. [Annotation definitions](ISL_ANNOTATION_GUIDE.md) · [Benchmark quality floors](DATASET_QUALITY_REVIEW.md#minimum-for-a-first-recognition-benchmark)

### Replay and regression results

| Existing licensed inputs | Decoded frames | Frames with at least one usable hand | Two-hand detections | Result under Phase 5.2's original hand-count rule |
| --- | ---: | ---: | ---: | --- |
| 24 static photos | 24 | 24 | 8 | 23 photos passed. The existing A photo with only one detection remains rejected. |
| 8 HELLO clips | 605 | 509 | 331 | 178 frames met the original exact-one-hand rule. |

All 605 video frames had source PTS and declared frame durations. The Phase 4 extractor returned motion features on 500 video frames with at least one track. Replay used MediaPipe 1.2.3 and PyAV 17.1.0 with the existing hand model. The 509 frames show usable geometry for at least one hand. Annotated HELLO active-hand coverage remains unmeasured on real media. One MediaPipe ROI-projection warning appeared during replay and produced no observed failure.

The full suite passed **98 tests** in `.venv`. All 32 raw media hashes matched the manifest. The 78-file inventory covering raw data, licenses and Phase 5.2 exports matched the previous SHA-256 snapshot `9b27e33540991b1ed2a4efb7971aec2502fd9a7d1b77ff405909ec0d58a13285`. A temporary run of the existing preprocessor regenerated all 38 Phase 5.2 export files byte for byte. The only change to the existing media pipeline adds an optional frame-end timestamp for pilot timing.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

### Rehearsal readiness audit

| Stage | Verified in the preparation session | Rehearsal-day action |
| --- | --- | --- |
| Python, model and entry points | Python 3.12.16, OpenCV 4.14.0, MediaPipe 1.2.3, NumPy 2.5.5 and PyAV 17.1.0 imported in `.venv`. The hand model hash matched the Phase 5.2 asset. `pip check` reported no broken requirements. Preview and all three pilot command help paths ran, and all 98 tests passed again. | Use the existing `.venv` and hand model. No additional Python dependency is needed for the pilot tools. |
| Camera and external recorder | The current command session could not open camera index 0. Windows Camera was not listed in this session. There is an earlier successful 720p webcam diagnostic. HandSign exposes preview and tracking controls. Actual recording is an external application step. | Confirm camera access from the operator's Windows login. Close the preview, open the chosen recorder, and verify playback and timestamp provenance from its first consented take. An approved phone or another local recorder can supply an original MP4. [Earlier camera measurements](CAMERA_DIAGNOSTIC.md) |
| Media and pilot validation | Replayed one licensed still and one licensed 72-frame MP4 in this audit using the installed model. The full suite exercised ledger validation, replay linkage, static checks and HELLO role-aware checks. | Enter the real ledger rows and confirm the recorder's actual resolution, PTS, mirroring and audio before continuing. Replay requires fixed display dimensions, verified media SHA-256, and a new output path. |
| Annotation and backup | The CLI validates supplied annotations, and the original 32 media hashes and 78-file inventory matched again. The repository has a schema and report template. | The team needs a frame-stepping player, a text editor, access-controlled storage and a separate backup. Manually bind tracks, resolve reviewer disagreements and verify backup copies. Identity, consent and review evidence need human checks. |

The offline tools and operating instructions are ready for the rehearsal. Live recording readiness depends on the operator preflight, consent, and prompt clearance. The audit used existing licensed inputs and saved no new camera recording.

## B. Human recording rehearsal

Plan two sittings each for **2–3 consenting signers**. The schedule covers static 1–5, A, B and D, and dynamic HELLO, with two attempts per cleared static label and four HELLO attempts per signer. Use the checklist for enrollment, capture commands and controls, annotation, validation and backup. [Rehearsal checklist and commands](HUMAN_REHEARSAL_CHECKLIST.md) · [Recording schedule](PILOT_RECORDING_SCHEDULE.md)

### Inspect a practice or licensed sample

Run from the HandSign root. This check prints an on-demand summary and leaves the file and ledgers alone. Use it on a local recording you have permission to process. Enter `--expected-hands 1` or `2` for a static pose. The report suggests a frame with the required number of usable hands, prioritizing a steady span when found. Review the pose at the suggested frame before using it in a pilot check.

```powershell
$pilotMedia = Read-Host 'Paste the full path to the saved video'
.\.venv\Scripts\python.exe -B -m dataset.pilot inspect --media "$pilotMedia" --expected-hands 1
.\.venv\Scripts\python.exe -B -m dataset.pilot inspect --licensed-sample 5c7949e6c8d289cdaf572fdd
```

The licensed sample command checks the media SHA-256 against the Phase 5.2 source manifest and reports the publisher label and license. Dynamic samples report any-hand detections and PTS without automatically selecting a static frame. Use the separate annotated HELLO check to measure active-hand coverage. [Licensed release details](DATASET_PREPROCESSING.md#acquiring-the-pilot) · [Hand-role annotation](ISL_ANNOTATION_GUIDE.md)

### Saved-file preflight

From the HandSign root, run the block below and paste the full path to an original saved video. Inspect the first file from each setup before entering dimensions or continuing the session. This read-only command uses the same importer as the validator. It reports display dimensions, audio stream count, and approximate cadence from the decoded PTS. Confirm mirroring and sound content in the original player. Resolve unexpected audio under the permission terms before distributing or backing up the take.

```powershell
$pilotMedia = (Read-Host 'Paste the full path to the original saved video').Trim().Trim('"')
if (-not $pilotMedia -or -not (Test-Path -LiteralPath $pilotMedia -PathType Leaf)) {
    throw 'Select an existing original video file.'
}
@'
import sys
from pathlib import Path

import av
from dataset.media import frame_stream

path = Path(sys.argv[1])
with av.open(str(path)) as media:
    print("Audio streams:", len(media.streams.audio))
times, sizes = [], set()
empty = 0
for frame in frame_stream(path):
    if frame.timestamp_source != "media_pts":
        raise SystemExit("Preflight expects a video with presentation timestamps.")
    times.append(frame.timestamp_ms)
    if frame.bgr is None:
        empty += 1
    else:
        height, width = frame.bgr.shape[:2]
        sizes.add((width, height))
if len(times) < 2 or len(sizes) != 1 or empty:
    raise SystemExit(f"Check capture: {len(times)} frames, sizes={sizes}, empty={empty}.")
print("Saved frame size (width, height):", sizes.pop())
print(f"Decoded frames: {len(times)}. Average PTS cadence: {(len(times)-1)*1000/(times[-1]-times[0]):.2f} FPS.")
print("Largest PTS step (ms):", max(later - earlier for earlier, later in zip(times, times[1:])))
'@ | .\.venv\Scripts\python.exe -B - "$pilotMedia"
```

### How to evaluate a take

| Check | What to record and how to interpret it |
| --- | --- |
| Detection coverage | Count frames with at least one replay track over all decoded frames. For HELLO, also record the same count inside the signing interval and state both denominators. A visible resting hand contributes to the any-hand count. |
| Active-hand coverage | Record `usable_active_frames / signing_frames`, `usable_with_additional_detections`, any quality exclusions, and unresolved roles. Confirm the active track visually. The validator excludes frames with only a resting hand or a missing or unreliable active binding from the numerator and retains them in the denominator. |
| Timestamp alignment | Spot-check the first in-sign frame, a distinguishing frame, and the first post-sign frame against the original video and replay PTS. Record `uncovered_signing_ms` and each cue's `longest_uncovered_ms`. A high frame ratio can coexist with a PTS hole. Record a stale replay, invalid boundary, missing timestamp, or absent source duration separately. |
| Annotation completeness | Check the exact media and replay references, label and variant, signing bounds, cue spans, roles and bindings, masks, and evidence and reviewer status. Record mismatches or disagreement as pending adjudication. A CLI success confirms that the check ran. `annotation_review_state` is the decision supplied by the team. |
| Static quality | Log the representative index and timestamp, detected and usable hands, expected hands and `quality_target_met`. Inspect focus, exposure, pose, finger and wrist clearance, and hand contact. A passing count still requires visual confirmation of the intended pose and hands. |
| Dynamic quality | Confirm complete motion with neutral context and review critical cues. The existing technical target uses at least 90% active-frame coverage and at most 150 ms of uncovered time per cue, with usable evidence in each cue and required two-hand evidence on decoded two-active-hand cue frames. Inspect `quality_target_met` separately from reviewer approval. |
| Technical failure | Record the exact error, affected sample and PTS range where known, severity and owner. Separate capture or import, metadata or hash, annotation, and detector failures. Save corrections as a new validated sidecar or replay revision where applicable, or link a new retake while preserving the original. |

The replay file lists frames in presentation order. To inspect frame indices and PTS, paste the replay path printed by the helper.

```powershell
$pilotRun = (Read-Host 'Paste the full replay JSON path printed by the helper').Trim().Trim('"')
if (-not $pilotRun -or -not (Test-Path -LiteralPath $pilotRun -PathType Leaf)) {
    throw 'Select the existing replay JSON for this take.'
}
$pilotReplayData = Get-Content -LiteralPath $pilotRun -Raw -Encoding utf8 | ConvertFrom-Json
$pilotReplayData.frames | Format-Table frame_index,timestamp_ms,source_pts,time_base,end_timestamp_ms
$pilotDetected = @($pilotReplayData.frames | Where-Object { $_.tracks.Count -gt 0 }).Count
"Any-hand detection across the whole file: $pilotDetected/$($pilotReplayData.frames.Count)"
```

### Rehearsal results template

Copy this template into the restricted rehearsal directory. Leave fields pending until they are observed or reviewed.

- Rehearsal ID, date, operator reference, reviewer references, and consent scope check
- Number of enrolled signers, sessions and attempted takes, and counts reviewed, technically passing, pending, and rejected
- Recorder and camera setup, saved dimensions and mirroring, observed frame timing and issues
- Prompt revisions and links to private replay or annotation evidence
- Backup location reference, hash verification result, and any failures or permission restrictions

| Take / sample | Label, variant and annotation revision | Technical failure and affected PTS range | Reviewer disagreement and evidence | Detected / usable hands at static frame or active / total signing frames | Uncovered PTS time and longest cue gap | Required correction, owner and linked retake or rerun | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | — | — | — | Pending |

## C. Decisions requiring Deaf ISL reviewer approval

- Confirm the exact static prompts and representative poses, including the required hands and contact for A. Confirm the exact HELLO form and which hands are linguistically required, including any supporting hand that holds still.
- Confirm signing onset and offset, distinguishing spans, occlusion or uncertainty decisions, and difficult identity bindings with a second reviewer where approval is recorded. Resolve disagreements in a new sidecar revision.
- For later benchmark planning, approve one second dynamic prompt. WASH-HANDS remains the preferred candidate and THANK-YOU the fallback. Confirm the exact form and permitted source or capture before including it. [Vocabulary review register](ISL_ANNOTATION_GUIDE.md#vocabulary-review-register)

**Phase 5.3 remains gated.** Finish the consented rehearsal, review corrections, then collect enough approved takes and verified signers per class to meet the benchmark floors with a frozen signer-disjoint split and reviewed quality results. [Release gate](DATASET_QUALITY_REVIEW.md#remediation-and-release-gate)

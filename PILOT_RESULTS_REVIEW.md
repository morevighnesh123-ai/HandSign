# HandSign Phase 5.2.4 · Pilot results review

Reviewed on 4 December 2026. The audit covers the available human practice recording and the licensed Phase 5.2 controls.

## Executive summary

The available practice video decoded successfully at **1280 × 720** and **29.45 FPS** based on its presentation timestamps. Zero-based **frame 79 at 2,768 ms** passed the existing static technical check with one hand and 21 landmarks. There were **174 usable one-hand frames out of 221**. The earlier steady interval of **2,096–3,424 ms** was reproduced.

**Readiness decision · PENDING.** The technical review of the available evidence is complete. The full human pilot review remains pending. The working ledgers contain zero records, there is no saved formal replay or decision for the take, and no human rehearsal HELLO recording or annotation was found. The available evidence supports a small, documented rehearsal. It provides no basis to begin full collection under Phase 5.2.5 or move to Phase 5.3.

## Available evidence

| Location or record | What was found |
| --- | --- |
| Local rehearsal folder, `C:\Users\morev\HandSign-Rehearsal\media\` | One MP4, `WIN_20261204_10_02_17_Pro.mp4`. The operator reported that they were the signer and intended to sign digit `1`. |
| Rehearsal `ledgers\` | `signers.csv`, `sessions.csv`, and `takes.csv` each had the exact schema header and **zero records**. The ledger lookup for proposed sample ID `S` returned “Selected sample is missing from takes.csv.” |
| Rehearsal `annotations\`, `replays\`, and `results\` | **NOT AVAILABLE**. All three directories were empty. No other recording or rehearsal results file was found in the workspace. |
| Phase 5.2 licensed source manifest and exports | 32 source files, 28 accepted export records, and three empty evaluation splits. This audit replayed all 32 as controls. The files retain their publisher provenance. [Source manifest](dataset/raw/pilot.jsonl) · [Historical validation](dataset/processed/phase-5-2-pilot/reports/validation.json) |

The practice review used a fresh in-memory replay of the original and the existing static checker. Its source SHA-256 matched the previous inspection. No rehearsal replay or ledger was written. The 32 public source hashes and 78-file raw and export inventory matched the Phase 5.2 baseline. [Review methods and thresholds](PILOT_VALIDATION_REPORT.md#how-to-evaluate-a-take)

## Practice recording · intended digit 1

| Check | Measured result |
| --- | --- |
| Recorded media | H.264 MP4, 1280 × 720, one audio stream. The audio stream count was read from the container. Audio content was outside this audit. |
| Decoded frames and average cadence | 221 frames, zero empty frames. First PTS 0 ms, last frame start 7,470 ms, final declared frame end 7,504 ms. Average cadence 29.45 FPS, computed as 220 intervals over 7.470 seconds. |
| Source PTS alignment | All 221 timestamps were strictly increasing and matched the relative integer milliseconds recomputed from decoder PTS and the source time base of 1/30,000 s. A saved rehearsal replay was **NOT AVAILABLE** for a comparison. |
| Timing variation | 219 of 220 steps were 31–47 ms. The initial step was 160 ms, and the source declared that first frame through 160 ms. No uncovered interval occurred between a declared frame end and the next PTS. The first step still shows a slower update at the start. |
| Usable whole-clip hand coverage | 174/221 (**78.7%**) with one usable hand. Zero frames had a detected hand with unusable features. Zero frames had two detections. |
| Frames without a detection | 47/221 (**21.3%**), at zero-based frames 0–3, 5, 9–31 and 202–220. All occurred before 1.20 s or from 6.864 s onward. No failure cause was assigned from counts alone. |
| Frame 79 | **PASS · technical static frame check.** PTS 83,043 at 1/30,000 s, relative timestamp 2,768 ms, declared end 2,800 ms. One detected and usable hand with 21 landmarks, matching the expected count of one. |
| Reproduced steady section | Frames 59–99, 2,096–3,424 ms. The previous practice heuristic required the same usable track and limited the largest consecutive projected landmark step to 0.012 normalized image coordinates. All 41 frames in this section met that check. The largest step was about 0.0118. |
| Current optional frame suggestion | `inspect` suggested frame 101 at 3,504 ms within a 2,000–4,992 ms candidate span. It bounds displacement relative to the span's starting frame and applies an image aspect correction. Frame 79 remains a valid technical candidate. The frames and methods should be recorded separately so an operator can reproduce the selected result. |
| Static sign and registration | **PENDING.** The existing static checker evaluates the reviewed representative frame. Whole-clip coverage is useful for diagnosis. The 90% coverage and 150 ms cue-gap thresholds apply to reviewed dynamic signing intervals. The exact static pose, framing, and approved variant still require a recorded human decision. |

The signer report and the detector evidence establish an intended digit `1` and a technically usable one-hand frame. A confirmed start/end interval or reliability score for a dynamic sign is **NOT AVAILABLE** for this static practice video.

## Licensed controls and dynamic evidence

The controls are source-labeled Phase 5.2 material. This replay checked capture and processing behavior on the unchanged MediaPipe model and Phase 4 extractor. A technical result on a control carries no human rehearsal admission status. [Source terms and attribution](DATASET_PREPROCESSING.md#acquiring-the-pilot)

### Static photos

Each listed control decoded to one 1280 × 1280 frame at 0 ms with `still_image` provenance, without empty frames. FPS and temporal stability do not apply to still photos. Detected hands had usable features. Each ID prefix identifies one file in the raw manifest.

| Publisher label | Sample ID prefix | Expected hands | Detected hands | Technical status for each listed ID |
| --- | --- | ---: | ---: | --- |
| 1 | `2b62d7`, `5c7949`, `c3bb83` | 1 | 1 | PASS |
| 2 | `37ce59`, `bf8310`, `cbb0d4` | 1 | 1 | PASS |
| 3 | `1042b6`, `82a324`, `ae6b0b` | 1 | 1 | PASS |
| 4 | `0c6bd7`, `8c6c8e`, `c5bd33` | 1 | 1 | PASS |
| 5 | `3cd825`, `bfb244`, `efc430` | 1 | 1 | PASS |
| A | `3f4082`, `7fce66` | 2 | 2 | PASS |
| A | `ccb548` | 2 | 1 | FAIL · missing second detection |
| B | `1ddd64`, `513151`, `a99c7a` | 2 | 2 | PASS |
| D | `01d99c`, `5710fc`, `7b3672` | 2 | 2 | PASS |

### HELLO video controls

All eight clips had ordered source PTS, zero empty frames, and zero uncovered time between declared frame ends and the following PTS. All five saved accepted replay timelines matched the fresh source frame index, PTS, time base, and relative milliseconds. Saved landmark timelines for the three historically rejected clips were **NOT AVAILABLE**. FPS below is from decoded PTS.

| Sample ID prefix | Display size | Frames | FPS / max PTS step | Frames with 0 / 1 / 2 detections | Any usable hand | Historical exact-one-hand status |
| --- | --- | ---: | --- | --- | --- | --- |
| `1c1720` | 1920 × 1080 | 84 | 25.00 / 40 ms | 0 / 13 / 71 | 84/84 | FAIL · 15.5% |
| `230223` | 1280 × 720 | 87 | 30.01 / 34 ms | 40 / 46 / 1 | 47/87 | PASS · 52.9% |
| `28d8f3` | 1920 × 1080 | 63 | 25.00 / 40 ms | 0 / 9 / 54 | 63/63 | FAIL · 14.3% |
| `2b0cd0` | 1920 × 1080 | 72 | 30.01 / 34 ms | 41 / 31 / 0 | 31/72 | PASS · 43.1% |
| `4d7b5d` | 1920 × 1080 | 53 | 25.00 / 40 ms | 0 / 19 / 34 | 53/53 | PASS · 35.8% |
| `76a5c3` | 1920 × 1080 | 90 | 30.00 / 34 ms | 15 / 30 / 45 | 75/90 | PASS · 33.3% |
| `a9bca9` | 1920 × 1080 | 56 | 25.00 / 40 ms | 0 / 17 / 39 | 56/56 | PASS · 30.4% |
| `e12d89` | 474 × 850 | 100 | 29.99 / 34 ms | 0 / 13 / 87 | 100/100 | FAIL · 13.0% |

There were **509/605 frames with at least one usable hand** and **331 frames with two detected hands**. The historical rule required exactly one hand over the whole clip and at least 25% usable coverage. The current role-aware check instead needs a reviewed signing interval and explicit active-hand bindings for each take. A resting or supporting hand can be visible while the active hand goes undetected. Any-hand coverage cannot establish the annotated hand's coverage. [Earlier HELLO and A findings](DATASET_QUALITY_REVIEW.md)

**Dynamic active-hand identification, annotation consistency and formal quality status · PENDING.** No human rehearsal HELLO take was found. The licensed controls have no approved sidecars in the reviewed records, so the active-frame ratio, cue gaps and annotation disputes are **NOT AVAILABLE**. The current proposed dynamic target is at least 90% valid active-hand frames and no uncovered distinguishing gap over 150 ms. [HELLO review procedure](ISL_ANNOTATION_GUIDE.md#hello--active-hand-review-procedure)

## Consent, review and disposition

| Record | Status |
| --- | --- |
| Practice clip · proposed ID `S` | **PENDING overall.** Technical frame check passed. Signer, session, take and hash linkage are absent from the ledgers. |
| Pseudonymous signer and consent | **PENDING.** The operator identified themself as the signer in conversation. The files checked contained no evidence-backed signer ID, verification record or consent reference. Private consent paperwork was outside the audit. |
| Digit `1` reviewer decision | **PENDING in records.** The operator reported confirmation of digit `1`. The available artifacts contained no reviewer reference, decision date, exact approved variant or evidence linking the decision to this take and frame. |
| Disagreements | **NOT AVAILABLE.** No review or adjudication record was found. |
| Licensed controls | Technical PASS or FAIL as listed above. Their approved human labels, signer links and benchmark admission remain **PENDING**. |

## Issues and corrections

| Category | Finding and impact | Correction |
| --- | --- | --- |
| Critical blockers | Empty rehearsal ledgers and missing consent evidence keep the clip outside the registered pilot and prevent the end-to-end helper check. | Have the coordinator verify and enroll each signer, document the permitted uses, and record opaque references. Use a fresh take if enrollment or consent at the original recording time cannot be supported. |
| Critical blockers | Only one practice take is available. Repeatability across signers and sittings and the HELLO review workflow are unverified. | Run the planned rehearsal with 2–3 consenting signers and two separate sittings each. Start with digit `1`, one approved two-hand static sign and HELLO before scaling. |
| Data quality issues | The practice clip has a 160 ms initial PTS step and carries an audio stream. The long first frame provides less temporal detail at startup. Audio requires a matching permission scope. | Keep neutral lead-in, check the first save from each setup, and disable the microphone when audio is unnecessary. Record actual resolution, cadence and mirroring. |
| Annotation issues | No recorded reviewer sign-off or selected static frame. No HELLO interval, hand roles, masks or track bindings were available. | Have the reviewer log the exact variant and representative frame for static takes. Annotate HELLO in actual PTS, bind the active hand to the replay and log reviewer disagreements with a new revision. |
| Tracking issues | All 47 practice frames without detection fall near the clip edges in time. One licensed A photo missed a required hand. Licensed HELLO clips often show two detections. | Review the beginning and end and inspect the selected pose. Keep both wrists and fingertips visible for the two-hand form. Confirm the identity of each active track for HELLO. Retain the current detector settings. |
| Documentation issues | Proposed `S` is absent from the ledger and differs from the existing filename stem. `S` also denotes static mode in the helper. Two static-frame suggestions use different heuristics. | Give each new original a pseudonymous filename that matches its recorded `sample_id`. Record the actual reviewed frame and timestamp separately from any proposed frame. Keep the replay and decision with the take. |
| Improvements for the next recording session | Capture and review responsibilities and the first-file check have yet to be exercised together on a registered take. | Log the operator, actual camera setup and dates, review the first saved file in each sitting, keep source bytes, and verify the recorded digest against the backup. |

## Readiness and exact next actions

1. **Enroll before recording.** Have the coordinator privately verify each signer and record consent for capture, storage, landmark extraction and review, with audio scope where relevant. Put only the pseudonymous ID and references in `signers.csv`. If dated enrollment and permission for the existing clip are unavailable, keep it as practice and use a fresh recording for the formal pilot.
2. **Record reviewer decisions.** Have the Deaf ISL reviewer confirm the exact digit `1` prompt and log the variant, prompt revision and review reference. Use the same process for one two-hand static sign and HELLO. For the existing clip, frame 79 at 2,768 ms is the reproduced candidate to show the reviewer.
3. **Register and validate the first take.** Fill `sessions.csv` with actual capture metadata. Save the original under its registered `sample_id` filename stem and add its checksum and links to `takes.csv`. From PowerShell, start the existing helper with the commands below. Enter the rehearsal folder, registered sample ID and mode `S`. Enter the reviewer-selected frame and expected hand count `1` for digit `1`. A fresh recording needs its own frame index.

   ```powershell
   Set-Location -LiteralPath 'C:\Users\morev\HandSign'
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_pilot_rehearsal.ps1
   ```

4. **Finish the small rehearsal.** Record across the planned signers and sessions, use mode `D` and a reviewed sidecar for HELLO, log technical failures and annotation disagreements, and check original and backup hashes. Save the formal results before reviewing readiness again. [Recording checklist](HUMAN_REHEARSAL_CHECKLIST.md) · [Two-session schedule](PILOT_RECORDING_SCHEDULE.md)

**Phase 5.2.5 · pending for full collection.** The roadmap inspected did not define a separate scope for Phase 5.2.5. This decision uses the documented rehearsal and collection prerequisites. Complete and review the registered rehearsal before scaling. **Phase 5.3 remains gated** on the reviewed dataset, required verified signer and take coverage, and a frozen signer-disjoint split. [Collection tracker](DATASET_COLLECTION_TRACKER.md#readiness-checklist)

## Verification

The full test suite passed **116 tests** using `.venv`. The original recording hash matched the previous practice inspection, and the 32 raw media hashes and 78-file public pilot inventory matched. The audit ran against existing artifacts and wrote this review and the status update.

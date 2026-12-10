# HandSign project status

## Word recognition MVP

- Added Word Mode alongside Alphabet Mode, a shared webcam collection workflow, and separate session-based word fitting and evaluation. Word Mode displays complete accepted words and adds them to the editable draft.
- Added selective public video import, timestamped landmark caches, and a side-by-side review window with trim and accept/reject controls. The local INCLUDE and Amrita import has 183 source entries, 176 distinct videos, and 107 encodable landmark sequences.
- Fitted a separate temporal model from the same four public word labels. It recovered 63 of the 69 previously withheld sequences. On the identical clips, isolated recognition rose from 7/19 to 11/19 and live boundary replay rose from 3/19 to 6/19. Both models withheld all 10 unknown controls in both protocols.
- Added a prioritized queue for the 69 clips and exposed encoder reasons while marking review bounds. Human form and angle review and webcam performance remain pending. All 367 regression tests passed. [Paired evaluation](reports/word_dataset_findings.md#temporal-candidate) · [Review and launch commands](README.md#train-word-mode-from-public-isl-videos)

## Editable text and offline speech

- Live Recognition appends accepted letters to an editable draft with spacing, Backspace, punctuation and Clear Text controls. Each accepted event is applied once. Two separately accepted signs can form double letters.
- Speak and Stop Speech use the installed Windows speech engine through Qt. Playback runs while Live Recognition and text editing remain available. [Demo instructions](README.md#compose-words-and-speak)

## Dynamic J and Z MVP

- Live Recognition can load a separate J/Z template model alongside the existing static classifiers. One MediaPipe detector feeds both paths. The motion recognizer uses timestamped wrist and fingertip trajectories, waits for the visible end of a movement, and adds one accepted letter to the existing sequence.
- The webcam recorder saves reviewed landmark takes by signer and session. Training fits templates from training sessions, chooses the distance limit on validation sessions and measures held-out test sessions separately.
- ISLAN contains six publisher-labeled clips per letter. Eleven passed the earlier landmark audit, and playback of their saved landmarks yielded exactly one completed motion window in three J clips and four Z clips. All still need ISL form review. The first webcam model and real J/Z metrics need confirmed local recordings. [Collection and demo commands](README.md#record-and-recognize-j-and-z)
- All 340 tests passed. Both saved static models matched their verified artifact hashes and reproduced their cached validation results.

## Live alphabet integration · 7 December 2026

- Live Recognition loads the eight-class and RealSign A–Z forests independently and reuses one landmark detection and one 282-feature vector for both. A shape-checked eight-class vote takes priority for A, B, and D. An alphabet vote for a shared letter must pass the same shape and hand-count checks. [Live recognition instructions](README.md#live-recognition)
- **All signs** withholds simultaneous letter and number candidates. **Letters only** and **Numbers only** resolve the context for poses such as V and 2. The alphabet raw score floor is 0.65, with 0.55 for Y based on cached validation examples. The current gesture and sequence mark J and Z as provisional still-image predictions.
- Cached-landmark checks retained all 134 original eight-class examples and found a matching prediction for each letter in Letters only. Both model directories and the recorded dataset inputs matched their checksums. The desktop opened and closed offscreen. All 275 automated tests passed. Webcam performance still needs measurement.

## Offline RealSign A–Z baseline · 7 December 2026

- Trained a separate 96-tree Random Forest on 15,563 usable training rows with 282 features. The best validation macro F1 came from the candidate with no depth cap. The original training and validation cache checksums matched after the run. `python -m recognition train-alphabet` fits and evaluates this model, using a new output directory for each run.
- Validation accuracy was **92.00%** on 2,162 usable images. Held-out test accuracy was **95.32%** on 4,593 usable images, with macro F1 of **95.37%**. Accuracy across all 5,159 test images was **84.86%**, including 566 images with no detected hand. [Per-letter metrics and confusion matrices](model/trained/static_alphabet_v1/evaluation.json)
- This offline model measures agreement with RealSign publisher labels. Signer independence and cross-partition near-duplicate overlap are unverified. J and Z are provisional still-image classes. The forest produces uncalibrated scores for A–Z. [Model metadata and provenance](model/trained/static_alphabet_v1/metadata.json)
- Both models loaded independently, and all three eight-class artifact checksums matched. The eight-class model remains active in the application. The full suite passed **252 tests**.

## Static alphabet expansion · Capture ready, model pending · 6 December 2026

- Verified 70 unpadded Multimodal ISL v2 RGB photos from the publisher manifest and archive member checks. A visual review against the ISLRTC chart found unresolved form differences in C (publisher photos curl the thumb and index with the remaining fingers folded) and E (publisher photos place a second index against the side of an open handshape). F and G have plausible corresponding shapes. The publisher files lack per-image signer IDs and include visually similar capture runs. [Publisher release and license](https://data.mendeley.com/datasets/2tj6c7pzfk/2) · [ISLRTC chart](https://cdnbbsr.s3waas.gov.in/s3f7e2b2b75b04175610e5a00c1e221ebb/uploads/2025/06/202506021220778202.pdf)
- The existing landmark and feature pipeline returned usable geometry with the expected hand count on 19/19 C (one hand), 17/20 E (two), 14/14 F (two) and 14/17 G (two) photos. All 70 candidate SHA-256 checks matched. The raw candidate manifest's C hand-count assumption is two. The collector uses one for C. These counts describe technical candidates. The mixed-sign rehearsal clip includes one plausible C hold around 9–10 seconds. It has no confirmed frame annotation or training intake record. No local E, F or G takes were located.
- Added `dataset capture-static` and `dataset prepare-webcam` for operator-confirmed, lossless webcam stills. Each take links its pseudonymous signer, session and consent reference to the original PNG digest. Preparation reuses the existing MediaPipe detector, features, duplicate checks and splitter. Live Validation now uses a general out-of-vocabulary control, with ISL O as an example. [Collection commands](README.md#collect-static-webcam-examples)
- The existing eight-class model is still active. Its historical grouped photo evaluation was 134/134 correct, with no per-image signer IDs. A new accuracy comparison needs reviewed C/E/F/G takes, split coverage by signer together with near-duplicate grouping, and fresh controls. G needs near-miss fist controls because stacked fists are its target configuration. C is a collection target. No twelve-class training or deployment took place.
- All 238 automated tests passed. Camera index 0 provided a 640 × 480 frame in a preview open/exit check. Temporary F and G publisher images passed the real detector and importer in a disposable technical check. Recorded analysis returned the expected events for digit 1, D and one B take. A second B take returned no stable event. All 297 files in the original eight-class model, raw data, processed data and rehearsal media inventory matched their hashes. A human collection session is pending.

## Active roadmap · Solo development

Build an offline static recognizer first, then add motion recognition and connect both to the existing webcam preview. The owner handles capture, consent and annotations. Use stable pseudonymous participant IDs and a private note of what each participant agreed to, including use of derived landmarks and model training when planned. Record provisional labels and annotation provenance as owner-reviewed. External ISL review can improve future accuracy claims. The phase entries below record the earlier workflow and its results.

### Starting data and vocabulary

- **Static prototypes** · The original one-hand digit model covers `1` and `2`. The expanded offline model covers digits `1`–`5` and two-hand letters `A`, `B` and `D`. Use neutral and out-of-vocabulary webcam takes to measure false acceptances. [Vocabulary notes](ISL_ANNOTATION_GUIDE.md#vocabulary-review-register)
- **Local recordings** · Replayed seven videos, including six clips from two owner-identified participant groups and one earlier practice clip. Both newer digit `1` clips have usable frames, at zero-based indices 88 and 55. One `B` clip has a usable two-hand frame at index 84 and the other has zero qualifying frames. There are no local digit `2` takes. The practice clip has a usable one-hand frame at index 79, and its relationship to the two participant groups is unconfirmed. The private intake draft records the six labels and groups. Registration CSVs are header-only. The two local HELLO clips have any-hand evidence on 38/100 and 115/156 frames. Their active-hand coverage awaits owner annotation.
- **Licensed controls** · All 32 raw source hashes match. The existing exports contain 23 static photos, including three each for digits `1` and `2`, and five historically accepted HELLO clips. All 32 raw samples lack confirmed signer IDs. The current split manifest has zero train, validation and test assignments. Use the controls to check the import and feature workflow. Keep them out of the initial local signer evaluation. [Dataset sources and export format](DATASET_PREPROCESSING.md)
- **Code** · Camera capture, MediaPipe tracking, Phase 4 features, offline import, replay and grouped split logic are implemented. The static classifier can now validate owner-selected frames from webcam recordings. Live recognition and text display remain future work. The training dataset exporter still selects a usable frame near each clip’s midpoint.

### External digit dataset · 5 December 2026

- Acquired and extracted features for **15 digit `1`** and **16 digit `2`** original RGB photos from Multimodal ISL v2 under CC BY 4.0. The commands `dataset acquire-digits` and `dataset prepare-digits` use the existing archive and feature pipeline. Originals are under `dataset/raw/static-digits/` and features, provenance and rejection reports are under `dataset/processed/static_digits/`. [Acquisition and quality report](ONLINE_DATASET_ACQUISITION_REPORT.md)
- No eligible digit videos were verified in INCLUDE or Amrita SLR. FDMSE-ISL media requires approved institutional research access. The photo dataset has no per-file signer IDs and all evaluation splits are empty. Use it for development and keep the local webcam evaluation separate.
- All 118 tests passed at acquisition. All 31 raw source hashes matched, regeneration reproduced 39 output files byte for byte, and the original 78-file pilot inventory matched.

### Static digit baseline · 5 December 2026

- Trained a 64-tree Random Forest on 31 photos using 136 existing one-hand shape and orientation values. Saved a checksum-validated JSON model, feature metadata and evaluation under `model/trained/static_digits/`. The offline `recognition` CLI supports `train`, `evaluate` and `predict`. A separate rebuild reproduced all three model artifacts byte for byte.
- Three-fold evaluation kept all 17 near-duplicate pairs in 18 connected groups and scored 31/31 out-of-fold predictions, with macro F1 of 1.00. All signer IDs are unknown. The result is exploratory and webcam performance remains unmeasured. No camera or feature extraction code changed. [Static model report](STATIC_MODEL_REPORT.md)
- All 130 automated tests passed. The raw photos, feature CSV, and provenance manifests matched their pre-training hashes.

### Multi-class static recognition · 5 December 2026

- Verified 139 unpadded CC BY 4.0 RGB photos from Multimodal ISL v2. The existing pipeline accepted 134 and rejected five for detecting one hand where two were expected. The expanded raw and processed data are under `dataset/raw/static-signs/` and `dataset/processed/static_signs/`.
- Trained a configurable one- and two-hand Random Forest and saved its JSON forest, metadata and evaluation under `model/trained/static_signs/`. The three grouped folds classified 134/134 held-out photos, with macro F1 of 1.00. All signer IDs are unavailable, and signer-disjoint webcam evaluation and language accuracy remain unverified.
- All 140 automated tests passed. Verified saved-model prediction for all eight labels, the legacy digit command and the unchanged legacy dataset and model inventories. [Class inventory, architecture and commands](MULTICLASS_RECOGNITION_REPORT.md)

### Offline webcam frame validation · 5 December 2026

- The frame picker previews recordings with playback, pause, zero-based frame steps and presentation timestamps. Enter evaluates the displayed full-resolution frame with the existing MediaPipe detector, feature extractor and eight-class model. The window shows the filename label, raw prediction, probabilities, hand count and match. On neutral clips, any known-sign output is recorded as a false positive. An invalid frame or failed feature extraction is recorded separately.
- Each launch writes a separate `data/results/webcam_validation/<run>/validation.json`. The report saves at most one selected frame per recording, retains media hashes and timestamp provenance, and groups outcomes by participant. Seven videos were found in the rehearsal media folder. Four older digit `1` and `B` clips were mapped using their checksums and the owner’s existing intake labels and draft participant IDs. Two `HELLO` clips and one unassigned practice clip are preview-only. No digit `2` or neutral clip was present.
- All 150 automated tests passed. The native window opened, stepped backward and saved a temporary two-hand `B` match at frame 84. Individual diagnostic checks matched both digit `1` clips and found zero hands in the inspected frame from the other `B` clip. The webcam owner still needs to select the validation frames. All seven originals and the three saved model files matched their pre-check hashes.

From the project directory in PowerShell, run:

~~~powershell
.\.venv\Scripts\python.exe -B -m recognition.webcam_validation --input 'C:\Users\morev\HandSign-Rehearsal\media' --legacy-map .\data\webcam_validation_legacy.json
~~~

Use Space to play or pause, Left and Right to step, Enter to save the displayed frame, P and N to change videos, and Esc to exit. The terminal prints the report path when the window opens. Add digit `2` and neutral takes for both participants using filenames such as `P1_digit2_01.mp4` and `P2_neutral_01.mp4`, and select one frame from each usable recording before drawing webcam performance conclusions.

### From dataset to working app

1. **Expand static evaluation.** Measure the frozen photo model on fresh webcam takes first. For a webcam-trained experiment, keep all frames, sessions and derivatives of a signer together, group duplicate recordings, and exclude unresolved overlap. With at least six independent groups and class coverage in each partition, reuse the existing grouped train, validation and test splitter. Freeze the split before training, set rejection thresholds on validation data, and evaluate the untouched test set. Report macro F1, per-class errors and false acceptances on unknown poses.
2. **Build the dynamic baseline.** Annotate each retained HELLO with its actual signing interval, hand roles, track bindings and any unreliable spans. Use the current timestamp and binding checks on owner annotations. Add one distinguishable motion class and neutral motion, then use signer-grouped splits with timestamped features and masks. Start with a simple pooled-motion classifier. Try the planned masked GRU once the dataset supports a comparison. [Dynamic feature and evaluation design](DATASET_STRATEGY.md#recommended-architectures-for-the-next-phase)
3. **Integrate, display and improve.** Use a shared prediction interface for static and dynamic recognition. Route stable holds and completed motions, abstain when evidence is weak, and avoid repeating the same sustained sign. Hook the pipeline into the existing webcam preview and show the recognized label or short text before building a separate overlay. Measure webcam FPS, latency, missed signs and false activations before optimizing.

**Verification on 4 December 2026.** All 116 existing tests passed. No model was trained during this audit. A prototype result measures consistency against provisional labels. Claims about ISL accuracy or generalization need suitable language review and stronger held-out data.

## Phase 1 · Project initialization complete

- Established the package layout and documented module responsibilities.
- Added central startup settings, console logging, and an application entry point.
- Documented Windows setup and the planned dependencies.
- Added Git ignore rules for local environments, Python and VS Code files, datasets, and trained models.

### Verification

- Confirmed all 31 scaffold files exist and all 22 Python modules and packages import from the project.
- Ran `main.py` from the project root and from a different working directory using the Windows x64 Python 3.12 virtual environment.
- Parsed all eight requirements and resolved compatible Windows wheels with a pip dry run.
- Checked `.gitignore` against generated files and the tracked directory markers.

## Phase 2 · Camera and video processing complete

- Implemented OpenCV webcam capture with a configurable camera index and requested resolution. The defaults are camera 0 at 640 × 480.
- Added a native OpenCV preview that validates each frame and displays its actual resolution and measured FPS.
- Added cleanup on Esc, window close, and errors. The preview retries transient read failures and exits with an error after 20 consecutive unusable reads.
- Installed the camera and test dependencies into the existing `.venv` using the bounds in `requirements.txt`.

### Verification

- Passed all 17 pytest cases in `.venv`, covering capture lifecycle, startup and read failures, frame validation, FPS, preview exit, and cleanup.
- Verified Phase 2 imports and passed `pip check` in `.venv`. The CLI displayed help and rejected an invalid resolution.
- Outside the sandbox, the default webcam captured 60 valid frames at 640 × 480 and about 28.8 FPS. The camera reopened and returned a valid frame after release.
- The native OpenCV preview displayed 30 live frames at the requested 1280 × 720 and reported 29.9 FPS. A scripted Esc result closed the window cleanly.
- Access conflicts and disconnects were exercised with simulated failures. The physical camera check used the built-in webcam. Manual testing instructions are in [README.md](README.md).

## Phase 3 · Hand detection and tracking complete

- Integrated MediaPipe Hand Landmarker in CPU video mode with configurable palm detection, hand presence, and tracking thresholds. The preview displays up to two hands, including landmarks, connections, handedness confidence, session IDs, FPS, and visible hand count.
- Added reusable landmark observations with IDs 0–20, MediaPipe image-normalized coordinates, and a wrist-centered pose normalization method. Track IDs use palm proximity and handedness and can survive a brief loss of up to 400 ms when the hand returns near its previous position.
- Installed MediaPipe 1.2.3 and its required dependencies into the Python 3.12.16 environment. OpenCV 4.14.0.94 and NumPy 2.5.5 were reused. The model is Google's Hand Landmarker float16 version 1 bundle. [Model download and checksum](model/assets/README.md)
- The default entry point now opens the tracking preview. Use `--camera-only` for the Phase 2 preview. Both modes use the same capture and cleanup code.

### Files

- Added `hand_tracking/tracking.py`, `hand_tracking/visualization.py`, `video_processing/frames.py`, `model/assets/README.md`, and `tests/test_hand_tracking.py`. The downloaded model is stored locally at `model/assets/hand_landmarker.task`.
- Updated `hand_tracking/detector.py`, `hand_tracking/landmarks.py`, `video_processing/processor.py`, `main.py`, `config/settings.py`, `tests/test_video_processing.py`, `.gitignore`, `README.md`, and `PROJECT_STATUS.md`.

### Verification and performance

- Passed all 30 automated tests in `.venv`, including the 17 existing tests. Package imports, `pip check`, the model checksum, and camera-only preview dispatch also passed.
- The official Google single- and two-hand samples returned the expected handedness and 21 finite landmarks per detected hand. Moving single- and mixed-handed fixture sequences kept the same IDs on all 60 measured frames per case at both 640 × 480 and 1280 × 720.
- On 720p fixture sequences, median CPU detection time was 21.95 ms for one moving hand and 18.49 ms for two. Median drawing time was 0.55 ms and 0.92 ms, respectively.
- The live 720p preview processed 578 frames at 23.08 FPS. Detector median latency was 19.36 ms and the 95th percentile was 21.87 ms. Both hands had the expected labels and kept the same two IDs on 147 of 151 sampled frames in the two-hand interval as their landmarks moved. The camera reopened after the scripted Esc shutdown.
- A single right hand was detected during the first run. In the isolated left-hand follow-up, all 294 sampled frames showed one hand labeled Left with the same ID. The left wrist moved across 11.2% of the image width. Shutdown and camera reopening passed again.

### Manual checks and limitations

- The README describes checking the empty view, left and right hands, two moving hands, brief occlusion, and Esc shutdown on a local camera. [Manual test instructions](README.md#testing)
- Occlusion, close crossings, or fast out-of-frame motion can change IDs. Handedness can fluctuate at difficult angles or during partial visibility. The label percentage is the model's handedness score.

## Phase 4 · Hand feature extraction and analysis complete

- Reused Phase 3's validated 21-point, wrist-centered pose, which corrects for frame aspect ratio and scales by the farthest wrist-to-landmark distance. Each result retains its source observation and original image coordinates.
- Extracted two interior angles per digit in thumb-to-little order. Thumb angles use MCP and IP joints. The remaining fingers use PIP and DIP joints. The extractor also measures thumb-to-tip, adjacent-tip, wrist-to-tip, and consecutive joint distances. A finger is estimated to be extended when both angles are at least 155° and its direct reach is at least 90% of the segment path length. A finger is estimated to be folded when either angle is at most 115° and reach is at most 80%. Other defined measurements are partially bent.
- Derived orthonormal palm axes, image-plane roll, palm-local finger directions, and the image-normalized palm center. With two hands, the extractor reports the center offset, corresponding tip distances, angle between palm normals, and whether the hands are approaching, separating, or stable.
- Used timestamp differences to compute image-plane displacement, velocity, direction, and changes in finger angles and palm rotation. History retains one previous sample per tracked ID, up to two IDs, plus the last pair. Motion can resume after a short gap of up to 400 ms for the same ID. Stale history and changes in aspect ratio start a new baseline. Duplicate and out-of-order timestamps return geometry and preserve the last usable sample.

### Feature API and preview

- `hand_features.FeatureExtractor.extract()` takes tracked hands, frame dimensions, and the frame timestamp in milliseconds. Its immutable `FrameFeatures` contains zero to two `HandFeatures` records sorted by track ID, plus an optional `TwoHandFeatures` record. Each hand record includes the source, timestamp, pose, fingers, distances, orientation, position, and optional motion.
- In-hand distances use the normalized hand scale. Cross-hand distances and motion use frame-width units in the shared image plane. Velocities and separation rates use those units per second. All angles use degrees.
- Use `--debug-features` for a compact row per visible hand. It shows each digit's geometric state, selected PIP angles, ID, handedness, and screen-space movement direction. The existing status line shows the hand count and FPS. The regular tracking preview does not run the extractor. [Feature usage](README.md#feature-debugging)
- Added `hand_features/__init__.py`, `hand_features/models.py`, `hand_features/geometry.py`, `hand_features/extractor.py`, `hand_features/visualization.py`, and `tests/test_hand_features.py`. Updated `main.py`, `README.md`, and `PROJECT_STATUS.md`.
- The feature API uses the Python standard library. The optional preview uses existing OpenCV and NumPy, and MediaPipe 1.2.3 remains the landmark source.

### Verification and performance

- Passed all 50 automated tests, including all 30 existing tests. The new tests cover normalization, known angles and distances, rotated finger states, palm orientation, single- and two-hand data, timestamp-based movement, absent and degenerate data, ID changes, and preview integration.
- The live 720p debug preview rendered 342 frames at 28.36 FPS. It saw no hands on 131 frames, one hand on 2, and two hands on 209. It produced 208 pair motion updates and median extraction took 0.194 ms across all frame counts. The webcam reopened at 640 × 480 and returned a frame after a scripted Esc.
- In a separate 720p replay through the installed MediaPipe model, 90 measured frames per case yielded the following timings. Debug drawing is the added text overlay and excludes the existing landmark visualization.

| Replay case | Median detection | Median extraction | 95th percentile extraction | Median debug drawing |
| --- | ---: | ---: | ---: | ---: |
| One-hand fixture | 20.185 ms | 0.119 ms | 0.195 ms | 0.488 ms |
| Two-hand fixture | 18.252 ms | 0.212 ms | 0.290 ms | 0.904 ms |

- The two-hand replay reported 41 approaching and 49 separating frames with the same two IDs. MediaPipe briefly returned an extra observation on 4 of the 90 single-hand fixture frames. The feature layer consumes the detections it receives.

### Known limitations

- Finger states are geometric estimates. The fixed angle and reach thresholds may assign different states near a boundary, and short or zero-length segments can leave individual features unavailable.
- MediaPipe z is wrist-relative and estimated. It contributes to in-hand geometry, while cross-hand separation and absolute movement are modeled in the shared image plane. Palm normal direction follows landmark order and can change with handedness and mirroring.
- Motion averages the change over the measured interval and can reflect jitter from the tracker or camera. Occlusion, rapid movement, or an ID change can interrupt continuity. The calculations describe landmarks and motion for future recognition work.

## Phase 5.1 · ISL dataset research and preparation plan complete

- Verified publisher records and licensing for Amrita SLR v1, INCLUDE, and Multimodal ISL v2. Confirmed the Amrita archive endpoint responds, the INCLUDE open release lists 4,292 clips, and the Multimodal manifest identifies padded duplicates. The metadata reviewed so far does not establish a signer-disjoint evaluation for the proposed starter vocabulary.
- Selected ISL digits 1–5 and two-handed A, B, and D for a static pilot. Proposed HELLO and WASH-HANDS as dynamic prompts pending review of their exact forms with Deaf ISL signers.
- Recommended Amrita SLR v1 for external dynamic preprocessing, Multimodal ISL v2 RGB photos for static preprocessing checks, and consented multi-signer webcam collection for the primary evaluation.
- Specified sample manifests, an offline interface for Phase 4 feature records, variable-length sequences and masks, signer and duplicate grouping, and unknown-sign evaluation. Proposed a Random Forest for static features and a compact masked GRU for dynamic clips in the training phase.
- Phase deliverables are the dataset strategy and this status update. Research used publisher metadata and a public manifest. [ISL dataset strategy](DATASET_STRATEGY.md)

## Phase 5.2 · Preprocessing pilot verified, dataset review open

- Acquired 24 original RGB photos from Multimodal ISL v2 and four HELLO clips each from Amrita SLR v1 and INCLUDE. Original member bytes, publisher metadata, licenses, and acquisition checks are stored under `dataset/raw/`.
- Implemented an offline BGR importer using PyAV 17.1.0 for presentation timestamps. Reused MediaPipe 1.2.3 and Phase 4 features to export static CSV, variable-length dynamic NPZ with masks, landmark JSONL, and validation and split manifests.
- Processed 32 files across nine classes. Accepted 23 static samples and five dynamic clips. Rejected one static A photo for unreliable hand count and three HELLO clips for low usable coverage. The eight clips yielded 605 frames, with 178 usable under the pilot rule. [Validation data](dataset/processed/phase-5-2-pilot/reports/validation.json)
- Verified all 32 raw digests, reloaded the exports, and passed all 60 automated tests. The public pilot has zero verified signer IDs, so all accepted samples are unassigned. No matching WASH-HANDS take was verified for this pilot.
- Phase 5.3 remains pending a review of the quality reports, source variants, and signer coverage. [Acquisition, formats, and review notes](DATASET_PREPROCESSING.md)

## Phase 5.2.1 · Dataset quality review complete, Phase 5.3 gated

- Replayed all 605 HELLO frames at the existing confidence thresholds. Of 427 unusable frames, 331 had two detections and failed the exact-one-hand rule. Representative frames show that a resting hand commonly contributed the second detection, and sometimes was the only hand detected during the sign.
- Reproduced one detection on the rejected A in both MediaPipe modes. In-memory padding and mirroring each recovered two detections. Keep the rejection and collect a retake with room around both wrists.
- Verified a WASH-HANDS dictionary reference. Matching training media and signer provenance remain open. Established per-class collection and hand-quality floors and a signer-disjoint release gate.
- Preserved the raw data, licenses, and Phase 5.2 exports. All 32 raw digests matched, the 78-file before/after inventory matched, and all 60 tests passed. [Dataset quality review](DATASET_QUALITY_REVIEW.md)

## Phase 5.2.2 · Signer collection and annotation preparation complete

- Prepared a capture checklist, signer and consent workflow, and linked session and take ledgers for human recording. [Signer data collection protocol](SIGNER_DATA_COLLECTION_PROTOCOL.md)
- Designed a versioned annotation sidecar for the exact sign interval, active and resting hands, uncertain or unreliable observations, track bindings, and reviewer decisions. WASH-HANDS is the preferred second dynamic label, with the dictionary-listed THANK-YOU as a fallback candidate. Exact variants and eligible recordings still require confirmation. [ISL annotation guide](ISL_ANNOTATION_GUIDE.md)
- Set up per-class counters, two-session minimums, and signer-disjoint partition targets. The benchmark ledger starts at zero verified signers and zero usable takes. Phase 5.3 remains gated on human review and eligible collection. [Dataset collection tracker](DATASET_COLLECTION_TRACKER.md)
- The preparation is documentation only. All 60 existing tests passed, all 32 raw media hashes matched, and the 78-file raw and pilot-export inventory matched the Phase 5.2.1 snapshot.

## Phase 5.2.3 · Pilot tooling verified, human rehearsal pending

- Added the `dataset.pilot` commands for pseudonymous ledger linkage, SHA-256-bound media replay, static frame checks, and dynamic annotation validation. An external recorder supplies original takes with source timestamps. [Pilot workflow and results template](PILOT_VALIDATION_REPORT.md)
- The dynamic checker counts only bound, reliable active hands inside the signing interval. It allows an extra resting-hand detection and reports active-hand frame coverage and uncovered time through distinguishing cues. Automated tests cover resting-hand-only detections, invalid timestamps, metadata conflicts, quality masks and review provenance.
- Replayed 24 licensed photos and all 605 video frames through the existing detector and feature extractor. All 98 tests passed. All 32 raw media hashes and the 78-file raw and Phase 5.2 export inventory matched.
- A rehearsal with 2–3 consenting, verified signers must confirm capture, timestamp alignment and real active-hand coverage. Deaf ISL reviewers must approve exact prompts and audit difficult annotation decisions. Phase 5.3 remains gated on reviewed quality, eligible collection and a frozen signer-disjoint split.

### Human rehearsal preparation · 4 December 2026

- Prepared the operator checklist, exact preview and validation commands, and a two-sitting technical schedule. It covers 1–5, A, B, D and HELLO, with 20 planned recordings per signer when all prompts are cleared. [Rehearsal checklist](HUMAN_REHEARSAL_CHECKLIST.md) · [Recording schedule](PILOT_RECORDING_SCHEDULE.md)
- Rechecked the installed environment, model, command entry points and static/video replay with licensed media. All 98 tests passed. All 32 raw hashes and the 78-file inventory still matched. The current command session could not open camera index 0 or confirm a Windows Camera installation, so the chosen recorder and actual saved output still need operator preflight. [Readiness audit and evaluation](PILOT_VALIDATION_REPORT.md#rehearsal-readiness-audit)
- Human enrollment, prompt approvals, capture and adjudication are pending. Rehearsal results are tracked separately from the benchmark. Phase 5.3 remains gated.
- Added an interactive PowerShell helper for registered recordings. It checks the folder, ledger, original extension and digest, writes a fresh replay, and guides static frame selection or HELLO sidecar validation. The operator reports a working webcam preview. Human recordings and review are still pending. [Helper instructions](HUMAN_REHEARSAL_CHECKLIST.md#run-the-helper)
- Added `dataset.pilot inspect` for local practice clips and licensed pilot samples. It reports hand counts, timestamps, and a static-frame suggestion. Verified it on a local rehearsal clip and CC BY 4.0 digit, letter, and HELLO controls. The benchmark admission requirements still apply. [Sample inspection commands](PILOT_VALIDATION_REPORT.md#inspect-a-practice-or-licensed-sample)

## Phase 5.2.4 · Available evidence reviewed, formal pilot review pending

- Reviewed the one available practice clip for digit `1` and all 32 licensed Phase 5.2 controls. Confirmed frame 79 at 2,768 ms passed the one-hand technical check, with 174/221 usable one-hand frames across the clip. The licensed controls reproduced the historical results. All 116 tests passed, and the original media and pilot exports matched their recorded hashes. [Pilot results review](PILOT_RESULTS_REVIEW.md)
- The rehearsal has no ledger records, saved formal replays, reviewer sign-off records or HELLO sidecars. Registered recordings and review across multiple signers and sessions remain pending. Full collection and Phase 5.3 remain gated.

## Later development

- The long-term vision covers shared video input, desktop and Android clients, sign-to-text, text-to-audio, and voice-to-sign. [Future vision and architecture](FUTURE_VISION.md)
- Continuous translation, the desktop overlay, and additional model frameworks follow the first working webcam recognition pipeline.

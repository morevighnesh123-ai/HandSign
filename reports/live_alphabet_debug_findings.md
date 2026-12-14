# Live alphabet recognition findings

10 December 2026

## Webcam evidence

The archived `live-webcam-phase10.log` predates the live routing and hold-recovery commit `b48fd42`. It contains an All signs session with 1,050 no-hand frames and zero recognitions, and a Letters only session with 26,397 frames. All 17,116 Letters only frames with a detected hand reached the alphabet model with 282 features. The capture's other 9,281 frames had no detected hand. The log contains two labeled F trials and one labeled K trial. The rest of the stream has no recorded intended gesture.

The K trial produced 126 alphabet votes from 193 frames. The model ranked J first on 99 frames, E on 26 and K on one. The K vote had a raw score of 0.168 and a top-two margin of 0.0024, below the existing 0.12 margin requirement. Two E votes passed frame checks and neither stabilized. There was no K event. The principal observed K failure was raw classifier confusion, before stabilization or display. Of the two F trials, one accepted F and the other ranked X first on 132 of 136 model votes and accepted nothing. Trial boundaries include time spent getting into and out of the pose, so the no-hand counts describe whole trials.

## Feature parity and reflection

RealSign preprocessing uses the Hand Landmarker in `IMAGE` mode, then `FeatureExtractor` and `frame_features(..., (1, 2))` to build a 282-column vector. Live recognition uses `VIDEO` tracking with the same landmarker asset and the same static geometry encoder. Static columns leave out time-based motion data. The stored extractor identity matches the current code, asset and dependency versions for all three caches, and both live classifiers accept the same feature schema. A detector-mode comparison on matched webcam frames remains pending. [Training extraction](../recognition/alphabet_data.py#L160) · [Live classifier](../recognition/live_models.py#L48)

The app feeds the webcam frame to the detector in the camera's delivered orientation. Both paths sort two-hand input by image-space palm x, then y, with a geometry tiebreaker. The first slot gets the sole visible hand in one-hand frames. Anatomical handedness and transient tracking IDs do not select the model slots. The actual webcam orientation relative to publisher captures remains unverified. Fixed anatomical slots would change the feature contract used by the existing models. [Shared encoder](../recognition/static_features.py#L75) · [MajorProject feature slots](https://github.com/avishkar-004/MajorProject/blob/main/src/features.py#L28)

Reflecting cached validation geometry horizontally and recomputing image slot order changed the top vote on 1,130 of 2,162 usable rows. Correct top votes went from 1,989 of 2,162 (92.00%) to 1,029 of 2,162 (47.59%). The numerical reflection was cross-checked against the shared extractor on 10 cached one-hand and 10 cached two-hand poses. This experiment tests classifier sensitivity to reflected landmarks. MediaPipe detection on mirrored frames and the live camera's actual orientation are still unmeasured. The result supports leaving input orientation and slot assignment as they are until matched webcam trials provide evidence for a change.

## Priority letters

Counts below use RealSign publisher labels. Test results are raw top votes on usable held-out images. The validation reflection is a sensitivity check on the same cached rows. [Saved evaluation](../model/trained/static_alphabet_v1/evaluation.json)

| Letter | Usable training rows and hand count | Validation correct, original / reflected | Held-out test correct and main wrong votes | Labeled webcam evidence |
| --- | --- | --- | --- | --- |
| I | 605/696, all one hand | 64/88 · 0/88 | 124/174, 50 Y | Pending |
| K | 566/584, 192 one hand and 374 two | 75/75 · 13/75 | 193/193 | One trial, mostly J and E, no event |
| M | 681/700, 100 one hand and 581 two | 89/98 · 1/98 | 182/198, 15 N and 1 W | Pending |
| N | 596/690, 426 one hand and 170 two | 78/90 · 41/90 | 168/174, 3 M and 1 each A, F, O | Pending |
| R | 640/642, 395 one hand and 245 two | 74/74 · 37/74 | 197/197 | Pending |
| S | 693/699, 323 one hand and 370 two | 61/75 · 48/75 | 124/151, 24 Q and 3 X | Pending |
| T | 644/648, 614 one hand and 30 two | 76/76 · 0/76 | 198/198 | Pending |
| Y | 512/529, 355 one hand and 157 two | 31/56 · 28/56 | 200/200 | Pending |
| Z | 478/648, 214 one hand and 264 two | 61/72 · 0/72 | 151/151 on provisional stills | Motion trial pending |

The current live routing already marks raw J and Z votes `requires_motion` and keeps both letters out of the static event vocabulary. The strong static Z test result applies to the publisher's still-image label. The K log predates that routing change. Future J and Z work needs labeled clips covering the complete movement and timestamped, per-hand landmark sequences. HandSign can reuse its existing detector and feature extractor for that evaluation. [Live routing](../recognition/live_models.py) · [INCLUDE keypoint sequences](https://github.com/AI4Bharat/INCLUDE/blob/master/generate_keypoints.py)

## Reproduced timing and display faults

- Replaying historical routed labels and timestamps through the current stabilizer found five cases where a confirmed letter vanished as a matching eligible vote returned within the 150 ms gap allowance. Four involved D and one H, all outside labeled trials. The event-wide two-thirds support check dropped the active sign immediately when it received the returning vote. In the H example, the last confirmed support ended at 487,828 ms and H returned after 125 ms. Processing its 31 ms supporting span discarded the active H. A continuation-only allowance equal to the existing maximum gap removed these five drops in an in-memory replay. The replay emitted 91 events versus 92 before, with one fewer D event. The three labeled trial outcomes and the separate no-hand session had the same results.
- The archived UI log contains 450 updates displaying a previously stabilized letter beside a status for a different or rejected current frame. This includes 32 with the current frame reporting no hands. The display needs a distinct status while retaining a confirmed gesture through the gap allowance. The raw vote and frame-level rejection still belong in diagnostics.
- The current source already logs each model's top vote, runner-up, raw score and rejection. The older webcam log lacks the runner-up fields. New traces should also show the track IDs in feature-slot order when palm positions distinguish them, the camera input orientation policy, the display state, and the instant a sign is accepted. The counts and rejection reasons can then be compared with the UI trace without saving landmark coordinates. [Acceptance diagnostics reference](https://github.com/KEYUR141/Real-Time-Indian-Sign-Language-Communication-Assistant/blob/main/src/isl_assistant/inference/decision.py#L47)

## Implementation and next measurement

Apply the existing gap allowance to continuation of confirmed live signs. Keep the confirmation requirement of at least 240 ms, three supporting frames and two-thirds support. Keep the existing per-frame score and margin rules, and expire a sign after the configured gap without eligible support. Update the UI and diagnostics so held, stable and blank states are explicit. The baseline test suite passed 303 tests.

Use Live Validation to record labeled static holds, releases and no-hand controls for the eight priority static letters. Record camera orientation and keep all trials from a signer together when constructing an independent evaluation. RealSign's partitions exclude exact cross-split hashes, and signer independence and near-duplicate overlap remain unverified. HandSign's grouped splitter can be reused when real signer and recording IDs are available. [Grouped splitter](../dataset/splitting.py) · [SignSetu evaluation protocol](https://github.com/ayush26011/signsetu-dataset/blob/master/experiments/stage-d-v1/reports/STAGE_D_REPORT.md)

## Verification after implementation

The full suite passed 315 tests, including 12 new slot-order and gap-continuation cases. Replaying the archived votes with the implemented tracker reproduced the in-memory experiment. The saved eight-class model matched all 134 labels in the existing static feature cache. All six artifacts from the two model directories matched their pre-change hashes, and all three RealSign feature caches and partition files matched their stored checksums. Fresh labeled webcam measurements are pending.

## Alphabet v2 and Dynamic J/Z Reliability Upgrade

### Static alphabet upgrade (`model/trained/static_alphabet_v2`)

- **Model & Training Changes:** Upgraded to a 352-tree ExtraTrees ensemble (`n_estimators=(160, 96, 96)`, `min_samples_leaf=1`, `class_weight="balanced"`, compatible with `StaticClassifier.load` at `0.998 ms` per-frame CPU inference). Training combines `RealSign` (`CC0-1.0`, `17,448` cached images) with data-driven horizontal mirroring of pure single-hand classes (`C, I, L, O, T, U, V`) plus `362` accepted external `CC-BY-4.0` training rows (`347` Multimodal, `15` ISLAN; zero validation/testing hash overlap). `static_alphabet_v1` remains preserved intact for rollback (`--live-alphabet-model .\model\trained\static_alphabet_v1`).
- **Held-out Testing Comparison (`4,593` usable RealSign testing images):** Overall accuracy improved from **`95.32%` (`v1`) to `97.71%` (`v2`, `+2.39%`)**, with Macro F1 **`0.9765`** (`validation: 92.00% -> 94.13%`, Macro F1 `0.9386`).
  - Targeted weak letters: **`I`: `71.3% -> 100.0%`** (`+28.7%`, `I->Y` misses `50 -> 0`), **`Q`: `76.6% -> 95.7%`** (`+19.0%`, `Q->N` misses `37 -> 0`), **`S`: `82.1% -> 88.7%`** (`+6.6%`, `S->Q` misses `24 -> 0`), **`W`: `81.0% -> 87.2%`** (`+6.1%`), **`E`: `88.9% -> 93.7%`** (`+4.8%`).
  - Remaining notable trade-off / confusions: `V` shifted `98.7% -> 90.7%` (13 rows confused with `F`), `S` confused with `C` (14) and `O` (3), `W` with `M` (14) and `O` (8), `M` with `N` (12).

### Dynamic J and Z (`model/trained/dynamic_jz_v1`)

- **Model & Sources:** Fitted locally from signer-disjoint `ISLAN v1` trajectories (`CC-BY-4.0`, DOI `10.17632/rc349j45m5.1`) with upright alignment for phone-portrait `J` recordings plus `33` training `OTHER` templates from the Word Mode public corpus (`INCLUDE`, `Amrita`, `Emergency ISL` `CC-BY-4.0`; `PES` `MIT`) and `other_margin = 0.06` (`distance_limit = 0.6225`). `main.py --live-recognition` loads `model/trained/dynamic_jz_v1` automatically when present, while `classify_live_pose` keeps raw static `J` and `Z` votes gated on `requires_motion`.
- **Offline Signer-Disjoint Results:** **10/10 (100%)** on validation (`J: 1/1`, `Z: 1/1`, `OTHER: 8/8`, `0` false accepts) and **52/54 (96.30%)** overall on held-out testing (`Signer_4 J -> J` at `0.3531`, `Signer_5 Z -> Z` at `0.5332`, `Signer_5 J5` unsegmented due to clip ending without the required `300 ms` trailing pause -> `OTHER`, `0/2` incomplete prefix false accepts, `1/48` Word `OTHER` false accept; `0.195–0.226 ms` per completed segment).
- **Known Limitations & Physical Webcam Status:** Physical webcam live recognition of `A–Z`, dynamic `J/Z`, and Word Mode across real camera lighting, camera angles, and handedness variations has **not** yet been tested on a hardware camera in this session and remains pending user webcam rehearsal. `word_signs_body_v2` was audited (`93.42%` isolated / `82.89%` causal live replay, `0/13` `OTHER` false accepts, zero cross-word confusion, `30.64 CPU FPS`) and preserved unchanged.

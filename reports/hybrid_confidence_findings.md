# Hybrid Recognition & Controlled 4-State Confidence Report (Iteration 7)

This report records the offline, held-out, and timing measurements for HandSign Iteration 7.

## 1. Hybrid Architecture & Feature Schemas

- **Schema version:** `hybrid_v1` (`recognition/hybrid_features.py`)
- **Single-detector reuse:** `HolisticTracker` runs one `HandLandmarker` (`21` landmarks/hand), one `FaceLandmarker` (nose, mouth center/corners, chin, eyes, forehead, contour), and one `PoseLandmarker` (`UpperBodyLandmarks`: shoulders, midpoint, hips/estimated chest reference, elbow bend angles, shoulder tilt).
- **Logical feature groups:**
  - `hands`: 282-col static geometry (`HYBRID_HAND_COLUMNS`) + 18-col compact summary (`HYBRID_HAND_SUMMARY_COLUMNS`: finger extension angles, openness, thumb extension, tip spread, palm normal/roll, inter-hand distance/symmetry).
  - `body`: 22-col shoulder-span normalized features (`HYBRID_BODY_COLUMNS`: hand-to-left/right/min/midpoint shoulder distances, hand/wrist-to-chest distances, torso `(x, y)` height, secondary hand context, left/right elbow interior angles, shoulder tilt).
  - `face`: 11-col outer-eye-span normalized proximity features (`HYBRID_FACE_COLUMNS`: `arcsinh`-scaled nose/mouth/chin/forehead/palm distances, roll-corrected face `(x, y)` coordinates, head tilt).
  - `temporal`: 12-col rolling trajectory features (`HYBRID_TEMPORAL_COLUMNS`: speed, acceleration, direction velocity, excursion, path straightness, inter-hand approach rate, body-relative & face-relative velocity/displacement, log duration).
- **Fallback behavior:** Missing `body` or `face` groups never fabricate landmarks or emit non-finite values; models fall back cleanly to available groups (`hand_only` when cropped/unavailable) and surface explicit limitations.

## 2. Task-Specific Model Evaluation

### A. Numbers (`0–9`) — `model/trained/static_numbers_v1`

- **Verified source:** Multimodal ISL v2 (`DOI 10.17632/2tj6c7pzfk.2`, CC-BY-4.0), excluding publisher-padded duplicates (`173/174` usable hand detections across `98` duplicate/sequence groups).
- **Holistic visibility on `static_numbers`:** Hands `173/173`, Upper Body `52/173` (`30.1%`), Face `2/173` (`1.2%`).
- **5-fold StratifiedGroupKFold (identical groups):**
  - **Hand-Only (`TWO_HAND_COLUMNS`, mirrored augmentation):** Accuracy `1.000`, Macro F1 `1.000` (selected for `static_numbers_v1` to avoid face/crop bias).
  - **Hybrid Hand + Body:** Accuracy `1.000`, Macro F1 `1.000`.
  - **Hybrid Hand + Body + Face:** Accuracy `1.000`, Macro F1 `1.000`.
- **4-State OOF (`n=173`) + OOV RealSign Alphabet (`n=260`):**
  - In-vocab `CONFIRMED`: `93.1%` coverage (`161/173`) at `100.0%` accuracy.
  - In-vocab `TENTATIVE` (`[0.48, 0.72)`): `6.9%` coverage (`12/173`) at `100.0%` accuracy.
  - Combined `CONFIRMED + TENTATIVE`: `100.0%` coverage at `100.0%` accuracy (`0.0%` missed).
  - OOV Alphabet rejection: `75.4%` (`5.38%` OOV false confirmed, `19.2%` OOV false tentative).

### B. Alphabet (`A–Z`) & Dynamic `J/Z`

- **Held-out visibility check (RealSign Validation `n=26` across `A–Z`, `124x367` crops):** Hands `25/26`, Face `2/26` (`7.7%`), Body `12/26` (`46.2%`). Because static alphabet photos are predominantly cropped hand close-ups, `static_alphabet_v2` (handshape route) and `dynamic_jz_v1` (trajectory route) remain optimal and intact (with `static_alphabet_v1` rollback).
- **`static_alphabet_v2` 4-State Held-out Testing (`n=4,593` usable frames):**
  - `CONFIRMED`: `86.9%` coverage (`3,991/4,593`) at **`99.70%` accuracy**.
  - `TENTATIVE` (`[0.45, confirm_floor)`): `5.0%` coverage (`231/4,593`) at **`97.84%` accuracy**.
  - Combined `CONFIRMED + TENTATIVE`: `91.9%` coverage at **`99.60%` accuracy** (`8.1%` `UNCERTAIN`/`UNKNOWN` withheld).
  - Inference speed: `1.23 ms/frame`.
- **`dynamic_jz_v1` 4-State Held-out Testing (`n=54`: `3` J/Z takes + `51` OTHER/prefix controls):**
  - Segmented J & Z takes (`2/2` segmented): `100.0%` `CONFIRMED` (`1` unsegmented J take = `UNKNOWN`).
  - `OTHER` control rejection: `96.1%` (`49/51` rejected as `UNKNOWN`/`UNCERTAIN`; `1` prefix clip false confirmed, `1` false tentative).

### C. Word Mode Ablations & 4-State Comparison (`word_signs_body_v2` & `word_signs_body_v3`)

Evaluated identically across held-out testing videos (`v2`: `89` clips / `6` words; `v3`: `124` clips / `15` words):

| Model & Variant | Protocol | Binary Acc | Confirmed Cov @ Acc | Tentative Cov @ Acc | Combined Cov @ Acc | OOV Rej | OOV Confirmed FAR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `word_signs_body_v2` · Hand-Only | Isolated | 79.8% | 77.6% @ 98.3% | 19.7% @ 60.0% | 97.4% @ 90.5% | 100.0% | 0.0% |
| `word_signs_body_v2` · Hand+Body | Isolated | 93.3% | 93.4% @ 98.6% | 5.3% @ 100.0% | 98.7% @ 98.7% | 100.0% | 0.0% |
| `word_signs_body_v2` · Hand+Body+Face | Isolated | **94.4%** | 93.4% @ **100.0%** | 6.6% @ 80.0% | **100.0% @ 98.7%** | 100.0% | 0.0% |
| `word_signs_body_v2` · Hand-Only | Live Replay | 69.7% | 65.8% @ 98.0% | 19.7% @ 66.7% | 85.5% @ 90.8% | 100.0% | 0.0% |
| `word_signs_body_v2` · Hand+Body | Live Replay | 82.0% | 80.3% @ 98.4% | 9.2% @ 100.0% | 89.5% @ 98.5% | 100.0% | 0.0% |
| `word_signs_body_v2` · Hand+Body+Face | Live Replay | **83.1%** | 80.3% @ **100.0%** | 5.3% @ 75.0% | 85.5% @ 98.5% | 100.0% | 0.0% |
| `word_signs_body_v3` · Hand-Only | Isolated | 68.5% | 69.8% @ 90.5% | 13.2% @ 64.3% | 83.0% @ 86.4% | 100.0% | 0.0% |
| `word_signs_body_v3` · Hand+Body | Isolated | 71.8% | 68.9% @ 97.3% | 14.2% @ 86.7% | 83.0% @ 95.5% | 94.4% | 0.0% |
| `word_signs_body_v3` · Hand+Body+Face | Isolated | **75.8%** | 74.5% @ 93.7% | 13.2% @ 85.7% | **87.7% @ 92.5%** | 100.0% | 0.0% |
| `word_signs_body_v3` · Hand-Only | Live Replay | 59.7% | 61.3% @ 87.7% | 10.4% @ 90.9% | 71.7% @ 88.2% | 94.4% | 5.6% |
| `word_signs_body_v3` · Hand+Body | Live Replay | 62.1% | 57.5% @ 98.4% | 19.8% @ 85.7% | **77.4% @ 95.1%** | 88.9% | 5.6% |
| `word_signs_body_v3` · Hand+Body+Face | Live Replay | 59.7% | 53.8% @ **98.2%** | 13.2% @ 85.7% | 67.0% @ **95.8%** | **100.0%** | **0.0%** |

## 3. Performance, Media Analysis & Hardware Smoke Check

- **Model load times:** `static_alphabet_v2`: `2,939.5 ms`, `static_numbers_v1`: `22.9 ms`, `dynamic_jz_v1`: `8.6 ms`, `word_signs_body_v3`: `5.7 ms`.
- **Per-stage latency (`HolisticTracker` on decoded INCLUDE video frames):** `hand_ms=17.13`, `face_ms=3.77`, `pose_ms=8.30`, `hybrid_feature_ms=0.22`, total `29.46 ms/frame` (**33.9 CPU FPS** throughput).
- **Real Image & Video runs:**
  - Multimodal Digit `5` photo (`1280x1280`): `CONFIRMED` `'5'` (`100.0%`, `detect 56.7 ms`, `feat 0.7 ms`, `infer 0.5 ms`).
  - Multimodal Letter `A` photo (`1280x1280`): `CONFIRMED` `'A'` (`89.2%`, margin `0.872`).
  - INCLUDE `HELLO` video (`c2b03593fcd76598dd7752ba.mp4`, `117` frames): surfaced `HELLO` as `TENTATIVE` (`71.5%`, `hands+face+body`) instead of silent rejection, at `28.74 ms/frame`.
  - INCLUDE `WELCOME` video (`00d12554a5cc1cca667ea7df.mp4`, `89` frames): `CONFIRMED` `'WELCOME'` (`87.2%`, `866–2233 ms`, `hands+hand_pair+face+body`), `26.85 ms/frame`.
  - ISLAN `Z` video (`z2.mp4`, `60` frames): `CONFIRMED` `'Z'` (`100%`, `0–1949 ms`), `35.81 ms/frame`.
- **Hardware check:** `Webcam(0)` opened and captured `(480, 640, 3)` frames cleanly. End-to-end human webcam accuracy across all 26 letters, 10 numbers, and 15 words remains subject to live human rehearsal.

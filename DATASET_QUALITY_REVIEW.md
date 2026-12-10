# HandSign Phase 5.2.1 · Dataset quality review

## Decision

**The dataset is not ready for Phase 5.3.** The current exports are useful for checking the pipeline. They contain 23 accepted static samples across eight classes and five accepted clips of a single dynamic class. All 32 files lack verified signer IDs, so none of the accepted samples can support a signer-independent split. HELLO needs active-hand and signing-window review, the rejected A needs a retake or a separately validated recovery, and WASH-HANDS needs consented, signer-indexed recordings of a reviewed variant.

## What was reviewed

Reviewed the project status, dataset strategy, preprocessing guide, future vision, video importer, MediaPipe detector, Phase 4 extractor, validation rules, and splitter. Replayed every decoded frame from all eight HELLO clips through the existing VIDEO-mode path and compared the same frames with MediaPipe IMAGE mode. Both modes used the same model and 0.5 confidence settings, with up to two hands. Visually reviewed 12 spaced frames per clip and additional frames where the modes disagreed. Checked all three source A photos in both modes and tried in-memory framing adjustments on the rejected one. The visual review is diagnostic and supplies no new sign, signer, or frame-level ground-truth labels. [Video importer](dataset/media.py) · [Quality rule](dataset/preprocessing.py) · [Original validation report](dataset/processed/phase-5-2-pilot/reports/validation.json)

## HELLO · why coverage was low

All eight replays reproduced the original VIDEO-mode usable-frame counts. The importer delivered 605 ordered frames with no empty frames or timestamp errors. Phase 4 found no degenerate palm orientations among the detected hands in this replay. Each row below shows the number of frames with **zero, one, or two** detections in each mode. The sample ID prefix matches the local manifest.

| Source / sample prefix | Pilot status | Frames | VIDEO 0 / 1 / 2 | IMAGE 0 / 1 / 2 |
| --- | --- | ---: | --- | --- |
| Amrita / `2b0cd0` | Accepted | 72 | 41 / 31 / 0 | 41 / 31 / 0 |
| Amrita / `230223` | Accepted | 87 | 40 / 46 / 1 | 40 / 47 / 0 |
| Amrita / `e12d89` | Rejected | 100 | 0 / 13 / 87 | 0 / 10 / 90 |
| Amrita / `76a5c3` | Accepted | 90 | 15 / 30 / 45 | 55 / 31 / 4 |
| INCLUDE / `28d8f3` | Rejected | 63 | 0 / 9 / 54 | 0 / 10 / 53 |
| INCLUDE / `a9bca9` | Accepted | 56 | 0 / 17 / 39 | 9 / 23 / 24 |
| INCLUDE / `4d7b5d` | Accepted | 53 | 0 / 19 / 34 | 16 / 26 / 11 |
| INCLUDE / `1c1720` | Rejected | 84 | 0 / 13 / 71 | 0 / 18 / 66 |
| **Total** | | **605** | **96 / 178 / 331** | **161 / 196 / 248** |

- **Preprocessing rule explains most of the shortfall.** VIDEO mode detected a hand on 509/605 frames (84.1%). The whole-clip rule accepted 178/605 (29.4%) because HELLO was configured to require exactly one detected hand. Two detections account for 331 of the 427 unusable frames (77.5%). Each of the three rejected clips had at least one detection on every frame. In the review frames, both boxes often corresponded to the raised signing hand and a separate resting hand. At 680 ms in `28d8f3`, only the resting hand was boxed during the arm raise, so the exact-one rule counted that frame as usable.
- **Framing and clip boundaries affected the counts.** In the first two Amrita clips, the hands drop below the lower frame edge during lead-in or trailing rest. The three rejected clips had room in the frame for both hands, including the resting hand. A full-body portrait clip and a more distant indoor clip put fewer pixels on the hands. Some fast raises or returns show a blurred signing hand, sometimes near the face. These factors can affect active-hand tracking even when another hand remains detectable. The representative views are mostly frontal. The review does not isolate camera angle or occlusion as a common cause across the clips.
- **MediaPipe mode matters for some takes.** IMAGE mode had fewer frames with any detection (444 versus 509), even though its one-detection bucket was slightly larger (196 versus 178). The distant Amrita clip `76a5c3` illustrates the difference, with 55 IMAGE-mode zeroes versus 15 in VIDEO mode. A larger one-hand bucket alone does not show improved signing-hand tracking. Frame-level active-hand ground truth is needed for that comparison.
- **Remedy.** Have Deaf ISL reviewers verify the exact HELLO variant, sign onset and offset, and which hand is linguistically active. Audit the active-hand tracks inside those windows, with separate observations for resting hands, blur, occlusion, and exits. Review clips with a detected resting hand and missing active hand first. Then evaluate a role-aware quality rule in a new dataset version with the same detector confidence settings. The existing whole-clip rule and all current exports remain the baseline.

## A · why the second hand was missed

The rejected Multimodal sample `ccb548` is `Dataset/English/RGB/A/15.jpg`. The original 1280 × 1280 image has two visible hands with the thumbs touching. The wrists and forearms reach the side edges in a tighter crop than the two accepted A images. Both MediaPipe modes returned a single hand on the original. The two accepted A controls each returned two detections in both modes.

Dropping the resolution to 640 × 640 still gave one detection. Adding a 15% replicated border or horizontally mirroring the image each gave two distinct detections in IMAGE mode at the original confidence settings. The result supports sensitivity to framing or orientation. The exact detector failure mechanism remains unverified. Keep the original rejection. Prefer a clean retake with both wrists and fingers visible, edge clearance, and the reviewed hand contact preserved. Evaluate any padding or mirroring policy on reviewed takes from multiple signers in a later dataset version. A transformed copy belongs to the original take and provides no new independent sample.

## Acquisition and signer provenance

| Candidate | Evidence and terms | Use for HandSign |
| --- | --- | --- |
| **Existing pilot releases** | Amrita SLR v1, INCLUDE, and Multimodal ISL v2 are CC BY 4.0. The inspected pilot metadata does not identify its signers per recording. | Ask the maintainers for a pseudonymous clip-to-signer and session or take mapping, with the release and media keys. Keep the unmapped material in the preprocessing pilot. File names, apparent identity, and MediaPipe tracks do not establish signer provenance. [Phase 5.2 acquisition](DATASET_PREPROCESSING.md#acquiring-the-pilot) |
| **ISLAN v1** | CC BY 4.0. The publisher reports six volunteers and organization by signer, with 350 unique images and 12 unique videos within 700 images and 24 videos. The public root file API returned no listed files in this check. | A promising static supplement if the publisher restores or confirms the archive and its per-file signer groups. Audit duplicate versions and one- versus two-hand variants. Session mappings remain unverified. [Publisher record](https://data.mendeley.com/datasets/rc349j45m5/1) |
| **FDMSE-ISL** | The authors document 20 Deaf native signers, logged sessions and synchronized views, and a signer-disjoint 10/2/8 partition. Institutional approval is required. The terms limit use to academic and non-commercial research and forbid redistribution. | A strong research benchmark if authorized and if its approved manifest covers the required signs with recording and view IDs. Keep it separate from a deployable corpus. [Project details](https://cs.rkmvu.ac.in/~isl/dataset.html) · [Agreement](https://cs.rkmvu.ac.in/~isl/isl-dataset/) |
| **ISL500 / ISL-DATA** | The uploader documents 15 user folders and session IDs in filenames. Its published split files are person-dependent. The card states research and academic use only. Raw per-file mappings and broader permissions remain unverified. | A provisional research lead. Verify the actual media, mapping, and written terms before use. Build a new signer-disjoint split if cleared. [Uploader card](https://huggingface.co/datasets/ISL500/ISL-DATA/raw/main/README.md) |
| **ISL-CSLTR v1** | CC BY 4.0. The publisher files endpoint lists a completed archive. The record describes signer variants and timing, but reports seven signers in its summary and describes two native signers plus four volunteers in collection notes. | A continuous-signing lead. Resolve the roster and per-file groups with the authors and obtain reviewed isolated-sign boundaries before use. Sentence prompts alone cannot verify an isolated WASH-HANDS sample. [Publisher record](https://data.mendeley.com/datasets/kcmpdxky7p/1) |

The strongest route for the exact vocabulary and webcam conditions is a consented collection with fluent Deaf ISL signers. Preserve a stable pseudonymous signer ID across sessions, session ID, parent recording and take IDs, reviewed variant, capture condition, camera/view and mirror metadata, and consent scope. Store identity and consent records separately. Retain original media and its SHA-256, release, attribution, and the provenance of any reviewed derivatives.

### WASH-HANDS

ISLRTC explicitly distinguishes washing hands from washing the face and washing utensils, and the government dictionary's indexed W page lists **Wash (Hands)**. This verifies the lexical reference. The linked dictionary page timed out on direct verification, and this review did not verify a downloadable, licensed, signer-indexed training set for that exact variant. The ISLRTC FAQ also specifies acknowledgement and limits resale and profiteering. Use the reference to review a prompt with Deaf ISL signers, then collect consented takes with a confirmed variant and active hand roles. The label stays pending until those takes pass review. [ISLRTC FAQ, Q19 and Q23](https://islrtc.nic.in/faq/) · [Government dictionary W index](https://divyangjan.depwd.gov.in/islrtc/listpage.php?type=W)

## Minimum for a first recognition benchmark

The following are project admission floors for the initial isolated-sign benchmark. Performance must still be measured on unseen signers.

| Required evidence | Static | Dynamic |
| --- | --- | --- |
| Signer diversity per evaluated label | 20 verified signers with roughly 14 train, 3 validation, and 3 test, across at least two sessions per signer | Same signer floor and participation across at least two sessions |
| Independent usable takes | At least 5 per signer per class, targeting 70/15/15 train/validation/test from the signer split | At least 8 per signer per class, targeting 112/24/24, with natural variation in speed |
| Annotation and technical quality | Reviewed ISL variant, one representative observation per take, all required hands and usable landmarks, meaningful wrist clearance | Reviewed variant and onset/offset, original timestamps, annotated active hand or hands. Target at least 90% valid active-hand frames during signing and no active-track gap longer than 150 ms through a distinguishing movement. Both required hands must be present on distinguishing two-handed poses. |
| Class scope and negatives | Digits 1–5 and A/B/D with separate neutral, incompletely formed, and confusable out-of-vocabulary examples | At least two reviewed positive classes before a multi-class benchmark. Include neutral movement, partial signs, and held-out unknown gestures. |

Cover both dominant hands and practical variation in lighting, distance, background, and camera sessions. Include additional held-out signers before claiming broad generalization. Every current label needs more independent takes and verified signer diversity. Prioritize A retakes alongside B and D comparators, then collect clean HELLO and the verified second dynamic class. A class may be evaluated only once it meets the floors in each partition.

### Signer-independent split

- Reconcile signer IDs across sources with publisher metadata or consent records. Keep each signer, session, parent recording, take, synchronized view, extracted frame, and augmentation within its group. Join exact and reviewed near-duplicates before assigning any group. Quarantine any group with unresolved signer identity or duplicate overlap.
- Freeze a seeded, grouped split around 70/15/15. Require each evaluated label to meet the signer and take floors within the three partitions. The current splitter already groups related IDs and files, but its technical minimum of six groups is lower than this benchmark floor. Audit the label-by-signer matrix before trusting an assignment.
- Use validation signers for quality or rejection decisions, and fit any transformations only on training signers. Keep the final test frozen. Publish per-class and per-signer metrics and unknown false acceptance, with uncertainty reflecting the number of test signers.

## Remediation and release gate

1. **Review the pilot media with Deaf ISL signers.** Confirm the exact vocabulary variants, mark HELLO signing bounds and active hands, and resolve the intended WASH-HANDS prompt. Keep the present pilot and quality settings as a comparison.
2. **Acquire sufficient verified data.** Request publisher mappings for existing releases and use eligible sources only after checking their terms and per-file evidence. Collect consented takes to fill every static class, two dynamic classes, and negative conditions, including replacement A samples. Apply the signer and session floors above.
3. **Validate a separate dataset version.** Recheck raw digests and duplicates, audit active-hand coverage and temporal gaps, and verify static two-hand quality. Save the versioned annotations and quality report alongside the new exports for review.
4. **Approve a frozen split and quality report.** Verify no signer or recording leakage and sufficient per-class coverage in all three partitions. Phase 5.3 stays gated on these results.

The before/after inventory matched across all **78 files** in the raw and Phase 5.2 pilot trees. All **32 raw media SHA-256 values** matched the manifest. The review used temporary diagnostic views and documentation changes. All **60 existing tests passed**.

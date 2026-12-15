# Word recognition dataset findings

The requested vocabulary is **HELLO, THANK YOU, PLEASE, SORRY, YES, NO, HELP, WATER, FOOD, GOODBYE**. Training starts with exact publisher labels for **HELLO, THANK YOU, HELP, and SORRY**. A reviewer can check the ISL form, boundaries and hand tracks in the original video.

## Public sources

| Requested word | INCLUDE publisher split paths | Amrita SLR v1 archive entries | Local pilot media |
| --- | ---: | ---: | ---: |
| HELLO | 21 .MOV (15 train, 2 validation, 4 test) | 18 .MP4 in `9.hello` | 4 INCLUDE and 4 Amrita |
| THANK YOU | 21 .MOV (15 train, 2 validation, 4 test) | 18 .MP4 and 3 .MOV in `38.thankyou` | 0 |
| PLEASE | No exact entry | No exact entry | 0 |
| SORRY | No exact entry | 15 .MP4 and 3 .MOV in `32.sorry` | 0 |
| YES | No exact entry | No exact entry | 0 |
| NO | No exact entry | No exact entry | 0 |
| HELP | No exact entry | 18 .MP4 and 3 .MOV in `24.help` | 0 |
| WATER | No exact entry | No exact entry | 0 |
| FOOD | No exact entry | No exact entry | 0 |
| GOODBYE | No exact entry | No exact entry | 0 |

INCLUDE counts come from the full publisher split indexes and label map at commit `df348f4`. The importer keeps the publisher's training, validation and test assignments per clip. Verified clip-level signer and session IDs are unavailable. The label `pleased` was excluded from PLEASE. [Pinned label map](https://github.com/AI4Bharat/INCLUDE/blob/df348f4a640060d4d39f02556d9f96851e8c46c7/label_maps/label_map_include.json) · [Pinned split indexes](https://github.com/AI4Bharat/INCLUDE/tree/df348f4a640060d4d39f02556d9f96851e8c46c7/train_test_paths) · [Release and license](https://zenodo.org/records/4010759)

Amrita counts come from the public v1 ZIP directory. The publisher records CC BY 4.0 and reports seven signers. The release lacks a verified clip-to-signer table and official split files. The importer groups recurring filename prefixes across classes, keeps the `0403` series together, and puts the remaining unattributed series into one group. It splits those groups as units. These groups approximate related recordings and signer-level independence remains unknown. The `eat` and `drinking` folders were excluded from FOOD and WATER. [Amrita publisher record](https://data.mendeley.com/datasets/dtg9s785v8/1)

The importer reuses the eight local HELLO clips when their archive member checks match. RealSign, ISLAN alphabet material, and Multimodal still images remain outside the initial word partitions. [Earlier pilot evidence](../PROJECT_STATUS.md)

## Preparation and evaluation

Video SHA-256 is checked across both sources before tracking. An exact copy supplies at most one sample. The test split takes priority over validation and training if publisher assignments differ for identical bytes. All conflicting-label copies are excluded. The manifest preserves media paths, exact labels, original splits and duplicate links.

Each source video is one trial. Training uses tracked sequences with an encodable window. The reviewer can set explicit bounds and save a decision without changing the source. For the provisional publisher baseline, a window covers the first through last hand observations when tracking meets the encoder's requirements. Pending decisions remain pending. Hand tracking cannot verify sign form or completion.

The unknown controls are INCLUDE **Good Morning** and Amrita **Good** and **Welcome**. The fit uses validation for distance calibration and evaluates the final thresholds on the test partition. The report also replays the original clip boundaries through the live detector. Many clips start or end with hands visible, while camera recognition requires a hand-free gap. The hand-only features capture limited face and body-relative information. Offline results describe these clips and this split protocol. [Preparation, review and launch commands](../README.md#train-word-mode-from-public-isl-videos)

## First public-video fit

The selective download and import completed for all 183 indexed clips in the four starter labels and three control labels. The input includes eight reused pilot videos. Each of the 176 distinct clips decoded and produced hand landmarks. The suggested window encoded for 107 clips. No hand was detected in 4,149 of 12,460 decoded frames (33.3%), including any rest frames. Tracking or window requirements withheld 69 of 176 sequences (39.2%).

| Source | Label | Original videos | Distinct tracked videos | Encodable windows |
| --- | --- | ---: | ---: | ---: |
| INCLUDE | HELLO | 21 | 21 | 2 |
| INCLUDE | THANK YOU | 21 | 21 | 0 |
| INCLUDE | OTHER | 21 | 21 | 13 |
| Amrita | HELLO | 18 | 18 | 8 |
| Amrita | THANK YOU | 21 | 20 | 17 |
| Amrita | HELP | 21 | 18 | 17 |
| Amrita | SORRY | 18 | 17 | 16 |
| Amrita | OTHER | 42 | 40 | 34 |

Seven duplicate entries were excluded. Five Amrita filename groups were assigned intact across training (two), validation (two) and testing (one). All 63 INCLUDE clips kept their publisher partitions. The inventory has zero verified clip-level signer IDs.

The provisional model uses 39 templates (HELLO 7, THANK YOU 11, HELP 10, SORRY 11). Amrita supplied 38, and INCLUDE supplied one HELLO template. All 176 review decisions remain pending. On validation, the shared cutoff recognized 5 of 21 target videos and falsely accepted 3 of 11 controls. Per-word cutoffs recognized 8 of 21 and withheld all 11 controls. The HELLO cutoff fell to zero because validation favored withholding that word over accepting false matches.

On the held-out isolated clips, the model recognized **7 of 19 known words (36.8%)**, including 7 of the 9 encodable known videos. It withheld **all 10 out-of-vocabulary clips**, of which 9 had encodable windows. The raw live-boundary replay recognized **3 of 19** known videos. There were zero recorded incomplete-sign controls. Webcam performance and signer independence remain unverified.

| Held-out publisher label | HELLO | THANK YOU | HELP | SORRY | Withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| HELLO | 0 | 0 | 0 | 0 | 6 |
| THANK YOU | 0 | 3 | 0 | 0 | 4 |
| HELP | 0 | 0 | 3 | 0 | 0 |
| SORRY | 0 | 0 | 0 | 1 | 2 |
| Out of vocabulary | 0 | 0 | 0 | 0 | 10 |

The training and validation clips exposed two INCLUDE issues. Sixteen of seventeen HELLO clips exceeded the encoder's two persistent track limit. All seventeen THANK YOU clips had a gap longer than 180 ms. Thirteen of those THANK YOU clips offered multiple encodable subwindows. The review tool lets an operator confirm whether any of those windows contains the complete intended sign before using it for a reviewed fit.

Local outputs are `dataset/processed/words_online_v1/preparation_summary.json` and `model/trained/word_signs_online_v1/evaluation.json`. The latter contains per-video decisions, per-word metrics, and both confusion matrices.

## Temporal candidate

Three held-out INCLUDE HELLO clips had fragmented hand IDs and two Amrita HELLO clips lacked a stable track. The only clip that reached the original matcher ranked HELLO first at distance 0.25. Its cutoff was zero because three validation controls scored close enough to be accepted under the previous shared cutoff. The other sixteen target clips missed in the original live replay all lacked a candidate segment. The old detector required a 400 ms hand-free interval to start and end a word, and discarded a pending segment when tracking resumed after an internal gap longer than 180 ms.

The technical audit attributed the 69 originally withheld clips to 34 fragmented tracks, 28 long gaps, five unstable tracks, and two low-coverage windows. All had some detected hands and decoded successfully. The 360 ms minimum did not account for any of these clips. The technical evidence leaves sign completeness, visual form, and camera angle to human review. The queue prioritizes training and validation HELLO and THANK YOU. It preserves publisher annotations and saves review decisions separately. [Review commands](../README.md#train-word-mode-from-public-isl-videos)

The candidate reconnects fragmented IDs using handedness votes and palm continuity, keeps simultaneous hands in separate slots, and retains a visibility mask over unobserved intervals. The encoder still scales and centers once for the full window, which preserves relative motion. Matching now scores wrist-relative hand shape separately from wrist travel. A visible sign can start on the first frame. It ends after a hand-free release or a sustained return to an observed starting rest position after an excursion. The release still separates consecutive outputs. All five correct isolated candidate matches lost in held-out replay failed to generate a live segment. The three recovered HELLO matches survived the return-to-rest boundary, which closed them 360 ms before the last recorded hand observation.

There were 170 encodable videos, including 63 recovered from the withheld set. The fit used 71 training templates, compared with 39 before. Using only training and validation, the candidate recognized 13/21 isolated validation signs and 9/21 in live replay. It withheld all 11 validation controls in each protocol. Cutoffs use correctly matched complete validation clips and must stay below unknown matches observed in either validation protocol. The comparison replays the original and candidate artifacts on the same 29 test videos with their original splits.

### Held-out comparison

| Word | Isolated original | Isolated candidate | Live replay original | Live replay candidate |
| --- | ---: | ---: | ---: | ---: |
| HELLO | 0/6 | 3/6 | 0/6 | 3/6 |
| THANK YOU | 3/7 | 5/7 | 2/7 | 2/7 |
| HELP | 3/3 | 2/3 | 0/3 | 0/3 |
| SORRY | 1/3 | 1/3 | 1/3 | 1/3 |
| All target words | 7/19 | 11/19 | 3/19 | 6/19 |
| False rejections | 12/19 | 8/19 | 16/19 | 13/19 |
| False acceptances | 0/10 | 0/10 | 0/10 | 0/10 |

| Candidate isolated label | HELLO | THANK YOU | HELP | SORRY | Withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| HELLO | 3 | 0 | 0 | 0 | 3 |
| THANK YOU | 0 | 5 | 0 | 0 | 2 |
| HELP | 0 | 0 | 2 | 0 | 1 |
| SORRY | 0 | 0 | 0 | 1 | 2 |
| Out of vocabulary | 0 | 0 | 0 | 0 | 10 |

Both protocols produced only correct acceptances and withheld results. The candidate resolved one of four one-hand windows and ten of fifteen two-hand windows in the isolated test. Those observations cover different sets of signs. A separate prefix probe gave the matcher only the first 60% of each target window. The original accepted six prefixes and the candidate accepted three. The probe used existing videos at scoring time. The dataset still lacks verified incomplete-sign recordings.

Among encodable training videos, removing the video's own template left the original raw top label correct on 36/39 clips and the candidate correct on 69/71. Removing the entire known filename group or, for INCLUDE, all templates from the same source lowered those counts to 19/39 and 34/71. That gap supports dependence on related recordings. The groups do not establish signer independence.

The raw replay makes HELLO the first webcam rehearsal candidate. Rehearse THANK YOU second. HELP failed the replay protocol, and SORRY has one correct replay. Reliability on a webcam remains unverified for all four words.

The local candidate and paired confusion matrices are in `model/trained/word_signs_online_v2/`. The full review queue is `dataset/processed/words_online_v1/withheld_review_queue.json`. All 176 original media SHA-256 values and all 63 INCLUDE split assignments matched the inventory.

## Independent audit and v3

Replaying the saved v1 and v2 models reproduced every saved validation and test decision, candidate score and confusion matrix. The 69 withheld clips had the reported technical causes, and v2 encoded 63 of them. The earlier conclusion about reliance on related recordings also reproduced. Review decisions are still pending for all 176 distinct videos.

### What changed in Word Mode

On validation, v2 produced a live segment on 12/21 target videos. Some complete publisher clips had only 367–401 ms between the last hand observation and the end of the video. The 400 ms release clock started at the first blank frame. In other clips the support hand entered or left while the signing hand rose and returned, breaking the original equal-hand-count rest comparison. Training and validation also contained internal tracking gaps longer than 300 ms.

The v3 `phases` profile uses a 300 ms observed hand-free pause when preceded by a descent of at least two palm lengths. A full release still rearms the detector. It also follows the highest visible palm through a sustained rise and return. That return requires the full observed hand count during its dwell. Replay consumes the original frame stream as it arrives, with no padding or end-of-file event.

Each reference summarizes observed hand shape, fingertip spacing and wrist travel in chronological thirds. The matcher also uses actual window duration and compares both assignments for two hands. The 71 target references each come from a different training video. For 15 HELLO and 13 THANK YOU templates, one causal segment started at the isolated window's onset and covered at least 70% of it. Using this endpoint reduces the difference in trailing rest between training and live recognition. Explicit human review bounds take precedence.

The matcher uses 39 other training videos as rejection references. A control can veto a supported word when the distances are too close. Word cutoffs use validation matches in both protocols, with a penalty for accepting the first 60% of a sign and a ceiling from competing signs and unknown controls. These probes never become training examples. In a development comparison, a duration-based veto discarded several complete THANK YOU clips, so v3 uses duration as a continuous cost. With its final settings v3 recognized 18/21 isolated validation targets and 14/21 through live segmentation. It rejected 11/11 validation controls in both protocols and 20/21 validation prefixes.

### Frozen test comparison

Each column uses the same 19 publisher-labeled targets and 10 unknown controls. All known recording groups and all video hashes are disjoint across partitions. INCLUDE retains its official splits and lacks recording-group IDs. The historical test results were already available before this audit. Candidate selection used training and validation, and the v3 cutoffs were frozen before its test replay.

| Held-out measure | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| Isolated target accuracy | 7/19 (36.8%) | 11/19 (57.9%) | 11/19 (57.9%) |
| Live replay target accuracy | 3/19 (15.8%) | 6/19 (31.6%) | 11/19 (57.9%) |
| Targets yielding a live segment | 3/19 (15.8%) | 10/19 (52.6%) | 14/19 (73.7%) |
| Target decisions agreeing between protocols | 15/19 | 14/19 | 17/19 |
| Isolated false rejections | 12/19 | 8/19 | 8/19 |
| Live replay false rejections | 16/19 | 13/19 | 8/19 |
| Unknown false accepts, isolated / replay | 0/10 / 0/10 | 0/10 / 0/10 | 0/10 / 0/10 |
| First-60% probes withheld | 13/19 | 16/19 | 19/19 |
| First-80% probes withheld, post-fit sensitivity check | 14/19 | 10/19 | 8/19 |

The prefix rows include probes that failed encoding. At 60% there were 12 encodable prefixes for v1 and all 19 for v2 and v3. At 80% the counts were 11, 19 and 19. V3 accepted 11 of those longer prefixes, including six THANK YOU clips. Truncation can remove trailing rest or part of a sign. The sources contain zero independently annotated incomplete-sign controls. A segment means that the detector delivered an encodable window before the video ended. Human confirmation of its boundaries is pending. No clip produced multiple live segments. The events delivered by the live application matched the replay report on all 29 videos for all three models.

**Confusion matrices.** Each cell gives counts in v1 / v2 / v3 order. “Withheld” includes absent segments and classifier rejections. The diagonal divided by the row's video count gives per-word accuracy.

| Protocol | True label (videos) | HELLO | THANK YOU | HELP | SORRY | Withheld |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Isolated | HELLO (6) | 0/3/4 | 0/0/0 | 0/0/0 | 0/0/0 | 6/3/2 |
| Isolated | THANK YOU (7) | 0/0/0 | 3/5/6 | 0/0/0 | 0/0/0 | 4/2/1 |
| Isolated | HELP (3) | 0/0/0 | 0/0/0 | 3/2/0 | 0/0/0 | 0/1/3 |
| Isolated | SORRY (3) | 0/0/0 | 0/0/0 | 0/0/0 | 1/1/1 | 2/2/2 |
| Isolated | Unknown (10) | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 10/10/10 |
| Live replay | HELLO (6) | 0/3/4 | 0/0/0 | 0/0/0 | 0/0/0 | 6/3/2 |
| Live replay | THANK YOU (7) | 0/0/0 | 2/2/6 | 0/0/0 | 0/0/0 | 5/5/1 |
| Live replay | HELP (3) | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 3/3/3 |
| Live replay | SORRY (3) | 0/0/0 | 0/0/0 | 0/0/0 | 1/1/1 | 2/2/2 |
| Live replay | Unknown (10) | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 10/10/10 |

- **HELLO.** All four v3 live successes came from INCLUDE. Both Amrita test clips ranked HELLO first in isolation but exceeded the cutoff, and neither produced a live segment.
- **THANK YOU.** Live segmentation reached 7/7 test clips, up from 3/7 under v2. Six were accepted in each v3 protocol. Two INCLUDE clips exchanged outcomes when live segmentation changed the endpoint.
- **HELP.** The v2 isolated regression was a rejection. The missed clip ranked HELP first at 1.542 against a limit of 1.227, with HELLO close behind at 1.588. All three v3 isolated clips also ranked HELP first. Their distances (0.420, 0.528 and 0.721) exceeded the 0.355 validation limit. On validation, admitting the more distant complete HELP example also admitted three target prefixes under the control-veto matcher. Only one held-out HELP clip reached the live matcher.
- **SORRY.** The same one of three clips succeeded in both v3 protocols. Two live clips yielded a segment. One of those exceeded the cutoff, and a third video produced no segment.

### Recording groups and detected hands

| Measure | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| Training raw top label, own video excluded | 36/39 | 69/71 | 70/71 |
| Training raw top label, whole group excluded | 19/39 | 34/71 | 45/71 |
| Held-out Amrita group, isolated | 7/11 | 5/11 | 4/11 |
| Held-out Amrita group, live replay | 3/11 | 2/11 | 4/11 |
| One detected hand, isolated / replay | 1/4 / 1/4 | 1/4 / 1/4 | 1/4 / 1/4 |
| Two detected hands, isolated / replay | 6/15 / 2/15 | 10/15 / 5/15 | 10/15 / 10/15 |

The first two rows measure ranking before rejection on encodable training targets only. With an unknown group, the audit removes all templates from that source. The independent Amrita test subset contains one unseen filename group with 11 targets and six controls. All six controls were withheld. Group-excluded ranking and live acceptance improved, while isolated accuracy fell on that group. The fixed hand-count strata use the v2 isolated encoder on each held-out video, so a model's missed segment still counts. Signer independence and webcam performance remain unverified.

For a demonstration, rehearse **THANK YOU** first and **HELLO** second. HELP and SORRY need more evidence. Review complete training and validation HELP clips alongside their tracked starts and ends before revising its cutoff. All original media hashes matched the inventory. The reproducible local outputs are `model/trained/word_signs_online_v3/model.json`, `evaluation.json` and `comparison.json`. [Launch and audit commands](../README.md#train-word-mode-from-public-isl-videos)

## Face-aware greetings v4

A webcam THANK YOU was reported as HELLO. The saved v3 matcher compares only references with the same retained hand count. All 28 THANK YOU references use two hands. Six of the 22 HELLO references use one. When a completed segment retains one track, v3 cannot even score THANK YOU. Its hand encoder also removes the clip's median wrist position. A saved trace of the reported webcam event was unavailable. A controlled one-track replay below reproduced the specific error.

### Signing location in the source videos

The investigation processed all 176 distinct, publisher-labeled INCLUDE and Amrita videos on their original presentation clocks. It retained the existing 115/32/29 training/validation/test assignment. All 71 target and 39 control training descriptors used the exact video hashes and windows of the v3 references. The following measurements use **training videos only**. At each paired frame, the signing point is the midpoint of the index and middle fingertips on the hand nearest the nose. The vertical axis points down relative to the eye line. Distances are in outer-eye spans. Each cell is the median across clips of its 10th-percentile measurement, so brief detector excursions have limited influence.

| Source and publisher label | Templates | Vertical fingertip position from nose | Distance to nose | Distance to mouth | Distance to chin |
| --- | ---: | ---: | ---: | ---: | ---: |
| INCLUDE HELLO | 15 | −0.85 | 1.15 | 1.43 | 1.80 |
| INCLUDE THANK YOU | 14 | +0.78 | 0.92 | 0.63 | 0.51 |
| Amrita HELLO | 7 | −1.87 | 0.95 | 1.27 | 1.73 |
| Amrita THANK YOU | 14 | −0.29 | 0.31 | 0.35 | 0.78 |
| Amrita HELP | 10 | +1.97 | 2.00 | 1.70 | 1.27 |
| Amrita SORRY | 11 | +2.31 | 2.43 | 2.14 | 1.64 |

HELLO reached higher relative to the nose than THANK YOU in both sources. THANK YOU came closest to the projected chin in INCLUDE and to the nose/mouth region in Amrita. These are image-plane measurements. Physical contact and depth remain unverified. HELP and SORRY both stayed substantially lower by this measure and had data from just one publisher. Their accepted hand-only decisions take priority. [INCLUDE publisher videos and annotations](https://zenodo.org/records/4010759) · [Amrita SLR v1](https://data.mendeley.com/datasets/dtg9s785v8/1)

The ISLRTC dictionary lists **two THANK YOU variants**, as well as HELLO, HELP and SORRY. Google Drive returned “Quota exceeded” for each of the five videos. Their titles and IDs were verified. Their movements could not be checked against the publisher clips in this run. The original 176 dataset reviews remain pending. [Dictionary](https://islrtc.nic.in/isl-dictionary/) · [THANK YOU](https://drive.google.com/file/d/1cZR2VpPZqc_DUKYBQAk2VBi_nkv9RcKG/view) · [THANK YOU, sign 2](https://drive.google.com/file/d/1WChCK1nr8tSBZwG3pYTlLYTx7GOJRe3A/view) · [HELLO](https://drive.google.com/file/d/1q25_z8OFiFiWlSAKuESn4mw9Cytpxmr3/view) · [HELP](https://drive.google.com/file/d/1gOcGWvH7K9KADpVCQL27auAbzFl3OrG8/view) · [SORRY](https://drive.google.com/file/d/11Rg-S5AWw_6tiFSW-vysz8D-uVJBiSkM/view)

Head movement varied by source. The median within-clip nose displacement between coordinate percentiles 10 and 90 ranged from 0.13 to 0.23 eye spans across the four Amrita words. It was 0.56 for INCLUDE HELLO and 0.47 for INCLUDE THANK YOU. Median eye-line roll ranges were 1.8–2.5° for Amrita and 8.9°/4.8° for the two INCLUDE greetings. V4 uses head position, scale and roll to normalize signing location. The data and annotations do not establish a requirement for a head-motion or facial-expression classifier.

### Face tracking and decisions

Full-frame detection found one usable face on 1,818/4,187 sampled frames. A development probe of the wide, upright signing videos found smaller faces when the detector was given an upper-center crop. Using that fixed crop, with the same MediaPipe thresholds, produced **4,185/4,187** successful calls (99.95%). INCLUDE had 1,370/1,370 and Amrita had 2,815/2,817. The mesh is mapped back into the original hand coordinate system. On the 12,460 video frames, 8,311 had hands and 8,305 paired at least one hand with a current face anchor. The cropped detector can miss an off-center signer. Multiple faces in the crop, a failed inference or an expired observation provide no anchor.

The feature channel measures fingertip and palm position relative to the nose, fingertip distances to nose, lip midpoint and chin, and movement across chronological thirds. It corrects aspect ratio, translation, scale and roll. It requires at least six paired frames, at least 65% coverage of the segment and two observations in each third. Recent anchors can be reused for less than 100 ms. The face matcher uses the same completed segment as the hand model.

With adequate face evidence, a single observed hand can compete against either hand of a real two-hand reference. A greeting needs agreement between the spatial vote and the joint hand/face vote, including the existing runner-up and control margins. An uncorroborated hand-only greeting can be withheld when its location clearly favors the other greeting. The joint distance adds half the mean absolute spatial descriptor difference to the hand-phase distance. Its own validation cutoffs used the existing complete-window, competing-word, control and truncated-prefix policy. The complete hand-only matcher remains available when face evidence is missing. Face processing runs only when the face-aware Word Mode model is selected.

### Paired results

Natural validation target accuracy improved from **18/21 to 19/21** in isolated scoring and **14/21 to 16/21** in live replay. The extra successes were HELLO. The same cross-hand matching experiment with the face channel disabled scored 18/21 and 14/21. Both greetings' joint cutoffs were frozen before v4's test replay. The historical v3 test results were already known.

| Frozen test measure | Hand-only v3 | Face-aware v4 |
| --- | ---: | ---: |
| HELLO, isolated / live | 4/6 · 4/6 | 4/6 · 4/6 |
| THANK YOU, isolated / live | 6/7 · 6/7 | 6/7 · 6/7 |
| HELP, isolated / live | 0/3 · 0/3 | 0/3 · 0/3 |
| SORRY, isolated / live | 1/3 · 1/3 | 1/3 · 1/3 |
| All target words, isolated / live | 11/19 · 11/19 (57.9%) | 11/19 · 11/19 (57.9%) |
| Unknowns withheld, isolated / live | 10/10 · 10/10 | 10/10 · 10/10 |
| First-60% target prefixes withheld | 19/19 | 19/19 |
| Targets producing a live segment | 14/19 | 14/19 |
| Unseen Amrita recording group, isolated / live | 4/11 · 4/11 | 4/11 · 4/11 |

**Natural held-out confusion matrix.** The counts below apply to each of the four model/protocol combinations. Accepted and withheld clip identities for each protocol are in the local evaluation JSON.

| Publisher label | HELLO | THANK YOU | HELP | SORRY | Withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| HELLO | 4 | 0 | 0 | 0 | 2 |
| THANK YOU | 0 | 6 | 0 | 0 | 1 |
| HELP | 0 | 0 | 0 | 0 | 3 |
| SORRY | 0 | 0 | 0 | 1 | 2 |
| Unknown | 0 | 0 | 0 | 0 | 10 |

**Hand-loss diagnostic.** For each isolated two-hand clip, retain the reassociated hand with the greater wrist excursion and rerun the encoder on the original time window. This uses real observations at evaluation time only. The following outcomes concern the seven held-out THANK YOU videos.

| Matcher | THANK YOU | HELLO | Withheld |
| --- | ---: | ---: | ---: |
| v3 | 0 | 3 | 4 |
| v3 plus cross-hand matching with its own validation cutoff, face channel disabled | 2 | 3 | 2 |
| v4 | 4 | 1 | 2 |

On the equivalent five validation THANK YOU probes, v4 returned four correct and one withheld, compared with one HELLO and four withheld under v3. On natural clips, zero held-out THANK YOU → HELLO errors occurred with either model. Removing all face observations reproduced every v3 decision on 32 validation and 29 test videos in both protocols. The independent Amrita test group includes six controls which both models withheld. INCLUDE preserves publisher splits but lacks verified recording-group IDs. Signer-independent performance remains unknown.

Local CPU measurements in the extraction pass were **10.13 ms median and 11.63 ms p95 per sampled face call**, or **3.40 ms amortized per decoded video frame**. These times cover cropping, conversion and face inference. Live webcam FPS and the rate of naturally occurring hand loss have not been measured. Two fits reproduced the same model SHA-256, `b4987dad8c1d4997902f8293adbcc2f913aff370afc0feae5b9ae2872ca04df9`. The saved candidate and full paired trials are in `model/trained/word_signs_online_v4/`. The practical next check is a short live rehearsal with diagnostics enabled, comparing the retained hand count, face coverage and hand-only vote on any repeat error. [Launch and reproduction commands](../README.md#train-word-mode-from-public-isl-videos)

## Expanded public word dataset and v5

### Publisher and license audit

| Release | Verified coverage and disposition |
| --- | --- |
| INCLUDE, Zenodo 4010759 | The full pinned label map has exact HELLO and THANK YOU, 21 clips each, and has no exact HELP or SORRY. The existing import already used the available target clips and GOOD MORNING controls. Original publisher partitions and license provenance are retained. CC BY 4.0. [Release](https://zenodo.org/records/4010759) · [Publisher label map](https://github.com/AI4Bharat/INCLUDE/blob/df348f4a640060d4d39f02556d9f96851e8c46c7/label_maps/label_map_include.json) |
| Amrita SLR v1 | The existing import already includes all four selected classes and two control labels from the published archive. The authors describe seven signers and variation in cameras, environments, framing and posture. The available filenames cannot establish a clip-to-signer mapping. CC BY 4.0. [Release](https://data.mendeley.com/datasets/dtg9s785v8/1) |
| Emergency ISL v1 | Downloaded the authors' two original archives, HELP and CALL, totaling 645,738,342 bytes. Both matched the publisher's SHA-256. Each contains two raw takes for each of 26 participant codes. CALL is an unknown control; the publisher label remains `call`. The lab setup used a fixed camera and black board. The publisher also provides cropped copies of the same material. CC BY 4.0 with attribution, a license link and disclosure of changes. [Adithya and Rajesh, 2020](https://doi.org/10.17632/2vfdm42337.1) · [License](https://creativecommons.org/licenses/by/4.0/) |
| PES Indian Sign Language Video Dataset v1 | Acquired 20 original HELLO and 20 original THANK YOU recordings via the public ZIP. Each selected member passed its ZIP CRC and has a saved SHA-256. Left/right tilt variants and the separate sample-reference directory were excluded. The author listing reports four contributors for the release, with no verified clip-to-signer mapping for these classes. Both classes were held out together as one publisher block. The uploader lists MIT for the release. Only author-recorded members were selected. [Publisher release](https://www.kaggle.com/datasets/prasadshet/indian-sign-language-video-dataset) · [Authors' paper](https://doi.org/10.1007/978-981-97-6992-6_19) · [MIT terms](https://opensource.org/license/mit) |
| ISLAN | The publisher's inventory is English alphanumeric signs. It provided no target word videos. [Release](https://data.mendeley.com/datasets/rc349j45m5/1) |
| ISLRTC dictionary | The earlier investigation located entries for all four terms and two THANK YOU variants. The publisher-linked video downloads were quota-limited. No reference video entered the dataset. [ISLRTC dictionary](https://islrtc.nic.in/isl-dictionary/) |
| FDMSE-ISL | A 20-signer isolated corpus with synchronized views and published signer-disjoint partitions. The publisher requires approved institutional access for academic and non-commercial research and prohibits redistribution. No protected files were accessed. [Dataset description](https://cs.rkmvu.ac.in/~isl/dataset.html) · [Access terms](https://cs.rkmvu.ac.in/~isl/isl-dataset/) |
| CISLR and iSign | The CISLR authors' GitHub release describes CC BY-NC, and its Hugging Face media and annotation files are gated. The iSign publisher files were likewise unavailable without authentication. Neither was acquired. [CISLR publisher](https://github.com/Exploration-Lab/CISLR) · [CISLR access](https://huggingface.co/datasets/Exploration-Lab/CISLR) · [iSign](https://huggingface.co/datasets/Exploration-Lab/iSign) |
| ISL-CSLTR | The CC BY 4.0 archive index lists 687 sentence-level video files and separate word-level stills. The relevant sentences include “can I help you,” “thank you so much,” and “I am so sorry to hear that.” The gloss CSV describes whole sentences, so these clips were left out of the isolated benchmark. [Publisher release](https://data.mendeley.com/datasets/kcmpdxky7p/1) |
| Other open listings | The Kaggle Greetings release identifies itself as an INCLUDE subset. IDSLD lists HELLO with derivations from base clips and gives no specific reuse license in its description. Two Creative Commons everyday-phrase collections describe their media as static images. These listings supplied no additional independent word videos for this run. [INCLUDE subset](https://www.kaggle.com/datasets/manojkumarcs28/indian-sign-language-greetings-video-dataset) · [IDSLD](https://www.kaggle.com/datasets/pratikshadewarde/indian-dynamic-sign-language-dataset) · [Everyday phrases](https://data.mendeley.com/datasets/w7fgy7jvs8/3) · [Common phrases](https://data.mendeley.com/datasets/y8vg69brn2/1) |

### Split and review protocol

The import records source URLs, release, original class and filename, checksums, split basis and any verified participant codes. It retains the parent's inventory hash. SHA-256 duplicates are collapsed globally. Five evenly spaced frame hashes and duration screen for possible re-encodes or related recordings. These matches are conservative review flags and can include distinct clips from the same setup. Links through hashes, signer codes and recording groups are resolved before assigning splits. When a linked group crosses an existing split, the expanded inventory withholds the linked entries from earlier partitions and keeps its most protected pinned split. There is no promotion into training and the old inventory remains available as published.

The Emergency recordings use source-scoped participant codes. All HELP and CALL takes for the same code go to one split. The entire PES greeting selection stays in testing. This provides a held-out source test, while distinct signer counts for PES remain unknown. Amrita's filename groups remain approximate, and the INCLUDE official partition has no verified signer mapping.

Frame clocks, hand tracking and track reconnection use the existing decoder and Word Mode encoders. Reuse verifies the source digest, model and appropriate landmark clocks. Face anchors are sampled every 100 ms separately from the hands. A technical window may fail because of insufficient coverage, fragments, gaps, instability or duration. The expanded inventory records these reasons per clip. Public labels and pending reviews do not establish the form or completeness of a sign.

The local reviewer plays the original video next to the cached hand tracks, lets the reviewer adjust bounds, and records acceptances, poor quality, incomplete signs, incorrect labels and questionable variants separately. Only accepted clips are eligible by default. The explicit publisher-baseline switch allows pending clips for a provisional experiment and still excludes manual rejects, label errors and variants. [Import, review and reproduction commands](../README.md#expanded-public-video-evaluation-v5)

### Prepared inventory

| Word or control | Usable training | Usable validation | Usable testing | Requested target |
| --- | ---: | ---: | ---: | --- |
| HELLO | 14 | 7 | 26 | 60 / 15 / 30 |
| THANK YOU | 22 | 4 | 27 | 60 / 15 / 30 |
| HELP | 40 | 14 | 13 | 60 / 15 / 30 |
| SORRY | 11 | 3 | 3 | 60 / 15 / 30 |
| Unknown controls | 66 | 20 | 20 | — |

The 144 acquired originals added 50 usable Emergency HELP clips, 51 CALL controls, and all 40 PES greetings after three newly found exact duplicates were excluded. The expanded manifest contains **327 inventory rows, 295 active videos, and 290 technically usable windows**. Across old and new sources, it excludes ten exact duplicates and withholds 22 earlier INCLUDE clips because of possible relationships crossing the inherited splits. The fingerprint screen produced 53 possible pairs and seven conflicting components. For active videos, three windows failed because of unstable tracks, one because of low coverage, and one because of a tracking gap. All 295 active clips were pending human review and there were zero manual rejections. None of the four words met every requested split total.

There are **26 source-scoped signer codes**, all from Emergency ISL, split 16/5/5. The 32 group keys comprise those 26 participant groups, five inferred Amrita groups, and the one conservative PES source block. Counts are 18 training, seven validation and seven test group keys. INCLUDE signer and recording-group IDs remain unknown. The final import reused 255 hand sequences and 255 face caches from previous processing. The provenance, hashes, original labels, withheld reasons and split links live in the expanded inventory.

### Validation and model selection

The phase candidate fitted 87 target templates and 66 unknown controls using training clips only. Training self-match accuracy was omitted since each clip is its own template. The same validation videos were used to compare the two phase models and a hand-only temporal trajectory matcher. Selection minimized unknown accepts first, then weighted live macro recall twice as heavily as isolated macro recall and penalized accepting a truncated prefix. The face-phase profile won on validation. The face features assist the two greetings and fall back to hand-only recognition when the face channel is missing.

| Profile | Validation isolated | Validation live replay | Test isolated | Test live replay | Test first-60% prefixes withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hand-only ordered phases | 22/29 | 12/29 | 15/69 | 8/69 | 67/69 |
| Face-aware ordered phases (v5) | 23/29 | 14/29 | 25/69 | 8/69 | 67/69 |
| Hand-only temporal trajectory | 19/29 | 6/29 | 16/69 | 2/69 | 56/69 |

All three variants withheld all 20 validation and all 20 test unknown controls in both protocols. The v5 prefix probe accepted two HELP clips. V4 withheld all comparable prefixes. Prefixes use the first 60% of already recorded target windows, scored only for evaluation. The public test set contains no separately annotated incomplete takes.

### Paired evaluation and generalization

| Common target clips | V4 isolated | V5 isolated | V4 live replay | V5 live replay |
| --- | ---: | ---: | ---: | ---: |
| Historical v4 cohort, all original targets | 11/19 | 7/19 | 11/19 | 8/19 |
| Original cohort after the stricter relationship screen | 6/13 | 6/13 | 5/13 | 5/13 |
| Newly acquired held-out clips | 12/50 | 18/50 | 4/50 | 0/50 |
| All comparable targets after screening | 18/63 | 24/63 | 9/63 | 5/63 |

Nine original test rows, including six targets and three controls, had a possible relationship to development rows from the v4 inventory. The historical line shows the same original clips for both models. The stricter lines leave those nine rows out of the paired comparison. The full expanded v5 test still includes the historical rows because its fit withheld the related earlier-partition rows. On the 17 strictly comparable unknowns, v4 falsely accepted three and v5 zero in isolated scoring. Both withheld all 17 in live replay.

V5 scored **25/69 (36.2%) isolated** and **8/69 (11.6%) live replay** across the full target test. Including the 20 unknown controls, the scores were **45/89 (50.6%)** and **28/89 (31.5%)**. All v5 target errors were withholdings. Each confusion cell below shows isolated / live-replay counts. Precision is defined as zero when the model emits no predictions of a class.

| Publisher label | HELLO | THANK YOU | HELP | SORRY | Withheld | Isolated precision / recall / F1 | Live precision / recall / F1 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| HELLO | 11 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 15 / 23 | 100% / 42.3% / 59.5% | 100% / 11.5% / 20.7% |
| THANK YOU | 0 / 0 | 5 / 4 | 0 / 0 | 0 / 0 | 22 / 23 | 100% / 18.5% / 31.3% | 100% / 14.8% / 25.8% |
| HELP | 0 / 0 | 0 / 0 | 8 / 0 | 0 / 0 | 5 / 13 | 100% / 61.5% / 76.2% | 0% / 0% / 0% |
| SORRY | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 2 / 2 | 100% / 33.3% / 50.0% | 100% / 33.3% / 50.0% |
| Unknown | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 20 / 20 | — | — |

| V5 test slice | Isolated correct | Live replay correct | Targets with a live segment |
| --- | ---: | ---: | ---: |
| All target clips | 25/69 | 8/69 | 54/69 |
| One retained hand in the isolated window | 6/11 | 1/11 | 2/11 |
| Two retained hands in the isolated window | 19/58 | 7/58 | 52/58 |
| Seven held-out group keys with usable target clips | 22/61 | 4/61 | 46/61 |
| Emergency, five held-out participant codes | 8/10 | 0/10 | 0/10 |
| PES, whole-source holdout | 10/40 | 0/40 | 40/40 |

Nine live-replayed unknowns reached the classifier and it withheld all nine. The HELP gain came from the hand channel on the new Emergency clips, where the live boundary detector found no completed segment. All 40 PES clips produced live segments. Twenty-two were withheld by the control comparison and 18 by the distance limit. The face channel added nine HELLO and one THANK YOU acceptances in isolated test scoring and changed no live test totals. The detector found one usable face on **5,460/8,037** calls overall, including **1,693/1,693** PES calls and **10/2,585** Emergency calls. Low Emergency face coverage therefore leaves HELP evaluation primarily hand-only.

The Emergency result is signer-disjoint for that corpus based on its participant codes. The other group results cannot establish signer independence across the full corpus. These are provisional publisher-label video scores. Real webcam performance is still unmeasured. The isolated gains and improved unknown rejection do not carry over to the live target scores, so v5 remains a separate opt-in candidate. Detailed per-clip outcomes are stored in `model/trained/word_signs_online_v5/evaluation.json`. [Launch and reproduction commands](../README.md#expanded-public-video-evaluation-v5)

## Live Word boundary audit

**Five additional HELP clips reached the text output in replay.** Using the same v5 weights and cutoffs, the opt-in held finish increased correct live events from 5/63 to 10/63 on the protected shared benchmark and from 8/69 to 13/69 on the full expanded test. Every previous live success was retained. No target produced a wrong word or a duplicate event on the expanded test.

### Where the paths diverged

The importer decodes presentation-order frames and runs the hand tracker once per frame. The isolated path encodes the first through last hand observations in each pending publisher clip. The camera path accumulates observations until a physical boundary closes the window. At that point both paths reconnect tracks, resample the hands over 24 steps, measure shape and wrist travel across thirds and score the window against the fitted references. Greeting models can also score hand position relative to the face. The camera delivers an accepted word once to the UI. The audit replayed this camera event path and checked scores, decisions and clip IDs against the saved v4 and v5 reports.

- **Emergency HELP.** On the ten test clips, at least one hand was tracked on all 791 frames, with at most 34 ms between observations. Seven clips had a single persistent ID and three had two IDs. The baseline acquired its initial resting pose on all ten. None produced the required sustained two-palm excursion, four-palm lift, or hand-free release. All ten ended in `word_collecting`. The live matcher received zero windows. The isolated matcher accepted eight, with distances 0.137–0.297 against the fitted HELP cutoff of 0.355. Only one frame had a face anchor across the ten clips.
- **PES HELLO and THANK YOU.** Every one of the 40 videos reached the baseline matcher through `lowered_to_rest`. The window ended 233–1,233 ms before the last tracked hand, with a median difference of 550 ms. All 5,044 frames had face anchors. All 40 window changes altered the hand features. The resulting scores lost 22 decisions to the control comparison and 18 to the distance limit. Ten HELLO clips that had passed in isolation were among these losses. On those ten, diagnostic substitutions recovered four votes when only the full-window face descriptor was restored, three when only the full-window hand features were restored, and zero when only duration was restored. The substitutions were offline comparisons. The human sign endpoint is still unknown.
- **Other sources.** The existing live boundary gave the same six windows as isolated scoring on the six segmented Amrita targets. It ended 200–560 ms earlier on the eight INCLUDE targets. The held-finish rule changed no live events in either source.

### Corrected live boundary

The additional boundary measures the wrist and five fingertips in palm-length units. It requires a settled start for 240 ms, a sustained small movement for 100 ms and a stable finish for 500 ms. The median displacement across the six points must reach 0.35 palm lengths on at least one hand. During a hold the median displacement on each hand must stay within 0.14 palm lengths of its hold reference. Changes in visible IDs, missing hands and invalid observations interrupt the evidence. Large excursions use the existing return and release rules. End of video never supplies a finish.

Each sign gets at most one held-finish proposal. The existing matcher applies its hand count, distance, runner-up, control and optional face checks. An accepted proposal latches until a real release. A rejected proposal keeps the accumulated frames available for a conventional completion. On development data this changed HELP from 2/15 to 5/15 and overall live accuracy from 14/29 to 17/29. All 20 validation controls were withheld. The rule was frozen before scoring the corrected candidate on the known test cohort. The local benchmark records the input hashes, per-clip timestamps, hand counts, track IDs and gaps, descriptor comparisons, scores and delivered events. [Reproduction commands](../README.md#expanded-public-video-evaluation-v5)

### Paired test results

The shared cohort has 63 targets and 17 unknown controls. Nine testing rows with a potential link to v4 development data stay outside this comparison. The full v5 test has 69 targets and 20 controls. The split assignments and publisher labels are the original pins from the v5 evaluation.

| Shared cohort | V4 | V5 | V5 + held finish |
| --- | ---: | ---: | ---: |
| Isolated correct | 18/63 (28.6%) | 24/63 (38.1%) | 24/63 (38.1%) |
| Live correct | 9/63 (14.3%) | 5/63 (7.9%) | 10/63 (15.9%) |
| Targets with a live segment | 48/63 | 48/63 | 53/63 |
| Isolated / live outcome agreement, including joint rejections | 54/63 | 44/63 | 49/63 |
| Unknowns withheld, isolated / live | 14/17 · 17/17 | 17/17 · 17/17 | 17/17 · 17/17 |
| First-60% prefixes withheld, isolated / live | 63/63 · 63/63 | 61/63 · 63/63 | 61/63 · 63/63 |

Each confusion-matrix cell below lists counts in **v4 / v5 / v5 with held finish** order. Withheld includes clips that supplied zero segments. Each row's diagonal divided by its clip count gives per-word accuracy.

| Shared protocol and true label | HELLO | THANK YOU | HELP | SORRY | Withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolated HELLO (23) | 13/11/11 | 0 | 0 | 0 | 10/12/12 |
| Isolated THANK YOU (24) | 0 | 4/4/4 | 0 | 0 | 20/20/20 |
| Isolated HELP (13) | 0 | 0 | 0/8/8 | 0 | 13/5/5 |
| Isolated SORRY (3) | 0 | 0 | 0 | 1/1/1 | 2/2/2 |
| Isolated unknown (17) | 3/0/0 | 0 | 0 | 0 | 14/17/17 |
| Live HELLO (23) | 5/1/1 | 0 | 0 | 0 | 18/22/22 |
| Live THANK YOU (24) | 0 | 3/3/3 | 0 | 0 | 21/21/21 |
| Live HELP (13) | 0 | 0 | 0/0/5 | 0 | 13/13/8 |
| Live SORRY (3) | 0 | 0 | 0 | 1/1/1 | 2/2/2 |
| Live unknown (17) | 0 | 0 | 0 | 0 | 17/17/17 |

| Full expanded test | Isolated, both | Original v5 live | V5 + held finish live |
| --- | ---: | ---: | ---: |
| HELLO | 11/26 | 3/26 | 3/26 |
| THANK YOU | 5/27 | 4/27 | 4/27 |
| HELP | 8/13 | 0/13 | 5/13 |
| SORRY | 1/3 | 1/3 | 1/3 |
| All targets correct | 25/69 (36.2%) | 8/69 (11.6%) | 13/69 (18.8%) |
| All targets with a segment | 69/69 | 54/69 | 59/69 |
| One retained hand | 6/11 | 1/11 | 4/11 |
| Two retained hands | 19/58 | 7/58 | 9/58 |
| Known recording groups, seven held-out groups | 22/61 | 4/61 | 9/61 |
| Emergency HELP, five held-out participants | 8/10 | 0/10 | 5/10 |
| Unknown controls withheld | 20/20 | 20/20 | 20/20 |
| First-60% probes withheld | 67/69 | 69/69 | 69/69 |

All full-test errors were withholdings. Isolated and live target outcomes now agree on 51/69 clips, up from 46/69. The five added HELP events span three held-out participants. Their scores ranged from 0.141 to 0.327 and the events arrived 2.00–2.47 seconds into their recordings. The other five Emergency clips yielded no new segment. All three Amrita HELP clips ranked HELP first in isolation, with distances of 0.420, 0.528 and 0.721 above the 0.355 cutoff. One reached the live matcher and scored 0.721. Only Emergency has verified participant-level separation.

Ten of the 20 unknown controls reached the corrected live matcher and all ten were rejected. The isolated prefix probe still accepted two HELP prefixes. The causal prefix probe counts any live event delivered through the first 60% of the actual sign window, including the original leading frames. All 69 causal replays withheld. This dataset has no independently annotated incomplete-sign takes. Turning off face context in the corrected path gave 15/69 isolated and 13/69 live, compared with 25/69 and 13/69 with face context. The five new HELP events used hand evidence alone.

### Timing and next check

The raw-media audit decoded all 89 originals and checked their SHA-256, dimensions, frame counts and source presentation clocks. Fresh tracking matched every cached hand count, track ID, hand landmark observation and face anchor on 8,591 frames. Fresh and cached inputs gave the same delivered words. An 87-frame development video also passed through the complete camera worker with its recorded clock and produced one stable HELP event at 2,366 ms. Timing below includes decoding, both CPU detectors and the camera word update. Each comparison shares the same decoded observations. Model startup, screen drawing and webcam capture are outside the measurement.

| Offline processing | Mean ms/frame | Median ms/frame | p95 ms/frame | Processing FPS |
| --- | ---: | ---: | ---: | ---: |
| V4 | 37.26 | 35.22 | 53.92 | 26.84 |
| V5 | 37.39 | 35.33 | 54.02 | 26.75 |
| V5 + held finish | 37.36 | 35.39 | 53.92 | 26.77 |

All 295 active clips await human review. Test the opt-in held finish on the webcam with complete HELP signs, still poses, interrupted movements and unrelated signs. Record the accepted event and boundary for each attempt. For the remaining greeting gap, review PES examples alongside their live and isolated endpoints before changing the greeting matcher. Use fresh validation material for any subsequent boundary selection. [Webcam launch and benchmark commands](../README.md#expanded-public-video-evaluation-v5)

## Body-relative word measurements

The developer's webcam test with v5 and the held finish produced HELLO, approximately one HELP per ten attempts, and no THANK YOU or SORRY. There is no saved trace from those attempts. The public videos below identify specific failure stages to check on the webcam. The three older webcam logs predate v5.

### Where v5 loses the public signs

The camera and replay use the same word segmenter. V1 represents hand trajectories relative to median wrist position and palm size. V2 adds hand reassociation, visibility masks and separate shape and motion costs. V3 compares phases and detects a return toward rest. V4 adds eye-span-normalized fingertip and palm positions and fingertip distances to the nose, mouth and chin. V5 uses expanded references and validation-selected limits. Face evidence can resolve the two greetings. The opt-in held finish changes when the live matcher can score a segment. None of these inputs locates the hands relative to the torso.

| Frozen test target | Isolated correct | Held-finish replay correct | What happened to the other attempts in replay |
| --- | ---: | ---: | --- |
| HELLO | 11/26 | 3/26 | Two clips ended without a scored segment. HELLO ranked first on all 24 scored clips. A competing control withheld 15, and six exceeded the distance limit. |
| THANK YOU | 5/27 | 4/27 | All 27 produced a segment. All 20 PES clips ranked HELLO first and were withheld, 13 by distance and seven by a control. Three INCLUDE clips ranked THANK YOU first and exceeded the limit. |
| HELP | 8/13 | 5/13 | Five Emergency clips ended while the segmenter was collecting and two Amrita clips ended during release. One Amrita segment ranked HELP first at distance 0.721 against a 0.355 limit. |
| SORRY | 1/3 | 1/3 | One ended during release. The other scored SORRY first at 0.227 against a 0.162 limit. |

No wrong word reached the display on these 69 targets. The full-test totals were 25/69 isolated and 13/69 live. V5 and the diagnostic path both withheld all 20 unknown controls and delivered zero events through the first 60% of the 69 target windows. The isolated prefix test previously accepted two partial HELP clips. [Held-finish benchmark](#live-word-boundary-audit)

### Which measurements were available

The prototype samples Pose Landmarker Lite every 200 ms. It uses both visible shoulders to establish origin, scale and roll in the image plane. Positive vertical coordinates point down. Two reliable hips allow an **estimated** upper-chest point a third of the way from the shoulders toward the hip midpoint. A missed sample, ambiguous person or unreliable shoulder pair clears the reference. The most recent successful sample can be reused for less than 200 ms. Physical contact and movement toward the camera cannot be determined from these 2-D measurements.

Each hand gets wrist and palm coordinates and distances. A window records palm displacement between the first and final thirds, excursion, observed time near the chest, and winding on a continuous path with observable radius. A terminal position requires consecutive observations in the final sixth of the window, capped at 180 ms. Two-hand separation requires both hands together at the end. A usable track needs observed intervals covering at least 65% of the window and observations in every third. Missing hands, missing shoulders, raw ID changes and gaps over 180 ms break timing and winding evidence. The active track is the eligible hand with the larger excursion.

The camera logs raw detector IDs. Window summaries use the same hand reassociation as v5 and list the contributing raw IDs. This distinction mattered on INCLUDE. Grouping by raw IDs alone yielded zero shoulder trajectories on its four test THANK YOU clips. Reassociation recovered all four. On the four test HELLO clips, median 10th-percentile palm height was 1.75 spans **below** the shoulders using raw IDs and 0.53 spans **above** after reassociation. A continuously visible support hand can otherwise dominate the measurement.

The extraction matched the original video hashes and hand clocks on all **295 active clips and 23,906 frames**. Hands were observed on 19,687 frames (82.4%), face anchors were available on 16,262 (68.0%), shoulders on 17,180 (71.9%), and an upper-chest estimate on 9,984 (41.8%). A hand and shoulders coincided on 13,099 frames (54.8%). On the remaining 6,726 frames without usable shoulders, the tracker reported no pose on 3,351, unreliable shoulders on 2,957 and multiple people on 418. Frame coverage includes references held between pose calls.

| Target windows by original split | Videos | Usable v5 hand encoding | Face descriptor available | Shoulder trajectory available |
| --- | ---: | ---: | ---: | ---: |
| Training | 91 | 87 | 60 | 61 |
| Validation | 29 | 28 | 19 | 18 |
| Testing | 69 | 69 | 59 | 57 |

| Test word | Shoulder trajectory | Chest dwell measurable | Active-hand endpoint | Two-hand endpoint | Median palm height in shoulder spans¹ | Median fingertip-to-chin distance in eye spans¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HELLO | 25/26 | 25/26 | 25/26 | 23/26 | −0.73 | 1.78 |
| THANK YOU | 26/27 | 24/27 | 25/27 | 24/27 | −0.10 | 0.33 |
| HELP | 3/13 | 0/13 | 3/13 | 1/13 | +0.54 | 1.92 |
| SORRY | 3/3 | 0/3 | 3/3 | 0/3 | +0.18 | 1.61 |

¹ Median across eligible clips of each window's 10th-percentile measurement. The palm comes from the more mobile retained hand. The existing face descriptor uses the fingertips of the hand nearest the nose. Of the test clips with one encoded hand, 3/11 yielded a shoulder trajectory. Of the clips with two encoded hands, 54/58 yielded at least one trajectory, 50 retained both and 48 had simultaneous endpoints.

### What the four words support

**THANK YOU and SORRY.** Amrita alone contains both labels. THANK YOU reached higher relative to the shoulders in all 154 training pairs (14 × 11 clips), all nine validation pairs (3 × 3), and all six measurable test pairs (2 × 3). V5's existing chin distance ordered the same pairs and all nine available test pairs when using face evidence alone. These are repeated comparisons of a few clips. Amrita has no verified clip-level signer IDs. There is evidence of a spatial difference and no demonstrated extra discrimination from shoulders on this comparison.

The time of closest approach also varied by release. For THANK YOU, median fingertip-to-chin distances in the first, middle and final thirds were 0.84, 0.88 and 3.45 eye spans in Amrita training. INCLUDE training gave 8.60, 1.16 and 7.68. PES testing gave 7.87, 0.44 and 8.38. A single starting-pose rule would be sensitive to where a publisher clip begins. Chest dwell was measurable in only two of 11 training SORRY clips and zero of six validation and test clips. One of the two training SORRY trajectories eligible for winding made a near-closed turn. Controls also produced turns. A circular-motion requirement lacks support here.

**HELP.** A shoulder-relative excursion of 0.52–0.97 spans and a terminal palm position were measurable in all three Amrita test clips. Only one yielded a joint two-hand endpoint. Emergency is the only source with verified participant separation. Shoulder trajectories were available on 5/30 training HELP clips, 0/10 validation clips and 0/10 test clips from five held-out participants. In their 791 test signing-window frames only 99 had a usable shoulder pair. The rest had no pose (268), unreliable shoulders (284), or multiple detected people (140). V5 still recognized five of those ten live. Requiring torso evidence would lose working HELP events.

**HELLO.** The diagnostic preserved all three accepted test replays. The maintainer's successful webcam observations and the PES rejections illustrate why the source holdout cannot establish webcam performance. All 295 publisher-labelled clips are pending human review. Regional equivalence, genuine sign completion, label errors and the developer's signing variant remain unverified.

### Runtime and next step

Fresh paired replay used the same 89 originals and 8,591 source timestamps for both paths. Hand counts, track IDs, hand landmarks and face anchors matched their pinned caches. V5 produced identical per-frame decisions, displayed events, accepted events and distances with or without the body diagnostic. The pose sample itself took 29.51 ms median and 41.98 ms p95 over 4,188 calls in the corpus extraction.

| CPU replay with held finish | Mean ms/frame | Median ms/frame | p95 ms/frame | Processing FPS |
| --- | ---: | ---: | ---: | ---: |
| V5 | 42.68 | 40.53 | 61.83 | 23.43 |
| V5 plus torso measurement | 48.16 | 40.86 | 86.15 | 20.76 |

These timings include decoding, hand and face detection, word decisions and the optional pose work. Webcam capture, UI rendering, text logging and startup are outside the measurement. Keep shoulders available as an opt-in diagnostic. Before fitting another model, log timestamped attempts of the four words, then compare a failed attempt and a successful HELLO with the publisher reference and the live boundary. A missing boundary and a scored rejection call for different fixes. [Webcam diagnostic and reproduction commands](../README.md#diagnose-a-word-mode-webcam-attempt)

## Full Hand, Face and Body-Aware Word Model (`word_signs_body_v1`)

### Simultaneous holistic extraction and coverage

Extracting `dataset/processed/words_online_holistic_v1` across all 295 active public clips (23,906 frames) with `FaceTracker` (crop + optional full-frame fallback, 100 ms interval), `UpperBodyTracker` (`min_confidence=0.35`, 120 ms interval, hip-based or shoulder-span chest estimate at 0.50 shoulder spans below shoulder midpoint) and `HandDetector` yielded:

- **Overall:** 19,687 hand frames, 12,268 hand+face frames, 13,602 hand+body frames, and 12,185 hand+face+body frames. On the 89 held-out testing clips (8,085 hand frames): **81.0% face-given-hand**, **83.6% body/chest/elbow-given-hand**, and **81.0% simultaneous hand+face+body coverage**.
- **By source (test hand frames):** `amrita` 99.6% face / 100% body; `include` 100% face / 100% body; `pes_greetings` 100% face / 100% body; **`emergency_isl` 0.26% face / 13.4% body**. Visual inspection confirms Emergency ISL films closely cropped torsos in front of a black board with heads cropped off the top edge, so face landmarks are genuinely absent there rather than dropped by a detector threshold.
- **Amortized extraction latency (CPU):** Face 4.58 ms/frame (12.75 ms median per active call), Pose 9.14 ms/frame (35.37 ms median per active call).

### Body-aware features, segmentation, and model

`recognition/word_body_features.py` extracts normalized, mirror-invariant temporal features (`HAND_FEATURE_NAMES` 31, `FACE_FEATURE_NAMES` 24, `BODY_FEATURE_NAMES` 24) while gating out stationary resting hands below the waist (`active_hand_count`): hand-to-chin/mouth/nose/forehead distances normalized by eye span, hand-to-shoulder/midpoint/chest torso coordinates normalized by shoulder width, dwell times near chin/mouth, chest, and above shoulders, trajectory/speed/duration, and two-hand separation and openness asymmetry. `BodyEndPoseHold` fixes the rigid `v5` end-hold failure on `HELP` and two-hand flickers without aborting above 2.0 palm lengths. `BodyAwareWordModel` combines calibrated per-modality logistic experts (`C=0.25`, weights `(1.0, 0.9, 1.1, 1.1)` selected strictly on validation) with per-class OOD prototype gating and cross-modality disagreement checks.

### Held-out testing evaluation: old `v5` vs `word_signs_body_v1`

No testing clips were used for training, threshold calibration, or hyperparameter selection. Live webcam accuracy on your own hardware remains unmeasured offline and requires live validation next.

| Metric (89 testing clips: 69 targets + 20 `OTHER` controls) | `v5` Isolated | `body_v1` Isolated | `v5` Live Replay (standard / held finish) | `body_v1` Live Replay |
| --- | ---: | ---: | ---: | ---: |
| Overall accuracy | 50.6% | **93.3%** | 31.5% / — | **86.5%** |
| Target-word accuracy | 25/69 (36.2%) | **63/69 (91.3%)** | 8/69 (11.6%) / 13/69 (18.8%) | **57/69 (82.6%)** |
| **HELLO** | 11/26 (42.3%) | **25/26 (96.2%)** | 3/26 (11.5%) | **22/26 (84.6%)** |
| **THANK YOU** | 5/27 (18.5%) | **27/27 (100.0%)** | 4/27 (14.8%) | **26/27 (96.3%)** |
| **HELP** | 8/13 (61.5%) | **8/13 (61.5%)** | 0/13 (0.0%) / 5/13 (38.5%) | **7/13 (53.8%)** |
| **SORRY** | 1/3 (33.3%) | **3/3 (100.0%)** | 1/3 (33.3%) | **2/3 (66.7%)** |
| Unknown (`OTHER`) false accepts | 0/20 (0.0%) | **0/20 (0.0%)** | 0/20 (0.0%) | **0/20 (0.0%)** |

- **Source-disjoint `pes_greetings` (unseen during training):** 40/40 (100%) isolated, 39/40 (97.5%) live replay (0/20 unknown FAs overall; `v5` missed all 20 PES `THANK YOU` clips).
- **Participant-disjoint `emergency_isl` (5 held-out participants):** 6/10 target isolated, 7/10 target live replay, 0/10 control false accepts.
- **Incomplete-sign 60% prefix rejection (69 test clips):** **63/69 (91.3%) withheld** in causal live replay (`THANK YOU`: 5, `HELP`: 1; many `amrita` 60% prefix windows contain full sign strokes before long trailing rest poses).
- **End-to-end test-media CPU benchmark (89 clips / 8,591 frames):** **19.82 FPS**, **50.46 ms mean** / **44.42 ms median** / **91.50 ms p95** per frame (hand 34.21 ms mean, amortized face 5.01 ms mean across 2,870 calls, amortized pose 10.21 ms mean across 2,246 calls).

## Expanded Body-Aware Word Model (`word_signs_body_v2`)

### Vocabulary audit, licenses, and split integrity

Target expansion audited **GOOD MORNING**, **YES**, **NO**, **PLEASE**, and **WELCOME** across the local/public verified ISL sources (`INCLUDE`, `Amrita`, `Emergency ISL`, `PES`, `ISLAN`, `Multimodal`, `RealSign`) without fabricating data or labels:

- **GOOD MORNING (added):** Promoted from cached `include/goodmorning` (`INCLUDE` `Greetings/51. Good Morning`, `CC-BY-4.0`) — **15 active holistic-tracked clips** (`10` training, `1` validation, `4` testing; `6` `related_split_conflict` takes excluded; 100% hand/face/body frame coverage).
- **WELCOME (added):** Promoted from cached `amrita/welcome` (`Amrita` `41.welcome`, `CC-BY-4.0`) — **20 active holistic-tracked clips** (`14` training, `3` validation, `3` testing across disjoint filename groups; 100% hand/face/body frame coverage).
- **YES, NO, PLEASE (unavailable — documented limitation):** Absent from all checked public/local verified ISL sources (`INCLUDE` 263 labels only has `Greetings/56. Pleased`, which is not `PLEASE`; `Amrita` external Mendeley download returns HTTP 403 here). Excluded rather than fabricated.
- **Unknown (`OTHER`) controls remaining:** **71 active clips** (`42` training, `16` validation, `13` testing across `amrita/good` and `emergency_isl/call`).

### Fixing `THANK YOU` vs `HELP` confusion and scalable v2 pipeline

- Validation stress analysis showed `word_signs_body_v1` triggered false two-hand pairing on desktop resting off-hands and relied on camera-angle-sensitive lateral nose/torso offsets (`tip_x_abs_nose_t1/t2`, `torso_disp_abs_x`), fingertip foreshortening (`dwell_face_upper`), waist-to-chin lead-in (`chin_approach_rise`), and return-ratio `straightness`.
- `word_signs_body_v2` refines idle off-hand suppression in `active_hand_count`, uses cleaned mirror-invariant `v2` schemas (`HAND_ACTIVE_V2_FEATURES`, `HAND_PAIR_V2_FEATURES`, `FACE_V2_FEATURES`, `BODY_V2_FEATURES`) with `C=0.5`, `(1.0, 0.9, 1.1, 1.1)` selected solely on validation, and generalizes `BodyAwareWordModel` (`vector_for(...)` schema routing + cross-modality disagreement guard) and `word_body_training.py` (`--words`, `--promote`, config-driven target sets) so adding future verified words requires no pipeline rewrite.

### Held-out testing evaluation (`word_signs_body_v2` vs `body_v1` and `v5`)

No held-out testing clip was used during training, feature selection, or threshold calibration.

| Word (89 testing clips) | `body_v2` Isolated | `body_v2` Live Replay | Shared-starter `body_v1` Iso / Live (69 tgt + 13 ctrl) |
| --- | ---: | ---: | ---: |
| **HELLO** | **26/26 (100.0%)** | **23/26 (88.5%)** | 25/26 (96.2%) / 22/26 (84.6%) |
| **THANK YOU** | **27/27 (100.0%)** | **24/27 (88.9%)** | 27/27 (100.0%) / 26/27 (96.3%) |
| **HELP** | **9/13 (69.2%)** | **7/13 (53.8%)** | 8/13 (61.5%) / 7/13 (53.8%) |
| **SORRY** | **3/3 (100.0%)** | **2/3 (66.7%)** | 3/3 (100.0%) / 2/3 (66.7%) |
| **GOOD MORNING** | **3/4 (75.0%)** | **4/4 (100.0%)** | — |
| **WELCOME** | **3/3 (100.0%)** | **3/3 (100.0%)** | — |
| **All targets** | **71/76 (93.4%)** | **63/76 (82.9%)** | 63/69 (91.3%) / 57/69 (82.6%) |
| **Overall (incl. 13 `OTHER`)** | **84/89 (94.4%)** | **76/89 (85.4%)** | 76/82 (92.7%) / 70/82 (85.4%) |
| **Unknown (`OTHER`) false accepts** | **0/13 (0.0%)** | **0/13 (0.0%)** | 0/13 (0.0%) / 0/13 (0.0%) |

- **Paired shared-starter comparison (exact 82 clips):** `body_v2` scored **78/82 (95.1% overall, 65/69 = 94.2% target)** isolated and **69/82 (84.1% overall, 56/69 = 81.2% target)** live replay vs `body_v1` (**76/82 = 92.7%**, **70/82 = 85.4%**) and hand-only `v5` (**25/69 = 36.2%** isolated, **8/69 = 11.6%** live replay).
- **Confusion matrices:** **Zero** cross-word misclassifications across all 6 words and `OTHER` in both isolated and live replay evaluation (`0` `THANK YOU` <-> `HELP` confusions; all non-accepted targets were withheld cleanly).
- **60% incomplete-sign prefix rejection (76 test clips):** **57/76 (75.0%) withheld** in causal live replay (`THANK YOU`: 12, `HELLO`: 6, `HELP`: 1; `GOOD MORNING`/`WELCOME`/`SORRY`: 0) and `31/76 (40.8%)` withheld in isolated evaluation (note: many long `pes_greetings`/`include` videos finish the core signing stroke before the 60% timestamp).
- **End-to-end test-media CPU benchmark (89 clips / 8,591 frames):** **30.64 FPS**, **32.64 ms mean** / **29.33 ms median** / **59.36 ms p95** per frame (hand 22.06 ms mean, amortized face 3.40 ms mean, amortized pose 6.64 ms mean).
- **Known limitations:** Small validation/test support for `GOOD MORNING` (1 val / 4 test), `WELCOME` (3 val / 3 test), and `SORRY` (3 val / 3 test); absence of verified `YES`/`NO`/`PLEASE` public clips; hardware webcam accuracy across varied rooms/angles remains unmeasured offline and should be verified in Live Recognition.

## Expanded Vocabulary Word Mode (`word_signs_body_v3`)

### Dataset audit, sources, licenses, and candidate selection

`dataset/word_expanded_catalog.py` prepared `dataset/processed/words_online_expanded_v2` (741 active public clips across 29 candidate labels and `OTHER`, plus 101 excluded duplicates/split-conflict takes) and `dataset/processed/words_online_holistic_v2` (`57,945` total frames, `40,384` hand frames with `32,159` face + `34,219` body + `32,027` combined frames; `0` shared `sha256` or signer groups across splits):

- **Verified public sources used:**
  - **INCLUDE** (`Zenodo 4010759`, `CC-BY-4.0`): Official train/val/test partitions (`HELLO`, `THANK YOU`, `GOOD MORNING`, `FAMILY`, `SCHOOL`, plus screened candidates `HOUSE`, `DOCTOR`, `GOOD AFTERNOON`, `GOOD NIGHT`, `HOSPITAL`, `HOW ARE YOU`).
  - **Amrita SLR v1** (`Mendeley dtg9s785v8/1`, `CC-BY-4.0`): Explicit signer-handle filename binding in `_amrita_annotation` (`0403` in `training`, `manideep`/`nachiketh` in `validation`, `krishnaraj` in `testing`) for `HELLO`, `THANK YOU`, `HELP`, `SORRY`, `WELCOME`, `STUDENT`, `WORK`, `NAME`, `FOOD` (`16.eat`), `DRINK` (`18.drinking`), `YESTERDAY`, `NIGHT`, `GOOD` (`9.good`), and unknown `OTHER` controls (`1.bird`, `2.black`, `47.umberlla`).
  - **Emergency ISL v1** (`CC-BY-4.0`): 26 source-scoped participant codes split disjointly across training/validation/testing (`HELP`, `call` `OTHER` control).
  - **PES Indian Sign Language Video Dataset v1** (`MIT`): Source-holdout `testing` (`20 HELLO`, `20 THANK YOU`, zero training/validation presence).
- **Unavailable external datasets (`HTTP 401 Unauthorized` gated):** `Exploration-Lab/iSign` (`ISLTranslate`) and `Exploration-Lab/CISLR` remained inaccessible; therefore `YES`, `NO`, `PLEASE`, `OKAY`, `WAIT`, `WATER`, `UNDERSTAND`, `DON'T UNDERSTAND`, `WHAT`, `WHERE`, `WHY`, `WHEN`, `WHO`, `NEED`, `WANT`, `FINISHED`, and `NICE TO MEET YOU` could not be sourced with verified ISL labels.
- **Validation-only vocabulary screening (`29 -> 15` reliable classes):** Before touching `testing`, candidate evaluation rejected classes with low validation accuracy, cross-word collisions, or single-validation-clip fragility:
  - *Retained `15` words (`BODY_V3_WORDS`):* `HELLO`, `THANK YOU`, `HELP`, `SORRY`, `GOOD MORNING`, `WELCOME`, **`FAMILY`**, **`STUDENT`**, **`SCHOOL`**, **`WORK`**, **`NAME`**, **`FOOD`**, **`DRINK`**, **`YESTERDAY`**, **`NIGHT`**.
  - *Omitted `14` candidates:* `FRIEND` (`0/6` calibrated val accuracy, false-fired `HELP` at `0.91`), `TODAY` (`0/3` raw/cal val accuracy), `TOMORROW` (`0/3` cal val accuracy), `DOCTOR` (only `4` training / `1` val clip, `0/1` live replay), `GOOD AFTERNOON` / `GOOD NIGHT` / `HOSPITAL` / `HOW ARE YOU` (`1` val clip each, collided with `GOOD MORNING` and `OTHER`), `HOUSE` (`2/7` validation `HELLO -> HOUSE` collision, only `7` train clips), `GOOD` (`2/6` cal val), `BAD` (`3/6` cal val), `BROTHER` (`3/6` cal val), `MOTHER` & `FATHER` (`4/6` val accuracy with mutual chin/mouth confusion).

### Model statistics, evaluation, and baseline comparison

- **Prepared 15-word subset (`model/trained/word_signs_body_v3/evaluation.json`):** **`505` usable videos** (`496` feature-usable; `288` training / `93` validation / `124` testing), **`26` Emergency signer codes**, **`100` unique signer/recording groups**, `0` cross-split leakage.
- **Selected hyperparameters (validation only):** `C=1.0`, channel weights `(1.0, 0.9, 1.1, 1.1)`, `word_margin=0.06`, `other_margin=0.06`, `balance_power=0.7` (`1 / n^0.7` balanced sampling preventing rare-class inflation), multi-class `OTHER`-first calibration (`base_floor >= 0.45`).
- **Validation summary (`93` clips: `68` targets + `25` `OTHER` controls):** **91.4%** overall (**88.2%** target, **`0.947` Macro F1**, `0/25` unknown FAs) isolated; **81.7%** overall (**75.0%** target, **`0.871` Macro F1**, `0/25` unknown FAs) causal live replay.

| Held-out Testing (`124` clips: `106` targets + `18` `OTHER`) | `v3` Isolated (`P` / `R` / `F1`) | `v3` Live Replay (`P` / `R` / `F1`) | Shared 6-Word Baseline (`v2` Iso / Live, `86` clips) |
| --- | ---: | ---: | ---: |
| **HELLO** (`26` clips) | 19/26 (1.00 / 0.73 / 0.84) | 14/26 (1.00 / 0.54 / 0.70) | **26/26 (100%)** / **23/26 (88.5%)** |
| **THANK YOU** (`27` clips) | 17/27 (1.00 / 0.63 / 0.77) | 8/27 (1.00 / 0.30 / 0.46) | **27/27 (100%)** / **24/27 (88.9%)** |
| **HELP** (`13` clips) | **10/13 (1.00 / 0.77 / 0.87)** | **8/13 (1.00 / 0.62 / 0.76)** | 9/13 (69.2%) / 7/13 (53.8%) |
| **SORRY** (`3` clips) | **3/3 (1.00 / 1.00 / 1.00)** | 2/3 (1.00 / 0.67 / 0.80) | 3/3 (100%) / 2/3 (66.7%) |
| **GOOD MORNING** (`7` `v3` / `4` `v2`) | 1/7 (1.00 / 0.14 / 0.25) | 2/7 (1.00 / 0.29 / 0.44) | **3/4 (75.0%)** / **4/4 (100%)** |
| **WELCOME** (`3` clips) | **3/3 (1.00 / 1.00 / 1.00)** | **3/3 (1.00 / 1.00 / 1.00)** | 3/3 (100%) / 3/3 (100%) |
| **FAMILY** (`2` clips) | **2/2 (1.00 / 1.00 / 1.00)** | 1/2 (1.00 / 0.50 / 0.67) | — |
| **STUDENT** (`3` clips) | **3/3 (1.00 / 1.00 / 1.00)** | **3/3 (1.00 / 1.00 / 1.00)** | — |
| **SCHOOL** (`4` clips) | 4/4 (0.36 / 1.00 / 0.53) | 2/4 (0.18 / 0.50 / 0.27) | — |
| **WORK** (`3` clips) | **3/3 (1.00 / 1.00 / 1.00)** | 2/3 (1.00 / 0.67 / 0.80) | — |
| **NAME** (`3` clips) | 2/3 (1.00 / 0.67 / 0.80) | 2/3 (1.00 / 0.67 / 0.80) | — |
| **FOOD** (`3` clips) | **3/3 (1.00 / 1.00 / 1.00)** | **3/3 (1.00 / 1.00 / 1.00)** | — |
| **DRINK** (`3` clips) | **3/3 (1.00 / 1.00 / 1.00)** | **3/3 (1.00 / 1.00 / 1.00)** | — |
| **YESTERDAY** (`3` clips) | 0/3 (0.00 / 0.00 / 0.00) | 0/3 (0.00 / 0.00 / 0.00) | — |
| **NIGHT** (`3` clips) | **3/3 (1.00 / 1.00 / 1.00)** | **3/3 (1.00 / 1.00 / 1.00)** | — |
| **All targets** (`106` `v3` / `76` `v2`) | **76/106 (71.7%)** | **56/106 (52.8%)** | 71/76 (93.4%) / 63/76 (82.9%) |
| **Overall & Macro F1** | **75.8% acc · `0.805` F1** | **59.7% acc · `0.713` F1** | **94.2% acc** / **84.9% acc** |
| **Unknown (`OTHER`) false accepts** | **0/18 (0.0%)** | **0/18 (0.0%)** | 0/10 (0.0%) / 0/10 (0.0%) |

- **Confusion matrix & prefix checks:** In held-out testing, `THANK YOU -> SCHOOL` was the only cross-word error (`7` isolated / `9` live replay; all other non-accepted targets were cleanly withheld as `OTHER`, `FRR = 21.7%` isolated / `38.7%` live replay). On first-60% incomplete-prefix probing (`106` clips), **93/106 (87.7%)** were withheld in causal live replay (`HELLO 6, SCHOOL 3, THANK YOU 2, HELP 1, FOOD 1`) and `50/106` in isolated windows. `participant_disjoint_emergency`: `8/10` targets & `0/10` control FAs in both isolated and live replay (`5` held-out participants).
- **Latency, memory, and hardware note:** Model load measured **`11.93–32.18 ms`** (`+1.51 MB` RSS delta). Clean uninterrupted offline CPU benchmark across all `124` testing videos (`11,424` frames): **`28.34 FPS`**, **`35.28 ms` mean / `30.55 ms` median / `66.68 ms` p95** per frame (hand `23.56 ms` mean, amortized face `3.89 ms`, amortized pose `7.22 ms`). A brief non-recording `Webcam(0)` capture smoke check ran `60` frames at **`27.2 FPS` reported** (`18.70 ms` median per-frame processing, `body_aware_active=True`, `15` labels, `237.0 MB` live RSS / `388.4 MB` peak RSS) and released cleanly; live human-signer accuracy across all 15 words remains unmeasured until physical webcam rehearsal, and `--live-word-model .\model\trained\word_signs_body_v2` preserves instant rollback to the 6-word model.

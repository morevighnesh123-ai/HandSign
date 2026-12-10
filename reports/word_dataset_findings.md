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

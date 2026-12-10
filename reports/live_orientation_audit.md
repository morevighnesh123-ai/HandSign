# Live webcam orientation audit

10 December 2026

## What reaches the classifier and preview

OpenCV's `Webcam.read()` returns the camera's delivered frame. The live worker sends that frame to the shared hand detector. The detector converts BGR to RGB, preserves pixel order and supplies the result to MediaPipe in `VIDEO` mode. After extraction, HandSign draws overlays in the same coordinates and copies the frame to a Qt image. The preview scales and centers that image. An asymmetric in-memory frame verified that both the MediaPipe input and the Qt preview retained the original left and right columns. [Camera capture](../camera/webcam.py#L51) · [Detector](../hand_tracking/detector.py#L61) · [Qt transfer](../video_processing/live_window.py#L49) · [Preview painting](../video_processing/recorded_preview.py#L51)

HandSign passes through MediaPipe's handedness categories. The tracker uses confident handedness as one signal for matching hands across frames. The static feature slots are ordered by the palms' image x and y coordinates, with geometry breaking exact position ties. A single visible hand always occupies slot 0. In a fixture with two separated palms, reflection exchanged the slots while the hand identities stayed the same. Changing or swapping the category labels alone produced identical encoded features. The caches contain coordinates in detector order, so they provide no measurement of how MediaPipe changes its category labels on a reflected camera frame. [Handedness handling](../hand_tracking/detector.py#L89) · [Track matching](../hand_tracking/tracking.py#L63) · [Static slots](../recognition/static_features.py#L68)

The historical webcam logs lack an asymmetric reference or a known physical hand side. The camera driver's delivered orientation and the publisher's still-image orientation convention remain unverified. In the earlier labeled webcam K trial, J ranked first on 99 of 126 usable frames. In this experiment, X was the main wrong vote for reflected K, with 61 of 75 validation rows and 159 of 193 test rows. E accounted for the remaining reflected K mistakes. The webcam K-to-J failure still needs a matched capture. [Earlier webcam findings](live_alphabet_debug_findings.md)

## Controlled landmark replay

The audit verifies the pinned RealSign validation and testing CSV and cache SHA-256 values against the saved alphabet model, cache metadata and evaluation. It runs the two partitions independently. It reads cached landmarks and geometry. Original images and the training partition are outside the replay. The saved 26-class forest supplies raw top votes. Live score thresholds, rejection, temporal stabilization and dynamic recognition are outside these metrics.

The cache stores landmark coordinates and encoded geometry. The audit recovers height/width from the original normalized y and x/z coordinates, then uses the existing extractor and encoder for every transform. The rebuilt original vectors differed by at most 0.0000153 in absolute value. Their top votes matched all 6,755 usable source vectors, and both original confusion matrices matched the saved evaluation.

Horizontal reflection maps x to 1 − x. The 90° and 180° transforms model the right-angle display rotations supported in HandSign's recorded-video decoder, which applies rotation metadata before landmark detection. Quarter turns exchange frame dimensions and rescale z in MediaPipe's width units. The live webcam route takes no orientation setting. These rotations and the reflection are numerical experiments after detection. Current MediaPipe detections and physical camera behavior require a controlled capture. [Recorded-video rotation](../dataset/media.py#L90) · [Audit command](../recognition/orientation_audit.py)

## Accuracy and prediction changes

The validation split has 2,468 rows, with 2,162 usable and 306 with no hand. The test split has 5,159 rows, with 4,593 usable and 566 with no hand. Table percentages use the usable denominator. The JSON also includes accuracy across all rows. Changes are paired comparisons to each row's original top vote.

| Orientation | Validation correct | Validation changes | Test correct | Test changes |
| --- | ---: | ---: | ---: | ---: |
| Original | 1,989/2,162 (92.00%) | 0 | 4,378/4,593 (95.32%) | 0 |
| Horizontally reflected | 1,029/2,162 (47.59%) | 1,130 | 2,078/4,593 (45.24%) | 2,511 |
| 90° counterclockwise | 963/2,162 (44.54%) | 1,193 | 2,078/4,593 (45.24%) | 2,483 |
| 180° | 860/2,162 (39.78%) | 1,310 | 1,783/4,593 (38.82%) | 2,820 |
| 90° clockwise | 890/2,162 (41.17%) | 1,288 | 1,858/4,593 (40.45%) | 2,771 |

Reflection exchanged the two feature slots in all 999 usable validation and all 2,212 usable test rows with two hands. It changed 986 correct validation votes to a wrong letter and recovered 26 wrong votes. On the test split, it changed 2,329 correct votes to a wrong letter and recovered 29 wrong votes. Original usable test confusions included I → Y on 50 rows, M → N on 15, N → M on three and S → Q on 24. The results measure agreement with publisher labels in still images. J and Z are provisional still-image classes. Webcam and signer-independent accuracy remain unmeasured.

### Per-letter results

| Letter | Validation original | Validation reflected | Validation changes | Test original | Test reflected | Test changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 92/93 (98.9%) | 92/93 (98.9%) | 1 | 195/195 (100.0%) | 195/195 (100.0%) | 0 |
| B | 75/75 (100.0%) | 75/75 (100.0%) | 0 | 150/150 (100.0%) | 144/150 (96.0%) | 6 |
| C | 84/84 (100.0%) | 27/84 (32.1%) | 57 | 161/162 (99.4%) | 45/162 (27.8%) | 117 |
| D | 75/75 (100.0%) | 0/75 (0.0%) | 75 | 140/140 (100.0%) | 0/140 (0.0%) | 140 |
| E | 76/89 (85.4%) | 64/89 (71.9%) | 37 | 168/189 (88.9%) | 119/189 (63.0%) | 66 |
| F | 97/97 (100.0%) | 92/97 (94.8%) | 5 | 192/192 (100.0%) | 181/192 (94.3%) | 11 |
| G | 83/83 (100.0%) | 81/83 (97.6%) | 2 | 173/173 (100.0%) | 167/173 (96.5%) | 6 |
| H | 75/75 (100.0%) | 0/75 (0.0%) | 75 | 199/199 (100.0%) | 0/199 (0.0%) | 199 |
| I | 64/88 (72.7%) | 0/88 (0.0%) | 88 | 124/174 (71.3%) | 0/174 (0.0%) | 174 |
| J (provisional) | 84/93 (90.3%) | 31/93 (33.3%) | 59 | 186/187 (99.5%) | 68/187 (36.4%) | 119 |
| K | 75/75 (100.0%) | 13/75 (17.3%) | 62 | 193/193 (100.0%) | 28/193 (14.5%) | 165 |
| L | 94/94 (100.0%) | 94/94 (100.0%) | 0 | 189/190 (99.5%) | 188/190 (98.9%) | 1 |
| M | 89/98 (90.8%) | 1/98 (1.0%) | 91 | 182/198 (91.9%) | 3/198 (1.5%) | 183 |
| N | 78/90 (86.7%) | 41/90 (45.6%) | 38 | 168/174 (96.6%) | 79/174 (45.4%) | 92 |
| O | 82/82 (100.0%) | 26/82 (31.7%) | 56 | 135/136 (99.3%) | 49/136 (36.0%) | 87 |
| P | 85/86 (98.8%) | 34/86 (39.5%) | 53 | 174/174 (100.0%) | 69/174 (39.7%) | 105 |
| Q | 54/87 (62.1%) | 0/87 (0.0%) | 85 | 141/184 (76.6%) | 0/184 (0.0%) | 180 |
| R | 74/74 (100.0%) | 37/74 (50.0%) | 37 | 197/197 (100.0%) | 108/197 (54.8%) | 89 |
| S | 61/75 (81.3%) | 48/75 (64.0%) | 27 | 124/151 (82.1%) | 97/151 (64.2%) | 54 |
| T | 76/76 (100.0%) | 0/76 (0.0%) | 76 | 198/198 (100.0%) | 0/198 (0.0%) | 198 |
| U | 81/82 (98.8%) | 81/82 (98.8%) | 0 | 155/157 (98.7%) | 154/157 (98.1%) | 3 |
| V | 74/75 (98.7%) | 51/75 (68.0%) | 24 | 149/151 (98.7%) | 101/151 (66.9%) | 49 |
| W | 75/90 (83.3%) | 37/90 (41.1%) | 64 | 145/179 (81.0%) | 103/179 (57.5%) | 98 |
| X | 94/98 (95.9%) | 76/98 (77.6%) | 21 | 189/199 (95.0%) | 150/199 (75.4%) | 48 |
| Y | 31/56 (55.4%) | 28/56 (50.0%) | 25 | 200/200 (100.0%) | 24/200 (12.0%) | 176 |
| Z (provisional) | 61/72 (84.7%) | 0/72 (0.0%) | 72 | 151/151 (100.0%) | 6/151 (4.0%) | 145 |

The full results give each letter's counts and accuracy for all five orientations. In `confusion_matrix`, rows are publisher labels and columns are predicted labels. In `prediction_transition_matrix`, rows are original predictions and columns are predictions after the transform. Both matrices use the JSON's A–Z class order. [All metrics and matrices](live_orientation_results.json)

## Verify your webcam

From the project directory in PowerShell, start the diagnostic session.

~~~powershell
.\.venv\Scripts\python.exe -B .\main.py --live-recognition --live-diagnostics | Tee-Object -FilePath .\live-orientation-check.log
~~~

1. Hold up a card with **HAND →** written normally and facing the camera. Record whether the text is readable or backward in HandSign. Backward text identifies a horizontal reflection in the delivered feed. The `input_mirrored_by_app` setting recorded in the log describes HandSign's own processing.
2. Show only your physical right hand for two seconds, then only your left. Compare those known sides with `tracked_hands[].handedness`. With both hands visible and separated, match the track IDs to `feature_slot_track_ids` from screen left to screen right.
3. In **Letters only**, record a labeled K trial in **Live Validation**. If your camera driver offers a mirror setting, repeat the card and K trials after switching it. Keep the hand pose, distance and lighting as similar as possible. Use the labeled trials to decide whether a camera setting merits further testing.

Regenerate the JSON from the pinned caches with the offline command.

~~~powershell
.\.venv\Scripts\python.exe -B -m recognition.orientation_audit
~~~

## Verification

All 326 regression tests passed, including 11 new tests for frame orientation, slot assignment, landmark transforms, pinned inputs and paired metrics. A second audit run produced identical JSON content. SHA-256 matched before and after for both model directories, the RealSign archive and all three partition manifests and feature caches. The eight-class forest matched all 134 labels in its existing cached feature set.

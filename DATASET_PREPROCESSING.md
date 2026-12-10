# HandSign Phase 5.2 · Dataset acquisition and preprocessing

This offline pipeline converts licensed ISL photos and clips into separate static and dynamic feature datasets. It reuses the MediaPipe 1.2.3 detector and Phase 4 `FeatureExtractor`. The phase's output is a preprocessing pilot. Review of vocabulary variants, coverage, and signer provenance remains open before Phase 5.3.

## Acquiring the pilot

| Release | Selected files | Publisher |
| --- | ---: | --- |
| Amrita SLR v1 | 4 MP4 clips from the archive's `9.hello` directory | [Mendeley Data](https://data.mendeley.com/datasets/dtg9s785v8/1) |
| INCLUDE release 4010759 | 4 MOV clips from `Greetings_1of2.zip`, `48. Hello` | [Zenodo](https://zenodo.org/records/4010759) |
| Multimodal ISL v2 | 24 JPEGs from the `RGB` directories, three each for 1–5 and A, B, D | [Mendeley Data](https://data.mendeley.com/datasets/2tj6c7pzfk/2) |

All three releases list CC BY 4.0. The pilot stores the publisher snapshot, source URLs, and an attribution notice per release. The Multimodal publisher manifest is kept with the original archive inputs. Retain attribution and indicate changes when sharing derived material under the license. [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

The selected member paths and media headers were checked against the actual ZIPs. Acquisition reads archive directories and requests byte ranges for the chosen members. It checks the returned ranges, file length, and each selected member's ZIP CRC. The manifest stores the extracted file's SHA-256. This range workflow verifies the selected members. The full-archive publisher checksum is used only for a complete locally supplied archive. Multimodal padded duplicates are excluded using the publisher CSV, and repeated ZIP members with matching label, size, and CRC are skipped. Reruns verify and reuse existing raw files.

From the project root in PowerShell, run the following with the existing virtual environment and hand model.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements.txt av
.\.venv\Scripts\python.exe -B -m dataset acquire
.\.venv\Scripts\python.exe -B -m dataset preprocess --output dataset/processed/phase-5-2-replay
```

PyAV 17.1.0 was used for the pilot. It provides video presentation timestamps, including variable frame timing. A different output directory is required for each run.

### Manual acquisition

If the endpoint refuses byte ranges or an acquisition is interrupted, keep any verified members and the saved `dataset/raw/publisher_catalog.json`. If needed, obtain the snapshot using `python -m dataset catalog` on a network that can reach the publisher metadata. Download only the required official files and place them under these exact paths.

- `dataset/raw/amrita/v1/archives/Amrita SLR Dataset.zip`
- `dataset/raw/include/4010759/archives/Greetings_1of2.zip`
- `dataset/raw/multimodal/v2/archives/Dataset.zip` and `manifest.csv` in the same directory

Run `python -m dataset acquire --catalog dataset/raw/publisher_catalog.json` using the virtual environment. A complete local archive takes precedence and is checked against publisher size and checksum. Remove or move a failed partial archive yourself after checking that you selected the intended file, then retry. The acquisition command preserves existing raw bytes and reports source errors.

## Layout and metadata

```text
dataset/raw/
  publisher_catalog.json
  acquisition.json
  pilot.jsonl
  <source>/<release>/
    ATTRIBUTION.txt
    archives/             # optional complete ZIPs and publisher manifest
    images/ or videos/    # original bytes of selected members
dataset/processed/phase-5-2-pilot/
  landmarks/<sample_id>.jsonl
  static/features.csv
  dynamic/<sample_id>.npz
  manifests/samples.jsonl
  manifests/schema.json
  manifests/splits.json
  reports/validation.json
```

The raw manifest records the local sample and sequence IDs, dataset and release, exact publisher member path, file SHA-256, sign label and category, static/dynamic type, expected hand count, and license. `signer_id` and `signer_evidence` are either both provided or both null. Provide an evidence-backed, consistently reconciled signer ID across sources before including a sample in grouped evaluation. Track IDs are local to a clip. `recording_group` and `duplicate_group` can join verified related media, including across sources. `variant_id` stays null until the ISL variant is reviewed.

The processed manifest adds the acceptance or rejection reason, timestamp provenance, representative-frame metadata for static samples, sequence length, quality counters, duplicate reference, and split assignment. The schema records feature column order, categorical codes, sampling policy, detector version, and hand-model digest.

## Offline frame and feature pipeline

`dataset.media.frame_stream(path)` yields `OfflineFrame` values with BGR pixels, presentation-order index, relative timestamp in milliseconds, original PTS, rational time base, and timestamp provenance. Still images carry a zero timestamp with `still_image` provenance. Videos use actual presentation timestamps. Clips with missing or non-increasing millisecond timestamps, a flagged corrupt frame, or a decoder failure are rejected. The millisecond input can also reject sources whose frame times collapse into the same millisecond. Optional `--sample-ms` samples by elapsed source time while retaining first and last frames and empty observations. The pilot used the default `0` and retained every decoded frame.

Each sample starts a fresh MediaPipe video session and Phase 4 feature extractor. Static images use the first observation of that fresh session. For a static sample supplied as video, the exporter chooses the usable frame closest to the temporal midpoint. Each independent take produces one static row. Dynamic preprocessing retains the variable-length sequence and time gaps. It stores decoded arrays only as needed and writes no extracted pixel frames.

Quality checks count absent hands, unexpected hand counts, invalid values, and unusable frames. A usable frame has the expected number of hands, where configured, with valid palm geometry. Both any-hand detection coverage and usable hand coverage are reported. The dynamic pilot export threshold requires at least two usable frames and `--min-coverage 0.25`. Acceptance means the sample passed these technical checks. Source labels and hand-count assumptions still need variant and signing-window review.

- **Static CSV** has one accepted row per independent take, with 289 feature columns plus sample ID and timestamp. Blanks represent unavailable values.
- **Dynamic NPZ** has 329 ordered feature columns per frame. Load with `np.load(path, allow_pickle=False)`. `values` is float32, `valid` identifies present values, `hand_present` identifies active clip-local slots, `usable` identifies frames meeting the quality rule, and `timestamps_ms` preserves the variable timeline. Sequence padding is deferred.
- **Landmark JSONL** retains original coordinates and IDs, handedness and confidence, slot order, and exact timestamp provenance for each exported frame. The numeric exports preserve normalized landmarks, angles, distances, finger states, palm axes, hand position, and pair features. Dynamic exports also preserve movement metrics and temporal validity. Signed pair positions follow slot order.

## Split methodology

The seeded splitter joins verified signer IDs, source sequence IDs, declared recording or duplicate groups, exact SHA-256 matches, and detected perceptual near matches before assigning partitions. Any linked component containing an unknown signer remains unassigned. The planner requires at least six independent verified components, reserves at least two per partition, and uses group-level class counts to approximate a 70/15/15 allocation. It reports per-partition class counts and withholds the assignment if an evaluation class is absent from training.

Near matches use image perceptual hashes and, for clips, hashes at five points along the timeline plus duration. This is a conservative grouping aid. Crops, strong edits, or different views still need reviewed duplicate or recording groups. This pilot has **0 verified signer IDs**, so all 28 accepted samples are unassigned and the train, validation, and test lists are empty.

## Pilot validation and review

| Source | Files processed | Accepted | Rejected | Accepted classes |
| --- | ---: | ---: | ---: | --- |
| Multimodal ISL v2 | 24 | 23 | 1 | 1–5, A, B, D |
| Amrita SLR v1 | 4 | 3 | 1 | HELLO |
| INCLUDE | 4 | 2 | 2 | HELLO |
| **Total** | **32** | **28** | **4** | **9 distinct classes** |

The rejected static A photo did not have the expected two detected hands. Three HELLO clips fell below the pilot's usable coverage threshold. The eight video inputs yielded 605 frames, with a hand detected on 509 and 178 meeting the expected count and geometry rule. Accepted dynamic sequences ranged from 53 to 90 frames and from 30.4% to 52.9% usable coverage. No corrupt files, empty frames, invalid feature values, or exact or perceptual duplicate matches were reported among the selected media.

Reopened the static CSV and all five dynamic NPZs. Checked array shapes, masks, original PTS and time base, strict timestamp order, 21-landmark records, and the split manifest. Rechecked all 32 raw SHA-256 hashes. The test suite passed **60 tests**, including coverage of variable-rate decoding, corrupt inputs, archive verification, static and dynamic reload, simulated two-hand masking, and split leakage prevention. [Validation JSON](dataset/processed/phase-5-2-pilot/reports/validation.json) · [Sample manifest](dataset/processed/phase-5-2-pilot/manifests/samples.jsonl)

Before the next phase, review the HELLO variants, expected hand count, and clip bounds with knowledgeable ISL signers. The selected source files provide no verified WASH-HANDS take, and the real pilot has one dynamic label. Two-hand dynamic export was verified with a fixture. Verify signer provenance or obtain suitable consented recordings before using any signer-independent evaluation.

# Online dataset acquisition · ISL digits 1 and 2

Checked on 5 December 2026. **The first dataset contains 31 usable static RGB photos** from the open Multimodal ISL v2 release, including **15 for digit 1** and **16 for digit 2**. The three requested video sources yielded **zero verified eligible videos for either digit**. FDMSE-ISL's recording inventory remains unavailable because its downloads require approval. Labels in the prepared dataset are provisional publisher labels.

## Publisher inventory and access

| Source | Access, license and digit evidence | Video and signer metadata |
| --- | --- | --- |
| INCLUDE, Zenodo 4010759 | Zenodo's official record API returned open **CC BY 4.0** and 44 ZIP archives. The authors' public metadata supplied all 5,250 rows across 263 gloss labels. It contained no exact cardinal `1`, `2`, `One`, or `Two` label. Eight rows labeled `Second (Number)` are outside the target vocabulary. Numeric prefixes in other labels are class indices. ZIP directory reads succeeded for 28 archives. The author metadata supplied the full vocabulary when Zenodo rate-limited or returned unreadable ranges for the remaining directories. No digit video was acquired. [Zenodo release](https://zenodo.org/records/4010759) · [Authors’ row metadata](https://huggingface.co/datasets/ai4bharat/INCLUDE) |
| Amrita SLR v1 | The Mendeley release lists **CC BY 4.0**. The official ZIP directory was readable from the publisher archive endpoint. No video folder matched cardinal digit 1 or 2. For example, `1.bird` and `2.black` label unrelated signs. A separate live file-list endpoint returned HTTP 502 during the probe. The previously recorded official file URL still provided its archive directory. No digit video was acquired. [Mendeley release](https://data.mendeley.com/datasets/dtg9s785v8/1) · [Authors’ paper](https://link.springer.com/article/10.1007/s44163-026-01429-3) |
| FDMSE-ISL | The public project page is readable. The publisher’s 2,002-entry public dictionary metadata includes a general `Number` entry and no exact `1`, `2`, `One`, or `Two` title. The authors list a numbers category. The protected per-clip manifest and exact digit video counts remain unverified. Media access is limited to academic, non-commercial research. Redistribution and credential sharing are prohibited. No protected media was acquired. [Project description](https://cs.rkmvu.ac.in/~isl/dataset.html) · [Public dictionary metadata](https://cs.rkmvu.ac.in/~isl/assets/words.json) · [Access and usage terms](https://cs.rkmvu.ac.in/~isl/isl-dataset/) |
| Multimodal ISL v2 | The official release is openly available under **CC BY 4.0**. The archived `Numbers/RGB/1` and `Numbers/RGB/2` labels match the target directly. The publisher manifest identifies padded entries. This release contains static RGB photographs and aligned derived modalities. The dataset uses RGB originals only. There are zero videos for the two classes. [Mendeley release](https://data.mendeley.com/datasets/2tj6c7pzfk/2) |

| Source | Resolution, FPS and duration | Signer and session evidence |
| --- | --- | --- |
| INCLUDE | Isolated word clips. The four locally available HELLO controls decoded at 1920 × 1080 and 25 FPS, with 53–84 frames. Digit video specifications are unavailable because no eligible cardinal label was found. | The authors’ row metadata contains category, gloss, video path and INCLUDE-50 membership. It does not expose signer IDs or session IDs. |
| Amrita v1 | Isolated word signs that can contain movement. The publisher reports 1920 × 1080 at 28 FPS and an average duration of 2.57 s for the release. Existing HELLO controls vary in dimensions and were measured near 30 FPS. Digit video specifications are unavailable. | The publisher reports seven signers overall. No signer or session mapping was verified for individual archive files. |
| FDMSE-ISL | The publisher describes isolated word clips, synchronized 1920 × 1080 RGB at 60 FPS, and durations of 1.5–9.5 s with a 3.25 s average. The reported frontal working crop is 1200 × 950. Target-specific format, sign motion and quality could not be measured. | The publisher reports 20 signers and a signer-disjoint 10/2/8 allocation. Sessions were logged. Target-specific signer counts, session counts and mappings are unverified. |
| Multimodal v2 | All 31 downloaded photos decoded at 1280 × 1280. FPS and duration are inapplicable. The importer recorded `still_image` provenance at frame 0 and 0 ms. | The publisher reports four participants across the release. The target manifest has no per-file signer or session fields. **Zero individual signers identified** for these photos. A unique signer count for either digit is unavailable. |

The FDMSE portal requires educational-institution affiliation and administrator approval. If you have that affiliation and an eligible research use, submit the portal request with an institutional supporting letter signed and stamped by an authorized official, your intended use, and the requested signature. Ask for the exact digit glosses and their signer, session, recording and view mapping under the agreement. The form does not offer ordinary standalone commercial or unrestricted use. [FDMSE access portal](https://cs.rkmvu.ac.in/~isl/isl-dataset/)

## Acquisition and feature results

| Digit | Verified eligible videos | Publisher RGB entries | Publisher padding excluded | Original photos acquired | Landmark pass | Landmark reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 20 | 5 | 15 | 15 | 0 |
| 2 | 0 | 20 | 4 | 16 | 16 | 0 |
| **Total** | **0** | **40** | **9** | **31** | **31** | **0** |

The existing ZIP reader used official HTTP byte ranges and verified each selected member’s ZIP CRC. It verified the publisher CSV against its recorded checksum. Each image’s SHA-256 is recorded. The originals retain the published archive paths and filenames under `dataset/raw/static-digits/multimodal/v2/Dataset/Numbers/RGB/`. The acquisition record also preserves the publisher’s source filename, license and archive URL. The original Phase 5.2 pilot was kept at its existing location. [Acquisition provenance](dataset/raw/static-digits/acquisition.json) · [Raw digit manifest](dataset/raw/static-digits/digits.jsonl) · [Attribution](dataset/raw/static-digits/multimodal/v2/ATTRIBUTION.txt)

Each photo was decoded once through the unchanged HandSign detector, tracker and Phase 4 feature extractor. All 31 passed the one-hand landmark and feature checks, producing one row per original photo. Visual inspection showed an extended index finger for `1` and extended index and middle fingers for `2` across the selected photos. Thumb placement and hand angle varied. This supports two visually consistent groups within this release. The inspection does not establish official ISL verification or equivalence to another source. The manifest records source-specific variant IDs and publisher label provenance.

## Quality, duplicates and evaluation

- **Labels and balance.** Zero missing labels. The usable classes are balanced at 15 and 16 photos. The exporter contains only externally sourced rows. Local videos in the rehearsal folder remain a separate source, with no inferred variant or signer mapping.
- **Exact duplicates.** No exact SHA-256 matches within the 31 acquired photos. Nine publisher-marked padded entries were omitted. Six exact matches to already held Phase 5.2 controls were confirmed, three per class. They are included once in this digit export. Treat the old and new digit rows as overlapping if comparing or combining datasets.
- **Possible near-duplicates.** The existing perceptual check flagged 17 pairs, seven within `1` and ten within `2`, spanning 20 photos. Some frames show very similar framing and hand posture under controlled lighting. Treat them as candidate related captures until assessed. The report retains the pairs so related records can stay together if signer provenance is later obtained.
- **Evaluation.** All 31 signer IDs are missing and train, validation and test contain zero assignments. There is no signer-independent benchmark. The prepared data can exercise feature preparation and may later support an explicitly exploratory Random Forest check. Keep held-out local webcam recordings separate for evaluation. [Split report](dataset/processed/static_digits/manifests/splits.json) · [Preparation report](dataset/processed/static_digits/reports/preparation.json)

## Files and reproduction

| Deliverable | Path |
| --- | --- |
| Feature CSV | [static/features.csv](dataset/processed/static_digits/static/features.csv) |
| Dataset manifest | [manifests/samples.jsonl](dataset/processed/static_digits/manifests/samples.jsonl) |
| Rejected samples and publisher padding | [reports/rejections.json](dataset/processed/static_digits/reports/rejections.json) |
| Class distribution | [reports/class_distribution.json](dataset/processed/static_digits/reports/class_distribution.json) |
| Dataset preparation and validation | [reports/preparation.json](dataset/processed/static_digits/reports/preparation.json) · [reports/validation.json](dataset/processed/static_digits/reports/validation.json) |

From the project root in PowerShell, use the existing publisher snapshot and its verified CSV. The export command requires a new output directory.

```powershell
.\.venv\Scripts\python.exe -B -m dataset acquire-digits
.\.venv\Scripts\python.exe -B -m dataset prepare-digits --output dataset/processed/static_digits_rebuild
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

**Readiness:** The feature dataset is prepared for development. A Random Forest evaluation on unseen signers remains pending. Compare the publisher poses with the exact forms you plan to record and collect a small set of fresh, consented digit `1` and `2` clips from identified participant groups for the local evaluation. Use known signer and recording groups before assigning splits. No recognition model was trained.

**Verification:** All 118 tests passed. A fresh rebuild produced all 39 output files byte for byte. All 31 new source hashes and the original 78-file Phase 5.2 inventory matched.

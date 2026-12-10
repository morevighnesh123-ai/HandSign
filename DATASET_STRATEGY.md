# HandSign Phase 5.1 · ISL dataset strategy

Research checked on 4 December 2026. The target is **isolated Indian Sign Language signs** recorded by a front-facing camera. The pilot has a static handshape track and a short dynamic clip track. Each recording contains one prompted sign or one separately annotated negative event.

## Current static development dataset

On 5 December 2026, the expanded Multimodal ISL v2 RGB export yielded **134 usable photos** for provisional digits `1`–`5` and letters `A`, `B` and `D`. The dataset retains 15–19 usable photos per label, with one detected hand for each digit and two for each letter. Use it for exploratory static model development. The CLI discovers static labels or accepts a selected vocabulary and requires grouped folds with full class coverage. Verified per-file signer IDs are unavailable, so the permanent train, validation and test assignments stay empty. Keep fresh consented webcam takes separate for evaluating transfer. [Expanded inventory, limitations and commands](MULTICLASS_RECOGNITION_REPORT.md)

For the next webcam check, aim for three independently recorded takes per label from each of two consenting participants, spread across sessions, plus neutral and out-of-vocabulary examples. Keep the existing larger signer and sample targets for benchmark claims. Keep `HELLO` and future dynamic labels in the timestamped, role-aware sequence path.

### Original digit 1 and 2 baseline

On 5 December 2026, HandSign acquired the unpadded RGB photos for digits `1` and `2` from Multimodal ISL v2. All **15 digit 1** photos and **16 digit 2** photos passed the existing static landmark pipeline. Use this source-specific, provisional dataset for development. Keep owner-reviewed local videos separate for webcam tests. [Acquisition, licenses and results](ONLINE_DATASET_ACQUISITION_REPORT.md)

The inspected INCLUDE and Amrita vocabularies contain no eligible cardinal digit 1 or 2 recordings. FDMSE-ISL is a research-only, application-controlled source whose per-clip digit inventory remains unverified. The Multimodal photos lack signer mappings and include potential near-duplicate groups, so the current export makes zero split assignments. Add known local participant groups for signer-independent evaluation and inspect form compatibility before pooling sources.

## Recommendation

Use **Amrita SLR v1** as the first external isolated-video source for the dynamic preprocessing pilot. Its varied backgrounds, camera distances, and signer positions are useful for testing hand detection under conditions closer to webcam use. Use **INCLUDE** as the second isolated-video source when broader vocabulary or more examples are needed. Use the **English-letter and digit RGB subset of the Multimodal ISL dataset v2** for static feature extraction checks.

Collect a small, consented, multi-signer **HandSign webcam dataset** for the exact pilot vocabulary and the headline signer-independent evaluation. The reviewed open releases help with pipeline development, but their exposed metadata does not establish a clean signer split for the proposed vocabulary and webcam setting. An unverified signer split stays out of the headline evaluation.

The Phase 5.2.1 review sets the benchmark admission floors and identifies the next collection priorities. HELLO needs active-hand and signing-window annotation, A needs better two-hand framing, and WASH-HANDS needs reviewed, signer-indexed recordings. Use the current preprocessing pilot for diagnostics while building the verified collection. [Quality review and release gate](DATASET_QUALITY_REVIEW.md)

Phase 5.2.2 provides the collection workflow, vocabulary register, annotation format, and progress ledger. WASH-HANDS is the preferred second dynamic label. THANK-YOU is a fallback pending variant review and eligible recordings. Use the collection tracker to count approved takes and keep the public pilot separate from benchmark progress. [Recording protocol](SIGNER_DATA_COLLECTION_PROTOCOL.md) · [Vocabulary and annotation](ISL_ANNOTATION_GUIDE.md) · [Collection tracker](DATASET_COLLECTION_TRACKER.md)

## Dataset research

The figures are publisher-reported unless otherwise indicated. Verification used public dataset records, file listings, a HEAD request for the Amrita archive, and the public static dataset manifest. The archives were not fetched, so per-class take counts, signer mappings inside archives, and landmark yield remain to be audited.

| Source and decision | Labels, samples, and signers | License and access check | Landmark suitability |
| --- | --- | --- | --- |
| **Amrita SLR v1** · first video pilot | 50 isolated lexical signs, about 16 clips per class, 7 signers. Exact clip count and per-clip signer IDs were not verified. | **CC BY 4.0**. The publisher lists a 1.47 GB ZIP. Its download endpoint answered HTTP 200 to a HEAD request. [Mendeley record](https://data.mendeley.com/datasets/dtg9s785v8/1) | RGB clips can be passed through the existing hand detector. Distance, occlusion, and motion blur will determine coverage. |
| **INCLUDE and INCLUDE-50** · second video source | 263 signs and **4,292 clips** in the repository release. The 2020 paper reports **4,287** before five clips were added. **958 clips** in the 50-class subset. Seven signers are reported in the CISLR paper's comparison table. [CISLR paper, Table 1](https://aclanthology.org/2022.emnlp-main.707.pdf#page=4) | **CC BY 4.0**. Zenodo API confirmed open access and listed raw video archive parts. Hugging Face supplies labels and paths as metadata. Its public index has no explicit signer field. [Zenodo release](https://zenodo.org/records/4010759) · [Hugging Face card](https://huggingface.co/datasets/ai4bharat/INCLUDE) | Authors provide a MediaPipe keypoint workflow. Use the raw video and HandSign's installed detector to keep the feature schema comparable. [Author code](https://github.com/AI4Bharat/INCLUDE) |
| **Multimodal ISL v2** · static preprocessing checks | 79 static classes across English letters, Marathi characters, and digits. Four participants. The 4,740 files represent three aligned modalities with **1,425 unique source photos** and **155 padded duplicates per modality**. | **CC BY 4.0**. Mendeley lists the archive and a 1,580-row manifest. The manifest identifies padded duplicates and source filenames. It has no explicit signer field. [Mendeley record and manifest](https://data.mendeley.com/datasets/2tj6c7pzfk/2) | Extract from the RGB images. The skeletal overlays and masks are derived from the same photos and do not count as new samples. |
| **RealSign** · optional static comparison | 26 fingerspelled letters, approximately 1,000 images per class across the published folders, 4 signers. A signer-disjoint split was not established from the README. | **CC0 1.0** as stated by the authors. The repository lists `Dataset.zip`. [Author repository](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset) | Photo input is suitable for landmark extraction. The existing split folders alone do not establish signer independence. |
| **FDMSE-ISL** · research reference | 2,002 isolated signs, 40,033 sign videos, 20 Deaf native ISL signers. The authors report signer-disjoint partitions and multiple synchronized views. | **Research use with approval**. The author site lists a request process. Excluded from the open-data acquisition plan. [Project record and access conditions](https://cs.rkmvu.ac.in/~isl/dataset.html) | The frontal RGB footage would be relevant for landmark research within the stated access terms. |

For CC BY 4.0 material, record the release, credited creators, source URL, license, and changes made during preprocessing. Archive-level checksums and the selected-file manifest should be saved when ingestion begins. Use the ISLRTC dictionary and charts as vocabulary references. The ISLRTC FAQ asks for acknowledgement and limits resale and profiteering, so its media stays out of the proposed training corpus. [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) · [ISLRTC FAQ, Q23](https://islrtc.nic.in/faq/)

## Starter vocabulary

Start with **eight static labels**. Develop the two dynamic prompts as a small, separate pilot after reviewing the specific variants with fluent Deaf ISL signers. The identifiers are English glosses or digits for cataloguing locally reviewed ISL forms.

| Scope | Proposed labels | Selection notes |
| --- | --- | --- |
| Static, one hand | **1, 2, 3, 4, 5** | Use the ISLRTC numeral handshapes for this pilot and document the chosen variants. [ISLRTC Numbers in ISL](https://cdnbbsr.s3waas.gov.in/s3f7e2b2b75b04175610e5a00c1e221ebb/uploads/2024/07/202407101943173279.pdf#page=1) |
| Static, two hands | **A, B, D** | Use the two-handed English-alphabet forms shown by ISLRTC. Retain examples where one hand partly obscures the other if the sign remains verifiable. [ISLRTC Alphabet in ISL](https://cdnbbsr.s3waas.gov.in/s3f7e2b2b75b04175610e5a00c1e221ebb/uploads/2025/06/202506021220778202.pdf#page=1) |
| Dynamic, one hand | **HELLO** | Pilot one reviewed moving form. The Amrita study lists HELLO. Confirm its clips match the chosen variant before merging labels. Check whether its location near the head is recoverable enough for this hand-only pilot. [Amrita study](https://link.springer.com/article/10.1007/s44163-026-01429-3) |
| Dynamic, two hands | **WASH-HANDS** | Pilot a reviewed two-handed moving form. ISLRTC distinguishes this concept from washing the face or utensils. Collect it locally unless an eligible public collection is verified to contain the matching form. Measure landmark loss when the hands overlap. [ISLRTC FAQ, Q19](https://islrtc.nic.in/faq/) |

Maintain a versioned vocabulary registry with `label_id`, `gloss`, `variant_id`, `static_or_dynamic`, `expected_hand_count`, reference, reviewer decision, and visible cue requirements. Check that signs are distinguishable using the observable hand features before locking the list. Treat uncertain or unmatched regional variants as pending review. Keep numeral and fingerspelling identifiers separate, and verify equivalence at the sign level before mapping any two sources. ISL source labels and forms define the vocabulary, including for letters also named in ASL. [ISLRTC FAQ on variants and meanings](https://islrtc.nic.in/faq/)

## Dataset format and collection design

Use the existing ignored `dataset/raw/` and `dataset/processed/` paths. Keep source files under a source and release directory. A versioned manifest and frozen split file should link samples, raw inputs, derived records, and quality decisions.

| Record | Proposed content |
| --- | --- |
| Sample manifest, JSONL | `sample_id`, source and release, original recording and take IDs, SHA-256, stable pseudonymous `signer_id`, `session_id`, `label_id`, `variant_id`, static/dynamic, expected hand count, declared dominant hand if known, camera and mirror metadata, sequence bounds, timestamps and clock source, license or consent reference, and quality and split status. Keep names and consent documents in separate access-controlled storage. |
| Static sample, JSONL | One record per independent take, linked to a short stable hold or a standalone image. Select a well-observed frame using a written quality rule, or pool a short hold into one record. Keep any additional views with that take. |
| Dynamic sample, JSONL | One record per isolated clip. Store variable-length, ordered frame features with millisecond timestamps relative to clip start, hand and pair availability masks, and annotated onset and offset. Preserve gaps and flag clips with unreliable timing or detection coverage. Optional fixed-width numeric arrays can be derived from these records later. |

Design a local recorder around the existing `Webcam` and tracking APIs. A future CLI can select a reviewed prompt and signer/session ID, preview and record a take, mark its bounds, and allow an operator to review, accept, or retake it. Capture the original frame timestamps, actual resolution, mirror status, and anatomical handedness where known. The same exporter should accept a webcam take or an allowed dataset file. Recordings and derived features need consent or license terms that cover their planned use.

For the initial webcam corpus, recruit **20 verified, consenting fluent signers per evaluated class**, with both hand dominances and variation in signing style and webcam conditions. Collect **at least five usable static takes or eight usable dynamic takes per signer and class, across at least two recording sessions**. Include a separately prompted set of neutral and out-of-vocabulary takes. Review a pilot round with Deaf ISL signers before scaling collection. Record who reviewed each class and when, and keep access, retention, and withdrawal records linked to the pseudonymous IDs.

## Phase 4 preprocessing interface

The proposed offline interface is `preprocess_sample(manifest_row, frame_stream) -> prepared_sample + quality_report`. The frame stream yields decoded BGR images and observation timestamps. Each clip gets isolated tracking and `FeatureExtractor` state. Use media presentation times or original capture times. A timestamp derived from verified constant frame rate must include its provenance. Quarantine dynamic samples with an unusable clock. An independent static image uses a fresh observation and has no motion history.

Map `FrameFeatures` into at most two hand slots and an optional pair record. Use anatomical side when supported by stable, reviewed metadata and bind the slot to a track across the clip. An uncertain side stays unknown, with a deterministic clip-local slot assignment. Keep track IDs as audit metadata. If an ID changes, reset temporal continuity and flag the gap. A signed pair offset must follow the chosen slot order, with its sign reversed when the order differs from Phase 4.

| Phase 4 data | Prepared representation |
| --- | --- |
| `HandFeatures.source`, `normalized_landmarks`, `position` | Preserve the original and normalized points, hand presence, position, and handedness metadata. |
| `fingers` and `distances` | Keep angles in degrees, segment and tip distances, reach ratios, geometric states, and palm-local directions in the documented digit order. Encode states categorically for model input. |
| `orientation` and `TwoHandFeatures` | Preserve the palm axes and roll, pair offset and distance, corresponding fingertip distances, relative normal angle, separation rate, and movement category. |
| `motion` and `FrameFeatures.timestamp_ms` | Preserve elapsed time, displacement, velocity, speed, direction, angle deltas, and rotation deltas. Keep timestamps and per-field validity when motion is unavailable. |

Retain `null` for unavailable values in the canonical export. For model tensors, use a numerical fill plus an explicit validity mask so a real zero differs from a missing value. Represent padding with a separate sequence mask. Keep zero-hand frames on the timeline and measure visible-hand coverage, expected two-hand coverage, and longest detection gap. Reuse Phase 4 geometry and its units, including wrist-relative Z for in-hand features and the image plane for shared distances. Preserve native sequence lengths. Start with padded batches and a cap derived from training durations. Any later resampling must respect time gaps and rerun temporal features from timestamped observations. Record dataset/schema version, source revision, detector and model version, thresholds, and preprocessing parameters.

## Evaluation and training preparation

1. **Split by verified signer before making derived examples.** Aim for about 70/15/15 by signer, for example 14/3/3 if the 20-signer target is reached. Keep every session, source recording, synchronized view, take, image modality, derived frame, and augmentation with its signer and parent recording. Group duplicate and near-duplicate sources before splitting. Audit cross-source overlap and class coverage, then freeze the test manifest. When the signer pool is small, use grouped development folds only when class coverage permits, and report the small cohort explicitly.
2. **Treat unidentified signers as a limit on evaluation.** A publisher's folder split or machine-generated track ID cannot establish signer identity. Use those files for preprocessing and exploratory development until reliable grouping is available. Keep external development data away from the final held-out cohort if any cross-source identity or recording overlap is unresolved.
3. **Balance effective examples.** Count independent takes, then inspect counts by signer, class, hand count, and source. Collect underrepresented combinations first and compare training-only class or sample weighting. Apply only label-preserving, training-only augmentation, such as mild image changes, common frame translations, and small coherent timing changes for videos. Review orientation-sensitive signs and any horizontal flip before use. Recompute landmarks, geometry, and temporal features from transformed inputs where required.
4. **Model abstention explicitly.** Collect no-hand/neutral activity, unrelated ISL signs, hand movements that resemble target forms, and incomplete attempts. Keep these categories distinct in the manifest from quality failures such as corrupted clips. Hold out some entire negative glosses to test unseen unknowns. Select rejection thresholds on validation signers and report unknown false acceptance alongside known-sign coverage. Keep augmentations, imputation, feature scaling, and any learned transformations inside the training split.
5. **Report clip-level results on unseen signers.** Use macro F1, per-class precision and recall, confusion matrices, per-signer results, and unknown false-acceptance rate. Report landmark coverage and evaluated signer and take counts next to the scores. Use the same frozen split to compare models.

### Recommended architectures for the next phase

- **Static** · Start with a small **Random Forest** on fixed-width Phase 4 geometry, presence masks, and encoded finger states. Use a regularized multinomial logistic regression as the simpler baseline. Compare on the same signer splits to see whether hand-pair and orientation features help.
- **Dynamic** · Start with a compact **masked GRU** over timestamped feature sequences. Concatenate two hand slots, pair features, validity masks, and elapsed-time information at each step. Pool valid steps or use the last valid state for one prediction per isolated clip. Compare against a simple pooled-feature baseline to check whether the sequence model adds value.

## Remaining limitations

Signer mappings inside the Amrita and INCLUDE archives, overlap across sources, sample quality, and actual landmark yield still require an ingestion audit. Four known static participants do not establish wide signer coverage. The webcam model captures hands and their image-plane relation. Body-relative location, facial expression, contact, and absolute depth are incompletely observed. A dictionary label may cover multiple regional forms or an explanatory sequence. Two-hand occlusion, mirrored footage, uneven frame timing, and short tracking gaps should be represented in quality reporting. The selected labels and dynamic variants remain pilot scope until reviewed with ISL signers and tested for separability.

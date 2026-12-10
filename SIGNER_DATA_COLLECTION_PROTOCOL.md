# HandSign Phase 5.2.2 · Signer data collection protocol

Use this protocol for a small, consented recording rehearsal before scaling the benchmark collection. The target is 20 verified signers per evaluated class across at least two recording sessions per signer and class. Each signer contributes at least five usable takes per static class and eight per dynamic class. Start with a few enrolled signers and use the review process to verify what the camera and annotation workflow can capture. [Vocabulary and annotation](ISL_ANNOTATION_GUIDE.md) · [Collection tracker](DATASET_COLLECTION_TRACKER.md)

## Enroll and verify

1. Ask a collection coordinator to explain the purpose and recording procedure in an accessible format. Discuss the specific permission scopes for capture, storage, landmark extraction, training, evaluation, sharing, and future release. Record the version of the information provided, scope decisions, retention period, contact for withdrawal, and how withdrawal affects media and derived data. Collect only under the applicable permissions.
2. A designated coordinator verifies the participant and checks the restricted roster for an existing enrollment. Assign one stable, random pseudonymous `signer_id` per verified person. Repeat visits reuse that ID. For imported footage, use a release-specific publisher mapping with a verifiable file key and reconcile overlapping cohorts only from documented evidence. Unresolved identity remains `null`, with the footage outside the signer-disjoint benchmark.
3. Keep identity, contact details, consent records, and any signer crosswalk in a restricted store separate from the project, shared trackers, and model features. The working ledger carries opaque evidence and consent references. Record which authorized coordinator performed the verification and when. Git ignore rules help keep local files out of commits. They do not provide access control.
4. Check permission scope before recording or using a take. For withdrawal or a scope change, flag the affected signer or takes in the restricted ledger, suspend further use, and trace affected raw media, annotations, exported features, and split snapshots for handling under the agreed terms. Derived landmarks can still carry personal information.

## Recording setup

| Setting | Baseline procedure |
| --- | --- |
| Camera | Use a stable, front-facing camera near eye level. Start with the verified 1280 × 720 webcam mode and aim for about 30 FPS. Record actual dimensions and timing, camera position, device or setup ID, and whether saved frames or the live preview are mirrored. |
| Framing and distance | At check-in, show the head, upper torso, and the full signing area down to the resting hands where the sign needs it. Keep elbows, wrists and fingertips clear of the edges throughout movement. Adjust distance using a reach rehearsal and record approximate distance. Recheck if the signer changes position. |
| Lighting and background | Use even frontal light, avoid strong backlighting, and use a quiet, contrasting background. Check a fast movement in the first replay for blur. Introduce moderate changes in lighting or background in later sessions while keeping the hands readable. |
| Hand visibility | Ask signers to use their natural signing hand. Keep room around both wrists for A, B, D, and two-handed dynamic material. Preserve natural contact or overlap from the reviewed form. Reframe or retake when framing hides a required part of the sign. |
| Privacy check | Choose a controlled space, keep bystanders and private objects out of frame, and capture audio only when specifically needed and covered by permission. Preserve body-relative cues needed for review. |

## Capture, check and submit

1. Start a new `session_id` for each independently scheduled capture session. Log the setup and confirm consent and signer ID. Aim for at least two sessions per signer and evaluated class. Technical changes within one sitting are setup changes within that session.
2. Use the exact approved prompt and variant revision. Show a reviewed reference or give a Deaf ISL reviewer-approved prompt. Record each prompted repetition as a new take using natural variation in pace. A retake has a new `take_id` and an optional `retake_of` link. Repeat recordings across sessions with practical variation in camera distance, lighting, and background and with both hand dominances represented across signers.
3. **Static takes:** capture a short, stable hold with the complete required handshape visible. Select one reviewed representative frame per take. Keep the original recording or photo for provenance.
4. **Dynamic takes:** record one full sign per take. Leave clear neutral context on both sides of the sign, roughly one second if comfortable, so a reviewer can mark the actual start and end. Keep both hands and relevant body locations in frame and let the resting hand sit naturally. Record neutral activity, incomplete signs, and reviewed out-of-vocabulary prompts as separate negative takes.
5. Replay the take at capture. Check cut-offs, blur, exposure, visibility, and that the complete motion or hold was recorded. Record failures and retakes in the ledger. Save original bytes and SHA-256 with the media identifier. Replays, alternate crops, synchronized views, and selected frames are linked derivatives of the same take.
6. Hand off the take and its capture metadata for consent, variant, annotation, and technical review. Count a take as usable only after those checks and the admission rules in the tracker. Save future collection media under a separate, access-controlled location or an ignored local subfolder such as `dataset/raw/collection/<release_id>/`, with write access limited to the collection team. Keep the Phase 5.2 pilot separate. [Existing preprocessing layout](DATASET_PREPROCESSING.md#layout-and-metadata)

## Metadata forms

Copy these headers into access-controlled working ledgers. These are empty forms. Store participant names and consent paperwork separately from all three.

```csv
signer_id,verification_ref,verified_by,verified_at,consent_ref,permission_status,declared_dominance
```

- `verification_ref` points to a restricted enrollment check or a publisher mapping with its release and file key. `permission_status` should distinguish active, pending, restricted, and withdrawn permission. Record the exact permitted uses in the consent record. Use `unknown` for undeclared dominance. Dominance is independent of the active hand in a take. An unresolved signer has no verified roster row and is represented as `null` in the take metadata.

```csv
session_id,signer_id,started_at,setup_id,camera_ref,actual_width,actual_height,clock_basis,preview_mirrored,saved_mirrored,distance_m,lighting,background,operator_id
```

```csv
take_id,session_id,signer_id,recording_id,video_id,sample_id,media_sha256,view_id,label_id,variant_id,prompt_revision,retake_of,consent_or_license_ref,annotation_ref,review_status
```

- Each `take_id` identifies an independent prompted repetition. `recording_id` identifies the direct parent recording. Multiple takes cut from one parent retain that parent ID. All angles of a take share its `take_id`, and each encoded video has its own `video_id` and checksum. For a standalone photo, leave `video_id` null and identify the photo by `sample_id` and its checksum. `sample_id` joins the selected view and annotation to the export. Keep equipment or capture details at session level unless the setup changes, then add a setup reference for the take.
- The future manifest can use the take ID as `sequence_id`, the parent recording under a stable source namespace as `recording_group`, and the restricted verification reference as `signer_evidence`. Store session and annotation records separately by key. A source with unresolved identity keeps the `signer_id` and `signer_evidence` fields null.
- Keep one verified signer in one split across every session, view, take, and derivative. Resolve cross-source overlaps from evidence before counting a signer twice. The split and counting procedure is in the tracker. [Collection accounting](DATASET_COLLECTION_TRACKER.md)

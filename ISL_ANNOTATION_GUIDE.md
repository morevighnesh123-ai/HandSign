# HandSign Phase 5.2.2 · ISL annotation guide

## Vocabulary review register

The IDs below identify project labels. The English glosses and the published form are reference material for a Deaf ISL reviewer. Until a variant is approved, treat the pilot labels as publisher or study labels and the requested hand roles as provisional.

| Label ID | Kind | Candidate hand roles | Current review state and reference |
| --- | --- | --- | --- |
| `1`, `2`, `3`, `4`, `5` | Static | One required hand per selected form | Existing pilot labels, pending separate review per digit. [ISLRTC numbers](https://cdnbbsr.s3waas.gov.in/s3f7e2b2b75b04175610e5a00c1e221ebb/uploads/2024/07/202407101943173279.pdf#page=1) |
| `A`, `B`, `D` | Static | Two required hands per selected form | Existing pilot labels, pending separate review per letter. Review contact and wrist visibility for A. [ISLRTC alphabet](https://cdnbbsr.s3waas.gov.in/s3f7e2b2b75b04175610e5a00c1e221ebb/uploads/2025/06/202506021220778202.pdf#page=1) |
| `HELLO` | Dynamic, slot 1 | Confirm the signing hand and any resting hand on each take | Existing pilot gloss. Review the exact variant, active role, and signing bounds before using the clips in a benchmark. [Pilot findings](DATASET_QUALITY_REVIEW.md#hello--why-coverage-was-low) |
| `WASH-HANDS` | Dynamic, proposed slot 2 | Review the required hand roles and contact through the motion | Preferred second dynamic sign. The dictionary lists the concept. The exact benchmark form and licensed, signer-indexed training takes are still pending. [ISLRTC W index](https://divyangjan.depwd.gov.in/islrtc/listpage.php?type=W) · [ISLRTC FAQ](https://islrtc.nic.in/faq/) |
| `THANK-YOU` | Dynamic, fallback for slot 2 | Review hand roles for the chosen variant | Alternate if WASH-HANDS cannot be sourced or captured for the pilot. The official index lists more than one form. Review separability from HELLO and acquire eligible takes before selecting this alternate. [ISLRTC T index](https://divyangjan.depwd.gov.in/islrtc/listpage.php?type=T) |

Activate one second dynamic label. Keep individual registry rows per label and variant, including each digit and letter above. The reviewer records the exact reference, intended meaning and context, visible distinguishing cues, hand configuration, active/supporting hand roles, expected signing stages, confusable forms, variant notes, and consent or source use terms. Record the decision as `pending`, `approved_prompt`, or `excluded`, with a version and reviewer reference. Keep new variant decisions versioned and preserve publisher glosses. For WASH-HANDS, review the handwashing meaning separately from washing a face, washing utensils, or a generic washing form.

Copy this header into the vocabulary review ledger. An approved prompt can be used for collection, and each resulting take still needs a review decision.

```csv
label_id,variant_id,prompt_revision,kind,source_gloss,reference_uri,meaning_context,expected_hand_roles,distinguishing_cues,variant_notes,confusable_forms,usage_terms_ref,review_status,reviewer_id,reviewed_at
```

## Dynamic annotation sidecar

Use one versioned JSON record per sample and selected video. Keep the sidecar alongside the new collection records, with the raw clip and existing pilot outputs intact. The template below is a draft with empty placeholders.

```json
{
  "schema_version": 1,
  "annotation_id": null,
  "revision": 1,
  "sample_id": null,
  "video_id": null,
  "take_id": null,
  "media_sha256": null,
  "time_basis": "video_pts_relative_ms",
  "frame_provenance_ref": null,
  "label_id": null,
  "source_gloss": null,
  "variant_id": null,
  "variant_notes": null,
  "annotation_source": {
    "kind": null,
    "reference": null
  },
  "signing_interval": null,
  "distinguishing_spans": [],
  "hands": [],
  "role_spans": [],
  "quality_spans": [],
  "detector_run_ref": null,
  "track_bindings": [],
  "review": {
    "state": "draft",
    "annotator_id": null,
    "reviewer_id": null,
    "reviewed_at": null,
    "evidence_ref": null,
    "notes": null
  }
}
```

| Field | How to fill it |
| --- | --- |
| Identifiers and provenance | Use collection ledger IDs and the exact media digest. For older clips, use the source sample and video keys without replacing the original label or signer metadata. `annotation_source.kind` is `human_video_review` for frame annotations and `publisher_annotation` when transcribing an accountable published annotation. Give the reference, including the original version when relevant. Review imported labels against the selected variant. |
| `signing_interval` | Use `{start_ms, end_ms}` in milliseconds relative to the first displayed frame's presentation timestamp. Start is inclusive and anchored to the first frame that belongs to the sign. End is exclusive, at the first post-sign frame or the verified end of the last frame. Exclude lead-in and trailing rest. Use `frame_provenance_ref` to point to the source frame index, PTS, and time base for this video. If boundaries are ambiguous, record uncertainty and leave the annotation pending. Use distinct sample IDs for multiple signs cut from one parent. |
| `distinguishing_spans` | Entries are `{start_ms, end_ms, cue}` inside the signing interval. Mark the movement or pose windows needed to distinguish this variant from similar signs. Use these windows to audit coverage and gaps at the critical moments. |
| `hands` | Entries are `{hand_id, anatomical_side}`. Assign clip-local human IDs to visible hand identities. Use `left`, `right`, or `unknown` in anatomical coordinates, accounting for saved mirroring. A clip-local hand ID can survive a tracker reset. It is independent of signer identity and detector track ID. |
| `role_spans` | Entries are `{start_ms, end_ms, active_hand_ids, resting_hand_ids}`. Within the signing interval, use ordered, nonoverlapping spans and make a new span when a role changes. A supporting hand required by the sign belongs in the active set even when held still. Both sets use IDs from `hands`. Leave unresolved role spans pending and mark `role_uncertain`. |
| `quality_spans` | Entries are `{start_ms, end_ms, hand_id, reason, notes}`. Use a hand ID for a hand-specific span and `null` for the full frame. Record `occluded`, `out_of_frame`, `motion_blur`, `decode_gap`, `detector_miss`, or `role_uncertain` as applicable. Spans may overlap when multiple issues occur. |
| `track_bindings` | Entries are `{start_ms, end_ms, hand_id, track_id}` scoped to `detector_run_ref`. The reference identifies the landmark export and its model and run revision. In each time span, bind each detected ID to at most one human hand and each human hand to at most one detected ID. Start a new binding at an ID change after visual confirmation. Gaps remain unbound. |
| `review` | Use stable reviewer references and decisions `draft`, `approved`, `needs_adjudication`, or `rejected`. Record the evidence, date, and rationale. Keep names and contacts in the private role roster. Preserve earlier revisions when changing decisions. |

## HELLO · active-hand review procedure

1. A Deaf ISL reviewer marks the exact variant and signing interval on the original video. Identify each active hand from the sign across time, including the preparation and distinguishing movement specific to that form. Record the resting hand as context. Dominance, raw MediaPipe handedness, and motion magnitude can help an annotator inspect the footage, but the reviewer confirms the roles.
2. Align the original video and Phase 5.2 landmarks by source frame index and PTS. Inspect the first, distinguishing, and last stages, then scrub through any occlusion, crossing, pause, or tracker reset. Establish track bindings from visible positions and continuity. Mark gaps or uncertainty when the active hand cannot be reliably matched. Do the same for new collection exports once they exist.
3. In a later dataset version, score **confirmed active-hand coverage within the reviewed signing interval**. A frame is usable when every required active hand has a confirmed binding and valid, reliable landmarks. Two detections can be usable if they include the required signing hand. A sole resting-hand detection is missing active evidence. Preserve the original detections and record the human quality mask separately.
4. Report the fraction of in-interval decoded frames meeting the active-hand rule, including unbound and occluded frames in the denominator. Separately measure uncovered PTS time, including decoding gaps, and the longest active-track gap through the distinguishing motion. Use the existing proposed benchmark floor of at least 90% valid active-hand frames and no distinguishing-movement gap longer than 150 ms. A two-handed sign also needs both required hands visible at distinguishing poses. [Quality review and floors](DATASET_QUALITY_REVIEW.md)
5. A second reviewer checks the variant and difficult timelines before approval. Disagreements about boundaries, supporting hands, confusable forms, or uncertain identity enter adjudication before the take is counted. The annotations are review records. Applying them to eligibility and exports is a later versioned change, using the unchanged detector and feature extractor as inputs. [Original pilot validation](dataset/processed/phase-5-2-pilot/reports/validation.json)

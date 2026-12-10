# HandSign Phase 5.2.2 · Dataset collection tracker

This is the initial collection ledger summary. Counts should be reconciled from the verified signer roster, session and take ledgers, and approved annotations and quality checks. The original preprocessing pilot has 28 technical acceptances and zero verified signers. It contributes **zero benchmark takes** at this stage. [Recording protocol](SIGNER_DATA_COLLECTION_PROTOCOL.md) · [Annotation guide](ISL_ANNOTATION_GUIDE.md)

## Per-class progress

| Label | Type | Pilot technical acceptances | Qualified signers / goal | Usable benchmark takes / goal | Next review |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | Static | 3 | 0 / 20 | 0 / 100 | Approve the numeral form |
| 2 | Static | 3 | 0 / 20 | 0 / 100 | Approve the numeral form |
| 3 | Static | 3 | 0 / 20 | 0 / 100 | Approve the numeral form |
| 4 | Static | 3 | 0 / 20 | 0 / 100 | Approve the numeral form |
| 5 | Static | 3 | 0 / 20 | 0 / 100 | Approve the numeral form |
| A | Static | 2 | 0 / 20 | 0 / 100 | Review contact and record retakes with wrist clearance |
| B | Static | 3 | 0 / 20 | 0 / 100 | Approve the two-hand form |
| D | Static | 3 | 0 / 20 | 0 / 100 | Approve the two-hand form |
| HELLO | Dynamic | 5 | 0 / 20 | 0 / 160 | Review variants, signing bounds, and active/resting hands |
| WASH-HANDS | Dynamic, proposed slot 2 | 0 | 0 / 20 | 0 / 160 | Review the form and collect eligible, signer-indexed takes |
| THANK-YOU | Fallback only | 0 | — | — | Review only if needed for the second dynamic slot |

Eight static classes and two approved dynamic classes imply **1,120 usable positive takes** at the planning floor. This assumes at least five static or eight dynamic takes per signer per class. The fallback shares the second dynamic slot. Consent-covered negative takes are tracked separately and do not fill positive quotas.

## Working ledger and counting rules

Keep per-signer progress in a restricted working file. Copy this header and use one row per verified signer and label. Log withdrawals and rejected takes in the source ledgers and reconcile the summary when a review is revised.

```csv
signer_id,label_id,variant_id,planned_partition,captured_unique_takes,awaiting_review,rejected,withdrawn,approved_usable_unique_takes,distinct_usable_session_count,qualified,reviewed_at,evidence_ref
```

1. A **usable take** has evidence-backed signer and session links, permission for the intended use, an approved exact variant, a reviewed label or dynamic sidecar, and passing media and landmark quality. Count at most one per independent repetition. Exclude duplicates, alternative views, augmented copies, unverified data, and unresolved or withdrawn records.
2. Count a **qualified signer** once per class when they have at least five usable static takes or eight usable dynamic takes in that class and those takes span at least two independently held recording sessions. Keep one consistent ID across every class and source.
3. Check both the qualified signer count and the usable take count in each partition. Extra recordings from one signer cannot fill another signer's minimum. Resolve any link across signer, session, parent recording, take, view, or duplicate groups before counting that group in a split.

## Evaluation allocation

| Partition | Planned verified signers per class | Usable static takes per class | Usable dynamic takes per class | Current state |
| --- | ---: | ---: | ---: | --- |
| Train | 14 | 70 | 112 | Unassigned |
| Validation | 3 | 15 | 24 | Unassigned |
| Test | 3 | 15 | 24 | Unassigned |

Use a single roughly 70/15/15 signer-disjoint split across labels. If signers record different classes, recruit to cover each partition's missing label-by-signer cells. Keep all sessions and derivatives of a signer in the same partition, along with linked recordings or duplicates. Reconcile exact file hashes and reviewed near-duplicates across sources, quarantine unresolved overlap, and freeze the final approved split manifest before training. [Quality review split requirements](DATASET_QUALITY_REVIEW.md#signer-independent-split)

## Readiness checklist

- [ ] A Deaf ISL reviewer approves the exact prompts, roles, and distinguishing cues for the static classes, HELLO, and one second dynamic class.
- [ ] Collection coordinator records valid permission and verified identities. Each capture session and take has complete provenance.
- [ ] Rehearsal confirms framing, timestamp alignment, annotation review, and the handling of HELLO's resting hand.
- [ ] Every evaluated class meets the approved take, signer, session, and quality floors in all three partitions.
- [ ] Reviewed quality audit and split manifest have been approved for Phase 5.3.

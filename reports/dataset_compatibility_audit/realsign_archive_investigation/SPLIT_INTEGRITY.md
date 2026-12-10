# RealSign split integrity

Keep RealSign's original `Training`, `Testing` and `Validation` names as provenance. They are **unsafe for evaluation as published**. The byte audit found **648** duplicate groups spanning folders, involving 1,397 labelled entries.

| Original split pair | SHA-256 groups appearing in both |
|---|---:|
| Training and Testing | 599 |
| Training and Validation | 98 |
| Testing and Validation | 51 |

The pair counts overlap. Fifty groups appear in all three original splits and contribute to all three rows. The 1,397 involved entries include 685 from Training, 612 from Testing and 100 from Validation. File hashes reveal exact leakage. Unknown signer and session identities leave other leakage unresolved even after exact deduplication. [Duplicate evidence](DUPLICATE_AND_LABEL_CONFLICTS.md)

**RealSign is the leading candidate for the primary static training source, pending ISL form review and an independent evaluation design.** It has the broadest available still-image coverage and a documented CC0 release. Review a sample of each intended class before adoption. Keep J and Z stills out of motion training. The ZIP contains no motion data.

Controlled preparation can start with a manifest from the existing archive index. Preserve publisher members, labels and split fields. Assign duplicate group keys by SHA-256, select one representative per same-label group, and exclude both E/K entries. Keep the `Letters/` references separate. Leave file extraction and training pending.

For future evaluation, use independently collected, consented recordings with known pseudonymous signer IDs, and reserve entire signers and their sessions for validation or test. Check these sets against development data for exact and near-duplicate overlap before freezing partitions. Keep RealSign in the development pool while its signer IDs are unknown. A new image-level split alone cannot establish signer independence. [Archive provenance](PROVENANCE_AND_LICENSE.md)

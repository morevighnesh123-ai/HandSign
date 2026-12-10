# RealSign duplicates and label conflicts

The audit recomputed SHA-256 for all 25,977 labelled member streams in the ZIP. Python's ZIP reader also checked each member's CRC. Every path, split, label, byte count and digest matched HandSign's previous archive index. The analysis below counts the three labelled folders. All 26 files under `Letters/` share hashes with labelled samples and add zero unique payloads. [Prior member index](../../../dataset/processed/alphabet_archive_inventory/members.csv)

| Measure | Count |
|---|---:|
| Distinct labelled payloads by SHA-256 | 25,086 |
| Exact duplicate groups | 787 |
| Copies beyond one per SHA-256 | 891 |
| Duplicate groups contained in one split | 139 |
| Duplicate groups spanning splits | 648 |
| Duplicate groups present in all three splits | 50 |
| Duplicate groups with conflicting labels | 1 |

## E/K conflict

`Testing/E/301.jpg` and `Testing/K/301.jpg` have the same 314-byte payload, the same CRC-32 (`54515db6`) and the same SHA-256 (`4a84bf5490d2e6b90fcc40500851b71e8e7d039c9cc5b374a696076c257d0121`). Both entries are in `Testing`. Their small size and identical bytes leave validity and intended label unresolved in this byte-only audit. Keep both paths and original labels in provenance. Exclude both from any prepared data until a human review with an ISL reference or a publisher correction resolves the conflict.

For same-label duplicate groups, preserve the source records and select one representative in a future derived manifest. Use the SHA-256 as the group key so aliases cannot cross partitions. Matching hashes establish byte equality. Re-encoded and visually near-identical samples require a separate assessment. [All 787 duplicate groups and original member paths](investigation_summary.json)

# RealSign preparation notes

The manifest uses the audited member CSV and investigation JSON. The preparation reads those text files and leaves media and the archive untouched.

Each SHA-256 group retains one representative when all its publisher labels agree. The representative is the lexicographically first original member path. `source_members_json` preserves all paths, original labels, split names and byte counts for the group. A group can contain repeats within a publisher split and across publisher splits.

Conflicting hashes are excluded as complete groups. The summary preserves their original member records for review. Publisher references under `Letters/` are listed separately in the summary.

The original split field records where the publisher placed the representative. The manifest defines no evaluation partitions. The dataset lacks per-sample signer and session metadata, which appears as blank CSV fields. All labels require form review before training. The J and Z entries are still photographs.

Reproduce from the HandSign project root with a new output directory.

```powershell
.\.venv\Scripts\python.exe -B -m dataset.realsign_manifest --output reports/dataset_compatibility_audit/realsign_archive_investigation/prepared_rebuild
```

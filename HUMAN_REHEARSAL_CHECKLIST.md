# HandSign human recording rehearsal checklist

Use this checklist for an operator-led technical rehearsal with **2–3 consenting ISL signers**. Keep the working checklist, results, recordings, and annotations in restricted local storage. [Recording schedule](PILOT_RECORDING_SCHEDULE.md) · [Recording protocol and ledger headers](SIGNER_DATA_COLLECTION_PROTOCOL.md)

## 1. Prepare the team and storage

- [ ] Assign a coordinator for identity and permissions, an operator for capture and logging, and an annotator and Deaf ISL reviewer. Arrange a second reviewer for approvals and difficult timelines. Keep each role's real identity in a restricted roster.
- [ ] Explain the procedure and the right to pause or withdraw in an accessible format. Check permission for the planned recording, original and backup storage, landmark extraction, annotation, and reviewer access. Record the permitted uses, retention period, withdrawal contact, and applicable restrictions in the private consent record. Check permission again at the second session.
- [ ] Verify each signer privately and check for an existing enrollment. Assign or reuse a stable random `signer_id`. Keep names, contacts, consent documents, and the identity crosswalk separately from the rehearsal files. Use opaque IDs and evidence references in working files, and leave undeclared hand dominance as `unknown`.
- [ ] Confirm the exact prompt and variant revision for each label with a Deaf ISL reviewer. Use the vocabulary register and skip any label whose prompt is pending. A reviewed prompt authorizes use of that form for the rehearsal. The resulting take gets its own review. [Vocabulary review register](ISL_ANNOTATION_GUIDE.md#vocabulary-review-register)
- [ ] Make an access-controlled rehearsal folder outside HandSign and a separate access-controlled backup location. Create `ledgers`, `media`, `replays`, `annotations`, and `results` folders under the rehearsal root. In `ledgers`, create UTF-8 `signers.csv`, `sessions.csv`, and `takes.csv` using the exact headers in the protocol. Restrict automatic sync and set the recorder's save location or import path before capture. [Metadata forms](SIGNER_DATA_COLLECTION_PROTOCOL.md#metadata-forms)

## 2. Check the camera and start a session

- [ ] Open the HandSign preview from the project root. Aim for 1280 × 720 near 30 FPS, with the camera near eye level and facing the signer. Use even frontal light and a quiet background. Include the head, upper torso, full signing area, and natural resting-hand position. Check wrist and fingertip clearance during a full-speed reach. Check the preview orientation, then close the preview with Esc to release the device.
- [ ] Open the team's approved recorder. Use one original file per prompted repetition. Select the intended camera and video mode in the recorder. Confirm that the scene excludes bystanders and that the audio setting and save location match permission. Windows Camera, if installed, uses its Video mode and on-screen record/stop controls. A phone or other approved recorder can provide an original MP4 if the desktop recorder is unavailable.
- [ ] Assign a new `session_id` for each independently scheduled sitting. Record the signer and operator references, setup and camera IDs, actual saved dimensions, approximate distance, lighting, background, and saved and preview mirroring. Use an ISO 8601 time with UTC offset, `video_pts_relative_ms` for video sessions, and `true` or `false` for the mirror fields. Verify recording properties on the first saved take before continuing. Keep the saved dimensions and mirroring fixed in that sitting.

```powershell
Set-Location -LiteralPath 'C:\Users\morev\HandSign'
.\.venv\Scripts\python.exe -B .\main.py --camera-index 0 --width 1280 --height 720 --debug-features
# After closing HandSign, launch Windows Camera if this login lists it.
$pilotCameraApp = Get-StartApps | Where-Object AppID -like 'Microsoft.WindowsCamera_*' | Select-Object -First 1
if ($pilotCameraApp) {
    Start-Process explorer.exe -ArgumentList ('shell:AppsFolder\' + $pilotCameraApp.AppID)
} else {
    'Open the team-approved recorder or use an approved phone.'
}
```

## 3. Record, name and register each take

- [ ] **Static:** Record a short, stable hold for each approved prompt. For 1–5, keep the required hand fully visible. For A, B and D, leave room around both wrists and fingertips and preserve the reviewed contact. Pick one representative frame during review. Save the entire original.
- [ ] **HELLO:** Record one full sign per clip with roughly one second of natural neutral context on either side where comfortable. Keep the full movement and relevant body locations visible. Allow the resting hand to stay naturally in frame on some takes. Preserve the approved form and the signer's natural pace and hand choice.
- [ ] Save the original bytes under `media/<sample_id>.<extension>`. Use a pseudonymous filename. Hash the file immediately after ingest. In the take row, link the actual signer and session, take, parent recording, selected view, video ID, sample ID, SHA-256, label, variant and prompt revision. Use the enrolled consent reference in `consent_or_license_ref` and start the take at `draft`. Even a static hold has a `video_id` when recorded as a clip. Leave `video_id` empty only for a standalone image.
- [ ] Play the take back before the next block. Check that the hands and the complete hold or motion were captured clearly. Log technical failures even when capture produced no file. Give each repeat or retake new IDs, and use `retake_of` when repeating a failed take. Preserve recorded originals and the reason for a retake under the applicable consent terms.
- [ ] For the second sitting, reuse the same signer ID and a new session ID. Recheck consent, framing, and a first saved file before continuing. [Per-session take plan](PILOT_RECORDING_SCHEDULE.md)

## 4. Replay, annotate and validate

### Register the original before replay

1. Open the restricted rehearsal folder in File Explorer. Inside it, confirm that `ledgers`, `media`, `replays`, `annotations` and `results` already exist. Confirm that `ledgers` contains `signers.csv`, `sessions.csv` and `takes.csv`. Use the exact UTF-8 CSV headers and record real signer, session, and consent information. [Metadata forms](SIGNER_DATA_COLLECTION_PROTOCOL.md#metadata-forms)
2. In `takes.csv`, find the row for the prompted recording. Copy the value under `sample_id` for that row. Store exactly one original in `media` whose filename before the extension is that ID, with matching capitalization. Keep the recorder's real extension. The helper reads the supported formats from the importer and checks that the extension agrees with the row's `video_id`. A static hold recorded as video still needs a `video_id`.
3. In **Windows PowerShell**, run the block below. Paste the original file's full path when prompted. Enter the printed lowercase SHA-256 under `media_sha256` in the take row and save the CSV. On the first video from each setup, check actual dimensions and PTS cadence before finalizing the session row. [Saved-file preflight](PILOT_VALIDATION_REPORT.md#saved-file-preflight)

```powershell
Set-Location -LiteralPath 'C:\Users\morev\HandSign'
$pilotMedia = (Read-Host 'Paste the full path to the saved original file').Trim().Trim('"')
if (-not $pilotMedia -or -not (Test-Path -LiteralPath $pilotMedia -PathType Leaf)) {
    throw 'Original file missing. Copy its full path from File Explorer and run this block again.'
}
.\.venv\Scripts\python.exe -B -c "import sys; from pathlib import Path; from dataset.manifest import file_digest; print(file_digest(Path(sys.argv[1])))" $pilotMedia
```

### Run the helper

Open Windows PowerShell from the Start menu. Copy both lines below. The first moves to the HandSign project folder. The second starts the helper in a fresh PowerShell process with execution policy set for that process.

```powershell
Set-Location -LiteralPath 'C:\Users\morev\HandSign'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_pilot_rehearsal.ps1
```

Enter the actual restricted rehearsal folder, then the exact `sample_id` from `takes.csv`. Choose **S** for a static pose or **D** for HELLO or another dynamic clip. Paste paths as ordinary text when prompted. The helper checks the ledgers, finds the original, compares the digest and prints the exact replay command before running it. Every successful replay has a new filename in `replays`. Keep the window open while reviewing the sample.

- [ ] **Static selection:** Step through the original and identify one sharp, stable frame with the required hands and reviewed pose. Match it to the zero-based `frame_index` in the saved replay. At the prompts, enter that index and the reviewed hand count, `1` or `2`. Use index `0` for a still image.
- [ ] **Dynamic timeline:** Step through the original in presentation order, matching `frame_index` and source PTS/time base to replay `timestamp_ms`. Start on the first in-sign frame. End at the first post-sign frame's timestamp, or at the verified final frame end when the sign runs to the end. Keep lead-in and trailing rest outside the half-open interval. Record distinctive movement or pose spans within it. Leave ambiguous boundaries pending.
- [ ] **Hands and uncertainty:** Assign clip-local hand IDs and anatomical sides using the saved orientation. Split ordered `role_spans` when roles change. A linguistically required supporting hand belongs in `active_hand_ids` even when still. A visible idle hand belongs in `resting_hand_ids`. Bind active IDs to replay tracks using the video and landmark positions and start a new binding after an observed ID change. Leave unconfirmed bindings open. Use `quality_spans` for occlusion, out-of-frame movement, blur, detector misses, decode gaps, and role uncertainty. Specify the affected hand or use `null` for the whole frame. Record the timestamps and reason.
- [ ] **Disagreements:** Record both interpretations and the affected PTS range in the private results. Use `needs_adjudication` in both the sidecar and ledger with reviewer reference, zoned timestamp, evidence and notes. Preserve earlier sidecar revisions. A different reviewer provides the recorded approval after resolution.
- [ ] **Provenance and validation:** Complete a human annotation using the sidecar schema. Copy the printed `detector_run_ref` and `frame_provenance_ref` and link the sample IDs, SHA-256, and human reviewer fields. Match `annotation_id` to the take's `annotation_ref` and the two review states to each other. Save it as UTF-8 JSON in `annotations` with a name such as the sample ID followed by `-r01.json`. Type that filename at the prompt. Press Enter with the field blank to finish with replay only. If you rerun the helper later and the replay references differ, review the new track bindings and save a revised sidecar before checking it. [Sidecar schema](ISL_ANNOTATION_GUIDE.md#dynamic-annotation-sidecar)
- [ ] Record the command result, metrics and review decision in the private results template. `quality_target_met: true` means the sample passed the technical checks for the supplied inputs. `false` calls for investigating the recorded frame or coverage metrics. A Deaf ISL reviewer still reviews the sign and annotation. [How to interpret results](PILOT_VALIDATION_REPORT.md#how-to-evaluate-a-take)

### Common problems

| Message or symptom | What to do |
| --- | --- |
| `argument --ledgers: expected one argument` | Start the helper with the two PowerShell lines above. It collects paths and arguments in the same run. |
| Missing rehearsal folder, subfolder, or CSV | Paste the existing root that contains the five named subfolders. Use the recording protocol headers and the coordinator's real records for any missing ledger. |
| Sample missing or preflight fails | Open `takes.csv` and copy the full `sample_id` with matching capitalization. Check the signer and session links, consent reference, required fields, and lowercase SHA-256. |
| Original missing, extension unsupported, or hash mismatch | Find the correct original. Check the filename stem and `video_id`, and keep only the ledger-linked original under that stem in `media`. Resolve any checksum discrepancy with the coordinator. |
| Missing or rejected annotation | Save the completed `.json` in `annotations` and enter its filename, including the extension. Check the take's `annotation_ref`, replay references, and the human annotation fields in the error message. |

## 5. Back up and close the session

- [ ] Copy the original media, ledgers, versioned sidecars, replay evidence and results to the authorized backup. Keep the identity and consent store separately protected. Verify every original and its backup against the recorded SHA-256. Verify copies of ledgers and review artifacts against the exact versions archived for the session.
- [ ] Record mismatches, failed backups, retakes and open review items with an owner. Re-copy from verified originals when a transfer fails, and preserve evidence of the failure. Complete the rehearsal report after both sessions. Record any remaining workflow changes before scaling collection. [Results template](PILOT_VALIDATION_REPORT.md#rehearsal-results-template)

```powershell
Set-Location -LiteralPath 'C:\Users\morev\HandSign'
$pilotMedia = (Read-Host 'Paste the full path to the original').Trim().Trim('"')
$pilotBackup = (Read-Host 'Paste the full path to the authorized backup copy').Trim().Trim('"')
$pilotExpected = (Read-Host 'Paste media_sha256 from the take row').Trim()
if (-not $pilotMedia -or -not $pilotBackup -or $pilotExpected -cnotmatch '^[0-9a-f]{64}$') {
    throw 'Two paths and the registered lowercase SHA-256 are required.'
}
@'
import sys
from pathlib import Path
from dataset.manifest import file_digest

original, backup, expected = sys.argv[1:]
try:
    matches = all(file_digest(Path(path)) == expected for path in (original, backup))
except OSError as error:
    raise SystemExit(f"Could not read the original or backup: {error}") from None
if not matches:
    raise SystemExit("Original or backup SHA-256 differs from the take ledger.")
print("Original and backup match the take ledger.")
'@ | .\.venv\Scripts\python.exe -B - $pilotMedia $pilotBackup $pilotExpected
```

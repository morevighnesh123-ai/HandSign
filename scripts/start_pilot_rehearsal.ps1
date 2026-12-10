# Run one registered sample through the existing HandSign pilot commands.

function Invoke-PilotPython {
    param(
        [string]$Python,
        [string[]]$Arguments,
        [string]$InputCode,
        [string]$OnFailure
    )

    if ([string]::IsNullOrWhiteSpace($Python) -or $Arguments.Count -eq 0 -or
        @($Arguments | Where-Object { [string]::IsNullOrWhiteSpace($_) }).Count -gt 0) {
        throw 'A command argument is empty. Restart the helper and complete all required prompts.'
    }
    # Preserve native stderr and handle the exit code ourselves in PowerShell 5.1 and 7.
    $PSNativeCommandUseErrorActionPreference = $false
    if ($InputCode) {
        $output = $InputCode | & $Python @Arguments
    } else {
        $quoted = (@($Python) + $Arguments) | ForEach-Object { "'" + $_.Replace("'", "''") + "'" }
        Write-Host ("& " + ($quoted -join ' '))
        $output = & $Python @Arguments
    }
    if ($LASTEXITCODE -ne 0) {
        throw $OnFailure
    }
    return (($output -join [Environment]::NewLine) | ConvertFrom-Json -ErrorAction Stop)
}

function Get-PilotRecording {
    param([string]$MediaFolder, [string]$Sample, $Selection, [string]$Mode)

    $files = @(Get-ChildItem -LiteralPath $MediaFolder -File |
        Where-Object { $_.BaseName -ceq $Sample })
    if ($files.Count -eq 0) {
        throw "No original found in '$MediaFolder' for sample '$Sample'. Place the original there with the sample ID as the filename stem and keep its real extension."
    }
    if ($files.Count -gt 1) {
        throw "Multiple files have the stem '$Sample'. Keep just the ledger-linked original under that exact name in the media folder."
    }
    $recording = $files[0]
    $extensions = @($Selection.extensions)
    if ($extensions -notcontains $recording.Extension) {
        $accepted = $extensions -join ', '
        throw "Unsupported extension '$($recording.Extension)' for this take. Expected $accepted based on video_id. Check the ledger and use the original file's real format."
    }
    if ($Mode -eq 'D' -and -not $Selection.is_video) {
        throw 'Dynamic validation needs a video and a video_id in takes.csv. Choose the registered video take.'
    }
    $stream = $recording.OpenRead()
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        $digest = [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '')
    } finally {
        $hasher.Dispose()
        $stream.Dispose()
    }
    if ($digest -ne $Selection.media_sha256) {
        throw 'The original SHA-256 differs from takes.csv. Locate the correct original or resolve the ledger discrepancy with the coordinator.'
    }
    return $recording.FullName
}

function Read-PilotAnnotation {
    param([string]$Folder, [string]$Sample)

    $suggestions = @(Get-ChildItem -LiteralPath $Folder -File -Filter '*.json' |
        Where-Object { $_.BaseName -ceq $Sample -or $_.BaseName.StartsWith("$Sample-", [StringComparison]::Ordinal) })
    if ($suggestions.Count) {
        Write-Host ("Candidate sidecars: " + ($suggestions.Name -join ', '))
    } else {
        Write-Host "No named sidecar found yet. Save the human annotation in '$Folder', for example as '$Sample-r01.json'."
    }
    $name = ([string](Read-Host 'Enter the annotation filename when ready, or press Enter to finish with replay only')).Trim().Trim('"')
    if (-not $name) { return }
    if ($name -match '[\\/:*?"<>|]' -or [IO.Path]::GetExtension($name) -ne '.json') {
        throw 'Enter a .json filename from the annotations folder. Use the filename only.'
    }
    $path = Join-Path $Folder $name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Annotation file missing: '$path'. Save the completed sidecar there, then run the helper again."
    }
    return $path
}

function Start-PilotRehearsal {
    $ErrorActionPreference = 'Stop'
    $rootText = ([string](Read-Host 'Paste the full path to your restricted rehearsal folder')).Trim().Trim('"')
    if (-not $rootText -or -not (Test-Path -LiteralPath $rootText -PathType Container)) {
        throw 'Rehearsal folder missing. Paste the full path of the existing folder that contains ledgers, media, replays, annotations and results.'
    }
    $root = (Get-Item -LiteralPath $rootText).FullName
    $missing = @(foreach ($name in 'ledgers', 'media', 'replays', 'annotations', 'results') {
        if (-not (Test-Path -LiteralPath (Join-Path $root $name) -PathType Container)) {
            "folder $name"
        }
    })
    $ledgers = Join-Path $root 'ledgers'
    foreach ($name in 'signers.csv', 'sessions.csv', 'takes.csv') {
        if (-not (Test-Path -LiteralPath (Join-Path $ledgers $name) -PathType Leaf)) {
            $missing += "file ledgers/$name"
        }
    }
    if ($missing.Count) {
        throw ("Missing rehearsal items: " + ($missing -join ', ') + '. Set them up with the checklist and use the recording protocol CSV headers and actual records.')
    }

    $sample = ([string](Read-Host 'Enter the exact sample_id from your takes.csv row')).Trim()
    if ($sample -cnotmatch '^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$') {
        throw 'Sample ID missing or invalid. Copy the sample_id value from takes.csv using letters, digits, hyphens and underscores.'
    }
    $project = Split-Path -Parent $PSScriptRoot
    $python = Join-Path $project '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'HandSign .venv Python is missing. Restore the project virtual environment using README.md.'
    }

    $preflight = @'
import csv
import json
import sys
from pathlib import Path

from config.settings import HAND_MODEL_PATH
from dataset.media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from dataset.pilot_metadata import load_pilot_take

try:
    take, session = load_pilot_take(Path(sys.argv[1]), sys.argv[2])
    is_video = bool(take["video_id"])
    if is_video and session["clock_basis"] != "video_pts_relative_ms":
        raise ValueError("A video take needs the video_pts_relative_ms session clock.")
    if not HAND_MODEL_PATH.is_file():
        raise ValueError("Hand model missing. See model/assets/README.md.")
except (OSError, ValueError, csv.Error) as error:
    raise SystemExit(f"Pilot preflight: {error}") from None

print(json.dumps({
    "label_id": take["label_id"],
    "media_sha256": take["media_sha256"],
    "is_video": is_video,
    "extensions": sorted(VIDEO_EXTENSIONS if is_video else IMAGE_EXTENSIONS),
}))
'@
    Push-Location -LiteralPath $project
    try {
        $selection = Invoke-PilotPython -Python $python -Arguments @('-B', '-', $ledgers, $sample) -InputCode $preflight -OnFailure 'Check the sample_id, required ledger fields, and consent with the coordinator. See the Python error above.'
        $mode = ([string](Read-Host "Label $($selection.label_id). Enter S for a static sign or D for a dynamic sign")).Trim()
        if ($mode -notin 'S', 'D') {
            throw 'Choose S for a static pose or D for a dynamic clip such as HELLO.'
        }
        if ($selection.label_id -ceq 'HELLO' -and $mode -ne 'D') {
            throw 'HELLO uses dynamic annotation. Run the helper again and enter D.'
        }
        $media = Get-PilotRecording (Join-Path $root 'media') $sample $selection $mode
        $runName = "$sample-run-$([Guid]::NewGuid().ToString('N')).json"
        $run = Join-Path (Join-Path $root 'replays') $runName
        $common = @('--ledgers', $ledgers, '--sample-id', $sample, '--media', $media)
        $replay = Invoke-PilotPython -Python $python -Arguments (@('-B', '-m', 'dataset.pilot', 'replay') + $common + @('--output', $run)) -OnFailure 'Replay failed. Check the Python error above for recording, dimensions or timestamp issues.'
        Write-Host "Replay saved to '$run'. Decoded frames: $($replay.decoded_frames)."
        Write-Host "detector_run_ref: $($replay.detector_run_ref)"
        Write-Host "frame_provenance_ref: $($replay.frame_provenance_ref)"

        if ($mode -eq 'S') {
            $frameText = ([string](Read-Host "Enter the reviewed zero-based frame index (0 to $($replay.decoded_frames - 1))")).Trim()
            $frame = 0
            if ($frameText -notmatch '^[0-9]+$' -or -not [int]::TryParse($frameText, [ref]$frame) -or
                $frame -ge $replay.decoded_frames) {
                throw 'Frame index missing or outside this replay. Choose the actual reviewed frame index, starting at zero.'
            }
            $hands = ([string](Read-Host 'Enter the reviewed number of required hands (1 or 2)')).Trim()
            if ($hands -notin '1', '2') {
                throw 'Enter 1 or 2 for the required hand count.'
            }
            $check = @('check-static', '--frame-index', "$frame", '--expected-hands', $hands)
        } else {
            $annotation = Read-PilotAnnotation (Join-Path $root 'annotations') $sample
            if (-not $annotation) {
                Write-Host 'Dynamic validation is pending. Use the saved replay to complete the human annotation.'
                return
            }
            $check = @('check-dynamic', '--annotation', $annotation)
        }
        $report = Invoke-PilotPython -Python $python -Arguments (@('-B', '-m', 'dataset.pilot') + $check + $common + @('--run', $run)) -OnFailure 'Validation failed. Check the Python error above and correct the reviewed inputs. The replay is available for inspection.'
        Write-Host ($report | ConvertTo-Json -Depth 10)
        Write-Host 'quality_target_met describes the technical checks. A false value needs investigation.'
        Write-Host 'A true value still needs human review of the actual sign, consent and annotation. Record the result separately.'
    } finally {
        Pop-Location
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    try {
        Start-PilotRehearsal
    } catch {
        [Console]::Error.WriteLine("HandSign pilot: $($_.Exception.Message)")
        exit 1
    }
}

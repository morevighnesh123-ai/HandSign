# Static digit model · exploratory baseline

Trained on 5 December 2026 from the existing Multimodal ISL v2 export. The saved model uses **31 publisher-labeled RGB photos**, with **15 digit `1`** and **16 digit `2`**. All rows joined to accepted provenance records and matched their recorded timestamps. There were zero invalid or missing model values, zero duplicate selected feature vectors, and zero exact duplicate source hashes. [Dataset acquisition](ONLINE_DATASET_ACQUISITION_REPORT.md)

## Model and inputs

- Scikit-learn 1.9.1 Random Forest with 64 trees, maximum depth 4, minimum two samples per leaf, balanced class weights, one worker, and seed 52.
- 136 existing single-hand values in canonical feature order. These include 63 normalized landmark coordinates, 50 finger geometry and state values, 13 finger and wrist distances, and 10 palm orientation values. Labels, IDs, timestamps, handedness, handedness confidence, image position, and all second-hand and pair fields are outside the model vector. The export has 149 structurally empty second-hand and pair fields per row. Prediction requires one usable hand and complete, finite geometry.
- The saved forest is data-only JSON with a checksum and a separate exact column and class order. The loader runs tree inference without pickle or scikit-learn. Reloaded probabilities matched the fitted model on all 31 training rows. The `predict_frame` API also matched the CSV-row API when the existing tracker and extractor reprocessed one original image per class.

## Evaluation

The existing fingerprint comparison reproduced all **17** flagged near-duplicate pairs, seven for `1` and ten for `2`. Their connected components and remaining singletons formed **18 groups**, nine per class. Each group stayed in one fold during three-fold stratified group cross-validation. Held-out fold sizes were 11, 10 and 10 photos. The metrics use one out-of-fold prediction per image. The saved forest was then fit on all 31 rows for offline use.

| Label | Precision | Recall | F1 | Held-out photos |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.000 | 1.000 | 1.000 | 15 |
| 2 | 1.000 | 1.000 | 1.000 | 16 |
| Macro average | 1.000 | 1.000 | 1.000 | 31 |

Out-of-fold accuracy was **31/31 (100%)**. Rows are actual labels and columns are predictions.

| Actual digit | Predicted 1 | Predicted 2 |
| --- | ---: | ---: |
| 1 | 15 | 0 |
| 2 | 0 | 16 |

The groups reflect potential duplicate recordings. All 31 signer IDs are unknown, so the same participant may appear across folds. Photos also share one publisher and controlled capture conditions. These metrics describe a small, two-class photo experiment with provisional labels. Webcam generalization, unknown-pose rejection and official ISL accuracy are unverified.

## Files and commands

The trained artifact is under `model/trained/static_digits/` with [model.json](model/trained/static_digits/model.json), [metadata.json](model/trained/static_digits/metadata.json) and [evaluation.json](model/trained/static_digits/evaluation.json). Run these from the HandSign folder in PowerShell.

```powershell
# Choose a new output folder when retraining.
.\.venv\Scripts\python.exe -B -m recognition train --output model/trained/static_digits_rebuild
.\.venv\Scripts\python.exe -B -m recognition evaluate
.\.venv\Scripts\python.exe -B -m recognition predict --sample-id 102b93a2b186f7b6a0c8d30b
```

`evaluate` repeats the held-out folds. `predict` loads the saved forest and prints the label and class probabilities for a row in the static CSV. The example row is a smoke test because it contributed to the saved forest. Use `--features` for a different CSV and `--model` to load the rebuild.

All **130 tests passed**, all three model files rebuilt byte for byte, and the raw and processed digit datasets matched their pre-training hashes.

**Next step:** Extract features from fresh, owner-labeled webcam clips of both digits and some unknown poses. Test the offline prediction API on these clips first. Add confidence rejection and stability checks, then connect the classifier to an opt-in webcam preview.

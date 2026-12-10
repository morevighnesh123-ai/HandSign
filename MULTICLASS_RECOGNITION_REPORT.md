# HandSign multi-class static recognition

On 5 December 2026, HandSign trained an offline Random Forest on **134 usable photos across eight provisional publisher labels**, adding `3`, `4`, `5`, `A`, `B` and `D` to the vocabulary. Three-fold grouped evaluation classified **134/134** held-out rows correctly, with macro F1 of **1.00**. The data comes from one controlled photo release, and all 134 signer IDs are unavailable. Signer-independent accuracy, webcam accuracy, unknown-sign rejection and official ISL accuracy remain unverified. [Saved model metadata](model/trained/static_signs/metadata.json) · [Evaluation and confusion matrix](model/trained/static_signs/evaluation.json)

## Measured class inventory

All eight classes are suitable for exploratory static training on Multimodal ISL v2 RGB photos. The publisher reports four participants for the release. No photo has a verified signer mapping. Accepted photos contained the listed number of usable detected hands. Counts exclude publisher-marked padding and derived skeletal and mask images. [Publisher release and CC BY 4.0 license](https://data.mendeley.com/datasets/2tj6c7pzfk/2) · [Local attribution](dataset/raw/static-signs/multimodal/v2/ATTRIBUTION.txt)

| Publisher label and sign | Kind | RGB photos verified | Usable photos | Detected hands in accepted photos | Held-out correct |
|---|---|---:|---:|---:|---:|
| `1` · digit 1 | Static | 15 | 15 | 1 | 15/15 |
| `2` · digit 2 | Static | 16 | 16 | 1 | 16/16 |
| `3` · digit 3 | Static | 16 | 16 | 1 | 16/16 |
| `4` · digit 4 | Static | 19 | 19 | 1 | 19/19 |
| `5` · digit 5 | Static | 17 | 17 | 1 | 17/17 |
| `A` · letter A | Static | 18 | 16 | 2 | 16/16 |
| `B` · letter B | Static | 19 | 16 | 2 | 16/16 |
| `D` · letter D | Static | 19 | 19 | 2 | 19/19 |
| **Total** | | **139** | **134** | | **134/134** |

Two `A` and three `B` photos showed one detected hand where two were expected. They were excluded under the existing quality checks. The 23 accepted static pilot photos come from this same release and are included in the expanded totals. [Raw provenance and CRCs](dataset/raw/static-signs/acquisition.json) · [Per-sample validation](dataset/processed/static_signs/manifests/samples.jsonl) · [Quality summary](dataset/processed/static_signs/reports/validation.json)

## Source coverage and eligibility

| Dataset | Verified inventory and access | Usable local samples and eligibility |
|---|---|---|
| **Multimodal ISL v2** | 79 static publisher labels. The manifest lists 1,425 unpadded RGB photos. CC BY 4.0. No per-file signer mapping. | Eight classes measured above. The other 71 have unmeasured usable counts and hand counts. Confirm each form and expected hand count before running the quality checks and grouped evaluation. [Publisher manifest](dataset/raw/static-signs/multimodal/v2/archives/manifest.csv) |
| **INCLUDE** | 263 indexed glosses across 15 categories in the authors’ public metadata. The index has 5,250 rows across its published partitions. The open Zenodo release separately reports 4,292 clips. Metadata rows are indexed references. CC BY 4.0. No verified per-file signer mapping. | Local `HELLO` has four video controls, of which two passed the original pipeline. Active signing evidence and hand roles still need annotation. Static or dynamic eligibility, hand counts and usable counts for other glosses are unmeasured. [Public label index](https://huggingface.co/datasets/ai4bharat/INCLUDE) · [Zenodo release](https://zenodo.org/records/4010759) |
| **Amrita SLR v1** | The open archive directory contains 978 video members across 49 numbered folders. The paper describes 50 classes. The open ZIP index has no class folder numbered 49. CC BY 4.0. No verified per-file signer mapping. | Local `HELLO` has four video controls, of which three passed the original pipeline. Active signing evidence and hand roles still need annotation. The archive indexes `thankyou` as a candidate for a future motion-class check. Static or dynamic eligibility, hand counts and usable counts for other glosses are unmeasured. [Open release](https://data.mendeley.com/datasets/dtg9s785v8/1) · [Paper](https://link.springer.com/article/10.1007/s44163-026-01429-3) |
| **FDMSE-ISL** | Public dictionary with 2,002 entries. The video release requires approved research access. | No recordings were acquired or tested. Per-clip labels, signer mappings, hand counts, motion categories and usable counts remain unverified here. [Public glossary index](https://cs.rkmvu.ac.in/~isl/assets/words.json) · [Access terms](https://cs.rkmvu.ac.in/~isl/isl-dataset/) |

The two sources of `HELLO` contribute five historical pipeline passes. The requested signing form uses one active hand, and a resting hand can also be visible. An older pipeline pass gives no evidence that the active hand remained usable. `WASH-HANDS` has a dictionary reference and still needs eligible training recordings. [HELLO quality review](DATASET_QUALITY_REVIEW.md) · [Dynamic vocabulary notes](ISL_ANNOTATION_GUIDE.md)

<details>
<summary>Publisher candidates and indexed counts</summary>

**Multimodal ISL v2** · Unpadded RGB photos for the 71 unprocessed static labels.

- **Digits** · 0 (20), 6 (20), 7 (15), 8 (20), 9 (16).
- **English** · C (19), E (20), F (14), G (17), H (14), I (20), J (18), K (20), L (16), M (16), N (18), O (19), P (18), Q (17), R (20), S (14), T (15), U (17), V (20), W (16), X (17), Y (18), Z (16).
- **Marathi** · अ (14), आ (20), इ (18), ई (20), उ (19), ऊ (20), ए (16), ऐ (17), ओ (17), औ (17), क (20), क्ष (19), ख (17), ग (12), घ (20), च (20), छ (19), ज (12), ज्ञ (9), झ (19), ट (20), ठ (20), ड (20), ढ (20), ण (20), त (20), थ (19), द (20), ध (20), न (20), प (15), फ (20), ब (19), भ (20), म (20), य (20), र (20), ल (20), ळ (20), व (20), श (19), स (20), ह (19).

**Amrita SLR v1** · Source folder names with numeric prefixes omitted. Counts are indexed MP4 and MOV members.

bird (18), black (18), cat (18), cow (18), dog (18), fish (18), goodmorning (18), grey (18), hello (18), youareperfect (21), monsoon (21), afternoon (18), angry (21), bad (21), boy (21), eat (21), friend (21), drinking (21), girl (21), brother (21), good (21), father (21), evening (21), help (21), mother (21), NAME (18), Night (21), Music (18), nose (21), sleep (18), sit (21), sorry (18), stand (21), stop (21), student (21), study (21), teacher (18), thankyou (21), today (21), tommorow (21), welcome (21), work (21), yesterday (21), teeth (21), hand (21), write (21), umberlla (18), ring (21), power (18).

**INCLUDE** · Author glosses with numeric prefixes omitted. Counts are metadata rows.

- **Adjectives** · loud (42), Mean (8), rich (8), poor (8), thick (8), thin (4), expensive (8), cheap (8), flat (8), curved (8), male (8), quiet (42), female (8), tight (8), loose (8), high (8), low (8), soft (8), hard (8), deep (8), shallow (8), clean (8), happy (42), dirty (8), strong (8), weak (8), dead (8), alive (8), heavy (8), light (8), famous (8), sad (42), Beautiful (9), Ugly (8), Deaf (8), long (42), short (44), Blind (8), tall (21), wide (21), narrow (21), big large (42), small little (44), slow (21), fast (21), hot (42), cold (20), warm (21), Nice (4), cool (21), new (42), old (21), young (21), good (42), bad (21), wet (21), dry (42), sick (21), healthy (21).
- **Animals** · Dog (40), Cat (20), Fish (20), Bird (50), Cow (42), Mouse (20), Horse (20), Animal (20).
- **Clothes** · Hat (40), Dress (20), Suit (19), Skirt (19), Shirt (20), T-Shirt (40), Pant (20), Shoes (40), Pocket (20), Clothing (20).
- **Colours** · Red (40), Green (20), Blue (20), Yellow (20), Brown (21), Pink (20), Orange (20), Black (40), White (40), Grey (21), Colour (20).
- **Days and time** · Sunday (14), Monday (28), Tuesday (14), Wednesday (14), Thursday (14), Friday (14), Saturday (14), Today (14), Tomorrow (14), Yesterday (14), Week (14), Month (14), Year (30), Hour (14), Minute (14), Second (15), Morning (14), Afternoon (14), Evening (14), Night (15), Time (30), Second (Number) (8).
- **Electronics** · Clock (13), Lamp (14), Fan (30), Cell phone (28), Computer (14), Laptop (14), Screen (14), Camera (14), Television (14), Radio (14).
- **Greetings** · Hello (42), How are you (21), Alright (21), Good Morning (42), Good afternoon (22), Good evening (21), Good night (21), Thank you (42), Pleased (21).
- **Home** · Table (14), Chair (14), Bed (14), Dream (14), Window (28), Door (14), Bedroom (14), Kitchen (14), Bathroom (14), Pencil (14), Pen (28), Photograph (14), Soap (14), Book (14), Page (14), Key (14), Paint (30), Letter (14), Paper (14), Lock (14), Telephone (14), Bag (14), Box (14), Gift (14), Card (14), Ring (14), Tool (14).
- **Jobs** · Teacher (28), Student (14), Lawyer (14), Doctor (14), Patient (14), Waiter (14), Secretary (14), Priest (30), Police (14), Soldier (14), Artist (14), Author (14), Manager (14), Reporter (14), Actor (14), Job (14).
- **Means of transportation** · Plane (21), Car (40), Truck (21), Bicycle (20), Bus (20), Boat (21), train ticket (42), Transportation (21), Train (21).
- **People** · Son (20), Daughter (20), Mother (20), Father (40), Parent (20), Baby (20), Man (20), Woman (20), Brother (42), Sister (20), Family (17), Grandfather (17), Grandmother (17), Husband (20), Wife (20), King (20), Queen (20), President (20), Neighbour (20), Boy (42), Girl (40), Child (20), Adult (20), Friend (20), Player (20), Crowd (20).
- **Places** · City (20), House (42), Street or Road (20), Train Station (22), Restaurant (20), Court (46), School (20), Office (20), University (21), Park (22), Store or Shop (44), Library (20), Hospital (20), Temple (21), Market (21), India (21), Ground (21), Bank (44), Location (22).
- **Pronouns** · I (42), you (21), he (21), she (21), it (42), we (21), you (plural) (42), they (21).
- **Seasons** · Summer (28), Spring (14), Winter (14), Fall (30), Season (14), Ex. Monsoon (14).
- **Society** · Religion (14), Energy (14), War (14), Peace (14), Attack (15), Election (28), Newspaper (14), Gun (14), Sport (14), Exercise (14), Ball (15), Death (28), Price (14), Sign (14), Science (14), God (14), Medicine (14), Money (14), Bill (14), Marriage (14), Team (14), Race (ethnicity) (14), Technology (14).

</details>

## Recognition architecture

- **Static, one or two hands.** Acquisition selects publisher classes and their expected hand counts. Training discovers accepted static labels from the export or takes a vocabulary selected with repeatable `--class` arguments. A one-hand model uses the original 136 features. Models supporting two hands use two 136-value geometry blocks, nine pair features and a second-hand presence flag. Image position gives the pair a deterministic order. Both training and the standalone prediction API use the same encoding over existing Phase 4 features. [Feature encoding](recognition/static_features.py) · [Prediction API](recognition/classifier.py)
- **Grouped evaluation.** The loader checks feature and provenance alignment, usable counts and exact duplicate feature vectors. The Random Forest uses balanced class weights. Evaluation groups known signers, exact-source hashes, sequences, recordings and near-duplicates transitively. All 76 detected near-duplicate pairs stayed within 79 connected groups. The three folds held out 45, 45 and 44 samples, with all labels represented on both sides. The largest class has 19 samples and the smallest has 15. Permanent signer-disjoint train, validation and test assignments remain empty. [Evaluation code](recognition/training.py) · [Dataset splits](dataset/processed/static_signs/manifests/splits.json)
- **Dynamic, one or two hands.** Keep the existing timestamped sequences, hand-presence and usability masks, temporal and pair motion features. Bind tracks to annotated active and resting or supporting roles. A one-hand gesture uses the active track even when a resting hand is visible. A two-hand gesture needs both roles maintained through movement and occlusion. Fit any future temporal model on signing intervals, with masks for gaps and signer-disjoint evaluation. [Dynamic design](DATASET_STRATEGY.md#recommended-architectures-for-the-next-phase)

## Run from PowerShell

Run these commands from `C:\Users\morev\HandSign`. The training command uses a new output folder. Pick a fresh folder name for subsequent runs.

~~~powershell
.\.venv\Scripts\python.exe -B -m recognition train --dataset dataset/processed/static_signs --output model/trained/static_signs_rebuild
.\.venv\Scripts\python.exe -B -m recognition evaluate --dataset dataset/processed/static_signs
.\.venv\Scripts\python.exe -B -m recognition predict --model model/trained/static_signs --features dataset/processed/static_signs/static/features.csv --sample-id 0ef4f3d24e38c24db99304e7
.\.venv\Scripts\python.exe -B -m recognition predict --sample-id 102b93a2b186f7b6a0c8d30b
~~~

To prepare a different publisher vocabulary, run `dataset acquire-static` with a new `--raw` directory and one `--class CATEGORY/LABEL=HANDS` per class. Run `dataset preprocess` against that directory’s `static.jsonl` and give the export a new output path. Then pass the export directory to `recognition train`. [Dataset CLI](dataset/__main__.py)

All **140 automated tests** passed. The saved eight-class model returned every class probability on an example from each class. The v1 baseline loaded and predicted digit `1` with probability `0.9609375`. Its three-file inventory and both legacy digit dataset inventories matched their pre-change SHA-256 inventories. All 139 expanded source files and all 32 original pilot files matched their manifests. [Original baseline](STATIC_MODEL_REPORT.md)

## Next development task

Prepare owner-selected frames from fresh webcam takes and run the saved model offline. Start with three independent takes per label from each of two participants absent from training, including neutral poses and out-of-vocabulary signs. Use separate sessions, verified pseudonymous IDs and consistent sign forms. This is a small webcam check. After measuring its errors, expand the signer-disjoint dataset and calibrate when the recognizer should abstain before connecting predictions to the live preview. For a new publisher class, first verify its expected hand count and obtain enough usable takes for every grouped evaluation fold. [Recording protocol](SIGNER_DATA_COLLECTION_PROTOCOL.md) · [Benchmark targets](DATASET_COLLECTION_TRACKER.md)

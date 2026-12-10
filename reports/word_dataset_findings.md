# Word recognition dataset findings

The initial capture vocabulary is **HELLO, THANK YOU, PLEASE, SORRY, YES, NO, HELP, WATER, FOOD, GOODBYE**. These are prompts. A person who knows the intended ISL form should check each recording before accepting it.

## Public sources

| Requested word | INCLUDE publisher split paths | Amrita SLR v1 archive entries | Local pilot media |
| --- | ---: | ---: | ---: |
| HELLO | 21 .MOV (15 train, 2 validation, 4 test) | 18 .MP4 in `9.hello` | 4 INCLUDE and 4 Amrita |
| THANK YOU | 21 .MOV (15 train, 2 validation, 4 test) | 18 .MP4 and 3 .MOV in `38.thankyou` | 0 |
| PLEASE | No exact entry | No exact entry | 0 |
| SORRY | No exact entry | 15 .MP4 and 3 .MOV in `32.sorry` | 0 |
| YES | No exact entry | No exact entry | 0 |
| NO | No exact entry | No exact entry | 0 |
| HELP | No exact entry | 18 .MP4 and 3 .MOV in `24.help` | 0 |
| WATER | No exact entry | No exact entry | 0 |
| FOOD | No exact entry | No exact entry | 0 |
| GOODBYE | No exact entry | No exact entry | 0 |

INCLUDE counts came from the author's full split path files and corresponding label map. Its CC BY 4.0 metadata provides media paths and word labels. Verified session IDs for these paths are unavailable. The label `pleased` was excluded from PLEASE. [Label map](https://github.com/AI4Bharat/INCLUDE/blob/master/label_maps/label_map_include.json) · [Split indexes](https://github.com/AI4Bharat/INCLUDE/tree/master/train_test_paths) · [License and metadata](https://huggingface.co/datasets/ai4bharat/INCLUDE)

Amrita counts came from the public v1 ZIP directory, read by HTTP ranges. The catalogue records CC BY 4.0. Counts describe archive entries before clip-level quality and session checks. The `eat` and `drinking` folders were excluded from FOOD and WATER. [Amrita publisher record](https://data.mendeley.com/datasets/dtg9s785v8/1)

The local pilot manifest has eight HELLO clips and no verified signer or session IDs for those clips. Five passed its earlier landmark check. A replay of those five stored landmark sequences produced zero completed segments under the new Word Mode boundary rule. These observations establish a difference in capture protocol. A human review of the sign form, boundaries and track coverage is still needed before using these clips for fitting. The RealSign, ISLAN alphabet and Multimodal still-image material provides alphabet or digit controls for this task. [Earlier pilot evidence](../PROJECT_STATUS.md)

## First word model

The pipeline can fit any subset of two or more of the ten words. A verified real-data model and held-out word metrics are pending. Start by recording **HELLO** and **THANK YOU** in separate training, validation and test sittings. Use **HELP** and **SORRY** as the next additions. Compare fresh examples with each known word and add unrelated, alphabet and incomplete controls to find false acceptances.

The first model matches complete timestamped hand sequences and can use one or two hands. It learns held poses and motion from the examples. The camera requires a short hand-free interval between signs. The hand-only features have limited information for distinctions involving the face, body-relative location or contact. Same-signer recordings in different sittings measure session generalization for that signer. [Recording and evaluation commands](../README.md#record-and-recognize-isl-words)

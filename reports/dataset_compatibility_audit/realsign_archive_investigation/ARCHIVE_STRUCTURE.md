# RealSign archive structure

Checked on 7 December 2026. The local `Dataset.zip` is **656,689,688 bytes**. Its SHA-256 matches the recorded publisher Git LFS object (`008cae248e346b8c31fbbea057fcc3f69c6909d29a88e6bb1fb0369f528de2b5`). [Archive source](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset/blob/main/Dataset.zip)

```text
Dataset.zip
├── Training/
│   └── A/ … Z/        18,198 labelled JPEG entries
├── Testing/
│   └── A/ … Z/         5,200 labelled JPEG entries
├── Validation/
│   └── A/ … Z/         2,579 labelled JPEG entries
└── Letters/
    └── A.jpg … Z.jpg      26 publisher reference entries
```

The central directory contains 26,081 entries, including 78 explicit letter-directory entries. All 26 letters appear in each of the three dataset folders. The archive has 25,977 labelled still-image entries. There were no other files, videos, zero-byte entries, case-insensitive path collisions, symlinks, or absolute or traversal paths in the inspected ZIP directory.

| Letter | Training | Testing | Validation | Total |
|---|---:|---:|---:|---:|
| A | 700 | 200 | 100 | 1,000 |
| B | 700 | 200 | 100 | 1,000 |
| C | 700 | 200 | 100 | 1,000 |
| D | 700 | 200 | 100 | 1,000 |
| E | 700 | 200 | 100 | 1,000 |
| F | 700 | 200 | 100 | 1,000 |
| G | 700 | 200 | 100 | 1,000 |
| H | 699 | 200 | 100 | 999 |
| I | 699 | 200 | 100 | 999 |
| J | 700 | 200 | 101 | 1,001 |
| K | 700 | 200 | 75 | 975 |
| L | 700 | 200 | 100 | 1,000 |
| M | 700 | 200 | 100 | 1,000 |
| N | 700 | 200 | 100 | 1,000 |
| O | 700 | 200 | 100 | 1,000 |
| P | 700 | 200 | 100 | 1,000 |
| Q | 700 | 200 | 101 | 1,001 |
| R | 700 | 200 | 100 | 1,000 |
| S | 700 | 200 | 100 | 1,000 |
| T | 700 | 200 | 100 | 1,000 |
| U | 700 | 200 | 101 | 1,001 |
| V | 700 | 200 | 100 | 1,000 |
| W | 700 | 200 | 100 | 1,000 |
| X | 700 | 200 | 100 | 1,000 |
| Y | 700 | 200 | 101 | 1,001 |
| Z | 700 | 200 | 100 | 1,000 |
| **Total** | **18,198** | **5,200** | **2,579** | **25,977** |

The existing `members/` folder holds 432 files across 24 letters, six per letter in each original split. J and Z appear in the ZIP as JPEGs and are absent from the local subset. All 432 subset paths and file sizes agreed with the ZIP index. The subset files were inspected through filesystem metadata. The archive was inspected using `zipfile` and byte-stream hashes, with no extraction or pixel decoding. [Machine-readable inventory](investigation_summary.json)

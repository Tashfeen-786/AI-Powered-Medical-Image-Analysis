# Dataset Documentation & Leakage Audit

**Developed by Mohammad Tashfeen**

## 1. Exact Source & Licensing

- **Title:** *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification* (Chest X-Ray subset)
- **Authors:** Daniel S. Kermany, Kang Zhang, Michael H. Goldbaum (2018), *Cell* (`doi:10.1016/j.cell.2018.02.010`)
- **Primary Archive:** Mendeley Data V2 — `https://data.mendeley.com/datasets/rscbjbr9sj/2` (`doi:10.17632/rscbjbr9sj.2`)
- **Mirror Used:** Hugging Face `hf-vision/chest-xray-pneumonia` — `https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia`
- **License:** Attribution 4.0 International (**CC BY 4.0**)
- **Download Date:** 2026-12-17

## 2. Raw Split Statistics

| Official Split | NORMAL | PNEUMONIA | Total | Missing | Corrupt |
|---|---:|---:|---:|---:|---:|
| `train` | 1,341 | 3,875 | 5,216 | 0 | 0 |
| `validation` | 8 | 8 | 16 | 0 | 0 |
| `test` | 234 | 390 | 624 | 0 | 0 |
| **Total** | **1,583** | **4,273** | **5,856** | **0** | **0** |

## 3. Patient-Level Separation & Duplicate Audit

Original filenames carry anonymized tokens (`IM-XXXX`, `NORMAL2-IM-XXXX`, `personXX`). Because generic numeric tokens could collide across classes, we scoped patient tokens by class label (`NORMAL::IM-XXXX`, `PNEUMONIA::personXX`) and ran exact SHA-256 and 64-bit perceptual hash (`pHash`) checks across splits:

- **Intra-train exact SHA-256 duplicates:** `26`
- **Official train ↔ test exact SHA-256 overlap:** `0`
- **Official train ↔ test identical `pHash` matches:** `0`
- **Official train ↔ test scoped patient-ID overlap tokens:** `170` (`457` training images excluded conservatively)
- **Label vs filename mismatches:** `0`

After removing duplicates and overlapping scoped patient tokens from the training pool, we generated a deterministic **patient-grouped stratified 85/15 split** (`seed=42`):

- `train_sub`: **4,024** (`1,139 NORMAL`, `2,885 PNEUMONIA`) — balanced class weights `{0: 1.7665, 1: 0.6974}`
- `val_sub`: **713** (`201 NORMAL`, `512 PNEUMONIA`)
- `test` (strictly held out): **624** (`234 NORMAL`, `390 PNEUMONIA`)
- Verified `train_sub` ↔ `val_sub` patient-ID overlap: **`0`**
- Verified `train_sub` ↔ `val_sub` SHA-256 overlap: **`0`**

## 4. Bundled Sample Library (`data/sample/`)

20 anonymized 256×256 grayscale JPEG images (`10 NORMAL`, `10 PNEUMONIA` — balanced bacterial/viral) drawn strictly from the held-out official test split are included for instant interactive testing. Full raw shards (~1.2 GB) are excluded from the repository/ZIP and can be reproduced anytime via `python scripts/download_dataset.py`.

## 5. Known Limitations

- Single-center pediatric cohort (ages 1–5); does not represent adults or diverse hospital scanners.
- Anterior-posterior (AP) view only; does not generalize to PA/lateral radiographs.
- Binary labels combine bacterial and viral pneumonia; cannot detect other pathologies.
- Noticeable contrast/distribution shift between official `train` and `test` splits drives elevated false positives under test evaluation.
- Filename-derived patient tokens cannot guarantee zero cross-folder patient reuse without clinical MRN metadata.

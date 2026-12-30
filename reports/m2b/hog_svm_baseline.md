# ink2sim — Classical PR (`HOG + Linear SVM`) Isolated-Symbol Baseline

- **Train Source:** `SyntheticRlcGenerator(SYNTHETIC_TEMPLATE_SPLITS['train'], n=240, degraded=True)` (240 images, strictly template-disjoint from `val` and `test`)
- **Val Source:** `data/processed/yolo_pose/images/val` (100 images)
- **Test Source:** `data/processed/yolo_pose/images/test` (100 images)
- **Descriptor:** `64×64` grayscale HOG (`orientations=9`, `8×8` cells, `2×2` `L2-Hys` blocks) + `StandardScaler` + `LinearSVC`

## Isolated-Symbol Classification Summary

| Suite | Train Crops | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Fit Time | Inference (ms/crop) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RLC Electrical Symbols (0–7)** | 1360 | 1.0000 | 1.0000 | **1.0000** | **1.0000** | 9.26s | 0.51 ms |
| **All Non-Text Symbols (+Junction/Crossover)** | 1920 | 1.0000 | 1.0000 | **1.0000** | **1.0000** | 285.69s | 0.46 ms |

## Test Split Per-Class F1 (`All Non-Text Symbols`)

| Symbol Class | HOG + Linear SVM F1 |
| --- | ---: |
| `resistor` | 1.0000 |
| `inductor` | 1.0000 |
| `capacitor` | 1.0000 |
| `vdc` | 1.0000 |
| `iac` | 1.0000 |
| `gnd` | 1.0000 |
| `junction` | 1.0000 |
| `crossover` | 1.0000 |

## Class Coverage & Scope Disclosure

- **RLC Suite (`0–7`):** `val` covers `5/8` classes (`capacitor, gnd, inductor, resistor, vac`); `test` covers `6/8` classes (missing in template-disjoint test split: `idc, vac`).
- **All Non-Text Suite (`0–7, 9–11`):** `val` covers `6/11` classes; `test` covers `8/11` classes (missing in template-disjoint test split: `idc, unsupported_symbol, vac`).
- **Synthetic-Only Scope:** Both suites evaluate on **camera-degraded synthetic canonical glyphs** using oracle ground-truth bounding-box crops (no real CGHD / Digitize-HCD handwriting crops), which explains the `1.0000` isolated-crop score.

## Key IPPR & ML Comparison Takeaway

- **Classical PR (`HOG + Linear SVM`)** operates only on **oracle ground-truth bounding-box crops** and cannot localize symbols, regress ordered terminal ports (for polarity), or suppress background grid/camera artifacts on full-page photos.
- **DL (`YOLO26s-Pose` + `CropPortHead`)** solves full-page end-to-end detection + classification + sub-pixel port localization simultaneously on camera-degraded images (`mAP@0.5 = 0.994`, `Port OKS = 0.983` on `synthetic_degraded_test`; `mAP@0.5 = 0.975` on real hand-drawn `digitize_hcd_test`).

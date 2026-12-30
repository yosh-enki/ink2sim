# ink2sim — 5-Level Controlled Ablation Report

- **Perception Mode:** live ONNX bundle
- **Models Dir:** `models`
- **Manifest Version:** `m2-l4-v2`
- **Port-Head Contingency Threshold:** `0.750`

## Port-Head Contingency Status

> **N/A:** No real-camera split with port keypoint ground truth was evaluated; port-head contingency remains unchecked.

## Dataset: `synthetic_degraded_val`

- **Split Class:** synthetic/other
- **Samples:** `100`
- **Manifest:** `data/processed/eval_manifests/val.json`

### Non-Nested 5-Level Summary

| Run | Wire | Crossing | Assoc | L1 mAP@0.5 | L1 Port OKS | L1 Wire IoU | L1 CER | L2 ERC Pass | L2 Refusal Prec | L3 Iso | L3 F1 | L3 NED | L4 Overall | L4 OP | L4 AC | L5 @1% | L5 @5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | unet | 180deg | hungarian3 | 0.997 | 0.982 | 0.977 | 0.006 | 0.890 | — | 0.910 | 0.972 | 0.028 | 0.890 | 0.890 | 0.890 | 0.830 | 0.840 |
| `ip_wire_baseline` | ip | 180deg | hungarian3 | 0.997 | 0.982 | 0.615 | 0.006 | 0.900 | — | 0.910 | 0.971 | 0.029 | 0.900 | 0.900 | 0.900 | 0.830 | 0.840 |
| `crossing_off` | unet | off | hungarian3 | 0.997 | 0.982 | 0.977 | 0.006 | 0.890 | — | 0.910 | 0.972 | 0.028 | 0.890 | 0.890 | 0.890 | 0.830 | 0.840 |
| `crossing_twopass` | unet | twopass | hungarian3 | 0.997 | 0.982 | 0.977 | 0.006 | 0.890 | — | 0.910 | 0.972 | 0.028 | 0.890 | 0.890 | 0.890 | 0.830 | 0.840 |
| `assoc_nearest` | unet | 180deg | nearest | 0.997 | 0.982 | 0.977 | 0.006 | 0.890 | — | 0.910 | 0.972 | 0.028 | 0.890 | 0.890 | 0.890 | 0.830 | 0.840 |

### Level 1 — Visual Perception

| Run | n | mAP@0.5 | mAP@0.5:0.95 | Port OKS | Port L2 (px) | Wire IoU | CER | WER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.997 | 0.936 | 0.982 | 0.460 | 0.977 | 0.006 | 0.014 |
| `ip_wire_baseline` | 100 | 0.997 | 0.936 | 0.982 | 0.460 | 0.615 | 0.006 | 0.014 |
| `crossing_off` | 100 | 0.997 | 0.936 | 0.982 | 0.460 | 0.977 | 0.006 | 0.014 |
| `crossing_twopass` | 100 | 0.997 | 0.936 | 0.982 | 0.460 | 0.977 | 0.006 | 0.014 |
| `assoc_nearest` | 100 | 0.997 | 0.936 | 0.982 | 0.460 | 0.977 | 0.006 | 0.014 |

### Level 2 — Schema & Static ERC Validity

| Run | n | ERC Pass | Zero Dangling | DC Path Valid | Ground Valid | Unsupported Refusal Prec |
| --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.890 | 0.990 | 1.000 | 1.000 | — |
| `ip_wire_baseline` | 100 | 0.900 | 1.000 | 1.000 | 1.000 | — |
| `crossing_off` | 100 | 0.890 | 0.990 | 1.000 | 1.000 | — |
| `crossing_twopass` | 100 | 0.890 | 0.990 | 1.000 | 1.000 | — |
| `assoc_nearest` | 100 | 0.890 | 0.990 | 1.000 | 1.000 | — |

### Level 3 — Topological Graph Equivalence

| Run | n | Bipartite Iso | Terminal-Pair F1 | Edit Count | NED |
| --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.910 | 0.972 | 0.550 | 0.028 |
| `ip_wire_baseline` | 100 | 0.910 | 0.971 | 0.570 | 0.029 |
| `crossing_off` | 100 | 0.910 | 0.972 | 0.550 | 0.028 |
| `crossing_twopass` | 100 | 0.910 | 0.972 | 0.550 | 0.028 |
| `assoc_nearest` | 100 | 0.910 | 0.972 | 0.550 | 0.028 |

### Level 4 — Simulator Executability

| Run | n | Overall | DC OP | AC Sweep |
| --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.890 | 0.890 | 0.890 |
| `ip_wire_baseline` | 100 | 0.900 | 0.900 | 0.900 |
| `crossing_off` | 100 | 0.890 | 0.890 | 0.890 |
| `crossing_twopass` | 100 | 0.890 | 0.890 | 0.890 |
| `assoc_nearest` | 100 | 0.890 | 0.890 | 0.890 |

### Level 5 — Functional Electrical Equivalence

| Run | n | Tol 1% | Tol 5% |
| --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.830 | 0.840 |
| `ip_wire_baseline` | 100 | 0.830 | 0.840 |
| `crossing_off` | 100 | 0.830 | 0.840 |
| `crossing_twopass` | 100 | 0.830 | 0.840 |
| `assoc_nearest` | 100 | 0.830 | 0.840 |

## Dataset: `synthetic_degraded_test`

- **Split Class:** synthetic/other
- **Samples:** `100`
- **Manifest:** `data/processed/eval_manifests/synthetic_degraded_test.json`

### Non-Nested 5-Level Summary

| Run | Wire | Crossing | Assoc | L1 mAP@0.5 | L1 Port OKS | L1 Wire IoU | L1 CER | L2 ERC Pass | L2 Refusal Prec | L3 Iso | L3 F1 | L3 NED | L4 Overall | L4 OP | L4 AC | L5 @1% | L5 @5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | unet | 180deg | hungarian3 | 0.994 | 0.983 | 0.975 | 0.007 | 0.760 | — | 0.790 | 0.962 | 0.038 | 0.760 | 0.760 | 0.560 | 0.700 | 0.700 |
| `ip_wire_baseline` | ip | 180deg | hungarian3 | 0.994 | 0.983 | 0.615 | 0.007 | 0.760 | — | 0.790 | 0.962 | 0.038 | 0.760 | 0.760 | 0.560 | 0.700 | 0.700 |
| `crossing_off` | unet | off | hungarian3 | 0.994 | 0.983 | 0.975 | 0.007 | 0.680 | — | 0.060 | 0.842 | 0.158 | 0.680 | 0.680 | 0.460 | 0.060 | 0.060 |
| `crossing_twopass` | unet | twopass | hungarian3 | 0.994 | 0.983 | 0.975 | 0.007 | 0.760 | — | 0.780 | 0.960 | 0.040 | 0.760 | 0.760 | 0.560 | 0.690 | 0.690 |
| `assoc_nearest` | unet | 180deg | nearest | 0.994 | 0.983 | 0.975 | 0.007 | 0.760 | — | 0.790 | 0.962 | 0.038 | 0.760 | 0.760 | 0.560 | 0.700 | 0.700 |

### Level 1 — Visual Perception

| Run | n | mAP@0.5 | mAP@0.5:0.95 | Port OKS | Port L2 (px) | Wire IoU | CER | WER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.994 | 0.947 | 0.983 | 0.451 | 0.975 | 0.007 | 0.016 |
| `ip_wire_baseline` | 100 | 0.994 | 0.947 | 0.983 | 0.451 | 0.615 | 0.007 | 0.016 |
| `crossing_off` | 100 | 0.994 | 0.947 | 0.983 | 0.451 | 0.975 | 0.007 | 0.016 |
| `crossing_twopass` | 100 | 0.994 | 0.947 | 0.983 | 0.451 | 0.975 | 0.007 | 0.016 |
| `assoc_nearest` | 100 | 0.994 | 0.947 | 0.983 | 0.451 | 0.975 | 0.007 | 0.016 |

### Level 2 — Schema & Static ERC Validity

| Run | n | ERC Pass | Zero Dangling | DC Path Valid | Ground Valid | Unsupported Refusal Prec |
| --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.760 | 0.990 | 0.990 | 1.000 | — |
| `ip_wire_baseline` | 100 | 0.760 | 0.990 | 0.990 | 1.000 | — |
| `crossing_off` | 100 | 0.680 | 0.830 | 0.900 | 1.000 | — |
| `crossing_twopass` | 100 | 0.760 | 0.990 | 0.990 | 1.000 | — |
| `assoc_nearest` | 100 | 0.760 | 0.990 | 0.990 | 1.000 | — |

### Level 3 — Topological Graph Equivalence

| Run | n | Bipartite Iso | Terminal-Pair F1 | Edit Count | NED |
| --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.790 | 0.962 | 2.140 | 0.038 |
| `ip_wire_baseline` | 100 | 0.790 | 0.962 | 2.140 | 0.038 |
| `crossing_off` | 100 | 0.060 | 0.842 | 8.560 | 0.158 |
| `crossing_twopass` | 100 | 0.780 | 0.960 | 2.240 | 0.040 |
| `assoc_nearest` | 100 | 0.790 | 0.962 | 2.140 | 0.038 |

### Level 4 — Simulator Executability

| Run | n | Overall | DC OP | AC Sweep |
| --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.760 | 0.760 | 0.560 |
| `ip_wire_baseline` | 100 | 0.760 | 0.760 | 0.560 |
| `crossing_off` | 100 | 0.680 | 0.680 | 0.460 |
| `crossing_twopass` | 100 | 0.760 | 0.760 | 0.560 |
| `assoc_nearest` | 100 | 0.760 | 0.760 | 0.560 |

### Level 5 — Functional Electrical Equivalence

| Run | n | Tol 1% | Tol 5% |
| --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.700 | 0.700 |
| `ip_wire_baseline` | 100 | 0.700 | 0.700 |
| `crossing_off` | 100 | 0.060 | 0.060 |
| `crossing_twopass` | 100 | 0.690 | 0.690 |
| `assoc_nearest` | 100 | 0.700 | 0.700 |

## Dataset Caveats & Scope Notes

No dataset caveats reported.

# ink2sim — 5-Level Controlled Ablation Report

- **Perception Mode:** live ONNX bundle
- **Models Dir:** `models`
- **Manifest Version:** `m2-l4-v1`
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
| `dl_hybrid_full` | unet | 180deg | hungarian3 | 0.892 | 0.989 | 0.977 | 0.009 | 0.320 | — | 0.310 | 0.640 | 0.360 | 0.320 | 0.320 | 0.320 | 0.310 | 0.310 |
| `ip_wire_baseline` | ip | 180deg | hungarian3 | 0.892 | 0.989 | 0.615 | 0.009 | 0.330 | — | 0.310 | 0.636 | 0.364 | 0.330 | 0.330 | 0.330 | 0.310 | 0.310 |
| `crossing_off` | unet | off | hungarian3 | 0.892 | 0.989 | 0.977 | 0.009 | 0.320 | — | 0.310 | 0.640 | 0.360 | 0.320 | 0.320 | 0.320 | 0.310 | 0.310 |
| `crossing_twopass` | unet | twopass | hungarian3 | 0.892 | 0.989 | 0.977 | 0.009 | 0.320 | — | 0.310 | 0.640 | 0.360 | 0.320 | 0.320 | 0.320 | 0.310 | 0.310 |
| `assoc_nearest` | unet | 180deg | nearest | 0.892 | 0.989 | 0.977 | 0.009 | 0.750 | — | 0.310 | 0.640 | 0.360 | 0.750 | 0.750 | 0.750 | 0.310 | 0.310 |

### Level 1 — Visual Perception

| Run | n | mAP@0.5 | mAP@0.5:0.95 | Port OKS | Port L2 (px) | Wire IoU | CER | WER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.892 | 0.792 | 0.989 | 0.258 | 0.977 | 0.009 | 0.022 |
| `ip_wire_baseline` | 100 | 0.892 | 0.792 | 0.989 | 0.258 | 0.615 | 0.009 | 0.022 |
| `crossing_off` | 100 | 0.892 | 0.792 | 0.989 | 0.258 | 0.977 | 0.009 | 0.022 |
| `crossing_twopass` | 100 | 0.892 | 0.792 | 0.989 | 0.258 | 0.977 | 0.009 | 0.022 |
| `assoc_nearest` | 100 | 0.892 | 0.792 | 0.989 | 0.258 | 0.977 | 0.009 | 0.022 |

### Level 2 — Schema & Static ERC Validity

| Run | n | ERC Pass | Zero Dangling | DC Path Valid | Ground Valid | Unsupported Refusal Prec |
| --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.320 | 0.950 | 1.000 | 1.000 | — |
| `ip_wire_baseline` | 100 | 0.330 | 0.980 | 1.000 | 1.000 | — |
| `crossing_off` | 100 | 0.320 | 0.950 | 1.000 | 1.000 | — |
| `crossing_twopass` | 100 | 0.320 | 0.950 | 1.000 | 1.000 | — |
| `assoc_nearest` | 100 | 0.750 | 0.950 | 1.000 | 1.000 | — |

### Level 3 — Topological Graph Equivalence

| Run | n | Bipartite Iso | Terminal-Pair F1 | Edit Count | NED |
| --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.310 | 0.640 | 4.420 | 0.360 |
| `ip_wire_baseline` | 100 | 0.310 | 0.636 | 4.520 | 0.364 |
| `crossing_off` | 100 | 0.310 | 0.640 | 4.420 | 0.360 |
| `crossing_twopass` | 100 | 0.310 | 0.640 | 4.420 | 0.360 |
| `assoc_nearest` | 100 | 0.310 | 0.640 | 4.420 | 0.360 |

### Level 4 — Simulator Executability

| Run | n | Overall | DC OP | AC Sweep |
| --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.320 | 0.320 | 0.320 |
| `ip_wire_baseline` | 100 | 0.330 | 0.330 | 0.330 |
| `crossing_off` | 100 | 0.320 | 0.320 | 0.320 |
| `crossing_twopass` | 100 | 0.320 | 0.320 | 0.320 |
| `assoc_nearest` | 100 | 0.750 | 0.750 | 0.750 |

### Level 5 — Functional Electrical Equivalence

| Run | n | Tol 1% | Tol 5% |
| --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.310 | 0.310 |
| `ip_wire_baseline` | 100 | 0.310 | 0.310 |
| `crossing_off` | 100 | 0.310 | 0.310 |
| `crossing_twopass` | 100 | 0.310 | 0.310 |
| `assoc_nearest` | 100 | 0.310 | 0.310 |

## Dataset: `synthetic_degraded_test`

- **Split Class:** synthetic/other
- **Samples:** `100`
- **Manifest:** `data/processed/eval_manifests/synthetic_degraded_test.json`

### Non-Nested 5-Level Summary

| Run | Wire | Crossing | Assoc | L1 mAP@0.5 | L1 Port OKS | L1 Wire IoU | L1 CER | L2 ERC Pass | L2 Refusal Prec | L3 Iso | L3 F1 | L3 NED | L4 Overall | L4 OP | L4 AC | L5 @1% | L5 @5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | unet | 180deg | hungarian3 | 0.636 | 0.912 | 0.975 | 0.028 | 0.270 | — | 0.220 | 0.627 | 0.373 | 0.270 | 0.270 | 0.000 | 0.220 | 0.220 |
| `ip_wire_baseline` | ip | 180deg | hungarian3 | 0.636 | 0.912 | 0.615 | 0.028 | 0.290 | — | 0.210 | 0.611 | 0.389 | 0.290 | 0.290 | 0.000 | 0.210 | 0.210 |
| `crossing_off` | unet | off | hungarian3 | 0.636 | 0.912 | 0.975 | 0.028 | 0.400 | — | 0.000 | 0.573 | 0.427 | 0.400 | 0.400 | 0.000 | 0.000 | 0.000 |
| `crossing_twopass` | unet | twopass | hungarian3 | 0.636 | 0.912 | 0.975 | 0.028 | 0.270 | — | 0.220 | 0.627 | 0.373 | 0.270 | 0.270 | 0.000 | 0.220 | 0.220 |
| `assoc_nearest` | unet | 180deg | nearest | 0.636 | 0.912 | 0.975 | 0.028 | 0.270 | — | 0.220 | 0.629 | 0.371 | 0.270 | 0.270 | 0.000 | 0.220 | 0.220 |

### Level 1 — Visual Perception

| Run | n | mAP@0.5 | mAP@0.5:0.95 | Port OKS | Port L2 (px) | Wire IoU | CER | WER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.636 | 0.538 | 0.912 | 0.977 | 0.975 | 0.028 | 0.086 |
| `ip_wire_baseline` | 100 | 0.636 | 0.538 | 0.912 | 0.977 | 0.615 | 0.028 | 0.086 |
| `crossing_off` | 100 | 0.636 | 0.538 | 0.912 | 0.977 | 0.975 | 0.028 | 0.086 |
| `crossing_twopass` | 100 | 0.636 | 0.538 | 0.912 | 0.977 | 0.975 | 0.028 | 0.086 |
| `assoc_nearest` | 100 | 0.636 | 0.538 | 0.912 | 0.977 | 0.975 | 0.028 | 0.086 |

### Level 2 — Schema & Static ERC Validity

| Run | n | ERC Pass | Zero Dangling | DC Path Valid | Ground Valid | Unsupported Refusal Prec |
| --- | --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.270 | 0.510 | 0.740 | 1.000 | — |
| `ip_wire_baseline` | 100 | 0.290 | 0.560 | 0.780 | 1.000 | — |
| `crossing_off` | 100 | 0.400 | 0.680 | 0.820 | 1.000 | — |
| `crossing_twopass` | 100 | 0.270 | 0.510 | 0.740 | 1.000 | — |
| `assoc_nearest` | 100 | 0.270 | 0.510 | 0.740 | 1.000 | — |

### Level 3 — Topological Graph Equivalence

| Run | n | Bipartite Iso | Terminal-Pair F1 | Edit Count | NED |
| --- | --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.220 | 0.627 | 16.410 | 0.373 |
| `ip_wire_baseline` | 100 | 0.210 | 0.611 | 18.130 | 0.389 |
| `crossing_off` | 100 | 0.000 | 0.573 | 22.260 | 0.427 |
| `crossing_twopass` | 100 | 0.220 | 0.627 | 16.410 | 0.373 |
| `assoc_nearest` | 100 | 0.220 | 0.629 | 16.330 | 0.371 |

### Level 4 — Simulator Executability

| Run | n | Overall | DC OP | AC Sweep |
| --- | --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.270 | 0.270 | 0.000 |
| `ip_wire_baseline` | 100 | 0.290 | 0.290 | 0.000 |
| `crossing_off` | 100 | 0.400 | 0.400 | 0.000 |
| `crossing_twopass` | 100 | 0.270 | 0.270 | 0.000 |
| `assoc_nearest` | 100 | 0.270 | 0.270 | 0.000 |

### Level 5 — Functional Electrical Equivalence

| Run | n | Tol 1% | Tol 5% |
| --- | --- | --- | --- |
| `dl_hybrid_full` | 100 | 0.220 | 0.220 |
| `ip_wire_baseline` | 100 | 0.210 | 0.210 |
| `crossing_off` | 100 | 0.000 | 0.000 |
| `crossing_twopass` | 100 | 0.220 | 0.220 |
| `assoc_nearest` | 100 | 0.220 | 0.220 |

## Dataset Caveats & Scope Notes

No dataset caveats reported.

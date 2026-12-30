# ink2sim — 5-Level Controlled Ablation Report

- **Perception Mode:** oracle (IP baseline only)
- **Models Dir:** `None`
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
| `ip_180_hungarian3` | ip | 180deg | hungarian3 | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `ip_off_hungarian3` | ip | off | hungarian3 | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `ip_twopass_hungarian3` | ip | twopass | hungarian3 | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `ip_180_nearest` | ip | 180deg | nearest | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Level 1 — Visual Perception

| Run | n | mAP@0.5 | mAP@0.5:0.95 | Port OKS | Port L2 (px) | Wire IoU | CER | WER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |

### Level 2 — Schema & Static ERC Validity

| Run | n | ERC Pass | Zero Dangling | DC Path Valid | Ground Valid | Unsupported Refusal Prec |
| --- | --- | --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |

### Level 3 — Topological Graph Equivalence

| Run | n | Bipartite Iso | Terminal-Pair F1 | Edit Count | NED |
| --- | --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 0.000 | 0.000 |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 | 0.000 | 0.000 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 0.000 | 0.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 0.000 | 0.000 |

### Level 4 — Simulator Executability

| Run | n | Overall | DC OP | AC Sweep |
| --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 1.000 |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 | 1.000 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 1.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 1.000 |

### Level 5 — Functional Electrical Equivalence

| Run | n | Tol 1% | Tol 5% |
| --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 |

## Dataset: `synthetic_degraded_test`

- **Split Class:** synthetic/other
- **Samples:** `100`
- **Manifest:** `data/processed/eval_manifests/synthetic_degraded_test.json`

### Non-Nested 5-Level Summary

| Run | Wire | Crossing | Assoc | L1 mAP@0.5 | L1 Port OKS | L1 Wire IoU | L1 CER | L2 ERC Pass | L2 Refusal Prec | L3 Iso | L3 F1 | L3 NED | L4 Overall | L4 OP | L4 AC | L5 @1% | L5 @5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | ip | 180deg | hungarian3 | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `ip_off_hungarian3` | ip | off | hungarian3 | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 0.000 | 0.844 | 0.156 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| `ip_twopass_hungarian3` | ip | twopass | hungarian3 | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `ip_180_nearest` | ip | 180deg | nearest | 1.000 | 1.000 | 0.615 | 0.000 | 1.000 | — | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Level 1 — Visual Perception

| Run | n | mAP@0.5 | mAP@0.5:0.95 | Port OKS | Port L2 (px) | Wire IoU | CER | WER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 1.000 | 0.000 | 0.615 | 0.000 | 0.000 |

### Level 2 — Schema & Static ERC Validity

| Run | n | ERC Pass | Zero Dangling | DC Path Valid | Ground Valid | Unsupported Refusal Prec |
| --- | --- | --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 1.000 | 1.000 | — |

### Level 3 — Topological Graph Equivalence

| Run | n | Bipartite Iso | Terminal-Pair F1 | Edit Count | NED |
| --- | --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 0.000 | 0.000 |
| `ip_off_hungarian3` | 100 | 0.000 | 0.844 | 8.000 | 0.156 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 0.000 | 0.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 0.000 | 0.000 |

### Level 4 — Simulator Executability

| Run | n | Overall | DC OP | AC Sweep |
| --- | --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 | 1.000 |
| `ip_off_hungarian3` | 100 | 1.000 | 1.000 | 1.000 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 | 1.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 | 1.000 |

### Level 5 — Functional Electrical Equivalence

| Run | n | Tol 1% | Tol 5% |
| --- | --- | --- | --- |
| `ip_180_hungarian3` | 100 | 1.000 | 1.000 |
| `ip_off_hungarian3` | 100 | 0.000 | 0.000 |
| `ip_twopass_hungarian3` | 100 | 1.000 | 1.000 |
| `ip_180_nearest` | 100 | 1.000 | 1.000 |

## Dataset Caveats & Scope Notes

No dataset caveats reported.

# ink2sim — Milestone 2 Comparison Report (`m2-l4-v1` vs `m2-l4-v2`)

This report compares the baseline Milestone 2 bundle (`m2-l4-v1`) against the upgraded Milestone 2 bundle (`m2-l4-v2`) across **local RTX 4050 (6 GB VRAM)** runtime benchmarks, **non-nested 5-level controlled ablations**, and **Colab L4 held-out hand-drawn evaluations**.

---

## 1. Bundle Composition & ONNX FP32 Parity

| Model Slot | `m2-l4-v1` | `m2-l4-v2` | FP32 ONNX Parity (`max_abs_diff`) | License |
| --- | --- | --- | --- | --- |
| `detector` (`YOLO26s-Pose`) | 100 ep, `imgsz=1024`, 600 synth train | 100 ep, `imgsz=1024`, 900 synth train (incl. `ac_shunt_rl_isrc_crossover`) | `1.22e-4` (`<= 1e-3`, PASS) | AGPL-3.0-only |
| `wire_seg` (`U-Net++`) | 40 ep, `mobilenet_v3_large`, `tile=256` | Reused from `m2-l4-v1` (`val IoU = 0.929`, `synth IoU = 0.977`) | Reused (PASS) | MIT |
| `ocr` (`PARSeq` ViT) | 30 ep, `32×128`, 600 synth train (no `"mA AC"`) | 30 ep, `32×128`, 900 synth train (150 `"mA AC"` train labels) | `4.41e-6` (`<= 1e-4`, PASS) | Apache-2.0 |
| `port_head` (`CropPortHead`) | *Not included* (`None`) | 30 ep, `mobilenetv3_large_100`, `320→80`, best ep 29 (`val_loss=2.81e-5`) | `3.20e-7` (`<= 1e-4`, PASS) | Apache-2.0 |
| Bundle Archive Size | `80.1 MiB` (3 ONNX) | `92.66 MiB` (4 ONNX, SHA-256 verified) | — | Mixed (manifest-tracked) |

---

## 2. Local RTX 4050 (6 GB VRAM) Runtime & VRAM Gates

Target gates: **median latency `<= 2.5 s/img`**, **peak VRAM `< 2.5 GiB`**.

| Mode | `n` | `v1` Median Latency | `v2` Median Latency | `v2` P95 Latency | `v1` Peak VRAM | `v2` Peak VRAM | Gate Status |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CUDA `dl_hybrid` (`unet`) | 100 | `0.191 s` | **`0.194 s`** | `0.207 s` | `1.205 GiB` | **`1.477 GiB`** | **PASS** (`12.9×` faster than gate) |
| CUDA `ip_wire` (`ip`) | 100 | `0.174 s` | **`0.167 s`** | `0.198 s` | `0.758 GiB` | **`1.027 GiB`** | **PASS** |
| CPU `dl_hybrid` (`unet`) | 20 | `1.980 s` | **`2.359 s`** | `2.388 s` | N/A | N/A | **PASS** |

- Adding `port_head.onnx` (`13.54 MiB`) increased CUDA peak VRAM by only `+0.27 GiB` (`1.205 -> 1.477 GiB`, still `> 1.0 GiB` below the `2.5 GiB` cap) and added `< 4 ms` to median CUDA parse latency (`0.191 -> 0.194 s`).

---

## 3. Local RTX 4050 Non-Nested 5-Level Controlled Ablation (`dl_hybrid_full`)

Evaluated on identical local `data/processed/eval_manifests/{val,synthetic_degraded_test}.json` (`n=100` each).

### 3.1 `synthetic_degraded_val` (`n=100`)

| Level / Metric | `m2-l4-v1` | `m2-l4-v2` | Delta (`v2 - v1`) |
| --- | :---: | :---: | :---: |
| L1 `mAP@0.5` / `mAP@0.5:0.95` | `0.892` / `0.792` | **`0.997`** / **`0.936`** | `+0.105` / `+0.144` |
| L1 `Port OKS` / `Port L2 (px)` | `0.989` / `0.258` | `0.982` / `0.460` | `-0.007` / `+0.202` |
| L1 `Wire IoU` (`unet` vs `ip`) | `0.977` (ip `0.615`) | **`0.977`** (ip `0.615`) | `0.000` |
| L1 `CER` / `WER` | `0.009` / `0.022` | **`0.006`** / **`0.014`** | `-0.003` / `-0.008` |
| L2 `ERC Pass` / `Zero Dangling` | `0.320` / `0.950` | **`0.890`** / **`0.990`** | **`+0.570`** / `+0.040` |
| L3 `Bipartite Iso` / `F1` / `NED` | `0.310` / `0.640` / `0.360` | **`0.910`** / **`0.972`** / **`0.028`** | **`+0.600`** / `+0.332` / `-0.332` |
| L4 `ngspice` (`Overall` / `OP` / `AC`) | `0.320` / `0.320` / `0.320` | **`0.890`** / **`0.890`** / **`0.890`** | **`+0.570`** |
| L5 `Functional` (`@1%` / `@5%`) | `0.310` / `0.310` | **`0.830`** / **`0.840`** | **`+0.520`** / **`+0.530`** |

### 3.2 `synthetic_degraded_test` (`n=100`, template-disjoint crossovers + junctions + AC current source)

| Level / Metric | `m2-l4-v1` | `m2-l4-v2` | Delta (`v2 - v1`) |
| --- | :---: | :---: | :---: |
| L1 `mAP@0.5` / `mAP@0.5:0.95` | `0.636` / `0.538` | **`0.994`** / **`0.947`** | **`+0.358`** / **`+0.409`** |
| L1 `Port OKS` / `Port L2 (px)` | `0.912` / `0.977` | **`0.983`** / **`0.451`** | **`+0.071`** / **`-0.526`** |
| L1 `Wire IoU` (`unet` vs `ip`) | `0.975` (ip `0.615`) | **`0.975`** (ip `0.615`) | `0.000` |
| L1 `CER` / `WER` | `0.028` / `0.086` | **`0.007`** / **`0.016`** | **`-0.021`** / **`-0.070`** |
| L2 `ERC Pass` / `Zero Dangling` | `0.270` / `0.510` | **`0.760`** / **`0.990`** | **`+0.490`** / **`+0.480`** |
| L3 `Bipartite Iso` / `F1` / `NED` | `0.220` / `0.627` / `0.373` | **`0.790`** / **`0.962`** / **`0.038`** | **`+0.570`** / **`+0.335`** / **`-0.335`** |
| L4 `ngspice` (`Overall` / `OP` / `AC`) | `0.270` / `0.270` / `0.000` | **`0.760`** / **`0.760`** / **`0.560`** | **`+0.490`** / **`+0.490`** / **`+0.560`** |
| L5 `Functional` (`@1%` / `@5%`) | `0.220` / `0.220` | **`0.700`** / **`0.700`** | **`+0.480`** / **`+0.480`** |

### 3.3 Controlled Crossover & Wire Ablation Highlights (`m2-l4-v2` on `synthetic_degraded_test`)

| Ablation Run | L1 Wire IoU | L2 ERC Pass | L3 Bipartite Iso | L3 NED | L4 Overall | L5 `@1%` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dl_hybrid_full` (`unet` + `180deg` + `hungarian3`) | **0.975** | **0.760** | **0.790** | **0.038** | **0.760** | **0.700** |
| `ip_wire_baseline` (`ip` + `180deg` + `hungarian3`) | 0.615 | 0.760 | 0.790 | 0.038 | 0.760 | 0.700 |
| `crossing_twopass` (`unet` + `twopass` + `hungarian3`) | 0.975 | 0.760 | 0.780 | 0.040 | 0.760 | 0.690 |
| `crossing_off` (`unet` + `off` + `hungarian3`) | 0.975 | 0.680 | **0.060** | **0.158** | 0.680 | **0.060** |

> **Key Scientific Takeaway (Non-Nested Evaluation):** Turning off crossover disambiguation (`crossing_off`) still yields `68.0%` `ngspice` convergence (Level 4), yet true topological isomorphism (Level 3) and electrical equivalence (Level 5) collapse from `79.0% / 70.0%` to **`6.0% / 6.0%`**. This quantitatively validates both explicit crossover resolution and the 5-level non-nested evaluation protocol.

---

## 4. Held-Out Real Hand-Drawn & Colab L4 Evaluations (`m2-l4-v2`)

Evaluated on Colab L4 (`MyDrive/ink2sim/artifacts_v2/eval_v2/`):

| Dataset | `n` | Key Metrics (`m2-l4-v2`) | Improvement Over `m2-l4-v1` |
| --- | :---: | --- | --- |
| `port_crops` (Digitize-HCD test) | 2,000 | Mean L2 **`2.40 px`** (median `1.58 px` on `320×320`), **Port OKS = `0.991`** | New `CropPortHead` contingency refiner |
| `port_crops` (Synthetic test) | 700 | Mean L2 **`1.72 px`**, **Port OKS = `0.993`** | New `CropPortHead` contingency refiner |
| `digitize_hcd_test` (hand-drawn) | 192 | L1 `mAP@0.5 = 0.975`, `CER = 0.136`, **`nonzero_nets = 100.0%`** (`7.46 nets/img`, **`89.8%` pins connected**), refusal prec `0.987` | Resolved `Nets: 0` failure on real drawings |
| `cghd_test` (hand-drawn) | 192 | L1 `mAP@0.5 = 0.595`, `CER = 0.503`, **`nonzero_nets = 90.6%`** (`9.21 nets/img`, **`59.7%` pins connected**), refusal prec `1.000` | Resolved `Nets: 0` failure on real drawings |
| `synthetic_degraded_val` (Colab seed) | 100 | L1 `mAP@0.5 = 0.997`, `CER = 0.0031`, L2 `0.890`, L3 Iso `0.900`, L4 OP/AC `0.890/0.890`, L5 `@1%/@5%` **`0.860/0.870`** | Consistent with local RTX 4050 |
| `synthetic_degraded_test` (Colab seed) | 100 | L1 `mAP@0.5 = 0.994`, `CER = 0.0055`, L2 `0.790` (`zero_dangling=1.000`), L3 Iso `0.770`, L4 OP/AC `0.790/`**`0.620`**, L5 `@1%/@5%` **`0.680/0.680`** | Retraining PARSeq on `"mA AC"` unlocked AC simulation (`0.000 -> 0.620`) |

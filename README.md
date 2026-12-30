# ink2sim — Hand-Drawn Electrical Circuit to SPICE Simulation

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![React 19 + TypeScript](https://img.shields.io/badge/Frontend-React_19_+_TypeScript-61DAFB?logo=react&logoColor=black)](frontend/)
[![ngspice 45.2](https://img.shields.io/badge/SPICE-ngspice_45.2_KLU-16A34A)](https://ngspice.sourceforge.io/)
[![ONNXRuntime CUDA](https://img.shields.io/badge/Runtime-ONNXRuntime_CUDA_%2F_CPU-005CED)](https://onnxruntime.ai/)
[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](LICENSE)

**`ink2sim`** is a **100% self-hosted, offline** engineering workbench, REST API, and CLI that converts camera photos or scans of hand-drawn **RLC electrical circuits** (with independent DC and AC sources) into a strictly typed **Circuit IR**, validates electrical physics with **Static Physics ERC**, and runs real **`ngspice 45.2`** `.op` DC operating-point and `.ac` Bode frequency-response simulations inside a **Classic LTspice Light Chrome** Visual Echo web application.

Built for both **production-grade reliability** and **IPPR (Image Processing & Pattern Recognition) & ML** course rigor: every Classical IP, Pattern Recognition/Graph, and Deep Learning stage is modularized behind typed ports, inspectable live in the 5-stage `ip_vs_dl_xray` tab, and verified through **non-nested 5-level controlled ablations**.

![ink2sim Classic LTspice Visual Echo Workbench](docs/assets/ltspice_bode_workbench.png)

---

## Core Engineering Principles

1. **Typed Intermediate Representation First (`CircuitIR`):** Vision stages compile into a closed Pydantic v2 schema backed by a single Central Pin Registry (`src/ink2sim/domain/registry.py`), strictly separating immutable photo-space `sketch_geometry` from editable orthogonal `schematic_layout` while keeping `pin.net_id` as the sole topological source of truth.
2. **Static Physics ERC Before Simulation:** Closes both silent simulator failures (dangling pins with `net degree < 2`) and floating DC-island `singular matrix` blind spots (capacitors open / inductors short at DC) with explicit 1-click UI remedies (`Set Ground '0'`, `Set V1 AC = 1 V`, explicit opt-in `1 GΩ DC-bleed resistor for AC convergence`, and `Convert/Delete unsupported_symbol`).
3. **Refusal Over Silent Substitution & `STRICT_REAL_SOLVE`:** Never invents missing component values, never silently coerces out-of-scope symbols (`Class 11: unsupported_symbol`), and never fabricates electrical math in Python or TypeScript—every voltage, current, power, and Bode curve comes from real `ngspice` CLI execution and binary `.raw` parsing.
4. **Explicit IEEE Dot-Required Crossing Disambiguation:** Plain 4-way `+` crossings without a solder dot and hop-arc bridges are resolved as non-connected `crossover` events via `180°` straight-through pairing (with `twopass` CCL ablation), while 4-way connections require an explicit `junction` dot.

---

## System Architecture & IPPR / ML Stage Isolation

```mermaid
flowchart TD
    A["Hand-Drawn Circuit Photo / Scan"] --> B["1. Classical IP Prep<br/>EXIF Orient · Aspect-Preserving Resize (1024px)"]
    B --> C["2a. DL Detection & Ports<br/>YOLO26s-Pose (ONNX) + CropPortHead"]
    B --> D["2b. Wire Extraction (Swappable)<br/>DL: U-Net++ 256px Tiled | IP: NLM + CLAHE + AdaptThresh + Morph"]
    C -->|"text crops (0°/90°)"| E["3. Engineering OCR (DL)<br/>PARSeq ViT (ONNX) + Unit Grammar"]
    C -->|"boxes + ordered ports"| F["4. Wire CC-Guided Topology (PR/Graph)<br/>Occlusion Suppression · CCL · DBSCAN · 180° Crossover · Union-Find"]
    D -->|"binary wire mask"| F
    E --> G["5. Text–Component Association (PR)<br/>Scale-Aware Hungarian + 3 PCBnet Constraints"]
    C --> G
    F --> H["6. Typed CircuitIR + Manhattan Auto-Router + Static Physics ERC"]
    G --> H
    H <-->|"Visual Echo Edits (Drag / Wire / Edit / Undo)"| J["Classic LTspice Web App<br/>circuit.asc · sketch_overlay.png · ip_vs_dl_xray · netlist.cir"]
    H --> I["7. 3-Section SPICE Compiler + Direct ngspice 45.2 CLI<br/>(.op DC + .ac Bode Binary .raw Parser)"]
    I --> K["Pure-Black circuit.raw Viewer<br/>Log-Freq Bode Plotter (-3 dB fc) & DC Table"]
```

### Explicit IP vs. PR/Graph vs. ML/DL Isolation

| Discipline | Implemented Stages in `ink2sim` | Swappable Baseline / Inspection |
| :--- | :--- | :--- |
| **Classical Image Processing (IP)** | EXIF orientation, aspect-preserving 1024 px normalization, NLM denoising, CLAHE contrast enhancement, adaptive thresholding, morphological closing, Zhang-Suen skeletonization | Live toggleable `Classical IP` wire extractor vs. `U-Net++` in `ip_vs_dl_xray` |
| **Pattern Recognition & Graph (PR)** | Occlusion-first masking, 8-connected CCL, DBSCAN keypoint consolidation, point-to-wire snapping, `180°` crossover pairing & two-pass CCL, sparse within-CC graph selection, Union-Find canonical nets, Scale-Aware 3-Constraint Hungarian matching, Static Physics ERC graph checks, Bipartite Graph Isomorphism, Manhattan MST auto-routing, standalone `HOG + Linear SVM` | Controlled ablations: `crossing_mode ∈ {180deg, twopass, off}`, `assoc_mode ∈ {hungarian3, nearest}`, `HOG + Linear SVM` isolated-symbol baseline |
| **Deep Learning / CV (ML/DL)** | `YOLO26s-Pose` (12-class NMS-Free/DFL-Free detector + keypoints), `CropPortHead` (MobileNetV3 2D Gaussian port-heatmap refiner), `U-Net++` (MobileNetV3-Large 256×256 overlapping tiled wire segmenter), `PARSeq` ViT (68-char engineering OCR) | Exported to SHA-256-verified FP32 ONNX (`m2-l4-v2`), running locally on RTX 4050 CUDA or CPU |

---

## Visual Echo & 5-Stage X-Ray Showcase

| Photo-Aligned AI Verification (`sketch_overlay.png`) | 5-Stage IP vs. DL Telemetry (`ip_vs_dl_xray`) |
| :---: | :---: |
| ![Sketch Overlay](docs/assets/sketch_overlay.png) | ![5-Stage IP vs DL X-Ray](docs/assets/ip_vs_dl_xray.png) |
| Toggleable YOLO26 boxes, ordered port dots (`p0`/`p1`), U-Net++ wire mask, OCR confidences, and ERC photo callouts locked to normalized `CircuitIR.image_size`. | Side-by-side Stage 2 Classical IP (`1.89% fg`, retaining page border/symbol ink) vs. U-Net++ (`1.11% fg`, clean wire-only isolation), per-stage latency bars (`209 ms` total on RTX 4050), and OCR matching table. |

---

## Verified Benchmarks & 5-Level Controlled Ablations

All evaluation numbers below were produced by running the **exact production pipeline** (`training/eval/run_ablations.py` and `training/eval/run_hog_svm_baseline.py`, full reports in [`reports/m2b/`](reports/m2b/)).

### 1. Local RTX 4050 (6 GB VRAM) Runtime & Memory Gates (`m2-l4-v2`)

Target gates: **median latency `≤ 2.5 s/img`**, **peak VRAM `< 2.5 GiB`**.

| Execution Mode | `n` | Median Latency | P95 Latency | Peak VRAM | Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CUDA `dl_hybrid` (`U-Net++` + 4 ONNX)** | 100 | **`0.194 s`** | `0.207 s` | **`1.477 GiB`** | **PASS** (`12.9×` faster than gate) |
| **CUDA `ip_wire` (`Classical IP` wire)** | 100 | **`0.167 s`** | `0.198 s` | **`1.027 GiB`** | **PASS** |
| **CPU `dl_hybrid` (`U-Net++` + 4 ONNX)** | 20 | **`2.359 s`** | `2.388 s` | N/A | **PASS** |

### 2. Non-Nested 5-Level Controlled Ablation (`synthetic_degraded_test`, `n = 100`, Template-Disjoint)

| Ablation Run | Wire | Crossing | Assoc | L1 `mAP@0.5` | L1 Port `OKS` | L1 Wire `IoU` | L1 `CER` | L2 ERC Pass | L3 Bipartite Iso | L3 `NED` | L4 `ngspice` | L5 Func `@1%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dl_hybrid_full`** | `unet` | `180deg` | `hungarian3` | **0.994** | **0.983** | **0.975** | **0.007** | **0.760** | **0.790** | **0.038** | **0.760** | **0.700** |
| `ip_wire_baseline` | `ip` | `180deg` | `hungarian3` | 0.994 | 0.983 | 0.615 | 0.007 | 0.760 | 0.790 | 0.038 | 0.760 | 0.700 |
| `crossing_twopass` | `unet` | `twopass` | `hungarian3` | 0.994 | 0.983 | 0.975 | 0.007 | 0.760 | 0.780 | 0.040 | 0.760 | 0.690 |
| **`crossing_off`** | `unet` | `off` | `hungarian3` | 0.994 | 0.983 | 0.975 | 0.007 | 0.680 | **0.060** | **0.158** | 0.680 | **0.060** |

> **Why Non-Nested 5-Level Evaluation Matters:** Disabling explicit crossover disambiguation (`crossing_off`) still achieves **`68.0%`** `ngspice` convergence (Level 4), yet true topological isomorphism (Level 3) and electrical equivalence (Level 5) collapse from **`79.0% / 70.0%`** down to **`6.0% / 6.0%`**. Simulator exit code alone is never a valid proxy for circuit correctness.

### 3. `m2-l4-v1` vs. `m2-l4-v2` Upgrade & Held-Out Real Hand-Drawn Datasets (Colab L4)

| Dataset | `n` | Highlights (`m2-l4-v2`) | Improvement Over `m2-l4-v1` |
| :--- | :---: | :--- | :--- |
| `synthetic_degraded_val` | 100 | L1 `mAP@0.5 = 0.997`, Wire `IoU = 0.977`, L3 Iso `0.910`, L5 `@1%/@5% = 0.830/0.840` | L5 `@5%`: `+0.530` (`0.310 → 0.840`) |
| `synthetic_degraded_test` | 100 | L1 `mAP@0.5 = 0.994`, Port `L2 = 0.451 px`, L3 Iso `0.790`, L5 `@1% = 0.700` | L5 `@1%`: `+0.480` (`0.220 → 0.700`) |
| `digitize_hcd_test` (real hand-drawn) | 192 | L1 `mAP@0.5 = 0.975`, `CER = 0.136`, **`nonzero_nets = 100.0%`**, `89.8%` pins connected, refusal prec `0.987` | Fixed real-sketch wire connectivity (`Nets: 0 → 7.46/img`) |
| `cghd_test` (real camera photos) | 192 | L1 `mAP@0.5 = 0.595`, `CER = 0.503`, **`nonzero_nets = 90.6%`**, `59.7%` pins connected, refusal prec **`1.000`** | Fixed real-camera wire connectivity (`Nets: 0 → 9.21/img`) |
| `port_crops` (`Digitize-HCD` / `Synth`) | 2,000 / 700 | `CropPortHead` Port OKS = **`0.991` / `0.993`**, Mean L2 = `2.40 px` / `1.72 px` on `320×320` | New decoupled port-heatmap refiner |

### 4. Classical PR (`HOG + Linear SVM`) vs. DL (`YOLO26s-Pose`) Symbol Baseline

Evaluated on strictly template-disjoint camera-degraded synthetic splits ([`reports/m2b/hog_svm_baseline.md`](reports/m2b/hog_svm_baseline.md)):

| Method | Task Scope | Test Split (`n`) | Primary Metric | Class Coverage & Capabilities |
| :--- | :--- | :---: | :--- | :--- |
| **Classical PR: `HOG + Linear SVM`** | Isolated oracle-crop RLC (canonical synthetic glyphs) | 700 crops | Acc `1.0000` / Macro-F1 `1.0000` | `6/8` RLC classes present in test (`idc`, `vac` absent); requires GT boxes, no port localization |
| **Classical PR: `HOG + Linear SVM`** | Isolated oracle-crop all non-text symbols | 1,250 crops | Acc `1.0000` / Macro-F1 `1.0000` | `8/11` non-text classes present in test (`idc`, `vac`, `unsupported_symbol` absent); requires GT boxes |
| **DL: `YOLO26s-Pose` + `CropPortHead`** | Full-page camera-degraded end-to-end | 100 schematics | `mAP@0.5 = 0.994` / `Port OKS = 0.983` | Full-page detection + classification + ordered port regression (plus real hand-drawn `digitize_hcd_test` `mAP@0.5 = 0.975`) |

---

## Quickstart

### Option A: Self-Hosted Docker Compose (Recommended)

Place the verified ONNX bundle (`manifest.yaml`, `yolo26s_pose.onnx`, `unet_wire.onnx`, `parseq_ocr.onnx`, `port_head.onnx`) in `./models/`:

```bash
# CPU default (completely offline, zero cloud calls)
docker compose up --build

# NVIDIA GPU acceleration (RTX 4050 / CUDA)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Open **`http://localhost:8080`** in your browser. Backend API & OpenAPI docs are served on `:8000` (and proxied at `/api/`).

> Even without ONNX weights in `./models/`, the workbench starts in **`Weights Offline`** mode so you can still draw/edit circuits manually, import `CircuitIR` JSON, run Static Physics ERC, and execute real `ngspice` DC/AC simulations.

### Option B: Local Development (`uv` + `npm`)

**Prerequisites:** Python 3.11–3.13 with [`uv`](https://docs.astral.sh/uv/), `ngspice` (`sudo apt install ngspice`), and Node.js 20+.

```bash
# 1. Install Python dependencies (add `--extra onnx` for ONNXRuntime CUDA/CPU)
uv sync --extra dev --extra onnx

# 2. Start the FastAPI backend with local ONNX weights
uv run ink2sim serve --models-dir ./models --host 127.0.0.1 --port 8000

# 3. In a second terminal, start the Classic LTspice React + Vite frontend
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`**.

### CLI & REST API Reference

```bash
# Parse a hand-drawn circuit image to typed CircuitIR JSON
uv run ink2sim parse path/to/sketch.png --models-dir ./models --out circuit_ir.json

# End-to-end parse + DC & AC Bode ngspice simulation
uv run ink2sim run path/to/sketch.png --models-dir ./models --analysis both --out-dir ./out

# Simulate an edited CircuitIR JSON directly
uv run ink2sim simulate circuit_ir.json --analysis ac --f-start 1 --f-stop 1e6
```

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/v1/health` | Real `ngspice` version, ONNXRuntime providers (`CUDA`/`CPU`), `models_loaded`, `manifest_version` |
| `GET /api/v1/samples` & `GET /api/v1/samples/{id}/image` | Curated DC & AC sample gallery (strict manifest allowlist) |
| `POST /api/v1/parse` | Image → normalized 5-stage X-Ray + typed `CircuitIR` + Static ERC |
| `POST /api/v1/parse-and-simulate` | One-shot parse + Manhattan auto-route + real `ngspice` `.op`/`.ac` simulation |
| `POST /api/v1/layout` | Deterministic Manhattan wire auto-routing + Static ERC (preserves `sketch_geometry`) |
| `POST /api/v1/simulate` | Simulate edited `CircuitIR` via `ngspice 45.2` and return updated auto-routed `circuit_ir` |
| `POST /api/v1/export/netlist` | ERC-gated 3-section `.cir` SPICE netlist export via production `SpiceNetlistCompiler` |

---

## Verification & Testing

```bash
# Python lint & full backend test suite (266+ tests)
uv run ruff check .
uv run pytest -q

# Frontend unit/integration tests & production bundle check
cd frontend && npm test -- --run && npm run build
```

---

## Third-Party License Hygiene

`ink2sim` is released under **`AGPL-3.0-only`** (see [LICENSE](LICENSE)) to remain fully compliant with Ultralytics YOLO26.

| Component / Dataset | Upstream Source | License | Role in `ink2sim` |
| :--- | :--- | :--- | :--- |
| **YOLO26s-Pose** | Ultralytics | `AGPL-3.0` | Unified 12-class component/text/crossing + port keypoint detector |
| **U-Net++ (`smp`)** | `segmentation-models-pytorch` | `MIT` | 256×256 tiled binary wire stroke segmentation |
| **PARSeq & `timm`** | Baudm / Hugging Face | `Apache-2.0` | Engineering OCR & `CropPortHead` MobileNetV3 backbone |
| **ONNXRuntime** | Microsoft | `MIT` | Local CUDA / CPU inference runtime |
| **ngspice 45.2 (KLU)** | ngspice Project | `BSD-3-Clause` | Real `.op` DC & `.ac` frequency-domain circuit simulator |
| **FastAPI / React / Vite** | Tiangolo / Meta / Vite | `MIT` | REST API and Classic LTspice Visual Echo SPA |
| **CGHD / Digitize-HCD / Circuit1K** | DFKI / Academic Releases | `CC BY 4.0` | Drafter-disjoint hand-drawn training & evaluation datasets |

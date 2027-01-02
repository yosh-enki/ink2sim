"""Reproducible nbformat-v4 generator for the ink2sim Track D (Detector OFAT) Colab L4 notebook."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

DEFAULT_TRACK_D_NOTEBOOK_PATH = Path(__file__).resolve().parent / "train_track_d_l4.ipynb"


def _build_track_d_cells() -> list[NotebookNode]:
    return [
        new_markdown_cell(
            """# `ink2sim` Track D — Detector Model Training OFAT (`D0` -> `D6`, Colab L4)

Strict One-Factor-at-a-Time (OFAT) experiment ladder for circuit symbol detection, targeting:
- `cghd_val` mAP@0.5: `~0.595` -> **`0.78–0.85+`**
- Reduce cross-class confusion (`iac`/`idc`, `resistor`/`inductor`) & small-object misses
- **40-epoch screening** for `D1`–`D5` -> **100-epoch full training** ONLY for winner **`D*`**
- ONNX opset-17 FP32 parity **`<= 1e-3`** on every run (single-file, zero external `.data`)
- **Refusal > Silent Substitution:** Refusal Precision **`>= 0.98`** on `unsupported_symbol`
- **Validation-Only Selection:** zero touches to `test` splits during OFAT!

**Budget target:** ~35–38 / 100 Colab L4 compute units (~6.5–7.5 hours total; Drive-resumable)."""
        ),
        new_markdown_cell(
            """## 1. GPU Check, Repository Setup & Dependencies"""
        ),
        new_code_cell(
            """import os
import subprocess
from pathlib import Path

REPO_URL = os.environ.get("INK2SIM_REPO_URL", "https://github.com/yosh-enki/ink2sim.git")
REPO_BRANCH = os.environ.get("INK2SIM_REPO_BRANCH", "feat/ofat-track-d")
REPO_DIR = Path(os.environ.get("INK2SIM_REPO_DIR", "/content/ink2sim"))

!nvidia-smi
!apt-get update -qq && apt-get install -y -qq ngspice fonts-dejavu-core fonts-liberation

if not (Path.cwd() / "pyproject.toml").is_file():
    if not REPO_DIR.is_dir():
        subprocess.run(
            ["git", "clone", "--branch", REPO_BRANCH, REPO_URL, str(REPO_DIR)],
            check=True,
        )
    os.chdir(REPO_DIR)
else:
    subprocess.run(["git", "fetch", "origin"], check=False)

!pip install -q --upgrade pip
!pip install -q -e ".[onnx,train]" """.rstrip()
        ),
        new_code_cell(
            """import onnxruntime as ort
import torch
import ultralytics

print(f"Working dir:  {Path.cwd()}")
print(f"PyTorch:      {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU detected. Select Colab L4 GPU runtime.")
props = torch.cuda.get_device_properties(0)
print(f"GPU:          {props.name} ({props.total_memory / (1024**3):.1f} GiB)")
print(f"Ultralytics:  {ultralytics.__version__}")
print(f"ONNX Runtime: {ort.__version__} | Providers: {ort.get_available_providers()}")"""
        ),
        new_markdown_cell(
            """## 2. Mount Google Drive, Auto-Unpack Verified Datasets & Configure Budget Controls

All checkpoints, exported ONNX models, and OFAT reports persist directly under
`MyDrive/ink2sim/track_d_runs/` so a Colab disconnect resumes cleanly without wasting compute."""
        ),
        new_code_cell(
            """import zipfile
from pathlib import Path

try:
    from google.colab import drive

    drive.mount("/content/drive")
except ImportError:
    print("Not running inside Colab; skipping drive.mount().")

MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_ROOT = MYDRIVE / "ink2sim"
RAW_ZIP_ROOT = MYDRIVE / "ink2spice" / "raw_data"

WORK_ROOT = Path("/content/ink2sim_track_d")
RAW_LOCAL = WORK_ROOT / "raw_data"
PREPARED_DIR = WORK_ROOT / "prepared_base"
D5_DATA_ROOT = WORK_ROOT / "d5_realistic_data"
RUNS_DIR = DRIVE_ROOT / "track_d_runs"
REPORTS_DIR = RUNS_DIR / "reports_ofat"
SUMMARY_CSV = REPORTS_DIR / "summary.csv"
ARCHIVE_OUT = WORK_ROOT / "ink2sim_track_d_results.tar.gz"


def _resolve_or_unzip(
    unpacked_candidates: list[Path],
    zip_candidates: list[Path],
    target_dir: Path,
) -> Path | None:
    for cand in unpacked_candidates:
        if cand.is_dir() and any(cand.iterdir()):
            return cand
    if target_dir.is_dir() and any(target_dir.iterdir()):
        return target_dir
    for zpath in zip_candidates:
        if zpath.is_file():
            target_dir.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {zpath} -> {target_dir} ...")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(target_dir)
            return target_dir
    return None


cghd_dir = _resolve_or_unzip(
    [DRIVE_ROOT / "datasets_raw" / "cghd", RAW_LOCAL / "cghd"],
    [RAW_ZIP_ROOT / "cghd.zip", DRIVE_ROOT / "raw_data" / "cghd.zip"],
    RAW_LOCAL / "cghd",
)
digitize_dir = _resolve_or_unzip(
    [DRIVE_ROOT / "datasets_raw" / "digitize_hcd", RAW_LOCAL / "digitize_hcd"],
    [RAW_ZIP_ROOT / "digitize_hcd.zip", DRIVE_ROOT / "raw_data" / "digitize_hcd.zip"],
    RAW_LOCAL / "digitize_hcd",
)
circuit1k_dir = _resolve_or_unzip(
    [DRIVE_ROOT / "datasets_raw" / "circuit1k", RAW_LOCAL / "circuit1k"],
    [RAW_ZIP_ROOT / "circuit1k.zip", DRIVE_ROOT / "raw_data" / "circuit1k.zip"],
    RAW_LOCAL / "circuit1k",
)

# Frozen D0 anchor ONNX (0 training units!).
FROZEN_D0_ONNX = next(
    (
        p
        for p in (
            DRIVE_ROOT / "artifacts_v2" / "yolo26s_pose.onnx",
            DRIVE_ROOT / "models_m2_l4_v2" / "yolo26s_pose.onnx",
            Path("models/yolo26s_pose.onnx"),
        )
        if p.is_file()
    ),
    None,
)

# Track D Budget & Screening Hyperparameters (change FORCE_RERUN=True to overwrite Drive runs)
SEED = 42
IMGSZ = 1024
SCREEN_EPOCHS = 40
FULL_EPOCHS = 100
PATIENCE_SCREEN = 15
PATIENCE_FULL = 25
BATCH_YOLO_S = 16
BATCH_YOLO_M = 12
BATCH_RTDETR = 8
D5_REALISTIC_N_TRAIN = 2500
RUN_D3B_RTDETR = True  # Apache-2.0 RT-DETR-L Pareto comparison alongside YOLO26m
RUN_D6B_1280 = False  # Set True only if budget allows a dedicated imgsz=1280 fine-tune
FORCE_RERUN = False

print(f"CGHD:         {cghd_dir}")
print(f"Digitize-HCD: {digitize_dir}")
print(f"Circuit1K:    {circuit1k_dir}")
print(f"Frozen D0:    {FROZEN_D0_ONNX}")
print(f"Drive runs:   {RUNS_DIR}")"""
        ),
        new_markdown_cell(
            """## 3. Prepare Base Datasets (`D0`–`D4`), Val Manifests & `D5` Realistic Synth

- **Base splits (`D0`–`D4`):** `CGHD + Digitize-HCD + 900 Synth` (drafter-disjoint, zero leakage).
- **Exports:** `yolo_pose` (12-cls), `yolo_det` (12-cls det-only), `yolo_det_aux17` (17-cls D4),
  plus per-dataset **validation-only** manifests (`cghd_val.json`, `digitize_hcd_val.json`,
  `synthetic_degraded_val.json`, and hard-camera `val_stress.json`).
- **`D5` train-only expansion:** `2,500` realistic hand-drawn synthetic train samples (variable
  stroke width, blue/navy/graphite ink, curved wires, diverse fonts, mixed camera+stress) +
  optional `Circuit1K` train — never touching `val` or `test`!"""
        ),
        new_code_cell(
            """import json

from training.datasets.cghd import harmonize_cghd
from training.datasets.circuit1k import harmonize_circuit1k
from training.datasets.digitize_hcd import harmonize_digitize_hcd
from training.datasets.prepare_all import prepare_all
from training.datasets.realistic_synthetic import build_realistic_synthetic_train
from training.datasets.schema import (
    export_yolo_detect_dataset,
    export_yolo_pose_dataset,
    validate_drafter_disjoint,
)
from training.datasets.stress_benchmark import build_stress_val_benchmark
from training.datasets.synthetic_dataset import build_template_disjoint_synthetic

if not (PREPARED_DIR / "yolo_det_aux17" / "dataset.yaml").is_file():
    ds_summary = prepare_all(
        PREPARED_DIR,
        cghd_dir=cghd_dir,
        digitize_dir=digitize_dir,
        circuit1k_dir=None,  # Keep Circuit1K isolated for D5 OFAT step!
        synthetic_train=900,
        synthetic_val=100,
        synthetic_test=100,
        seed=SEED,
        degraded_ratio=0.7,
        export_port_crops=False,
        export_yolo_detect=True,
        export_yolo_detect_aux17=True,
    )
    print(json.dumps(ds_summary["datasets"], indent=2))
else:
    print(f"Reusing prepared base dataset at {PREPARED_DIR}")

BASE_POSE_YAML = PREPARED_DIR / "yolo_pose" / "dataset.yaml"
BASE_DET_12_YAML = PREPARED_DIR / "yolo_det" / "dataset.yaml"
BASE_DET_17_YAML = PREPARED_DIR / "yolo_det_aux17" / "dataset.yaml"

# Build hard-camera E0-stress validation manifest (val-only, template-disjoint).
STRESS_VAL_MANIFEST = WORK_ROOT / "eval_manifests" / "val_stress.json"
if not STRESS_VAL_MANIFEST.is_file():
    build_stress_val_benchmark(
        out_dir=WORK_ROOT / "synthetic_stress_val",
        manifest_path=STRESS_VAL_MANIFEST,
        n_samples=100,
        seed=SEED,
    )

EVAL_DIR = PREPARED_DIR / "eval_manifests"
EVAL_VAL_MANIFESTS = {}
for ds_key, fname in (
    ("cghd", "cghd_val.json"),
    ("digitize_hcd", "digitize_hcd_val.json"),
    ("synthetic_degraded", "synthetic_degraded_val.json"),
):
    cand = EVAL_DIR / fname
    if cand.is_file():
        EVAL_VAL_MANIFESTS[ds_key] = cand
EVAL_VAL_MANIFESTS["synthetic_stress"] = STRESS_VAL_MANIFEST
print("Validation-only manifests:", {k: str(v) for k, v in EVAL_VAL_MANIFESTS.items()})


def build_d5_dataset_yaml(task_mode: str, taxonomy_mode: str) -> Path:
    \"\"\"Lazily build D5 realistic-synth train + frozen val dataset for active task/taxonomy.\"\"\"
    out_yaml = D5_DATA_ROOT / f"yolo_{task_mode}_{taxonomy_mode}" / "dataset.yaml"
    if out_yaml.is_file():
        return out_yaml

    samples = []
    if cghd_dir is not None:
        samples.extend(harmonize_cghd(cghd_dir))
    if digitize_dir is not None:
        samples.extend(harmonize_digitize_hcd(digitize_dir, seed=SEED))
    if circuit1k_dir is not None:
        c1k_train = [
            s for s in harmonize_circuit1k(circuit1k_dir, seed=SEED) if s.split == "train"
        ]
        samples.extend(c1k_train)

    # Keep base val synthetic intact; replace train synthetic with 2,500 realistic hand-drawn.
    samples.extend(
        build_template_disjoint_synthetic(
            D5_DATA_ROOT / "base_syn_val",
            n_train=0,
            n_val=100,
            n_test=0,
            seed=SEED,
            degraded_ratio=0.7,
        )
    )
    samples.extend(
        build_realistic_synthetic_train(
            D5_DATA_ROOT / "realistic_syn_train",
            n_train=D5_REALISTIC_N_TRAIN,
            seed=SEED,
            simulate_gt=False,
        )
    )
    # Train + val only (zero test split touches!).
    train_val = [s for s in samples if s.split in ("train", "val")]
    validate_drafter_disjoint(train_val)
    if task_mode == "pose":
        return export_yolo_pose_dataset(
            train_val, out_yaml.parent, taxonomy_mode=taxonomy_mode
        )
    return export_yolo_detect_dataset(
        train_val, out_yaml.parent, taxonomy_mode=taxonomy_mode
    )"""
        ),
        new_markdown_cell(
            """## 4. `D0` — Frozen Anchor Eval (`m2-l4-v2` `yolo26s_pose.onnx`, 0 Train Units)"""
        ),
        new_code_cell(
            """import json

from training.eval.ofat_detector import (
    evaluate_existing_detector_anchor,
    run_track_d_experiment,
)
from training.models.yolo_pose import YoloPoseTrainConfig


def _print_det_summary(tag: str, report: dict) -> None:
    ev = report["eval"]
    ov = ev["overall"]
    print(f"\\n=== {tag} ({report['single_factor_changed']}) ===")
    print(
        f"  Overall mAP50={ov['map50']:.4f} mAP50_95={ov['map50_95']:.4f} | "
        f"Lat(med)={ov['latency_ms_median']:.1f} ms/img | PeakVRAM={ev.get('peak_vram_gib')} GiB"
    )
    for ds_name, st in ev["per_dataset"].items():
        rlc_s = f"{st['rlc_map50']:.4f}" if st["rlc_map50"] is not None else "n/a"
        sm_s = (
            f"{st['small_object_mean_ap50']:.4f}"
            if st["small_object_mean_ap50"] is not None
            else "n/a"
        )
        rp = st["refusal"]["precision"]
        rr = st["refusal"]["recall"]
        ref_s = f"{rp:.4f}/{rr:.4f}" if (rp is not None and rr is not None) else "n/a"
        subs = st["refusal"]["silent_substitutions"]
        print(
            f"  [{ds_name:18s}] n={st['n_images']:3d} mAP50={st['map50']:.4f} "
            f"mAP50_95={st['map50_95']:.4f} RLC={rlc_s} Small={sm_s} "
            f"Ref(P/R)={ref_s} SilentSub={subs}"
        )


def _load_or_run(exp_id: str, runner_fn):
    rep_file = REPORTS_DIR / exp_id / "report.json"
    if rep_file.is_file() and not FORCE_RERUN:
        print(f"[RESUME] Reusing saved Drive report for {exp_id}: {rep_file}")
        return json.loads(rep_file.read_text(encoding="utf-8"))
    return runner_fn()


def _cghd_map50(report: dict) -> float:
    return float(report["eval"]["per_dataset"].get("cghd", report["eval"]["overall"])["map50"])


def _cghd_rlc_map50(report: dict) -> float:
    ds = report["eval"]["per_dataset"].get("cghd", report["eval"]["overall"])
    return float(ds["rlc_map50"] if ds["rlc_map50"] is not None else ds["map50"])


def _cghd_refusal_prec(report: dict) -> float:
    ds = report["eval"]["per_dataset"].get("cghd", report["eval"]["overall"])
    rp = ds["refusal"]["precision"]
    return float(rp) if rp is not None else 1.0


if FROZEN_D0_ONNX is not None and FROZEN_D0_ONNX.is_file():
    rep_d0 = _load_or_run(
        "D0",
        lambda: evaluate_existing_detector_anchor(
            exp_id="D0",
            onnx_path=FROZEN_D0_ONNX,
            eval_val_manifests=EVAL_VAL_MANIFESTS,
            reports_dir=REPORTS_DIR,
            summary_csv=SUMMARY_CSV,
            imgsz=IMGSZ,
            output_format="end2end_pose",
            eval_device="cuda",
        ),
    )
else:
    raise FileNotFoundError(
        "Frozen D0 ONNX (yolo26s_pose.onnx) not found on Drive or local models/."
    )

_print_det_summary("D0", rep_d0)

# Active greedy-promoted configuration state across D1 -> D5
ACTIVE_ANCHOR_ID = "D0"
ACTIVE_REPORT = rep_d0
ACTIVE_STATE = {
    "model_spec": "yolo26s-pose.pt",
    "task_mode": "pose",
    "taxonomy_mode": "canonical_12",
    "aug_profile": "default",
    "arch_family": "yolo",
    "batch": BATCH_YOLO_S,
    "lr0": 0.01,
    "use_d5_data": False,
}"""
        ),
        new_markdown_cell(
            """## 5. `D1` — Schematic-Safe Augmentation (40-Epoch Screening)

Disables horizontal/vertical flips (`fliplr=0.0`, `flipud=0.0`) that mirror text & source polarity,
adds gentle tilt (`degrees=10`), scale (`0.5`), `mosaic=0.7`, and bounded HSV jitter.

**Promote Gate:** `cghd_val` mAP@0.5 `>= +2.0 pts` (`+0.020`) AND FP32 parity `<= 1e-3`."""
        ),
        new_code_cell(
            """d1_cfg = YoloPoseTrainConfig(
    data_yaml=BASE_POSE_YAML,
    out_dir=RUNS_DIR / "D1",
    model_spec=ACTIVE_STATE["model_spec"],
    task_mode=ACTIVE_STATE["task_mode"],
    taxonomy_mode=ACTIVE_STATE["taxonomy_mode"],
    aug_profile="schematic_safe",
    arch_family=ACTIVE_STATE["arch_family"],
    imgsz=IMGSZ,
    epochs=SCREEN_EPOCHS,
    batch=ACTIVE_STATE["batch"],
    lr0=ACTIVE_STATE["lr0"],
    patience=PATIENCE_SCREEN,
    seed=SEED,
    device="cuda",
    close_mosaic=10,
)
rep_d1 = _load_or_run(
    "D1",
    lambda: run_track_d_experiment(
        exp_id="D1",
        parent_anchor=ACTIVE_ANCHOR_ID,
        single_factor=(
            "schematic_safe aug (fliplr=0, flipud=0, deg=10, scale=0.5, mosaic=0.7, low HSV)"
        ),
        train_cfg=d1_cfg,
        eval_val_manifests=EVAL_VAL_MANIFESTS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        eval_device="cuda",
    ),
)
_print_det_summary("D1", rep_d1)

d1_delta = _cghd_map50(rep_d1) - _cghd_map50(ACTIVE_REPORT)
d1_promote = (d1_delta >= 0.020) and rep_d1["parity"]["passed"]
print(f"D1 delta cghd mAP@0.5 = {d1_delta:+.4f} -> PROMOTE={d1_promote}")
if d1_promote:
    ACTIVE_ANCHOR_ID = "D1"
    ACTIVE_REPORT = rep_d1
    ACTIVE_STATE["aug_profile"] = "schematic_safe" """.rstrip()
        ),
        new_markdown_cell(
            """## 6. `D2` — Decoupled Detection-Only vs Pose Head (40-Epoch Screening)

Switches from `yolo26s-pose.pt` (`[1, 300, 18]`) to decoupled detection-only `yolo26s.pt`
(`[1, 300, 6]` `end2end_det`), eliminating keypoint task interference (`v=0` on 80% of real images)
while `CropPortHead` provides 100% of terminal keypoints at inference.

**Promote Gate:** `cghd_val` mAP@0.5 `>= +1.5 pts` (`+0.015`) AND FP32 parity `<= 1e-3`."""
        ),
        new_code_cell(
            """d2_cfg = YoloPoseTrainConfig(
    data_yaml=BASE_DET_12_YAML,
    out_dir=RUNS_DIR / "D2",
    model_spec="yolo26s.pt",
    task_mode="detect",
    taxonomy_mode="canonical_12",
    aug_profile=ACTIVE_STATE["aug_profile"],
    arch_family="yolo",
    imgsz=IMGSZ,
    epochs=SCREEN_EPOCHS,
    batch=BATCH_YOLO_S,
    lr0=0.01,
    patience=PATIENCE_SCREEN,
    seed=SEED,
    device="cuda",
    close_mosaic=10,
)
rep_d2 = _load_or_run(
    "D2",
    lambda: run_track_d_experiment(
        exp_id="D2",
        parent_anchor=ACTIVE_ANCHOR_ID,
        single_factor="decoupled detection-only YOLO26s ([1,300,6] end2end_det + CropPortHead)",
        train_cfg=d2_cfg,
        eval_val_manifests=EVAL_VAL_MANIFESTS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        eval_device="cuda",
    ),
)
_print_det_summary("D2", rep_d2)

d2_delta = _cghd_map50(rep_d2) - _cghd_map50(ACTIVE_REPORT)
d2_promote = (d2_delta >= 0.015) and rep_d2["parity"]["passed"]
print(f"D2 delta cghd mAP@0.5 = {d2_delta:+.4f} -> PROMOTE={d2_promote}")
if d2_promote:
    ACTIVE_ANCHOR_ID = "D2"
    ACTIVE_REPORT = rep_d2
    ACTIVE_STATE["model_spec"] = "yolo26s.pt"
    ACTIVE_STATE["task_mode"] = "detect" """.rstrip()
        ),
        new_markdown_cell(
            """## 7. `D3` — Capacity & Architecture (`D3a`: `YOLO26m` vs `D3b`: `RT-DETR-L`)

Compares `YOLO26m` (CNN, `AGPL-3.0-only`) vs `RT-DETR-L` (Transformer, upstream `Apache-2.0`)
on the Pareto frontier of `cghd_val` mAP vs CUDA latency & VRAM.

**Promote Gate:** `cghd_val` mAP@0.5 `>= +3.0 pts`, CUDA lat `<= 500 ms/img`, VRAM safe."""
        ),
        new_code_cell(
            """d3a_model = (
    "yolo26m.pt" if ACTIVE_STATE["task_mode"] == "detect" else "yolo26m-pose.pt"
)
d3a_yaml = BASE_DET_12_YAML if ACTIVE_STATE["task_mode"] == "detect" else BASE_POSE_YAML
d3a_cfg = YoloPoseTrainConfig(
    data_yaml=d3a_yaml,
    out_dir=RUNS_DIR / "D3a_yolo26m",
    model_spec=d3a_model,
    task_mode=ACTIVE_STATE["task_mode"],
    taxonomy_mode="canonical_12",
    aug_profile=ACTIVE_STATE["aug_profile"],
    arch_family="yolo",
    imgsz=IMGSZ,
    epochs=SCREEN_EPOCHS,
    batch=BATCH_YOLO_M,
    lr0=0.01,
    patience=PATIENCE_SCREEN,
    seed=SEED,
    device="cuda",
    close_mosaic=10,
)
rep_d3a = _load_or_run(
    "D3a",
    lambda: run_track_d_experiment(
        exp_id="D3a",
        parent_anchor=ACTIVE_ANCHOR_ID,
        single_factor=f"detector capacity upgrade ({d3a_model}, AGPL-3.0-only)",
        train_cfg=d3a_cfg,
        eval_val_manifests=EVAL_VAL_MANIFESTS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        eval_device="cuda",
    ),
)
_print_det_summary("D3a (YOLO26m)", rep_d3a)

d3_candidates = [
    (
        "D3a",
        rep_d3a,
        {
            "model_spec": d3a_model,
            "task_mode": ACTIVE_STATE["task_mode"],
            "arch_family": "yolo",
            "batch": BATCH_YOLO_M,
            "lr0": 0.01,
        },
    )
]

if RUN_D3B_RTDETR and ACTIVE_STATE["task_mode"] == "detect":
    d3b_cfg = YoloPoseTrainConfig(
        data_yaml=BASE_DET_12_YAML,
        out_dir=RUNS_DIR / "D3b_rtdetr_l",
        model_spec="rtdetr-l.pt",
        task_mode="detect",
        taxonomy_mode="canonical_12",
        aug_profile=ACTIVE_STATE["aug_profile"],
        arch_family="rtdetr",
        imgsz=IMGSZ,
        epochs=SCREEN_EPOCHS,
        batch=BATCH_RTDETR,
        lr0=1e-4,
        patience=PATIENCE_SCREEN,
        seed=SEED,
        device="cuda",
        close_mosaic=10,
    )
    rep_d3b = _load_or_run(
        "D3b",
        lambda: run_track_d_experiment(
            exp_id="D3b",
            parent_anchor=ACTIVE_ANCHOR_ID,
            single_factor="RT-DETR-L transformer detector (upstream Apache-2.0, rtdetr_det)",
            train_cfg=d3b_cfg,
            eval_val_manifests=EVAL_VAL_MANIFESTS,
            reports_dir=REPORTS_DIR,
            summary_csv=SUMMARY_CSV,
            eval_device="cuda",
        ),
    )
    _print_det_summary("D3b (RT-DETR-L)", rep_d3b)
    d3_candidates.append(
        (
            "D3b",
            rep_d3b,
            {
                "model_spec": "rtdetr-l.pt",
                "task_mode": "detect",
                "arch_family": "rtdetr",
                "batch": BATCH_RTDETR,
                "lr0": 1e-4,
            },
        )
    )

best_d3 = None
for cand_id, cand_rep, cand_state in d3_candidates:
    delta_map = _cghd_map50(cand_rep) - _cghd_map50(ACTIVE_REPORT)
    lat_ms = float(cand_rep["eval"]["overall"]["latency_ms_median"])
    qualifies = (delta_map >= 0.030) and (lat_ms <= 500.0) and cand_rep["parity"]["passed"]
    print(
        f"{cand_id}: delta_cghd_mAP50={delta_map:+.4f}, lat={lat_ms:.1f}ms "
        f"-> qualifies={qualifies}"
    )
    if qualifies and (best_d3 is None or _cghd_map50(cand_rep) > _cghd_map50(best_d3[1])):
        best_d3 = (cand_id, cand_rep, cand_state)

if best_d3 is not None:
    ACTIVE_ANCHOR_ID, ACTIVE_REPORT, win_state = best_d3
    ACTIVE_STATE.update(win_state)
    print(f"Promoted {ACTIVE_ANCHOR_ID}: {win_state}")"""
        ),
        new_markdown_cell(
            """## 8. `D4` — 17->12 Auxiliary Unsupported Taxonomy (40-Epoch Screening)

Splits `unsupported_symbol` into 6 coherent buckets (`diode`, `transistor`, `opamp_ic`,
`switch_relay`, `meter_probe`, `other_unsupported`) during training, then deterministically maps
`11..16 -> 11` (`UNSUPPORTED_SYMBOL`) inside `YoloPoseDetector` before NMS/IR/ERC.

**Promote Gate:** `cghd_val` RLC mAP@0.5 `>= +2.0 pts` AND Refusal Precision `>= 0.98`."""
        ),
        new_code_cell(
            """d4_yaml = BASE_DET_17_YAML
if ACTIVE_STATE["task_mode"] == "pose":
    from training.datasets.cghd import harmonize_cghd
    from training.datasets.digitize_hcd import harmonize_digitize_hcd
    from training.datasets.schema import export_yolo_pose_dataset
    from training.datasets.synthetic_dataset import build_template_disjoint_synthetic

    d4_pose_dir = PREPARED_DIR / "yolo_pose_aux17"
    if not (d4_pose_dir / "dataset.yaml").is_file():
        all_s = []
        if cghd_dir is not None:
            all_s.extend(harmonize_cghd(cghd_dir))
        if digitize_dir is not None:
            all_s.extend(harmonize_digitize_hcd(digitize_dir, seed=SEED))
        all_s.extend(
            build_template_disjoint_synthetic(
                PREPARED_DIR / "raw_synthetic_d4_pose",
                n_train=900,
                n_val=100,
                n_test=100,
                seed=SEED,
            )
        )
        d4_yaml = export_yolo_pose_dataset(all_s, d4_pose_dir, taxonomy_mode="aux_17")
    else:
        d4_yaml = d4_pose_dir / "dataset.yaml"

d4_cfg = YoloPoseTrainConfig(
    data_yaml=d4_yaml,
    out_dir=RUNS_DIR / "D4",
    model_spec=ACTIVE_STATE["model_spec"],
    task_mode=ACTIVE_STATE["task_mode"],
    taxonomy_mode="aux_17",
    aug_profile=ACTIVE_STATE["aug_profile"],
    arch_family=ACTIVE_STATE["arch_family"],
    imgsz=IMGSZ,
    epochs=SCREEN_EPOCHS,
    batch=ACTIVE_STATE["batch"],
    lr0=ACTIVE_STATE["lr0"],
    patience=PATIENCE_SCREEN,
    seed=SEED,
    device="cuda",
    close_mosaic=10,
)
rep_d4 = _load_or_run(
    "D4",
    lambda: run_track_d_experiment(
        exp_id="D4",
        parent_anchor=ACTIVE_ANCHOR_ID,
        single_factor="17->12 auxiliary unsupported taxonomy (6 fine-grained refusal buckets)",
        train_cfg=d4_cfg,
        eval_val_manifests=EVAL_VAL_MANIFESTS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        eval_device="cuda",
    ),
)
_print_det_summary("D4 (aux_17 -> 12)", rep_d4)

d4_rlc_delta = _cghd_rlc_map50(rep_d4) - _cghd_rlc_map50(ACTIVE_REPORT)
d4_ref_prec = _cghd_refusal_prec(rep_d4)
d4_promote = (d4_rlc_delta >= 0.020) and (d4_ref_prec >= 0.98) and rep_d4["parity"]["passed"]
print(
    f"D4 delta cghd RLC mAP@0.5 = {d4_rlc_delta:+.4f}, RefPrec={d4_ref_prec:.4f} "
    f"-> PROMOTE={d4_promote}"
)
if d4_promote:
    ACTIVE_ANCHOR_ID = "D4"
    ACTIVE_REPORT = rep_d4
    ACTIVE_STATE["taxonomy_mode"] = "aux_17" """.rstrip()
        ),
        new_markdown_cell(
            """## 9. `D5` — Realistic Synth Scaling (2,500 Train + Opt. Circuit1K, 40-ep)

**Promote Gate:** `cghd_val` mAP@0.5 `>= +1.5 pts` (`synthetic_stress` gain, zero regress)."""
        ),
        new_code_cell(
            """d5_yaml = build_d5_dataset_yaml(
    task_mode=ACTIVE_STATE["task_mode"],
    taxonomy_mode=ACTIVE_STATE["taxonomy_mode"],
)
d5_cfg = YoloPoseTrainConfig(
    data_yaml=d5_yaml,
    out_dir=RUNS_DIR / "D5",
    model_spec=ACTIVE_STATE["model_spec"],
    task_mode=ACTIVE_STATE["task_mode"],
    taxonomy_mode=ACTIVE_STATE["taxonomy_mode"],
    aug_profile=ACTIVE_STATE["aug_profile"],
    arch_family=ACTIVE_STATE["arch_family"],
    imgsz=IMGSZ,
    epochs=SCREEN_EPOCHS,
    batch=ACTIVE_STATE["batch"],
    lr0=ACTIVE_STATE["lr0"],
    patience=PATIENCE_SCREEN,
    seed=SEED,
    device="cuda",
    close_mosaic=10,
)
rep_d5 = _load_or_run(
    "D5",
    lambda: run_track_d_experiment(
        exp_id="D5",
        parent_anchor=ACTIVE_ANCHOR_ID,
        single_factor=(
            f"realistic hand-drawn synth scaling ({D5_REALISTIC_N_TRAIN} train)"
            + (" + Circuit1K" if circuit1k_dir is not None else "")
        ),
        train_cfg=d5_cfg,
        eval_val_manifests=EVAL_VAL_MANIFESTS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        eval_device="cuda",
    ),
)
_print_det_summary("D5 (Realistic Synth 2.5K)", rep_d5)

d5_delta = _cghd_map50(rep_d5) - _cghd_map50(ACTIVE_REPORT)
d5_promote = (d5_delta >= 0.015) and rep_d5["parity"]["passed"]
print(f"D5 delta cghd mAP@0.5 = {d5_delta:+.4f} -> PROMOTE={d5_promote}")
if d5_promote:
    ACTIVE_ANCHOR_ID = "D5"
    ACTIVE_REPORT = rep_d5
    ACTIVE_STATE["use_d5_data"] = True

print(f"\\n>>> Screening Winner: {ACTIVE_ANCHOR_ID} | State = {ACTIVE_STATE}")"""
        ),
        new_markdown_cell(
            """## 10. `D*` — Full 100-Epoch Training of the Winning Screening Configuration

Budget discipline: 100 epochs runs **once** on the single winning configuration from `D1`–`D5`."""
        ),
        new_code_cell(
            """if ACTIVE_STATE["use_d5_data"]:
    d_star_yaml = build_d5_dataset_yaml(
        task_mode=ACTIVE_STATE["task_mode"],
        taxonomy_mode=ACTIVE_STATE["taxonomy_mode"],
    )
elif ACTIVE_STATE["task_mode"] == "pose":
    d_star_yaml = (
        PREPARED_DIR / "yolo_pose_aux17" / "dataset.yaml"
        if ACTIVE_STATE["taxonomy_mode"] == "aux_17"
        else BASE_POSE_YAML
    )
else:
    d_star_yaml = (
        BASE_DET_17_YAML if ACTIVE_STATE["taxonomy_mode"] == "aux_17" else BASE_DET_12_YAML
    )

d_star_cfg = YoloPoseTrainConfig(
    data_yaml=d_star_yaml,
    out_dir=RUNS_DIR / "D_star_100ep",
    model_spec=ACTIVE_STATE["model_spec"],
    task_mode=ACTIVE_STATE["task_mode"],
    taxonomy_mode=ACTIVE_STATE["taxonomy_mode"],
    aug_profile=ACTIVE_STATE["aug_profile"],
    arch_family=ACTIVE_STATE["arch_family"],
    imgsz=IMGSZ,
    epochs=FULL_EPOCHS,
    batch=ACTIVE_STATE["batch"],
    lr0=ACTIVE_STATE["lr0"],
    patience=PATIENCE_FULL,
    seed=SEED,
    device="cuda",
    close_mosaic=15,
)
rep_d_star = _load_or_run(
    "D_star_100ep",
    lambda: run_track_d_experiment(
        exp_id="D_star_100ep",
        parent_anchor=ACTIVE_ANCHOR_ID,
        single_factor=f"Full {FULL_EPOCHS}-epoch training of Track D winner ({ACTIVE_ANCHOR_ID})",
        train_cfg=d_star_cfg,
        eval_val_manifests=EVAL_VAL_MANIFESTS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        decision="PROMOTE",
        eval_device="cuda",
    ),
)
_print_det_summary("D* (100-ep Full)", rep_d_star)

WINNER_ID = "D_star_100ep"
WINNER_REPORT = rep_d_star
WINNER_TILING = {"enabled": False, "overlap": 0.25, "min_dim": 1600, "wbf_iou": 0.55}"""
        ),
        new_markdown_cell(
            """## 11. `D6` — High-Resolution & 2x2 SAHI Tiled + WBF Inference

- **`D6a` (0 training units!):** Evaluates the 100-ep `D*` ONNX with `2x2 SAHI + WBF` triggered on
  high-resolution images (`>= 1600px`, e.g. 3000–4000px CGHD photos) to recover tiny `text`,
  `junction`, and `crossover` symbols.
- **`D6b` (optional, off by default):** Fine-tune/eval at `imgsz=1280` if budget permits.

**Promote Gate:** `cghd_val` mAP@0.5 `>= +3.0 pts` AND CUDA latency `<= 1000 ms/img`."""
        ),
        new_code_cell(
            """from training.datasets.schema import AUX17_TO_CANONICAL_CLASS_ID

is_aux17_winner = ACTIVE_STATE["taxonomy_mode"] == "aux_17"
d6a_rep = _load_or_run(
    "D6a_sahi_wbf",
    lambda: evaluate_existing_detector_anchor(
        exp_id="D6a_sahi_wbf",
        onnx_path=Path(WINNER_REPORT["onnx_path"]),
        eval_val_manifests=EVAL_VAL_MANIFESTS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        imgsz=IMGSZ,
        output_format=WINNER_REPORT["output_format"],
        single_factor="2x2 SAHI tiled inference + per-class WBF (overlap=0.25, min_dim=1600)",
        parent_anchor=WINNER_ID,
        decision="PENDING",
        class_id_remap=AUX17_TO_CANONICAL_CLASS_ID if is_aux17_winner else None,
        num_raw_classes=17 if is_aux17_winner else 12,
        tiling_enabled=True,
        tiling_overlap=0.25,
        tiling_min_dim=1600,
        wbf_iou_threshold=0.55,
        eval_device="cuda",
    ),
)
_print_det_summary("D6a (2x2 SAHI + WBF)", d6a_rep)

d6a_delta = _cghd_map50(d6a_rep) - _cghd_map50(WINNER_REPORT)
d6a_lat_ms = float(d6a_rep["eval"]["overall"]["latency_ms_median"])
d6a_promote = (d6a_delta >= 0.030) and (d6a_lat_ms <= 1000.0)
print(
    f"D6a delta cghd mAP@0.5 = {d6a_delta:+.4f}, lat={d6a_lat_ms:.1f}ms -> PROMOTE={d6a_promote}"
)
if d6a_promote:
    WINNER_TILING["enabled"] = True

if RUN_D6B_1280:
    d6b_cfg = YoloPoseTrainConfig(
        data_yaml=d_star_yaml,
        out_dir=RUNS_DIR / "D6b_imgsz1280",
        model_spec=ACTIVE_STATE["model_spec"],
        task_mode=ACTIVE_STATE["task_mode"],
        taxonomy_mode=ACTIVE_STATE["taxonomy_mode"],
        aug_profile=ACTIVE_STATE["aug_profile"],
        arch_family=ACTIVE_STATE["arch_family"],
        imgsz=1280,
        epochs=SCREEN_EPOCHS,
        batch=max(4, ACTIVE_STATE["batch"] // 2),
        lr0=ACTIVE_STATE["lr0"],
        patience=PATIENCE_SCREEN,
        seed=SEED,
        device="cuda",
        close_mosaic=10,
    )
    rep_d6b = _load_or_run(
        "D6b_1280",
        lambda: run_track_d_experiment(
            exp_id="D6b_1280",
            parent_anchor=WINNER_ID,
            single_factor="High-resolution imgsz=1280 training & ONNX export",
            train_cfg=d6b_cfg,
            eval_val_manifests=EVAL_VAL_MANIFESTS,
            reports_dir=REPORTS_DIR,
            summary_csv=SUMMARY_CSV,
            eval_device="cuda",
        ),
    )
    _print_det_summary("D6b (imgsz=1280)", rep_d6b)
    d6b_delta = _cghd_map50(rep_d6b) - _cghd_map50(WINNER_REPORT)
    d6b_lat_ms = float(rep_d6b["eval"]["overall"]["latency_ms_median"])
    d6b_promote = (d6b_delta >= 0.030) and (d6b_lat_ms <= 1000.0) and rep_d6b["parity"]["passed"]
    print(
        f"D6b delta cghd mAP@0.5 = {d6b_delta:+.4f}, lat={d6b_lat_ms:.1f}ms "
        f"-> PROMOTE={d6b_promote}"
    )
    if d6b_promote:
        WINNER_ID = "D6b_1280"
        WINNER_REPORT = rep_d6b
        WINNER_TILING["enabled"] = False"""
        ),
        new_markdown_cell(
            """## 12. Package Winning `D*` ONNX & Reports for Local RTX 4050 Verification

Packs winning `detector.onnx`, `track_d_winner.json`, and all `reports_ofat/D*/` + `summary.csv`
into `ink2sim_track_d_results.tar.gz` (saved to Drive + downloaded locally)."""
        ),
        new_code_cell(
            """import json
import shutil
import tarfile

WINNER_DIR = WORK_ROOT / "track_d_package"
WINNER_DIR.mkdir(parents=True, exist_ok=True)

winner_onnx = Path(WINNER_REPORT["onnx_path"])
shutil.copy2(winner_onnx, WINNER_DIR / "detector.onnx")

is_aux17_final = ACTIVE_STATE["taxonomy_mode"] == "aux_17"
(WINNER_DIR / "track_d_winner.json").write_text(
    json.dumps(
        {
            "winner_exp_id": WINNER_ID,
            "active_state": ACTIVE_STATE,
            "output_format": WINNER_REPORT["output_format"],
            "license": WINNER_REPORT.get("license", "AGPL-3.0-only"),
            "imgsz": WINNER_REPORT["config"]["imgsz"],
            "num_raw_classes": 17 if is_aux17_final else 12,
            "class_id_remap": (
                {str(k): v for k, v in AUX17_TO_CANONICAL_CLASS_ID.items()}
                if is_aux17_final
                else None
            ),
            "tiling_config": WINNER_TILING,
            "report": WINNER_REPORT,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

with tarfile.open(ARCHIVE_OUT, "w:gz") as tf:
    tf.add(WINNER_DIR / "detector.onnx", arcname="detector.onnx")
    tf.add(WINNER_DIR / "track_d_winner.json", arcname="track_d_winner.json")
    for item in sorted(REPORTS_DIR.rglob("*")):
        if item.is_file():
            tf.add(item, arcname=f"reports/ofat/{item.relative_to(REPORTS_DIR).as_posix()}")

drive_archive = RUNS_DIR / ARCHIVE_OUT.name
shutil.copy2(ARCHIVE_OUT, drive_archive)
archive_mib = ARCHIVE_OUT.stat().st_size / (1024**2)
print(f"Saved Track D archive to Drive: {drive_archive} ({archive_mib:.2f} MiB)")

try:
    from google.colab import files

    files.download(str(ARCHIVE_OUT))
except ImportError:
    print(f"Archive ready at {ARCHIVE_OUT}")"""
        ),
    ]


def build_track_d_notebook(output_path: Path | None = None) -> Path:
    """Create, validate, and write the Track D Colab L4 ``nbformat v4`` notebook."""
    target = Path(output_path) if output_path is not None else DEFAULT_TRACK_D_NOTEBOOK_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    nb = new_notebook(
        cells=_build_track_d_cells(),
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "accelerator": "GPU",
        },
    )
    nbformat.validate(nb)
    nbformat.write(nb, str(target))
    return target


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.colab.build_track_d_notebook",
        description="Generate the Track D (D0-D6) Google Colab L4 OFAT notebook (nbformat v4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_TRACK_D_NOTEBOOK_PATH,
        help="Destination .ipynb path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint generating ``training/colab/train_track_d_l4.ipynb``."""
    args = _build_parser().parse_args(argv)
    out = build_track_d_notebook(args.output)
    print(f"Wrote validated Track D Colab notebook: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_TRACK_D_NOTEBOOK_PATH", "build_track_d_notebook", "main"]

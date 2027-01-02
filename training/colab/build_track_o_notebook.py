"""Reproducible nbformat-v4 generator for the ink2sim Track O (OCR OFAT) Colab L4 notebook."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

DEFAULT_TRACK_O_NOTEBOOK_PATH = Path(__file__).resolve().parent / "train_track_o_l4.ipynb"


def _build_track_o_cells() -> list[NotebookNode]:
    return [
        new_markdown_cell(
            """# `ink2sim` Track O — OCR Model Training OFAT (`O0` -> `O5`, Colab L4)

Strict One-Factor-at-a-Time (OFAT) experiment ladder for engineering OCR (`32x128`, 74-char
charset, **Apache-2.0** `baudm/parseq`), targeting:
- `cghd_val` CER: `~50%` -> **`< 12%`**
- `digitize_val` CER: `~13.6%` -> **`< 5%`**
- Fix Epoch-3 overfitting via pretrained STR weights + differential LR + linear warmup
- ONNX opset-17 FP32 parity **`<= 1e-4`** on every run
- **Validation-Only Selection:** zero touches to `test` splits during OFAT!

**Budget target:** ~12–15 / 100 Colab L4 compute units (~2–2.5 hours total)."""
        ),
        new_markdown_cell(
            """## 1. GPU Check, Repository Setup & Dependencies"""
        ),
        new_code_cell(
            """import os
import subprocess
from pathlib import Path

REPO_URL = os.environ.get("INK2SIM_REPO_URL", "https://github.com/yosh-enki/ink2sim.git")
REPO_BRANCH = os.environ.get("INK2SIM_REPO_BRANCH", "feat/ofat-track-o")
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

print(f"Working dir: {Path.cwd()}")
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU detected. Select Colab L4 GPU runtime.")
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GiB)")
print(f"ONNX Runtime: {ort.__version__} | Providers: {ort.get_available_providers()}")"""
        ),
        new_markdown_cell(
            """## 2. Mount Google Drive & Configure Paths / Hyperparameters

Checkpoints and OFAT reports are persisted directly to Google Drive under
`MyDrive/ink2sim/track_o_runs/` so a Colab disconnect never wastes compute units."""
        ),
        new_code_cell(
            """from pathlib import Path

try:
    from google.colab import drive

    drive.mount("/content/drive")
except ImportError:
    print("Not running inside Colab; skipping drive.mount().")

DRIVE_ROOT = Path("/content/drive/MyDrive/ink2sim")
RAW_CGHD_DIR = DRIVE_ROOT / "datasets_raw" / "cghd"
RAW_DIGITIZE_DIR = DRIVE_ROOT / "datasets_raw" / "digitize_hcd"
RAW_CIRCUIT1K_DIR = DRIVE_ROOT / "datasets_raw" / "circuit1k"

# Optional: existing m2-l4-v2 parseq_ocr.onnx on Drive to score frozen O0 in ~5s (0 training cost).
FROZEN_O0_ONNX = DRIVE_ROOT / "models_m2_l4_v2" / "parseq_ocr.onnx"

WORK_ROOT = Path("/content/ink2sim_track_o")
PREPARED_DIR = WORK_ROOT / "prepared_base"
SYNTH_OCR_10K_DIR = WORK_ROOT / "synth_ocr_10k"
CIRCUIT1K_OCR_DIR = WORK_ROOT / "circuit1k_ocr"
RUNS_DIR = DRIVE_ROOT / "track_o_runs"
REPORTS_DIR = RUNS_DIR / "reports_ofat"
SUMMARY_CSV = REPORTS_DIR / "summary.csv"
ARCHIVE_OUT = WORK_ROOT / "ink2sim_track_o_results.tar.gz"

SEED = 42
EPOCHS = 30
BATCH_SIZE = 128
LR = 5e-4
ENCODER_LR_SCALE = 0.1
WARMUP_EPOCHS = 2
WEIGHT_DECAY = 1e-2
STR_PRESET = "parseq"  # Official baudm/parseq (ViT-Small, 384d, Apache-2.0)

cghd_dir = RAW_CGHD_DIR if RAW_CGHD_DIR.is_dir() else None
digitize_dir = RAW_DIGITIZE_DIR if RAW_DIGITIZE_DIR.is_dir() else None
circuit1k_dir = RAW_CIRCUIT1K_DIR if RAW_CIRCUIT1K_DIR.is_dir() else None

print(f"CGHD:         {cghd_dir}")
print(f"Digitize-HCD: {digitize_dir}")
print(f"Circuit1K:    {circuit1k_dir}")
print(f"Frozen O0:    {FROZEN_O0_ONNX if FROZEN_O0_ONNX.is_file() else 'will train O0'}")"""
        ),
        new_markdown_cell(
            """## 3. Prepare Drafter-Disjoint Base OCR Dataset (`O0`–`O4`) + `O5` Extra Train Data

- **Base dataset (`O0`–`O4`):** CGHD + Digitize-HCD + Synthetic 900 (exact drafter-disjoint splits).
- **Stress validation crops:** Optional `syn_stress_val` crops from hard-camera synthetic circuits.
- **`O5` train-only extras:** Circuit1K train crops (if present) + **10,000 handwritten-font
  synthetic engineering text crops** (never added to `val`)."""
        ),
        new_code_cell(
            """import json

from training.datasets.prepare_all import prepare_all
from training.datasets.stress_benchmark import build_stress_val_benchmark
from training.datasets.synthetic_ocr_crops import (
    extract_circuit1k_ocr_train_jsonl,
    generate_synthetic_ocr_crops,
)
from training.eval.ofat_ocr import export_eval_manifest_ocr_crops

if not (PREPARED_DIR / "parseq_ocr" / "labels" / "val.jsonl").is_file():
    ds_summary = prepare_all(
        PREPARED_DIR,
        cghd_dir=cghd_dir,
        digitize_dir=digitize_dir,
        circuit1k_dir=None,  # Keep Circuit1K strictly isolated for O5 OFAT step!
        synthetic_train=900,
        synthetic_val=100,
        synthetic_test=100,
        seed=SEED,
        degraded_ratio=0.7,
        export_port_crops=False,
    )
    print(json.dumps(ds_summary["datasets"], indent=2))
else:
    print(f"Reusing prepared base dataset at {PREPARED_DIR}")

BASE_OCR_DIR = PREPARED_DIR / "parseq_ocr"
VAL_JSONL = BASE_OCR_DIR / "labels" / "val.jsonl"

# Build hard-camera synthetic stress val crops (syn_stress_val) so all 4 val splits are tracked!
STRESS_VAL_OCR_DIR = WORK_ROOT / "parseq_ocr_stress_val"
STRESS_VAL_JSONL = STRESS_VAL_OCR_DIR / "labels" / "val.jsonl"
if not STRESS_VAL_JSONL.is_file():
    stress_manifest = build_stress_val_benchmark(
        out_dir=WORK_ROOT / "synthetic_stress_val",
        manifest_path=WORK_ROOT / "eval_manifests" / "val_stress.json",
        n_samples=100,
        seed=SEED,
    )
    STRESS_VAL_JSONL = export_eval_manifest_ocr_crops(
        stress_manifest,
        STRESS_VAL_OCR_DIR,
        dataset_name="synthetic_stress",
    )
EVAL_VAL_JSONLS = (VAL_JSONL, STRESS_VAL_JSONL)

# Prepare O5 train-only synthetic handwritten-font crops (10,000)
if not (SYNTH_OCR_10K_DIR / "labels" / "train.jsonl").is_file():
    synth_summary = generate_synthetic_ocr_crops(
        SYNTH_OCR_10K_DIR,
        n_samples=10_000,
        seed=SEED,
    )
    print("Generated O5 synthetic OCR crops:", json.dumps(synth_summary, indent=2))
SYNTH_10K_TRAIN_JSONL = SYNTH_OCR_10K_DIR / "labels" / "train.jsonl"

O5_EXTRA_TRAIN_JSONLS = [SYNTH_10K_TRAIN_JSONL]
if circuit1k_dir is not None:
    c1k_train = extract_circuit1k_ocr_train_jsonl(circuit1k_dir, CIRCUIT1K_OCR_DIR, seed=SEED)
    if c1k_train is not None:
        O5_EXTRA_TRAIN_JSONLS.append(c1k_train)
        print(f"Added Circuit1K train OCR JSONL: {c1k_train}")
print("O5 extra train JSONLs:", [str(p) for p in O5_EXTRA_TRAIN_JSONLS])"""
        ),
        new_markdown_cell(
            """## 4. `O0` — Frozen Anchor Evaluation

Evaluates the frozen `m2-l4-v2` `parseq_ocr.onnx` on drafter-disjoint `cghd_val`,
`digitize_hcd_val`, and `synthetic_degraded_val` (or trains `O0` from scratch if not mounted)."""
        ),
        new_code_cell(
            """import json

from training.eval.ofat_ocr import evaluate_existing_ocr_anchor, run_track_o_experiment
from training.models.parseq_ocr import ParseqTrainConfig


def _print_report_summary(tag: str, report: dict) -> None:
    g = report["eval_greedy"]
    b = report["eval_grammar_beam"]
    print(f"\\n=== {tag} ({report['single_factor_changed']}) ===")
    print(
        f"  Overall Greedy CER={g['overall']['cer']:.4f} WER={g['overall']['wer']:.4f} | "
        f"Beam CER={b['overall']['cer']:.4f} WER={b['overall']['wer']:.4f} | "
        f"Lat={g['latency_ms_per_10_crops']:.2f} ms/10crops"
    )
    for ds_name, stats in g["per_dataset"].items():
        short_s = f"{stats['short_cer']:.4f}" if stats["short_cer"] is not None else "n/a"
        print(
            f"  [{ds_name:18s}] n={stats['count']:4d} "
            f"CER={stats['cer']:.4f} WER={stats['wer']:.4f} short(<=3)CER={short_s}"
        )


if FROZEN_O0_ONNX.is_file():
    rep_o0 = evaluate_existing_ocr_anchor(
        exp_id="O0",
        onnx_path=FROZEN_O0_ONNX,
        eval_val_jsonls=EVAL_VAL_JSONLS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        crop_pad_mode="stretch",
        eval_device="cuda",
    )
else:
    o0_cfg = ParseqTrainConfig(
        data_dir=BASE_OCR_DIR,
        out_dir=RUNS_DIR / "O0",
        encoder_name="vit_tiny_patch16_224",
        pretrained_encoder=True,
        str_preset="none",
        crop_pad_mode="stretch",
        aug_profile="basic",
        refine_iters=0,
        epochs=EPOCHS,
        batch_size=64,
        lr=LR,
        seed=SEED,
        device="cuda",
    )
    rep_o0 = run_track_o_experiment(
        exp_id="O0",
        parent_anchor="E0",
        single_factor="Frozen O0 baseline (ImageNet vit_tiny, stretch, basic aug, 1-pass NAR)",
        train_cfg=o0_cfg,
        eval_val_jsonls=EVAL_VAL_JSONLS,
        reports_dir=REPORTS_DIR,
        summary_csv=SUMMARY_CSV,
        decision="ANCHOR",
        eval_device="cuda",
    )

_print_report_summary("O0", rep_o0)

# Active greedy-promoted configuration state across O1 -> O5
ACTIVE_ANCHOR_ID = "O0"
ACTIVE_REPORT = rep_o0
ACTIVE_STATE = {
    "str_preset": "none",
    "crop_pad_mode": "stretch",
    "aug_profile": "basic",
    "refine_iters": 0,
    "extra_train_jsonls": (),
}"""
        ),
        new_markdown_cell(
            """## 5. `O1` — Pretrained Scene-Text Backbone (`baudm/parseq`, Apache-2.0)

**Promote Gate:** `cghd_val` CER `-15 pts` AND `digitize_val` CER `-4 pts`;
ONNX FP32 parity `<= 1e-4`."""
        ),
        new_code_cell(
            """o1_cfg = ParseqTrainConfig(
    data_dir=BASE_OCR_DIR,
    out_dir=RUNS_DIR / "O1",
    str_preset=STR_PRESET,
    load_pretrained_str=True,
    crop_pad_mode=ACTIVE_STATE["crop_pad_mode"],
    aug_profile=ACTIVE_STATE["aug_profile"],
    refine_iters=ACTIVE_STATE["refine_iters"],
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LR,
    encoder_lr_scale=ENCODER_LR_SCALE,
    warmup_epochs=WARMUP_EPOCHS,
    weight_decay=WEIGHT_DECAY,
    select_best_by="val_cer",
    seed=SEED,
    device="cuda",
)
rep_o1 = run_track_o_experiment(
    exp_id="O1",
    parent_anchor=ACTIVE_ANCHOR_ID,
    single_factor=f"baudm/{STR_PRESET} pretrained STR + diff LR ({ENCODER_LR_SCALE}x) + warmup",
    train_cfg=o1_cfg,
    eval_val_jsonls=EVAL_VAL_JSONLS,
    reports_dir=REPORTS_DIR,
    summary_csv=SUMMARY_CSV,
    eval_device="cuda",
)
_print_report_summary("O1", rep_o1)

o0_ds = ACTIVE_REPORT["eval_greedy"]["per_dataset"]
o1_ds = rep_o1["eval_greedy"]["per_dataset"]
d_cghd = o1_ds.get("cghd", {}).get("cer", 0.0) - o0_ds.get("cghd", {}).get("cer", 0.0)
d_dig = (
    o1_ds.get("digitize_hcd", {}).get("cer", 0.0)
    - o0_ds.get("digitize_hcd", {}).get("cer", 0.0)
)
o1_promote = (d_cghd <= -0.15) and (d_dig <= -0.04) and rep_o1["parity"]["passed"]
print(f"O1 delta: cghd_cer={d_cghd:+.4f}, digitize_cer={d_dig:+.4f} -> PROMOTE={o1_promote}")
if o1_promote:
    ACTIVE_ANCHOR_ID = "O1"
    ACTIVE_REPORT = rep_o1
    ACTIVE_STATE["str_preset"] = STR_PRESET"""
        ),
        new_markdown_cell(
            """## 6. `O2` — Aspect-Ratio-Preserving Pad (`32x128`, Paper-Color Right/Center Pad)

**Promote Gate:** `cghd_val` / `digitize_val` CER `-1.5 pts`
(especially short labels `<= 3` chars)."""
        ),
        new_code_cell(
            """o2_cfg = ParseqTrainConfig(
    data_dir=BASE_OCR_DIR,
    out_dir=RUNS_DIR / "O2",
    str_preset=ACTIVE_STATE["str_preset"],
    load_pretrained_str=True,
    crop_pad_mode="aspect_pad",
    aug_profile=ACTIVE_STATE["aug_profile"],
    refine_iters=ACTIVE_STATE["refine_iters"],
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LR,
    encoder_lr_scale=ENCODER_LR_SCALE if ACTIVE_STATE["str_preset"] != "none" else 1.0,
    warmup_epochs=WARMUP_EPOCHS if ACTIVE_STATE["str_preset"] != "none" else 0,
    weight_decay=WEIGHT_DECAY,
    select_best_by="val_cer",
    seed=SEED,
    device="cuda",
)
rep_o2 = run_track_o_experiment(
    exp_id="O2",
    parent_anchor=ACTIVE_ANCHOR_ID,
    single_factor="aspect_pad (scale-to-height 32 + paper-color pad to 128)",
    train_cfg=o2_cfg,
    eval_val_jsonls=EVAL_VAL_JSONLS,
    reports_dir=REPORTS_DIR,
    summary_csv=SUMMARY_CSV,
    eval_device="cuda",
)
_print_report_summary("O2", rep_o2)

prev_ds = ACTIVE_REPORT["eval_greedy"]["per_dataset"]
o2_ds = rep_o2["eval_greedy"]["per_dataset"]
d_cghd = o2_ds.get("cghd", {}).get("cer", 0.0) - prev_ds.get("cghd", {}).get("cer", 0.0)
d_dig = (
    o2_ds.get("digitize_hcd", {}).get("cer", 0.0)
    - prev_ds.get("digitize_hcd", {}).get("cer", 0.0)
)
o2_promote = ((d_cghd <= -0.015) or (d_dig <= -0.015)) and rep_o2["parity"]["passed"]
print(f"O2 delta: cghd_cer={d_cghd:+.4f}, digitize_cer={d_dig:+.4f} -> PROMOTE={o2_promote}")
if o2_promote:
    ACTIVE_ANCHOR_ID = "O2"
    ACTIVE_REPORT = rep_o2
    ACTIVE_STATE["crop_pad_mode"] = "aspect_pad" """.rstrip()
        ),
        new_markdown_cell(
            """## 7. `O3` — Handwritten & Camera Crop Augmentation (`handwritten_camera`)

Adds rotation (`±8°`), perspective tilt, elastic stroke warp, faint ink, notebook grid overlay,
and bbox crop jitter (`±12%`) with zero flips.

**Promote Gate:** `cghd_val` CER `-3.0 pts`."""
        ),
        new_code_cell(
            """o3_cfg = ParseqTrainConfig(
    data_dir=BASE_OCR_DIR,
    out_dir=RUNS_DIR / "O3",
    str_preset=ACTIVE_STATE["str_preset"],
    load_pretrained_str=True,
    crop_pad_mode=ACTIVE_STATE["crop_pad_mode"],
    aug_profile="handwritten_camera",
    refine_iters=ACTIVE_STATE["refine_iters"],
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LR,
    encoder_lr_scale=ENCODER_LR_SCALE if ACTIVE_STATE["str_preset"] != "none" else 1.0,
    warmup_epochs=WARMUP_EPOCHS if ACTIVE_STATE["str_preset"] != "none" else 0,
    weight_decay=WEIGHT_DECAY,
    select_best_by="val_cer",
    seed=SEED,
    device="cuda",
)
rep_o3 = run_track_o_experiment(
    exp_id="O3",
    parent_anchor=ACTIVE_ANCHOR_ID,
    single_factor="handwritten_camera aug (rot ±8, persp, elastic, faint ink, grid, jitter ±12%)",
    train_cfg=o3_cfg,
    eval_val_jsonls=EVAL_VAL_JSONLS,
    reports_dir=REPORTS_DIR,
    summary_csv=SUMMARY_CSV,
    eval_device="cuda",
)
_print_report_summary("O3", rep_o3)

prev_ds = ACTIVE_REPORT["eval_greedy"]["per_dataset"]
o3_ds = rep_o3["eval_greedy"]["per_dataset"]
d_cghd = o3_ds.get("cghd", {}).get("cer", 0.0) - prev_ds.get("cghd", {}).get("cer", 0.0)
o3_promote = (d_cghd <= -0.030) and rep_o3["parity"]["passed"]
print(f"O3 delta: cghd_cer={d_cghd:+.4f} -> PROMOTE={o3_promote}")
if o3_promote:
    ACTIVE_ANCHOR_ID = "O3"
    ACTIVE_REPORT = rep_o3
    ACTIVE_STATE["aug_profile"] = "handwritten_camera" """.rstrip()
        ),
        new_markdown_cell(
            """## 8. `O4` — Static 2-Pass NAR -> 1-Step Cloze Refinement in ONNX

**Promote Gate:** `cghd_val` & `digitize_val` WER `-2.0 pts`
AND ONNX latency delta `< +15 ms/img`."""
        ),
        new_code_cell(
            """o4_cfg = ParseqTrainConfig(
    data_dir=BASE_OCR_DIR,
    out_dir=RUNS_DIR / "O4",
    str_preset=ACTIVE_STATE["str_preset"],
    load_pretrained_str=True,
    crop_pad_mode=ACTIVE_STATE["crop_pad_mode"],
    aug_profile=ACTIVE_STATE["aug_profile"],
    refine_iters=1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LR,
    encoder_lr_scale=ENCODER_LR_SCALE if ACTIVE_STATE["str_preset"] != "none" else 1.0,
    warmup_epochs=WARMUP_EPOCHS if ACTIVE_STATE["str_preset"] != "none" else 0,
    weight_decay=WEIGHT_DECAY,
    select_best_by="val_cer",
    seed=SEED,
    device="cuda",
)
rep_o4 = run_track_o_experiment(
    exp_id="O4",
    parent_anchor=ACTIVE_ANCHOR_ID,
    single_factor="static 2-pass NAR -> 1-step Cloze Refinement in ONNX (refine_iters=1)",
    train_cfg=o4_cfg,
    eval_val_jsonls=EVAL_VAL_JSONLS,
    reports_dir=REPORTS_DIR,
    summary_csv=SUMMARY_CSV,
    eval_device="cuda",
)
_print_report_summary("O4", rep_o4)

prev_g = ACTIVE_REPORT["eval_greedy"]
o4_g = rep_o4["eval_greedy"]
prev_pd = prev_g["per_dataset"]
o4_pd = o4_g["per_dataset"]
d_cghd_wer = o4_pd.get("cghd", {}).get("wer", 0.0) - prev_pd.get("cghd", {}).get("wer", 0.0)
d_dig_wer = (
    o4_pd.get("digitize_hcd", {}).get("wer", 0.0)
    - prev_pd.get("digitize_hcd", {}).get("wer", 0.0)
)
d_lat_ms = o4_g["latency_ms_per_10_crops"] - prev_g["latency_ms_per_10_crops"]
o4_promote = (
    (d_cghd_wer <= -0.020 or d_dig_wer <= -0.020)
    and (d_lat_ms < 15.0)
    and rep_o4["parity"]["passed"]
)
print(
    f"O4 delta: cghd_wer={d_cghd_wer:+.4f}, dig_wer={d_dig_wer:+.4f}, "
    f"lat={d_lat_ms:+.2f} ms/10crops -> PROMOTE={o4_promote}"
)
if o4_promote:
    ACTIVE_ANCHOR_ID = "O4"
    ACTIVE_REPORT = rep_o4
    ACTIVE_STATE["refine_iters"] = 1"""
        ),
        new_markdown_cell(
            """## 9. `O5` — OCR Data Scaling (+Circuit1K + 10K Handwritten-Font Synth)

**Promote Gate:** Real splits (`cghd_val`, `digitize_val`) CER `-1.0 pt` each
AND zero regression on synthetic."""
        ),
        new_code_cell(
            """o5_cfg = ParseqTrainConfig(
    data_dir=BASE_OCR_DIR,
    out_dir=RUNS_DIR / "O5",
    str_preset=ACTIVE_STATE["str_preset"],
    load_pretrained_str=True,
    crop_pad_mode=ACTIVE_STATE["crop_pad_mode"],
    aug_profile=ACTIVE_STATE["aug_profile"],
    refine_iters=ACTIVE_STATE["refine_iters"],
    extra_train_jsonls=tuple(O5_EXTRA_TRAIN_JSONLS),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LR,
    encoder_lr_scale=ENCODER_LR_SCALE if ACTIVE_STATE["str_preset"] != "none" else 1.0,
    warmup_epochs=WARMUP_EPOCHS if ACTIVE_STATE["str_preset"] != "none" else 0,
    weight_decay=WEIGHT_DECAY,
    select_best_by="val_cer",
    seed=SEED,
    device="cuda",
)
rep_o5 = run_track_o_experiment(
    exp_id="O5",
    parent_anchor=ACTIVE_ANCHOR_ID,
    single_factor="+Circuit1K train crops + 10K handwritten-font synthetic engineering crops",
    train_cfg=o5_cfg,
    eval_val_jsonls=EVAL_VAL_JSONLS,
    reports_dir=REPORTS_DIR,
    summary_csv=SUMMARY_CSV,
    eval_device="cuda",
)
_print_report_summary("O5", rep_o5)

prev_ds = ACTIVE_REPORT["eval_greedy"]["per_dataset"]
o5_ds = rep_o5["eval_greedy"]["per_dataset"]
d_cghd = o5_ds.get("cghd", {}).get("cer", 0.0) - prev_ds.get("cghd", {}).get("cer", 0.0)
d_dig = (
    o5_ds.get("digitize_hcd", {}).get("cer", 0.0)
    - prev_ds.get("digitize_hcd", {}).get("cer", 0.0)
)
d_syn = (
    o5_ds.get("synthetic_degraded", {}).get("cer", 0.0)
    - prev_ds.get("synthetic_degraded", {}).get("cer", 0.0)
)
o5_promote = (
    (d_cghd <= -0.010)
    and (d_dig <= -0.010)
    and (d_syn <= 0.005)
    and rep_o5["parity"]["passed"]
)
print(
    f"O5 delta: cghd_cer={d_cghd:+.4f}, dig_cer={d_dig:+.4f}, syn_cer={d_syn:+.4f} "
    f"-> PROMOTE={o5_promote}"
)
if o5_promote:
    ACTIVE_ANCHOR_ID = "O5"
    ACTIVE_REPORT = rep_o5
    ACTIVE_STATE["extra_train_jsonls"] = tuple(str(p) for p in O5_EXTRA_TRAIN_JSONLS)

print(f"\\n>>> Winning Track O Anchor O* = {ACTIVE_ANCHOR_ID} | State = {ACTIVE_STATE}")"""
        ),
        new_markdown_cell(
            """## 10. Package Winning `O*` ONNX & Reports for RTX 4050 Verification

Packs winning `parseq_ocr.onnx`, `track_o_winner.json`, and `reports_ofat/O0..O5/` + `summary.csv`
into `ink2sim_track_o_results.tar.gz` (saved to Drive + downloaded locally)."""
        ),
        new_code_cell(
            """import json
import shutil
import tarfile

WINNER_DIR = WORK_ROOT / "track_o_package"
WINNER_DIR.mkdir(parents=True, exist_ok=True)

winner_onnx = Path(ACTIVE_REPORT["onnx_path"])
shutil.copy2(winner_onnx, WINNER_DIR / "parseq_ocr.onnx")
serialized_state = {
    k: (list(v) if isinstance(v, tuple) else v) for k, v in ACTIVE_STATE.items()
}
(WINNER_DIR / "track_o_winner.json").write_text(
    json.dumps(
        {
            "winner_exp_id": ACTIVE_ANCHOR_ID,
            "active_state": serialized_state,
            "crop_pad_mode": ACTIVE_STATE["crop_pad_mode"],
            "refine_iters": ACTIVE_STATE["refine_iters"],
            "str_preset": ACTIVE_STATE["str_preset"],
            "report": ACTIVE_REPORT,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

with tarfile.open(ARCHIVE_OUT, "w:gz") as tf:
    tf.add(WINNER_DIR / "parseq_ocr.onnx", arcname="parseq_ocr.onnx")
    tf.add(WINNER_DIR / "track_o_winner.json", arcname="track_o_winner.json")
    for item in sorted(REPORTS_DIR.rglob("*")):
        if item.is_file():
            tf.add(item, arcname=f"reports/ofat/{item.relative_to(REPORTS_DIR).as_posix()}")

drive_archive = RUNS_DIR / ARCHIVE_OUT.name
shutil.copy2(ARCHIVE_OUT, drive_archive)
archive_mib = ARCHIVE_OUT.stat().st_size / (1024**2)
print(f"Saved Track O archive to Drive: {drive_archive} ({archive_mib:.2f} MiB)")

try:
    from google.colab import files

    files.download(str(ARCHIVE_OUT))
except ImportError:
    print(f"Archive ready at {ARCHIVE_OUT}")"""
        ),
    ]


def build_track_o_notebook(output_path: Path | None = None) -> Path:
    """Create, validate, and write the Track O Colab L4 ``nbformat v4`` notebook."""
    target = Path(output_path) if output_path is not None else DEFAULT_TRACK_O_NOTEBOOK_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    nb = new_notebook(
        cells=_build_track_o_cells(),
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
        prog="python -m training.colab.build_track_o_notebook",
        description="Generate the Track O (O0-O5) Google Colab L4 OFAT notebook (nbformat v4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_TRACK_O_NOTEBOOK_PATH,
        help="Destination .ipynb path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint generating ``training/colab/train_track_o_l4.ipynb``."""
    args = _build_parser().parse_args(argv)
    out = build_track_o_notebook(args.output)
    print(f"Wrote validated Track O Colab notebook: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_TRACK_O_NOTEBOOK_PATH", "build_track_o_notebook", "main"]

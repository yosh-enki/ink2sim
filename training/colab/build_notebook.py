"""Reproducible nbformat-v4 generator for the ink2sim Colab L4 training notebook."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "train_ink2sim_l4.ipynb"


def _build_cells() -> list[NotebookNode]:
    return [
        new_markdown_cell(
            """# `ink2sim` Milestone 2 — Turnkey Google Colab L4 Training Notebook

Trains, exports (opset-17 single-file ONNX), FP32-parity-checks, and packages the complete
`ink2sim` Milestone 2 perception bundle (`ink2sim_models_bundle.tar.gz`):

1. **Detector + Terminal Keypoints:** `YOLO26s-Pose` (`imgsz=1024`, `kpt_shape=[4, 3]`,
   NMS-Free `end2end_pose`, 12 closed-taxonomy classes, **AGPL-3.0-only**).
2. **Wire Stroke Segmenter:** `U-Net++` (`mobilenet_v3_large`, `tile_size=256`, BCE+Dice, **MIT**).
3. **Engineering OCR:** `PARSeq` ViT (`vit_tiny_patch16_224`, `32x128`, 74-char engineering
   charset, **Apache-2.0**).
4. **2nd-Stage Port Localizer (`CropPortHead`):** `mobilenetv3_large_100` (`320x320` -> `80x80`
   heatmaps, **Apache-2.0**) trained on Digitize-HCD `Component Port Location Data` + synthetic
   crops to supply real-camera terminal keypoints where full-circuit labels have `v=0`.

**Runtime requirement:** Select **GPU -> L4 (24 GB VRAM)** in Colab before running."""
        ),
        new_markdown_cell(
            """## 1. GPU / Environment Check & Repository Setup

Verifies CUDA availability, checks `nvidia-smi`, installs `ngspice` (required for real SPICE
ground truth during synthetic dataset generation in Section 3), clones/updates the repository if
needed, and installs `ink2sim` with the `[onnx,train]` optional extras (which pull
`onnxruntime-gpu[cuda,cudnn]` on Linux)."""
        ),
        new_code_cell(
            """import os
import subprocess
from pathlib import Path

REPO_URL = os.environ.get("INK2SIM_REPO_URL", "https://github.com/yosh-enki/ink2sim.git")
REPO_BRANCH = os.environ.get("INK2SIM_REPO_BRANCH", "main")
REPO_DIR = Path(os.environ.get("INK2SIM_REPO_DIR", "/content/ink2sim"))

!nvidia-smi
!apt-get update -qq && apt-get install -y -qq ngspice

if not (Path.cwd() / "pyproject.toml").is_file():
    if not REPO_DIR.is_dir():
        subprocess.run(
            ["git", "clone", "--branch", REPO_BRANCH, REPO_URL, str(REPO_DIR)],
            check=True,
        )
    os.chdir(REPO_DIR)

!pip install -q --upgrade pip
!pip install -q -e ".[onnx,train]" """.rstrip()
        ),
        new_code_cell(
            """import shutil
import subprocess
from pathlib import Path

import onnxruntime as ort
import torch

print(f"Working directory: {Path.cwd()}")
ngspice_bin = shutil.which("ngspice")
if ngspice_bin is None:
    raise RuntimeError(
        "ngspice binary not found on PATH. Install it via `apt-get install ngspice`."
    )
ngspice_ver = subprocess.run([ngspice_bin, "--version"], capture_output=True, text=True, check=True)
ver_line = (ngspice_ver.stdout or ngspice_ver.stderr).strip().splitlines()[0]
print(f"ngspice: {ngspice_bin} ({ver_line})")

print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GiB VRAM)")
else:
    raise RuntimeError("No CUDA GPU detected. Switch Colab runtime to L4 GPU.")

print(f"ONNX Runtime: {ort.__version__} | Providers: {ort.get_available_providers()}")"""
        ),
        new_markdown_cell(
            """## 2. Google Drive Mount & Raw Dataset Configuration

Mount Google Drive and point to your downloaded raw dataset directories:
- **CGHD** (v15/v16 Pascal VOC, Bayer drafter split: val `21-22`, test `23-24`, `v=0` masked)
- **Digitize-HCD** (volunteer-disjoint split, 2D Gaussian port peaks + OCR polygons)
- **Circuit1K** (Sketch2Sim, DC-only caveat preserved in manifest)
- **Synthetic RLC** (template-disjoint clean + camera-degraded DC/AC with real `ngspice` GT)

Missing external dataset directories are skipped explicitly (never fabricated)."""
        ),
        new_code_cell(
            """from pathlib import Path

try:
    from google.colab import drive

    drive.mount("/content/drive")
except ImportError:
    print("Not running inside Google Colab; skipping drive.mount().")

DRIVE_ROOT = Path("/content/drive/MyDrive/ink2sim")
RAW_CGHD_DIR = DRIVE_ROOT / "datasets_raw" / "cghd"
RAW_DIGITIZE_DIR = DRIVE_ROOT / "datasets_raw" / "digitize_hcd"
RAW_CIRCUIT1K_DIR = DRIVE_ROOT / "datasets_raw" / "circuit1k"

# Optional override if pre-built port-crops manifest already exists; otherwise built in Section 3.
PORT_HEAD_DATA_DIR = Path("/content/ink2sim_work/prepared/port_crops")

# Working & artifact directories
PREPARED_DIR = Path("/content/ink2sim_work/prepared")
RUNS_DIR = Path("/content/ink2sim_work/runs")
MODELS_OUT_DIR = Path("/content/ink2sim_work/models_bundle")
BUNDLE_ARCHIVE = Path("/content/ink2sim_models_bundle.tar.gz")

SEED = 42
BUNDLE_VERSION = "m2-l4-v2"
SYNTHETIC_TRAIN = 900
SYNTHETIC_VAL = 100
SYNTHETIC_TEST = 100
DEGRADED_RATIO = 0.7

# Training hyperparameters (sized for Colab L4 24 GB VRAM)
YOLO_EPOCHS = 100
YOLO_BATCH = 16
YOLO_IMGSZ = 1024

UNET_EPOCHS = 40
UNET_BATCH = 16
UNET_TILE_SIZE = 256

PARSEQ_EPOCHS = 30
PARSEQ_BATCH = 64

# Enabled by default in m2-l4-v2 so real circuits (CGHD/Digitize-HCD) get port keypoints.
TRAIN_PORT_HEAD_CONTINGENCY = True
PORT_HEAD_EPOCHS = 30
PORT_HEAD_BATCH = 64
PORT_HEAD_MAX_PER_CLASS = 2500

cghd_dir = RAW_CGHD_DIR if RAW_CGHD_DIR.is_dir() else None
digitize_dir = RAW_DIGITIZE_DIR if RAW_DIGITIZE_DIR.is_dir() else None
circuit1k_dir = RAW_CIRCUIT1K_DIR if RAW_CIRCUIT1K_DIR.is_dir() else None

print("Dataset availability:")
print(f"  CGHD:         {cghd_dir}")
print(f"  Digitize-HCD: {digitize_dir}")
print(f"  Circuit1K:    {circuit1k_dir}")
print(f"  Synthetic:    train={SYNTHETIC_TRAIN}, val={SYNTHETIC_VAL}, test={SYNTHETIC_TEST}")"""
        ),
        new_markdown_cell(
            """## 3. Drafter-Disjoint Harmonization & Leakage Gate

Runs `training.datasets.prepare_all.prepare_all`, enforces `validate_drafter_disjoint` (raising
`DataLeakageError` on any cross-split drafter or template overlap), and exports unified
`yolo_pose`, `unet_wire`, `parseq_ocr`, and `eval_manifests` directories."""
        ),
        new_code_cell(
            """import json

from training.datasets.prepare_all import prepare_all

dataset_summary = prepare_all(
    PREPARED_DIR,
    cghd_dir=cghd_dir,
    digitize_dir=digitize_dir,
    circuit1k_dir=circuit1k_dir,
    synthetic_train=SYNTHETIC_TRAIN,
    synthetic_val=SYNTHETIC_VAL,
    synthetic_test=SYNTHETIC_TEST,
    seed=SEED,
    degraded_ratio=DEGRADED_RATIO,
    export_port_crops=TRAIN_PORT_HEAD_CONTINGENCY,
    port_crops_max_per_class=PORT_HEAD_MAX_PER_CLASS,
)
print(json.dumps(dataset_summary, indent=2))

YOLO_DATA_YAML = Path(dataset_summary["exports"]["yolo_pose"])
UNET_DATA_DIR = Path(dataset_summary["exports"]["unet_wire"]).parent
PARSEQ_DATA_DIR = Path(dataset_summary["exports"]["parseq_ocr"]).parent
if "port_crops" in dataset_summary["exports"]:
    PORT_HEAD_DATA_DIR = Path(dataset_summary["exports"]["port_crops"]).parent"""
        ),
        new_markdown_cell(
            """## 4. Train & Export `YOLO26s-Pose` (Detector + Ordered Terminal Keypoints)

Trains `yolo26s-pose.pt` at `imgsz=1024` with `kpt_shape=[4, 3]` and NMS-Free `end2end_pose`,
exports single-file opset-17 ONNX, and verifies FP32 parity (`max_abs_diff <= 1e-3`)."""
        ),
        new_code_cell(
            """from dataclasses import asdict

from training.models.yolo_pose import (
    YoloPoseTrainConfig,
    export_yolo_pose_onnx,
    train_yolo_pose,
)

yolo_run_dir = RUNS_DIR / "yolo_pose"
yolo_cfg = YoloPoseTrainConfig(
    data_yaml=YOLO_DATA_YAML,
    out_dir=yolo_run_dir,
    model_spec="yolo26s-pose.pt",
    imgsz=YOLO_IMGSZ,
    epochs=YOLO_EPOCHS,
    batch=YOLO_BATCH,
    seed=SEED,
    device="cuda",
    lr0=0.01,
    patience=20,
    name="yolo26s_pose",
    pretrained=True,
    end2end=True,
    workers=2,
)
yolo_ckpt_path = train_yolo_pose(yolo_cfg)
yolo_onnx_path = MODELS_OUT_DIR / "yolo26s_pose.onnx"
yolo_parity = export_yolo_pose_onnx(
    yolo_ckpt_path,
    yolo_onnx_path,
    imgsz=YOLO_IMGSZ,
    end2end=True,
    max_det=300,
    tolerance=1e-3,
)
print("YOLO26s-Pose checkpoint:", yolo_ckpt_path)
print("YOLO26s-Pose ONNX parity:", asdict(yolo_parity))
assert yolo_parity.passed, f"YOLO26s-Pose ONNX parity failed: {yolo_parity}" """.rstrip()
        ),
        new_markdown_cell(
            """## 5. Train & Export `U-Net++` (Tiled Binary Wire Segmenter)

Trains `UnetPlusPlus` with `mobilenet_v3_large` encoder using 70% wire-centered / 30%
hard-negative `256x256` tiles and BCE+Dice loss, exports single-file opset-17 ONNX, and verifies
FP32 parity (`max_abs_diff <= 1e-4`)."""
        ),
        new_code_cell(
            """from dataclasses import asdict

from training.models.unet_wire import (
    UnetTrainConfig,
    export_unet_onnx,
    train_unet_wire,
)

unet_run_dir = RUNS_DIR / "unet_wire"
unet_cfg = UnetTrainConfig(
    data_dir=UNET_DATA_DIR,
    out_dir=unet_run_dir,
    encoder_name="mobilenet_v3_large",
    encoder_weights="imagenet",
    tile_size=UNET_TILE_SIZE,
    epochs=UNET_EPOCHS,
    batch_size=UNET_BATCH,
    lr=1e-3,
    seed=SEED,
    device="cuda",
)
unet_ckpt_path = train_unet_wire(unet_cfg)
unet_onnx_path = MODELS_OUT_DIR / "unet_wire.onnx"
unet_parity = export_unet_onnx(
    unet_ckpt_path,
    unet_onnx_path,
    encoder_name="mobilenet_v3_large",
    tile_size=UNET_TILE_SIZE,
    tolerance=1e-4,
)
print("U-Net++ checkpoint:", unet_ckpt_path)
print("U-Net++ ONNX parity:", asdict(unet_parity))
assert unet_parity.passed, f"U-Net++ ONNX parity failed: {unet_parity}" """.rstrip()
        ),
        new_markdown_cell(
            """## 6. Train & Export `PARSeq` Engineering OCR (`32x128`, 74-Char Charset)

Trains `ParseqEngineeringModel` (`vit_tiny_patch16_224` encoder + leakage-free two-stream permuted
AR decoder), exports static single-pass opset-17 ONNX, and verifies FP32 parity
(`max_abs_diff <= 1e-4`)."""
        ),
        new_code_cell(
            """from dataclasses import asdict

from training.models.parseq_ocr import (
    ParseqTrainConfig,
    export_parseq_onnx,
    train_parseq_ocr,
)

parseq_run_dir = RUNS_DIR / "parseq_ocr"
parseq_cfg = ParseqTrainConfig(
    data_dir=PARSEQ_DATA_DIR,
    out_dir=parseq_run_dir,
    encoder_name="vit_tiny_patch16_224",
    pretrained_encoder=True,
    img_height=32,
    img_width=128,
    max_len=24,
    decoder_layers=2,
    num_heads=6,
    dropout=0.1,
    epochs=PARSEQ_EPOCHS,
    batch_size=PARSEQ_BATCH,
    lr=5e-4,
    seed=SEED,
    device="cuda",
)
parseq_ckpt_path = train_parseq_ocr(parseq_cfg)
parseq_onnx_path = MODELS_OUT_DIR / "parseq_ocr.onnx"
parseq_parity = export_parseq_onnx(
    parseq_ckpt_path,
    parseq_onnx_path,
    tolerance=1e-4,
)
print("PARSeq checkpoint:", parseq_ckpt_path)
print("PARSeq ONNX parity:", asdict(parseq_parity))
assert parseq_parity.passed, f"PARSeq ONNX parity failed: {parseq_parity}" """.rstrip()
        ),
        new_markdown_cell(
            """## 7. Train & Export `CropPortHead` (`320x320` -> `80x80` Port Heatmaps)

Enabled by default in `m2-l4-v2` (`TRAIN_PORT_HEAD_CONTINGENCY = True`) because full-circuit
CGHD and Digitize-HCD labels lack terminal keypoints (`v=0`). Trains `PortHeatmapModel`
(`mobilenetv3_large_100`) with bbox-jitter and camera degradation augmentation on Digitize-HCD
`Component Port Location Data` + synthetic crops, exports `port_head.onnx`, and verifies FP32
parity (`max_abs_diff <= 1e-4`)."""
        ),
        new_code_cell(
            """from dataclasses import asdict

from training.models.port_heatmap import (
    PortHeadTrainConfig,
    export_port_head_onnx,
    train_port_head,
)

port_onnx_path = None
port_parity = None

if TRAIN_PORT_HEAD_CONTINGENCY:
    if not (PORT_HEAD_DATA_DIR / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Expected port-head crop manifest at {PORT_HEAD_DATA_DIR / 'manifest.json'}."
        )
    port_run_dir = RUNS_DIR / "port_head"
    port_cfg = PortHeadTrainConfig(
        data_dir=PORT_HEAD_DATA_DIR,
        out_dir=port_run_dir,
        backbone_name="mobilenetv3_large_100",
        pretrained=True,
        crop_size=320,
        heatmap_size=80,
        num_ports=4,
        epochs=PORT_HEAD_EPOCHS,
        batch_size=PORT_HEAD_BATCH,
        lr=1e-3,
        seed=SEED,
        device="cuda",
        augment=True,
    )
    port_ckpt_path = train_port_head(port_cfg)
    port_onnx_path = MODELS_OUT_DIR / "port_head.onnx"
    port_parity = export_port_head_onnx(
        port_ckpt_path,
        port_onnx_path,
        tolerance=1e-4,
    )
    print("CropPortHead checkpoint:", port_ckpt_path)
    print("CropPortHead ONNX parity:", asdict(port_parity))
    assert port_parity.passed, f"CropPortHead ONNX parity failed: {port_parity}"
else:
    print("Skipping optional CropPortHead contingency (TRAIN_PORT_HEAD_CONTINGENCY=False).")"""
        ),
        new_markdown_cell(
            """## 8. Assemble Bundle, Verify SHA-256 Checksums & Download Archive

Builds `manifest.yaml` via `build_model_manifest`, verifies SHA-256 checksums and the canonical
12-class taxonomy via `ModelManifest.verify_checksums`, creates `ink2sim_models_bundle.tar.gz`,
and triggers download in Colab.

After downloading locally:
```bash
mkdir -p models
tar -xzf ink2sim_models_bundle.tar.gz -C models
```"""
        ),
        new_code_cell(
            """import tarfile
from dataclasses import asdict

from ink2sim.runtime.manifest import ModelManifest
from training.models.bundle import build_model_manifest

parity_summary = {
    "yolo_pose": asdict(yolo_parity),
    "unet_wire": asdict(unet_parity),
    "parseq_ocr": asdict(parseq_parity),
}
if port_parity is not None:
    parity_summary["port_head"] = asdict(port_parity)

training_info = {
    "seed": SEED,
    "datasets": dataset_summary["datasets"],
    "split_totals": dataset_summary["split_totals"],
    "caveats_by_dataset": dataset_summary["caveats_by_dataset"],
    "yolo_epochs": YOLO_EPOCHS,
    "yolo_imgsz": YOLO_IMGSZ,
    "unet_epochs": UNET_EPOCHS,
    "unet_tile_size": UNET_TILE_SIZE,
    "parseq_epochs": PARSEQ_EPOCHS,
    "port_head_enabled": bool(port_onnx_path is not None),
    "port_head_epochs": PORT_HEAD_EPOCHS if port_onnx_path is not None else 0,
    "port_head_max_per_class": PORT_HEAD_MAX_PER_CLASS if port_onnx_path is not None else None,
    "parity_reports": parity_summary,
}

manifest_path = build_model_manifest(
    MODELS_OUT_DIR,
    detector_onnx=yolo_onnx_path,
    wire_onnx=unet_onnx_path,
    ocr_onnx=parseq_onnx_path,
    port_head_onnx=port_onnx_path,
    bundle_version=BUNDLE_VERSION,
    detector_output_format="end2end_pose",
    training_info=training_info,
)
manifest = ModelManifest.from_yaml(manifest_path)
manifest.verify_checksums(MODELS_OUT_DIR)
print(f"Verified bundle manifest at {manifest_path}")

BUNDLE_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
with tarfile.open(BUNDLE_ARCHIVE, "w:gz") as tf:
    for item in sorted(MODELS_OUT_DIR.rglob("*")):
        if item.is_file():
            tf.add(item, arcname=item.relative_to(MODELS_OUT_DIR).as_posix())
archive_mb = BUNDLE_ARCHIVE.stat().st_size / (1024**2)
print(f"Packed bundle archive: {BUNDLE_ARCHIVE} ({archive_mb:.2f} MiB)")

try:
    from google.colab import files

    files.download(str(BUNDLE_ARCHIVE))
except ImportError:
    print(f"Archive ready at {BUNDLE_ARCHIVE} (skipping google.colab.files.download).")"""
        ),
    ]


def build_notebook(output_path: Path | None = None) -> Path:
    """Create, validate, and write the turnkey Colab L4 ``nbformat v4`` notebook."""
    target = Path(output_path) if output_path is not None else DEFAULT_OUTPUT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    nb = new_notebook(
        cells=_build_cells(),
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
        prog="python -m training.colab.build_notebook",
        description="Generate the turnkey Google Colab L4 launcher notebook (nbformat v4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination .ipynb path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint generating ``training/colab/train_ink2sim_l4.ipynb``."""
    args = _build_parser().parse_args(argv)
    out = build_notebook(args.output)
    print(f"Wrote validated Colab notebook: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_OUTPUT_PATH", "build_notebook", "main"]

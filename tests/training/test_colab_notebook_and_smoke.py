from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import nbformat

from ink2sim.runtime.manifest import ModelManifest

NOTEBOOK_PATH = Path("training/colab/train_ink2sim_l4.ipynb")


def _strip_notebook_magics(source: str) -> str:
    """Strip IPython shell (`!`) and line/cell magic (`%`) lines before `ast.parse`."""
    cleaned: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            cleaned.append("")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def test_colab_notebook_is_valid_nbformat_with_syntax_clean_python_cells():
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)
    assert nb.nbformat >= 4

    code_sources: list[str] = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        parsed_source = _strip_notebook_magics(cell.source)
        ast.parse(parsed_source, filename=f"{NOTEBOOK_PATH}::cell_{idx}")
        code_sources.append(cell.source)

    assert len(code_sources) >= 6
    combined_code = "\n".join(code_sources)
    required_in_order = [
        "prepare_all",
        "train_yolo_pose",
        "train_unet_wire",
        "train_parseq_ocr",
        "build_model_manifest",
        "verify_checksums",
    ]
    positions = [combined_code.find(token) for token in required_in_order]
    for token, pos in zip(required_in_order, positions, strict=True):
        assert pos >= 0, f"Required stage token {token!r} not found in notebook code cells."
    assert positions == sorted(positions), (
        f"Notebook stage order mismatch: {dict(zip(required_in_order, positions, strict=True))}"
    )

    # Confirm export, optional port-head contingency, ngspice setup, and bundle archive.
    for token in (
        "apt-get install -y -qq ngspice",
        'shutil.which("ngspice")',
        "export_port_crops=TRAIN_PORT_HEAD_CONTINGENCY",
        "PORT_HEAD_MAX_PER_CLASS",
        "export_yolo_pose_onnx",
        "export_unet_onnx",
        "export_parseq_onnx",
        "train_port_head",
        "export_port_head_onnx",
        "ink2sim_models_bundle.tar.gz",
    ):
        assert token in combined_code, f"Missing expected token {token!r} in notebook code cells."

    # Confirm Section 8 archives from configurable BUNDLE_ARCHIVE and MODELS_OUT_DIR.
    bundle_cell = code_sources[-1]
    assert 'tarfile.open(BUNDLE_ARCHIVE, "w:gz")' in bundle_cell
    assert "MODELS_OUT_DIR" in bundle_cell
    assert "/content/ink2sim_work/models_bundle" not in bundle_cell
    assert "/content/ink2sim_models_bundle.tar.gz" not in bundle_cell

    full_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "74-char" in full_text
    assert "74-Char" in full_text
    assert "73-char" not in full_text
    assert 'os.environ.get(\\"INK2SIM_REPO_BRANCH\\", \\"main\\")' in full_text
    assert "2026-12-29-milestone-2-ml-dl-pipeline" not in full_text


def test_local_smoke_train_runs_end_to_end_and_produces_verified_bundle(tmp_path: Path):
    from training.smoke_train_local import run_local_smoke_train

    summary = run_local_smoke_train(tmp_path / "smoke", device="cpu")
    assert summary["device"] == "cpu"
    assert summary["all_parity_passed"] is True
    assert summary["inference_ok"] is True

    manifest_path = Path(summary["manifest_path"])
    assert manifest_path.is_file()
    manifest = ModelManifest.from_yaml(manifest_path)
    manifest.verify_checksums(manifest_path.parent)

    assert summary["active_providers"] == ["CPUExecutionProvider"]
    parity_reports = summary["parity_reports"]
    assert set(parity_reports) == {"yolo_pose", "unet_wire", "parseq_ocr"}
    for name, report in parity_reports.items():
        assert report["passed"] is True, f"Parity failed for {name}: {report}"
        assert report["max_abs_diff"] <= report["tolerance"]

    assert summary["dataset_summary"]["total_samples"] == 12
    assert summary["dataset_summary"]["split_totals"] == {"train": 6, "val": 3, "test": 3}
    assert set(summary["timings_ms"]).issuperset(
        {
            "dataset_prepare",
            "yolo_train",
            "yolo_export",
            "unet_train",
            "unet_export",
            "parseq_train",
            "parseq_export",
            "manifest_build",
            "inference_parse",
        }
    )

    # Confirm serialized JSON output is valid.
    encoded = json.dumps(summary)
    assert isinstance(encoded, str)


def test_smoke_train_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "training.smoke_train_local", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--work-dir" in proc.stdout
    assert "--device" in proc.stdout

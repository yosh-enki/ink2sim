"""Track O (OCR) OFAT evaluator, per-dataset breakdown, and experiment runner.

Enforces Validation-Only Selection (refusing ``*test*`` JSONLs unless ``allow_test=True``),
uses the exact production ONNX session + canonical ``preprocess_ocr_crop`` + greedy/grammar-beam
decoders, reports overall and per-dataset CER/WER/short-label (<=3 chars)/latency metrics, and
logs every experiment under ``reports/ofat/<EXP_ID>/`` plus ``reports/ofat/summary.csv``.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from ink2sim.runtime.onnx_session import DevicePreference, create_onnx_session
from ink2sim.stages.ocr.parseq_ocr import (
    OcrCropPadMode,
    OcrDecodeMode,
    decode_parseq_logits,
    decode_parseq_logits_grammar_beam,
    preprocess_ocr_crop,
)
from training.eval.ofat import upsert_summary_csv, validate_manifest_split
from training.models.parseq_ocr import (
    EOS_ID,
    ParseqTrainConfig,
    _levenshtein,
    _resolve_jsonl_image_path,
    export_parseq_onnx,
    train_parseq_ocr,
)


def _compute_bucket_stats(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    count = len(pairs)
    total_edits = 0
    total_chars = 0
    wrong_words = 0

    short_count = 0
    short_edits = 0
    short_chars = 0
    short_wrong = 0

    for pred, ref in pairs:
        edits = _levenshtein(pred, ref)
        chars = max(1, len(ref))
        is_wrong = int(pred != ref)
        total_edits += edits
        total_chars += chars
        wrong_words += is_wrong
        if len(ref) <= 3:
            short_count += 1
            short_edits += edits
            short_chars += chars
            short_wrong += is_wrong

    cer = float(total_edits) / float(max(1, total_chars)) if count else 0.0
    wer = float(wrong_words) / float(max(1, count)) if count else 0.0
    short_cer = float(short_edits) / float(max(1, short_chars)) if short_count else None
    short_wer = float(short_wrong) / float(max(1, short_count)) if short_count else None
    return {
        "count": count,
        "cer": cer,
        "wer": wer,
        "exact_match": 1.0 - wer if count else 0.0,
        "short_count": short_count,
        "short_cer": short_cer,
        "short_wer": short_wer,
    }


def evaluate_ocr_onnx_splits(
    onnx_path: Path,
    jsonl_paths: Sequence[Path],
    *,
    crop_pad_mode: OcrCropPadMode = "stretch",
    img_height: int = 32,
    img_width: int = 128,
    charset: Sequence[str] = ENGINEERING_CHARSET,
    device: DevicePreference = "auto",
    batch_size: int = 64,
    decode_mode: OcrDecodeMode = "greedy",
    beam_width: int = 5,
    grammar_bonus: float = 2.0,
    dataset_label_overrides: Mapping[Path, str] | None = None,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Evaluate an exported ONNX OCR model across one or more validation JSONL splits."""
    if not jsonl_paths:
        raise ValueError("jsonl_paths must be non-empty.")

    resolved_overrides = (
        {Path(k).resolve(): v for k, v in dataset_label_overrides.items()}
        if dataset_label_overrides
        else {}
    )
    records: list[tuple[Path, str, str]] = []
    for raw_jsonl in jsonl_paths:
        jp = Path(raw_jsonl)
        validate_manifest_split(jp, allow_test=allow_test)
        if not jp.is_file():
            raise FileNotFoundError(f"OCR eval JSONL not found: {jp}")
        override_name = resolved_overrides.get(jp.resolve())
        for raw_line in jp.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_path = _resolve_jsonl_image_path(str(row["image"]), jp, jp.parent.parent)
            if not img_path.is_file():
                raise FileNotFoundError(f"OCR eval crop missing: {img_path}")
            ds_name = override_name or str(row.get("dataset_name") or "unknown")
            records.append((img_path, str(row["text"]).strip(), ds_name))

    if not records:
        raise ValueError("No OCR evaluation crops found across provided JSONL splits.")

    session, active_providers = create_onnx_session(Path(onnx_path), device=device)
    input_name = session.get_inputs()[0].name

    # Preload and preprocess crops identically to production ParseqOcrAdapter.
    tensors: list[np.ndarray] = []
    for img_path, _ref, _ds in records:
        with Image.open(img_path) as img:
            rgb = np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)
        tensors.append(
            preprocess_ocr_crop(
                rgb,
                img_height=img_height,
                img_width=img_width,
                pad_mode=crop_pad_mode,
            )
        )

    # Warmup ONNX Runtime session on first 1..4 crops for accurate latency timing.
    warmup_batch = np.ascontiguousarray(np.stack(tensors[: min(4, len(tensors))], axis=0))
    session.run(None, {input_name: warmup_batch})

    all_logits: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(tensors), max(1, int(batch_size))):
        chunk = np.ascontiguousarray(
            np.stack(tensors[start : start + max(1, int(batch_size))], axis=0),
            dtype=np.float32,
        )
        out = np.asarray(session.run(None, {input_name: chunk})[0], dtype=np.float32)
        all_logits.append(out)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    logits = np.concatenate(all_logits, axis=0)
    if decode_mode == "grammar_beam":
        decoded = decode_parseq_logits_grammar_beam(
            logits,
            charset,
            eos_id=EOS_ID,
            beam_width=beam_width,
            grammar_bonus=grammar_bonus,
        )
    else:
        decoded = decode_parseq_logits(logits, charset, eos_id=EOS_ID)

    all_pairs: list[tuple[str, str]] = []
    by_dataset: dict[str, list[tuple[str, str]]] = defaultdict(list)
    errors: list[dict[str, Any]] = []

    for (_img_path, ref, ds_name), (pred, conf) in zip(records, decoded, strict=True):
        all_pairs.append((pred, ref))
        by_dataset[ds_name].append((pred, ref))
        if pred != ref:
            errors.append(
                {
                    "dataset": ds_name,
                    "ref": ref,
                    "pred": pred,
                    "conf": round(float(conf), 4),
                    "edits": _levenshtein(pred, ref),
                }
            )

    errors.sort(key=lambda e: (-int(e["edits"]), str(e["dataset"]), str(e["ref"])))
    ms_per_crop = elapsed_ms / float(max(1, len(records)))
    return {
        "onnx_path": str(onnx_path),
        "active_providers": active_providers,
        "crop_pad_mode": crop_pad_mode,
        "decode_mode": decode_mode,
        "overall": _compute_bucket_stats(all_pairs),
        "per_dataset": {
            ds_name: _compute_bucket_stats(ds_pairs)
            for ds_name, ds_pairs in sorted(by_dataset.items())
        },
        "latency_ms_total": elapsed_ms,
        "latency_ms_per_crop": ms_per_crop,
        "latency_ms_per_10_crops": ms_per_crop * 10.0,
        "sample_errors": errors[:15],
    }


def _format_summary_row(
    *,
    exp_id: str,
    parent_anchor: str,
    single_factor: str,
    eval_greedy: dict[str, Any],
    decision: str,
    artifact_dir: Path,
) -> dict[str, Any]:
    per_ds = eval_greedy["per_dataset"]
    overall_cer = eval_greedy["overall"]["cer"]
    cghd_cer = per_ds.get("cghd", {}).get("cer")
    dig_cer = per_ds.get("digitize_hcd", {}).get("cer")
    syn_cer = per_ds.get("synthetic_degraded", {}).get("cer")

    primary_parts: list[str] = [f"overall_cer={overall_cer:.4f}"]
    if dig_cer is not None:
        primary_parts.append(f"dig_cer={dig_cer:.4f}")
    if syn_cer is not None:
        primary_parts.append(f"syn_cer={syn_cer:.4f}")

    cghd_key = ""
    if cghd_cer is not None:
        cghd_wer = per_ds["cghd"]["wer"]
        cghd_key = f"CER={cghd_cer:.4f} WER={cghd_wer:.4f}"

    return {
        "exp_id": exp_id,
        "track": "O",
        "parent_anchor": parent_anchor,
        "single_factor_changed": single_factor,
        "val_primary_metric": "; ".join(primary_parts),
        "val_l1_map50": "",
        "val_l1_cer": f"{overall_cer:.4f}",
        "val_l2_erc": "",
        "val_l3_iso": "",
        "val_l3_f1": "",
        "val_l4_ac": "",
        "val_l5_1pct": "",
        "val_l5_5pct": "",
        "cghd_val_key_metric": cghd_key,
        "cuda_lat_ms": f"{eval_greedy['latency_ms_per_10_crops']:.2f}",
        "peak_vram_gib": "",
        "decision": decision,
        "artifact_path": str(artifact_dir),
    }


def evaluate_existing_ocr_anchor(
    *,
    exp_id: str,
    onnx_path: Path,
    eval_val_jsonls: Sequence[Path],
    reports_dir: Path,
    summary_csv: Path,
    crop_pad_mode: OcrCropPadMode = "stretch",
    single_factor: str = "Frozen O0 baseline (m2-l4-v2 parseq_ocr.onnx)",
    eval_device: DevicePreference = "auto",
    dataset_label_overrides: Mapping[Path, str] | None = None,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Evaluate a pre-existing ONNX OCR model (e.g. frozen ``O0``) and log OFAT artifacts."""
    eval_greedy = evaluate_ocr_onnx_splits(
        onnx_path,
        eval_val_jsonls,
        crop_pad_mode=crop_pad_mode,
        device=eval_device,
        decode_mode="greedy",
        dataset_label_overrides=dataset_label_overrides,
        allow_test=allow_test,
    )
    eval_beam = evaluate_ocr_onnx_splits(
        onnx_path,
        eval_val_jsonls,
        crop_pad_mode=crop_pad_mode,
        device=eval_device,
        decode_mode="grammar_beam",
        dataset_label_overrides=dataset_label_overrides,
        allow_test=allow_test,
    )
    exp_dir = Path(reports_dir) / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "exp_id": exp_id,
        "track": "O",
        "parent_anchor": "E0",
        "single_factor_changed": single_factor,
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "onnx_path": str(onnx_path),
        "crop_pad_mode": crop_pad_mode,
        "eval_greedy": eval_greedy,
        "eval_grammar_beam": eval_beam,
        "decision": "ANCHOR",
    }
    (exp_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    upsert_summary_csv(
        summary_csv,
        _format_summary_row(
            exp_id=exp_id,
            parent_anchor="E0",
            single_factor=single_factor,
            eval_greedy=eval_greedy,
            decision="ANCHOR",
            artifact_dir=exp_dir,
        ),
    )
    return report


def run_track_o_experiment(
    *,
    exp_id: str,
    parent_anchor: str,
    single_factor: str,
    train_cfg: ParseqTrainConfig,
    eval_val_jsonls: Sequence[Path],
    reports_dir: Path,
    summary_csv: Path,
    decision: str = "PENDING",
    parity_tolerance: float = 1e-4,
    eval_device: DevicePreference = "auto",
    dataset_label_overrides: Mapping[Path, str] | None = None,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Train, export ONNX with FP32 parity gate, evaluate on val splits, and log Track O OFAT."""
    ckpt_path = train_parseq_ocr(train_cfg)
    onnx_path = Path(train_cfg.out_dir) / f"{exp_id.lower()}_parseq_ocr.onnx"
    parity = export_parseq_onnx(ckpt_path, onnx_path, tolerance=parity_tolerance)
    if not parity.passed:
        raise AssertionError(f"Track O {exp_id} failed ONNX FP32 parity: {parity}")

    eval_greedy = evaluate_ocr_onnx_splits(
        onnx_path,
        eval_val_jsonls,
        crop_pad_mode=train_cfg.crop_pad_mode,
        img_height=train_cfg.img_height,
        img_width=train_cfg.img_width,
        device=eval_device,
        decode_mode="greedy",
        dataset_label_overrides=dataset_label_overrides,
        allow_test=allow_test,
    )
    eval_beam = evaluate_ocr_onnx_splits(
        onnx_path,
        eval_val_jsonls,
        crop_pad_mode=train_cfg.crop_pad_mode,
        img_height=train_cfg.img_height,
        img_width=train_cfg.img_width,
        device=eval_device,
        decode_mode="grammar_beam",
        dataset_label_overrides=dataset_label_overrides,
        allow_test=allow_test,
    )

    train_metrics_path = Path(train_cfg.out_dir) / "train_metrics.json"
    train_metrics = (
        json.loads(train_metrics_path.read_text(encoding="utf-8"))
        if train_metrics_path.is_file()
        else {}
    )

    exp_dir = Path(reports_dir) / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "exp_id": exp_id,
        "track": "O",
        "parent_anchor": parent_anchor,
        "single_factor_changed": single_factor,
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "checkpoint_path": str(ckpt_path),
        "onnx_path": str(onnx_path),
        "config": {
            "str_preset": train_cfg.str_preset,
            "crop_pad_mode": train_cfg.crop_pad_mode,
            "aug_profile": train_cfg.aug_profile,
            "refine_iters": train_cfg.refine_iters,
            "epochs": train_cfg.epochs,
            "batch_size": train_cfg.batch_size,
            "lr": train_cfg.lr,
            "encoder_lr_scale": train_cfg.encoder_lr_scale,
            "warmup_epochs": train_cfg.warmup_epochs,
            "weight_decay": train_cfg.weight_decay,
            "select_best_by": train_cfg.select_best_by,
            "extra_train_jsonls": [str(p) for p in train_cfg.extra_train_jsonls],
            "seed": train_cfg.seed,
        },
        "train_summary": {
            "best_epoch": train_metrics.get("best_epoch"),
            "best_val_loss": train_metrics.get("best_val_loss"),
            "best_val_cer": train_metrics.get("best_val_cer"),
            "train_samples": train_metrics.get("train_samples"),
            "val_samples": train_metrics.get("val_samples"),
        },
        "parity": asdict(parity),
        "eval_greedy": eval_greedy,
        "eval_grammar_beam": eval_beam,
        "decision": decision,
    }
    (exp_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    upsert_summary_csv(
        summary_csv,
        _format_summary_row(
            exp_id=exp_id,
            parent_anchor=parent_anchor,
            single_factor=single_factor,
            eval_greedy=eval_greedy,
            decision=decision,
            artifact_dir=exp_dir,
        ),
    )
    return report


def export_eval_manifest_ocr_crops(
    eval_manifest_path: Path,
    out_dir: Path,
    *,
    dataset_name: str = "synthetic_stress",
    allow_test: bool = False,
) -> Path:
    """Export 10%-padded validation OCR crops from an eval manifest (e.g. ``val_stress.json``)."""
    manifest_file = Path(eval_manifest_path)
    validate_manifest_split(manifest_file, allow_test=allow_test)
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_dir = manifest_file.parent

    root = Path(out_dir)
    crops_dir = root / "crops" / "val"
    labels_dir = root / "labels"
    crops_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for sample in payload.get("samples", []):
        texts = sample.get("texts") or []
        if not texts:
            continue
        raw_img = Path(str(sample["image_path"]))
        img_path = raw_img if raw_img.is_absolute() else manifest_dir / raw_img
        if not img_path.is_file():
            continue
        with Image.open(img_path) as img:
            arr = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        img_h, img_w = arr.shape[:2]
        sid = str(sample.get("sample_id") or img_path.stem)
        for idx, txt in enumerate(texts):
            raw_text = str(txt.get("raw_text") or "").strip()
            bbox = txt.get("bbox") or []
            if not raw_text or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            bw, bh = x2 - x1, y2 - y1
            if bw < 2.0 or bh < 2.0:
                continue
            cx1 = max(0, int(math.floor(x1 - 0.10 * bw)))
            cy1 = max(0, int(math.floor(y1 - 0.10 * bh)))
            cx2 = min(img_w, int(math.ceil(x2 + 0.10 * bw)))
            cy2 = min(img_h, int(math.ceil(y2 + 0.10 * bh)))
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            rel_crop = f"crops/val/{sid}_{idx}.png"
            Image.fromarray(arr[cy1:cy2, cx1:cx2], mode="RGB").save(root / rel_crop)
            rows.append(
                {
                    "image": rel_crop,
                    "text": raw_text,
                    "sample_id": sid,
                    "dataset_name": dataset_name,
                }
            )

    jsonl_path = labels_dir / "val.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return jsonl_path


__all__ = [
    "evaluate_existing_ocr_anchor",
    "evaluate_ocr_onnx_splits",
    "export_eval_manifest_ocr_crops",
    "run_track_o_experiment",
]

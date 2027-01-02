"""TDD tests for Track O (O1-O5) OCR model training, augmentation, cloze ONNX, and OFAT eval."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image, ImageDraw

from ink2sim.runtime.manifest import ENGINEERING_CHARSET


def _make_mini_ocr_dataset(root: Path) -> Path:
    train_rows_spec = [
        ("10kΩ", "cghd"),
        ("4.7µF", "digitize_hcd"),
        ("5V", "synthetic_degraded"),
        ("R1", "cghd"),
        ("100nF", "digitize_hcd"),
        ("10mH", "synthetic_degraded"),
        ("1V AC", "synthetic_degraded"),
        ("2.2k", "cghd"),
    ]
    val_rows_spec = [
        ("22kΩ", "cghd"),
        ("R2", "cghd"),
        ("1µF", "digitize_hcd"),
        ("5V", "synthetic_degraded"),
    ]
    for split, items in (("train", train_rows_spec), ("val", val_rows_spec)):
        crop_dir = root / "crops" / split
        crop_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        for idx, (text, ds_name) in enumerate(items):
            img = Image.new("RGB", (96, 36), color=(240, 238, 230))
            draw = ImageDraw.Draw(img)
            draw.text((8, 10), text, fill=(20, 20, 25))
            rel = f"crops/{split}/crop_{idx}.png"
            img.save(root / rel)
            rows.append(
                {
                    "image": rel,
                    "text": text,
                    "sample_id": f"{ds_name}_{split}_{idx}",
                    "dataset_name": ds_name,
                }
            )
        lbl_dir = root / "labels"
        lbl_dir.mkdir(parents=True, exist_ok=True)
        (lbl_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    return root


def _build_synthetic_baudm_state_dict(embed_dim: int = 192) -> dict[str, torch.Tensor]:
    """Build a valid offline state_dict matching official baudm/parseq checkpoint keys/shapes."""
    from training.models.parseq_ocr import ParseqEngineeringModel

    ref = ParseqEngineeringModel(
        str_preset="parseq_tiny" if embed_dim == 192 else "parseq",
        load_pretrained_str=False,
        max_len=24,
    )
    rng = torch.Generator().manual_seed(123)
    sd: dict[str, torch.Tensor] = {}
    for k, v in ref.encoder.state_dict().items():
        sd[f"encoder.{k}"] = torch.randn(v.shape, generator=rng, dtype=torch.float32) * 0.05
    layer = ref.decoder[0]
    sd["decoder.layers.0.self_attn.in_proj_weight"] = torch.randn(
        layer.self_attn.in_proj_weight.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.self_attn.in_proj_bias"] = torch.randn(
        layer.self_attn.in_proj_bias.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.self_attn.out_proj.weight"] = torch.randn(
        layer.self_attn.out_proj.weight.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.self_attn.out_proj.bias"] = torch.randn(
        layer.self_attn.out_proj.bias.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.cross_attn.in_proj_weight"] = torch.randn(
        layer.cross_attn.in_proj_weight.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.cross_attn.in_proj_bias"] = torch.randn(
        layer.cross_attn.in_proj_bias.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.cross_attn.out_proj.weight"] = torch.randn(
        layer.cross_attn.out_proj.weight.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.cross_attn.out_proj.bias"] = torch.randn(
        layer.cross_attn.out_proj.bias.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.linear1.weight"] = torch.randn(
        layer.ffn[0].weight.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.linear1.bias"] = torch.randn(
        layer.ffn[0].bias.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.linear2.weight"] = torch.randn(
        layer.ffn[3].weight.shape, generator=rng
    ) * 0.05
    sd["decoder.layers.0.linear2.bias"] = torch.randn(
        layer.ffn[3].bias.shape, generator=rng
    ) * 0.05
    for norm_name in ("norm_q", "norm_c", "norm1", "norm2"):
        sd[f"decoder.layers.0.{norm_name}.weight"] = torch.ones(embed_dim)
        sd[f"decoder.layers.0.{norm_name}.bias"] = torch.zeros(embed_dim)
    sd["decoder.norm.weight"] = torch.ones(embed_dim)
    sd["decoder.norm.bias"] = torch.zeros(embed_dim)
    sd["pos_queries"] = torch.randn((1, 26, embed_dim), generator=rng) * 0.02
    sd["text_embed.embedding.weight"] = torch.randn((97, embed_dim), generator=rng) * 0.1
    sd["head.weight"] = torch.randn((95, embed_dim), generator=rng) * 0.1
    sd["head.bias"] = torch.randn((95,), generator=rng) * 0.1
    return sd


def test_o1_baudm_parseq_weight_transfer_maps_encoder_decoder_and_69_chars() -> None:
    from training.models.parseq_ocr import (
        BAUDM_PARSEQ_CHARSET_94,
        BOS_ID,
        EOS_ID,
        PAD_ID,
        ParseqEngineeringModel,
        load_baudm_parseq_weights,
    )

    model = ParseqEngineeringModel(
        str_preset="parseq_tiny",
        load_pretrained_str=False,
        max_len=24,
    )
    assert model.encoder.num_features == 192
    assert model.num_prefix_tokens == 0
    assert model.decoder_layers == 1
    assert model.num_heads == 6

    src_sd = _build_synthetic_baudm_state_dict(embed_dim=192)
    summary = load_baudm_parseq_weights(model, src_sd, target_charset=ENGINEERING_CHARSET)

    assert summary["missing_keys"] == []
    assert summary["matched_chars"] == 69
    assert set(summary["new_chars"]) == {"Ω", "µ", "°", "∠", " "}

    # Encoder, decoder norm_q/norm_c, and pos_queries copied verbatim.
    torch.testing.assert_close(
        model.encoder.pos_embed, src_sd["encoder.pos_embed"], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        model.decoder[0].norm_q.weight,
        src_sd["decoder.layers.0.norm_q.weight"],
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        model.pos_queries, src_sd["pos_queries"][:, :24, :], atol=0.0, rtol=0.0
    )

    # <eos>, <bos>, <pad>, and overlapping ASCII characters transferred verbatim.
    torch.testing.assert_close(
        model.token_embed.weight[EOS_ID], src_sd["text_embed.embedding.weight"][0]
    )
    torch.testing.assert_close(
        model.token_embed.weight[BOS_ID], src_sd["text_embed.embedding.weight"][95]
    )
    torch.testing.assert_close(
        model.token_embed.weight[PAD_ID], src_sd["text_embed.embedding.weight"][96]
    )
    for ch in ("0", "5", "V", "k", "R", "."):
        dst_idx = ENGINEERING_CHARSET.index(ch) + 1
        src_idx = BAUDM_PARSEQ_CHARSET_94.index(ch) + 1
        torch.testing.assert_close(
            model.token_embed.weight[dst_idx], src_sd["text_embed.embedding.weight"][src_idx]
        )
        torch.testing.assert_close(model.head.weight[dst_idx], src_sd["head.weight"][src_idx])
        torch.testing.assert_close(model.head.bias[dst_idx], src_sd["head.bias"][src_idx])


def test_o1_parseq_base_and_tiny_param_groups_and_onnx_parity(tmp_path: Path) -> None:
    from training.models.parseq_ocr import (
        ParseqTrainConfig,
        build_parseq_optimizer_param_groups,
        export_parseq_onnx,
        train_parseq_ocr,
    )

    src_sd = _build_synthetic_baudm_state_dict(embed_dim=192)
    weights_file = tmp_path / "parseq_tiny_local.pt"
    torch.save(src_sd, weights_file)

    data_dir = _make_mini_ocr_dataset(tmp_path / "ocr_ds")
    out_dir = tmp_path / "run_o1"
    cfg = ParseqTrainConfig(
        data_dir=data_dir,
        out_dir=out_dir,
        str_preset="parseq_tiny",
        pretrained_str_weights=weights_file,
        load_pretrained_str=True,
        crop_pad_mode="aspect_pad",
        encoder_lr_scale=0.1,
        warmup_epochs=1,
        epochs=2,
        batch_size=4,
        lr=5e-4,
        seed=42,
        device="cpu",
        smoke=True,
    )
    ckpt_path = train_parseq_ocr(cfg)
    assert ckpt_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert ckpt["str_preset"] == "parseq_tiny"
    assert ckpt["crop_pad_mode"] == "aspect_pad"
    assert ckpt["refine_iters"] == 0

    metrics = json.loads((out_dir / "train_metrics.json").read_text(encoding="utf-8"))
    assert "per_dataset_val" in metrics["history"][0]
    assert set(metrics["history"][0]["per_dataset_val"].keys()) == {
        "cghd",
        "digitize_hcd",
        "synthetic_degraded",
    }

    onnx_path = out_dir / "parseq_o1.onnx"
    report = export_parseq_onnx(ckpt_path, onnx_path, tolerance=1e-4)
    assert report.passed is True
    assert report.max_abs_diff <= 1e-4

    # Verify differential LR parameter grouping directly.
    from training.models.parseq_ocr import ParseqEngineeringModel

    m = ParseqEngineeringModel(str_preset="parseq_tiny", load_pretrained_str=False)
    groups = build_parseq_optimizer_param_groups(
        m, base_lr=1e-3, encoder_lr_scale=0.1, weight_decay=1e-2
    )
    lrs = {round(g["lr"], 7) for g in groups}
    assert lrs == {1e-4, 1e-3}


def test_o4_cloze_mask_zero_self_leakage_and_post_eos_masking() -> None:
    from training.models.parseq_ocr import ParseqEngineeringModel, build_cloze_attn_mask

    seq_len = 8
    model = ParseqEngineeringModel(
        str_preset="parseq_tiny",
        load_pretrained_str=False,
        max_len=seq_len,
        dropout=0.0,
        refine_iters=1,
    ).eval()

    images = torch.randn(2, 3, 32, 128, dtype=torch.float32)
    # Sample 0 has length 4 then <eos>=0 at pos 4; sample 1 has length 2 then <eos>=0 at pos 2.
    targets = torch.tensor(
        [
            [1, 2, 3, 4, 0, 11, 12, 13],
            [5, 6, 0, 14, 15, 16, 17, 18],
        ],
        dtype=torch.long,
    )
    cloze_mask = build_cloze_attn_mask(targets, num_heads=model.num_heads, eos_id=0)
    assert cloze_mask.shape == (2 * model.num_heads, seq_len, seq_len)

    with torch.no_grad():
        base_logits = model.forward_cloze_teacher(images, targets)
        saw_neighbor_effect = False
        # Mutating token k before <eos> MUST NOT change logits at position k (zero self-leakage),
        # MUST influence other positions i != k.
        for k in range(4):
            mutated = targets.clone()
            mutated[0, k] = (mutated[0, k] + 15) % 70 + 1
            mut_logits = model.forward_cloze_teacher(images, mutated)
            self_diff = float((mut_logits[0, k] - base_logits[0, k]).abs().max().item())
            assert self_diff == 0.0, f"Cloze self-leakage at pos {k}: diff={self_diff}"
            for i in range(seq_len):
                if i != k:
                    nb_diff = float((mut_logits[0, i] - base_logits[0, i]).abs().max().item())
                    if nb_diff > 1e-6:
                        saw_neighbor_effect = True
        assert saw_neighbor_effect, "Neighbor tokens never influenced cloze predictions."

        # Mutating tokens strictly after <eos> (pos 5, 6, 7 in sample 0) must have ZERO effect.
        mut_after_eos = targets.clone()
        mut_after_eos[0, 5:] = torch.tensor([21, 22, 23])
        after_logits = model.forward_cloze_teacher(images, mut_after_eos)
        assert float((after_logits[0] - base_logits[0]).abs().max().item()) == 0.0


def test_o4_static_two_pass_cloze_refinement_onnx_export_and_parity(tmp_path: Path) -> None:
    from training.models.parity import assert_onnx_parity
    from training.models.parseq_ocr import (
        ParseqEngineeringModel,
        ParseqTrainConfig,
        export_parseq_onnx,
        train_parseq_ocr,
    )

    # Confirm refine_iters=1 executes Pass 2 and alters output vs refine_iters=0.
    m0 = ParseqEngineeringModel(
        str_preset="parseq_tiny", load_pretrained_str=False, max_len=12, dropout=0.0, refine_iters=0
    ).eval()
    m1 = ParseqEngineeringModel(
        str_preset="parseq_tiny", load_pretrained_str=False, max_len=12, dropout=0.0, refine_iters=1
    ).eval()
    m1.load_state_dict(m0.state_dict(), strict=True)
    x = torch.randn(2, 3, 32, 128, dtype=torch.float32)
    with torch.no_grad():
        diff = float((m1(x) - m0(x)).abs().max().item())
    assert diff > 1e-4, "refine_iters=1 did not execute second-pass cloze refinement."

    # Smoke train with refine_iters=1 and verify opset-17 ONNX FP32 parity across batch sizes 1 & 3.
    data_dir = _make_mini_ocr_dataset(tmp_path / "ocr_ds")
    out_dir = tmp_path / "run_o4"
    ckpt_path = train_parseq_ocr(
        ParseqTrainConfig(
            data_dir=data_dir,
            out_dir=out_dir,
            str_preset="parseq_tiny",
            load_pretrained_str=False,
            refine_iters=1,
            epochs=1,
            batch_size=4,
            device="cpu",
            smoke=True,
        )
    )
    onnx_path = out_dir / "parseq_o4_cloze.onnx"
    report = export_parseq_onnx(ckpt_path, onnx_path, tolerance=1e-4)
    assert report.passed is True
    assert report.max_abs_diff <= 1e-4

    # Verify dynamic batch sizes (B=1 and B=3) match PyTorch within 1e-4.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pt_model = ParseqEngineeringModel(
        str_preset=ckpt["str_preset"],
        load_pretrained_str=False,
        max_len=ckpt["max_len"],
        refine_iters=ckpt["refine_iters"],
    ).eval()
    pt_model.load_state_dict(ckpt["state_dict"], strict=True)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(99)
    for bsz in (1, 3):
        inp = rng.uniform(-1.0, 1.0, size=(bsz, 3, 32, 128)).astype(np.float32)
        with torch.no_grad():
            pt_out = pt_model(torch.from_numpy(inp)).numpy()
        ort_out = np.asarray(sess.run(None, {"input": inp})[0], dtype=np.float32)
        dyn_report = assert_onnx_parity([pt_out], [ort_out], tolerance=1e-4, input_shape=inp.shape)
        assert dyn_report.passed is True


def test_o1_real_cached_baudm_parseq_tiny_zero_shot_reads_clean_label() -> None:
    cache_path = Path.home() / ".cache/torch/hub/checkpoints/parseq_tiny-e7a21b54.pt"
    if not cache_path.is_file():
        pytest.skip("baudm/parseq_tiny cached checkpoint not present locally.")

    from training.models.parseq_ocr import ParseqEngineeringModel, load_baudm_parseq_weights

    from ink2sim.stages.ocr import decode_parseq_logits, preprocess_ocr_crop

    model = ParseqEngineeringModel(
        str_preset="parseq_tiny",
        load_pretrained_str=False,
        max_len=24,
        refine_iters=1,
    ).eval()
    sd = torch.load(cache_path, map_location="cpu", weights_only=True)
    load_baudm_parseq_weights(model, sd, target_charset=ENGINEERING_CHARSET)

    canvas = np.full((64, 192, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, "10k", (32, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (15, 15, 15), 3)
    chw = preprocess_ocr_crop(canvas, img_height=32, img_width=128, pad_mode="stretch")
    with torch.no_grad():
        logits = model(torch.from_numpy(chw[None])).numpy()
    text, conf = decode_parseq_logits(logits, ENGINEERING_CHARSET, eos_id=0)[0]
    assert text == "10k"
    assert conf > 0.7


def test_o3_handwritten_camera_augmenter_is_deterministic_non_flipping_and_complete(
    tmp_path: Path,
) -> None:
    from training.datasets.ocr_augmentations import OcrCropAugmenter
    from training.models.parseq_ocr import OcrCropsDataset

    # Asymmetric crop: dark ink in left third so any horizontal flip is immediately caught.
    base = np.full((44, 132, 3), 240, dtype=np.uint8)
    cv2.rectangle(base, (12, 10), (36, 34), (15, 15, 15), thickness=-1)

    aug_a = OcrCropAugmenter(profile="handwritten_camera", seed=42)
    aug_b = OcrCropAugmenter(profile="handwritten_camera", seed=42)
    out_a = aug_a.apply(base)
    out_b = aug_b.apply(base)
    assert out_a.dtype == np.uint8 and out_a.ndim == 3 and out_a.shape[2] == 3
    np.testing.assert_array_equal(out_a, out_b)

    # Confirm zero horizontal flips across 20 random draws: dark ink centroid stays on left half.
    for _ in range(20):
        sample = aug_a.apply(base)
        assert sample.shape[0] >= 4 and sample.shape[1] >= 4
        gray = sample.mean(axis=2)
        dark = gray < (float(gray.min()) + 40.0)
        assert np.any(dark)
        xs = np.where(dark)[1]
        assert float(xs.mean()) < 0.45 * sample.shape[1]

    # Individual primitives execute cleanly and produce real pixel modifications.
    rng = np.random.default_rng(7)
    for fn_name in (
        "apply_crop_jitter",
        "apply_rotation",
        "apply_perspective",
        "apply_elastic_warp",
        "apply_faint_ink",
        "apply_grid_overlay",
    ):
        fn = getattr(aug_a, fn_name)
        mod = fn(base, rng)
        assert mod.dtype == np.uint8 and mod.ndim == 3 and mod.shape[2] == 3
        assert not np.array_equal(mod, base), f"{fn_name} produced no change on test crop."

    with pytest.raises(ValueError, match="profile"):
        OcrCropAugmenter(profile="unknown")  # type: ignore[arg-type]

    # Verify dataset integration with aug_profile="handwritten_camera".
    data_dir = _make_mini_ocr_dataset(tmp_path / "ocr_o3")
    ds = OcrCropsDataset(
        data_dir,
        split="train",
        crop_pad_mode="aspect_pad",
        augment=True,
        aug_profile="handwritten_camera",
        seed=42,
    )
    chw, target_ids, text = ds[0]
    assert chw.shape == (3, 32, 128)
    assert torch.isfinite(chw).all()
    assert target_ids.shape == (24,)
    assert text == "10kΩ"


def test_o5_synthetic_ocr_crops_generator_and_train_only_extra_jsonls(tmp_path: Path) -> None:
    from training.datasets.synthetic_ocr_crops import generate_synthetic_ocr_crops
    from training.models.parseq_ocr import OcrCropsDataset

    synth_dir = tmp_path / "synth_ocr"
    summary = generate_synthetic_ocr_crops(synth_dir, n_samples=60, seed=42)
    jsonl_path = Path(summary["labels_jsonl"])
    assert jsonl_path.is_file()
    assert summary["count"] == 60

    charset_set = set(ENGINEERING_CHARSET)
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln]
    assert len(rows) == 60
    texts = [r["text"] for r in rows]
    for row in rows:
        assert row["dataset_name"] == "synthetic_ocr_handwritten"
        assert set(row["text"]).issubset(charset_set)
        img_file = synth_dir / row["image"]
        assert img_file.is_file()
    # Verify engineering domain coverage across generated labels.
    joined = " ".join(texts)
    for token in ("k", "F", "H", "V", "A", "AC", "Hz"):
        assert token in joined, f"Expected engineering token {token!r} in synthetic OCR labels."

    # Determinism check.
    synth_dir_b = tmp_path / "synth_ocr_b"
    summary_b = generate_synthetic_ocr_crops(synth_dir_b, n_samples=10, seed=99)
    synth_dir_c = tmp_path / "synth_ocr_c"
    summary_c = generate_synthetic_ocr_crops(synth_dir_c, n_samples=10, seed=99)
    assert Path(summary_b["labels_jsonl"]).read_text(encoding="utf-8") == Path(
        summary_c["labels_jsonl"]
    ).read_text(encoding="utf-8")

    # OcrCropsDataset merges extra_jsonls for train ONLY, and blocks them on val/test.
    base_dir = _make_mini_ocr_dataset(tmp_path / "base_ocr")
    train_ds = OcrCropsDataset(base_dir, split="train", extra_jsonls=(jsonl_path,))
    assert len(train_ds) == 8 + 60
    chw, _tgt, _txt = train_ds[10]
    assert chw.shape == (3, 32, 128)

    with pytest.raises(ValueError, match="split='train'"):
        OcrCropsDataset(base_dir, split="val", extra_jsonls=(jsonl_path,))


def test_ofat_ocr_evaluator_reports_per_dataset_short_labels_and_blocks_test_splits(
    tmp_path: Path,
) -> None:
    import csv

    from training.eval.ofat import OFAT_SUMMARY_COLUMNS
    from training.eval.ofat_ocr import evaluate_ocr_onnx_splits, run_track_o_experiment
    from training.models.parseq_ocr import ParseqTrainConfig

    data_dir = _make_mini_ocr_dataset(tmp_path / "ocr_ds")
    val_jsonl = data_dir / "labels" / "val.jsonl"

    # Validation-only guard must block test.jsonl unless allow_test=True.
    fake_test_jsonl = data_dir / "labels" / "test.jsonl"
    fake_test_jsonl.write_text(val_jsonl.read_text(encoding="utf-8"), encoding="utf-8")

    reports_dir = tmp_path / "reports"
    summary_csv = reports_dir / "summary.csv"
    cfg = ParseqTrainConfig(
        data_dir=data_dir,
        out_dir=tmp_path / "run_o1_smoke",
        str_preset="parseq_tiny",
        load_pretrained_str=False,
        crop_pad_mode="aspect_pad",
        refine_iters=1,
        epochs=1,
        batch_size=4,
        device="cpu",
        smoke=True,
    )
    res = run_track_o_experiment(
        exp_id="O1_smoke",
        parent_anchor="O0",
        single_factor="baudm/parseq_tiny + aspect_pad + cloze",
        train_cfg=cfg,
        eval_val_jsonls=(val_jsonl,),
        reports_dir=reports_dir,
        summary_csv=summary_csv,
        eval_device="cpu",
    )
    assert res["exp_id"] == "O1_smoke"
    assert res["parity"]["passed"] is True
    assert res["parity"]["max_abs_diff"] <= 1e-4

    greedy_eval = res["eval_greedy"]
    assert greedy_eval["overall"]["count"] == 4
    assert set(greedy_eval["per_dataset"].keys()) == {
        "cghd",
        "digitize_hcd",
        "synthetic_degraded",
    }
    # "R2" (len 2) in cghd and "5V" (len 2) in synthetic_degraded must populate short_count.
    assert greedy_eval["per_dataset"]["cghd"]["short_count"] == 1
    assert greedy_eval["per_dataset"]["synthetic_degraded"]["short_count"] == 1
    assert greedy_eval["latency_ms_per_crop"] > 0.0
    assert greedy_eval["latency_ms_per_10_crops"] == pytest.approx(
        greedy_eval["latency_ms_per_crop"] * 10.0, rel=1e-5
    )

    assert (reports_dir / "O1_smoke" / "report.json").is_file()
    with summary_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["exp_id"] == "O1_smoke"
    assert rows[0]["track"] == "O"
    assert set(rows[0].keys()) == set(OFAT_SUMMARY_COLUMNS)

    onnx_path = Path(res["onnx_path"])
    with pytest.raises(ValueError, match="Validation-only guard"):
        evaluate_ocr_onnx_splits(onnx_path, (fake_test_jsonl,), device="cpu")


def test_track_o_colab_notebook_is_valid_nbformat_and_syntax_clean() -> None:
    import ast

    import nbformat
    from training.colab.build_track_o_notebook import DEFAULT_TRACK_O_NOTEBOOK_PATH

    assert DEFAULT_TRACK_O_NOTEBOOK_PATH.is_file()
    nb = nbformat.read(DEFAULT_TRACK_O_NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)
    assert nb.nbformat >= 4

    code_sources: list[str] = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        cleaned = "\n".join(
            "" if ln.lstrip().startswith(("!", "%")) else ln for ln in cell.source.splitlines()
        )
        ast.parse(cleaned, filename=f"{DEFAULT_TRACK_O_NOTEBOOK_PATH}::cell_{idx}")
        code_sources.append(cell.source)

    combined = "\n".join(code_sources)
    required_in_order = [
        "prepare_all(",
        "build_stress_val_benchmark(",
        "generate_synthetic_ocr_crops(",
        'exp_id="O0"',
        'exp_id="O1"',
        'exp_id="O2"',
        'exp_id="O3"',
        'exp_id="O4"',
        'exp_id="O5"',
        'tarfile.open(ARCHIVE_OUT, "w:gz")',
    ]
    positions = [combined.find(tok) for tok in required_in_order]
    for tok, pos in zip(required_in_order, positions, strict=True):
        assert pos >= 0, f"Missing expected Track O token {tok!r} in notebook."
    assert positions == sorted(positions)
    assert "run_track_o_experiment" in combined
    assert "evaluate_existing_ocr_anchor" in combined
    assert "feat/ofat-track-o" in combined
    # Validation-only OFAT rule: never evaluate test.jsonl in Track O tuning notebook.
    assert "test.jsonl" not in combined


def test_orchestrator_reads_ocr_crop_pad_mode_from_manifest(tmp_path: Path) -> None:
    import os
    import shutil

    import yaml

    from ink2sim.pipeline.config import PipelineConfig
    from ink2sim.pipeline.orchestrator import PipelineOrchestrator
    from ink2sim.runtime.manifest import ModelManifest
    from ink2sim.stages.ocr.parseq_ocr import ParseqOcrAdapter

    src_models = Path("models")
    if not (src_models / "manifest.yaml").is_file():
        pytest.skip("Local models/ bundle not present.")

    # Hardlink (or copy) ONNX artifacts inside tmp_path so verify_checksums passes.
    dst = tmp_path / "models_o2"
    dst.mkdir(parents=True, exist_ok=True)
    for item in src_models.iterdir():
        if item.suffix == ".onnx":
            try:
                os.link(item.resolve(), dst / item.name)
            except OSError:
                shutil.copy2(item, dst / item.name)
    raw = yaml.safe_load((src_models / "manifest.yaml").read_text(encoding="utf-8"))
    raw["ocr"]["metadata"]["crop_pad_mode"] = "aspect_pad"
    (dst / "manifest.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    manifest = ModelManifest.from_yaml(dst / "manifest.yaml")
    assert manifest.ocr.metadata["crop_pad_mode"] == "aspect_pad"

    orch = PipelineOrchestrator.from_models_dir(
        dst, config=PipelineConfig(mode="dl_hybrid", wire_mode="unet", device="cpu")
    )
    assert isinstance(orch.ocr, ParseqOcrAdapter)
    assert orch.ocr.crop_pad_mode == "aspect_pad"

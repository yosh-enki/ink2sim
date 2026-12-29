"""Tests for PARSeq OCR, PortHeatmap, YOLO26-Pose trainers/exporters, and bundle builder."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from ink2sim.domain.registry import CLASS_ID_TO_TYPE, ComponentType
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from ink2sim.ports.stages import NormalizedImage, RawDetection
from ink2sim.runtime.manifest import ENGINEERING_CHARSET, ModelManifest


def _make_norm_image(rgb: np.ndarray) -> NormalizedImage:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = rgb.shape[:2]
    return NormalizedImage(
        rgb_u8=rgb,
        gray_u8=gray,
        original_size=(w, h),
        scale_factor=1.0,
        exif_applied=False,
    )


def _make_ocr_dataset(root: Path) -> Path:
    labels_train = ["10kΩ", "4.7µF", "5V", "R1", "100nF", "10mH", "2A", "1kHz"]
    labels_val = ["22kΩ", "1µF"]
    for split, labels in (("train", labels_train), ("val", labels_val)):
        crop_dir = root / "crops" / split
        crop_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        for idx, text in enumerate(labels):
            img = Image.new("RGB", (128, 32), color=(250, 250, 250))
            draw = ImageDraw.Draw(img)
            draw.text((8, 10), text, fill=(20, 20, 25))
            rel = f"crops/{split}/crop_{idx}.png"
            img.save(root / rel)
            rows.append({"image": rel, "text": text})
        lbl_dir = root / "labels"
        lbl_dir.mkdir(parents=True, exist_ok=True)
        (lbl_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    manifest = {
        "schema_version": "1.0",
        "charset": list(ENGINEERING_CHARSET),
        "splits": {
            "train": {"labels_jsonl": "labels/train.jsonl", "count": len(labels_train)},
            "val": {"labels_jsonl": "labels/val.jsonl", "count": len(labels_val)},
            "test": {"labels_jsonl": "labels/test.jsonl", "count": 0},
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return root


def _make_gaussian_heatmap(
    cx: float, cy: float, size: int = 80, sigma: float = 2.5
) -> np.ndarray:
    xs = np.arange(size, dtype=np.float32)[None, :]
    ys = np.arange(size, dtype=np.float32)[:, None]
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def _make_port_dataset(root: Path) -> Path:
    rng = np.random.default_rng(7)
    splits: dict[str, list[dict[str, object]]] = {"train": [], "val": []}
    for split, count in (("train", 4), ("val", 2)):
        img_dir = root / "images" / split
        hm_dir = root / "heatmaps" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        hm_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            img = np.full((320, 320, 3), 245, dtype=np.uint8)
            cv2.rectangle(img, (80, 130), (240, 190), (20, 20, 25), thickness=4)
            cv2.line(img, (20, 160), (80, 160), (20, 20, 25), thickness=4)
            cv2.line(img, (240, 160), (300, 160), (20, 20, 25), thickness=4)
            p1x = float(rng.uniform(10.0, 22.0))
            p2x = float(rng.uniform(58.0, 70.0))
            hms = np.zeros((4, 80, 80), dtype=np.float32)
            hms[0] = _make_gaussian_heatmap(p1x, 40.0)
            hms[1] = _make_gaussian_heatmap(p2x, 40.0)
            mask = [1.0, 1.0, 0.0, 0.0]
            rel_img = f"images/{split}/crop_{idx}.png"
            rel_hm = f"heatmaps/{split}/crop_{idx}.npy"
            Image.fromarray(img, mode="RGB").save(root / rel_img)
            np.save(root / rel_hm, hms)
            splits[split].append({"image": rel_img, "heatmaps": rel_hm, "mask": mask})
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": "1.0", "splits": splits}, indent=2),
        encoding="utf-8",
    )
    return root


def _make_yolo_pose_dataset(root: Path, *, imgsz: int = 128) -> Path:
    names = {cid: CLASS_ID_TO_TYPE[cid].value for cid in range(12)}
    for split, count in (("train", 2), ("val", 2)):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            img = np.full((imgsz, imgsz, 3), 245, dtype=np.uint8)
            x1, y1, x2, y2 = 24 + idx * 8, 40, 96 + idx * 4, 88
            cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), thickness=3)
            cv2.line(img, (8, 64), (x1, 64), (20, 20, 20), thickness=3)
            cv2.line(img, (x2, 64), (imgsz - 8, 64), (20, 20, 20), thickness=3)
            Image.fromarray(img, mode="RGB").save(img_dir / f"sample_{idx}.png")
            cx = 0.5 * (x1 + x2) / imgsz
            cy = 0.5 * (y1 + y2) / imgsz
            bw = (x2 - x1) / imgsz
            bh = (y2 - y1) / imgsz
            kx0, ky0 = x1 / imgsz, 64.0 / imgsz
            kx1, ky1 = x2 / imgsz, 64.0 / imgsz
            # class 0 (resistor) with 2 visible keypoints and 2 masked (v=0) slots
            line = (
                f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} "
                f"{kx0:.6f} {ky0:.6f} 2 {kx1:.6f} {ky1:.6f} 2 "
                "0.000000 0.000000 0 0.000000 0.000000 0\n"
            )
            (lbl_dir / f"sample_{idx}.txt").write_text(line, encoding="utf-8")
    data_yaml = root / "dataset.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(root.resolve()),
                "train": "images/train",
                "val": "images/val",
                "kpt_shape": [4, 3],
                "names": names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def _make_unet_dataset(root: Path) -> Path:
    from training.datasets import HarmonizedSample, export_unet_wire_dataset

    raw = root / "_raw"
    raw.mkdir(parents=True, exist_ok=True)
    samples: list[HarmonizedSample] = []
    for sample_id, split, drafter_id in (
        ("u_t0", "train", "d0"),
        ("u_t1", "train", "d0"),
        ("u_v0", "val", "d1"),
    ):
        img = np.full((256, 256, 3), 245, dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.line(img, (20, 128), (236, 128), (20, 20, 20), thickness=3)
        cv2.line(mask, (20, 128), (236, 128), 255, thickness=3)
        ip = raw / f"{sample_id}.png"
        mp = raw / f"{sample_id}_mask.png"
        Image.fromarray(img, mode="RGB").save(ip)
        Image.fromarray(mask, mode="L").save(mp)
        samples.append(
            HarmonizedSample(
                sample_id=sample_id,
                dataset_name="synthetic",
                split=split,  # type: ignore[arg-type]
                drafter_id=drafter_id,
                template_id=f"tpl_{sample_id}",
                image_path=ip,
                image_size=(256, 256),
                detections=[],
                texts=[],
                wire_mask_path=mp,
            )
        )
    export_unet_wire_dataset(samples, root / "ds")
    return root / "ds"


def test_parseq_smoke_train_export_parity_and_runtime_load(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.models.parseq_ocr import (
        BOS_ID,
        EOS_ID,
        PAD_ID,
        VOCAB_SIZE,
        ParseqTrainConfig,
        encode_text,
        export_parseq_onnx,
        train_parseq_ocr,
    )

    from ink2sim.ports.stages import OcrResult
    from ink2sim.stages.ocr.parseq_ocr import ParseqOcrAdapter

    assert EOS_ID == 0
    assert BOS_ID == len(ENGINEERING_CHARSET) + 1
    assert PAD_ID == len(ENGINEERING_CHARSET) + 2
    assert VOCAB_SIZE == len(ENGINEERING_CHARSET) + 3
    encoded = encode_text("10kΩ", max_len=24)
    assert len(encoded) == 24
    assert encoded[4] == EOS_ID
    assert all(tok == PAD_ID for tok in encoded[5:])

    data_dir = _make_ocr_dataset(tmp_path / "ocr_ds")
    out_dir = tmp_path / "ocr_run"
    cfg = ParseqTrainConfig(
        data_dir=data_dir,
        out_dir=out_dir,
        pretrained_encoder=False,
        epochs=1,
        batch_size=4,
        lr=5e-4,
        seed=42,
        device="cpu",
        smoke=True,
    )
    ckpt_path = train_parseq_ocr(cfg)
    assert ckpt_path.is_file()

    onnx_path = out_dir / "parseq_ocr.onnx"
    report = export_parseq_onnx(ckpt_path, onnx_path, tolerance=1e-4)
    assert report.passed is True
    assert report.max_abs_diff <= 1e-4
    assert report.output_shape == (2, 24, VOCAB_SIZE)
    assert onnx_path.is_file()
    assert not Path(f"{onnx_path}.data").exists()

    adapter = ParseqOcrAdapter(model_path=onnx_path, device="cpu", charset=ENGINEERING_CHARSET)
    canvas = np.full((80, 180, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, "10k", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)
    res = adapter.recognize(
        _make_norm_image(canvas),
        [RawDetection(type=ComponentType.TEXT, bbox=(10.0, 12.0, 140.0, 62.0), confidence=0.95)],
    )
    assert isinstance(res, OcrResult)


def test_port_heatmap_smoke_train_export_parity_and_runtime_load(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.models.port_heatmap import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        PortHeadTrainConfig,
        export_port_head_onnx,
        masked_heatmap_mse_loss,
        train_port_head,
    )

    from ink2sim.stages.detect.port_heatmap_head import (
        _IMAGENET_MEAN as PH_MEAN,
    )
    from ink2sim.stages.detect.port_heatmap_head import (
        _IMAGENET_STD as PH_STD,
    )
    from ink2sim.stages.detect.port_heatmap_head import (
        CropPortHeadRefiner,
    )

    assert np.array_equal(IMAGENET_MEAN, PH_MEAN)
    assert np.array_equal(IMAGENET_STD, PH_STD)

    # Inactive channels (mask=0) must contribute zero loss.
    preds = torch.zeros((1, 4, 8, 8), dtype=torch.float32)
    targets = torch.zeros((1, 4, 8, 8), dtype=torch.float32)
    targets[0, 2:] = 1.0
    loss = masked_heatmap_mse_loss(preds, targets, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    assert float(loss.item()) == pytest.approx(0.0, abs=1e-8)

    data_dir = _make_port_dataset(tmp_path / "port_ds")
    out_dir = tmp_path / "port_run"
    cfg = PortHeadTrainConfig(
        data_dir=data_dir,
        out_dir=out_dir,
        pretrained=False,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        seed=42,
        device="cpu",
        smoke=True,
    )
    ckpt_path = train_port_head(cfg)
    assert ckpt_path.is_file()

    onnx_path = out_dir / "port_head.onnx"
    report = export_port_head_onnx(ckpt_path, onnx_path, tolerance=1e-4)
    assert report.passed is True
    assert report.max_abs_diff <= 1e-4
    assert report.input_shape == (2, 3, 320, 320)
    assert report.output_shape == (2, 4, 80, 80)
    assert onnx_path.is_file()
    assert not Path(f"{onnx_path}.data").exists()

    refiner = CropPortHeadRefiner(model_path=onnx_path, device="cpu", crop_size=320)
    img = np.full((320, 320, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (80, 130), (240, 190), (20, 20, 20), thickness=3)
    det = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(60.0, 120.0, 260.0, 200.0),
        confidence=0.9,
    )
    refined = refiner.refine_detections(_make_norm_image(img), [det])
    assert len(refined) == 1
    assert len(refined[0].keypoints) == 2


def test_yolo_pose_config_and_export_parity_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.models.yolo_pose import (
        YoloPoseTrainConfig,
        export_yolo_pose_onnx,
        train_yolo_pose,
    )

    from ink2sim.stages.detect.yolo_pose_detector import YoloPoseDetector

    # Reject mismatched kpt_shape before kicking off training.
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "train": "images/train",
                "val": "images/val",
                "kpt_shape": [17, 3],
                "names": {i: CLASS_ID_TO_TYPE[i].value for i in range(12)},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kpt_shape"):
        train_yolo_pose(
            YoloPoseTrainConfig(
                data_yaml=bad_yaml,
                out_dir=tmp_path / "bad_out",
                model_spec="yolo26n-pose.yaml",
                imgsz=128,
                epochs=1,
                batch=2,
                device="cpu",
                pretrained=False,
                smoke=True,
            )
        )

    data_yaml = _make_yolo_pose_dataset(tmp_path / "yolo_ds", imgsz=128)
    out_dir = tmp_path / "yolo_run"
    cfg = YoloPoseTrainConfig(
        data_yaml=data_yaml,
        out_dir=out_dir,
        model_spec="yolo26n-pose.yaml",
        imgsz=128,
        epochs=1,
        batch=2,
        seed=42,
        device="cpu",
        pretrained=False,
        smoke=True,
    )
    weights_path = train_yolo_pose(cfg)
    assert weights_path.is_file()
    assert weights_path.suffix == ".pt"

    onnx_path = out_dir / "yolo26n_pose.onnx"
    report = export_yolo_pose_onnx(weights_path, onnx_path, imgsz=128, tolerance=1e-3)
    assert report.passed is True
    assert report.max_abs_diff <= 1e-3
    assert report.output_shape[0] == 1
    assert report.output_shape[2] == 18
    assert onnx_path.is_file()
    assert not Path(f"{onnx_path}.data").exists()

    detector = YoloPoseDetector(
        model_path=onnx_path,
        device="cpu",
        imgsz=128,
        output_format="end2end_pose",
        conf_threshold=0.99,
    )
    img = np.full((128, 128, 3), 245, dtype=np.uint8)
    dets = detector.detect(_make_norm_image(img))
    assert isinstance(dets, list)

    raw_onnx = out_dir / "yolo26n_pose_raw.onnx"
    raw_report = export_yolo_pose_onnx(
        weights_path, raw_onnx, imgsz=128, end2end=False, tolerance=1e-3
    )
    assert raw_report.passed is True
    assert raw_report.output_shape[0] == 1
    assert raw_report.output_shape[1] == 28
    assert not Path(f"{raw_onnx}.data").exists()


def test_build_model_manifest_produces_verified_orchestrator_bundle(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.models.bundle import build_model_manifest
    from training.models.parseq_ocr import ParseqTrainConfig, export_parseq_onnx, train_parseq_ocr
    from training.models.port_heatmap import (
        PortHeadTrainConfig,
        export_port_head_onnx,
        train_port_head,
    )
    from training.models.unet_wire import UnetTrainConfig, export_unet_onnx, train_unet_wire
    from training.models.yolo_pose import (
        YoloPoseTrainConfig,
        export_yolo_pose_onnx,
        train_yolo_pose,
    )

    # Export all 4 models into separate external directories so bundle copying is exercised.
    yolo_yaml = _make_yolo_pose_dataset(tmp_path / "ds_yolo", imgsz=128)
    yolo_w = train_yolo_pose(
        YoloPoseTrainConfig(
            data_yaml=yolo_yaml,
            out_dir=tmp_path / "run_yolo",
            model_spec="yolo26n-pose.yaml",
            imgsz=128,
            epochs=1,
            batch=2,
            device="cpu",
            pretrained=False,
            smoke=True,
        )
    )
    yolo_onnx = tmp_path / "ext_yolo" / "yolo26n_pose.onnx"
    export_yolo_pose_onnx(yolo_w, yolo_onnx, imgsz=128, tolerance=1e-3)

    unet_ds = _make_unet_dataset(tmp_path / "ds_unet")
    unet_w = train_unet_wire(
        UnetTrainConfig(
            data_dir=unet_ds,
            out_dir=tmp_path / "run_unet",
            encoder_name="mobilenet_v3_large",
            encoder_weights=None,
            tile_size=256,
            epochs=1,
            batch_size=2,
            device="cpu",
            smoke=True,
        )
    )
    unet_onnx = tmp_path / "ext_unet" / "unetpp_wire.onnx"
    export_unet_onnx(unet_w, unet_onnx, encoder_name="mobilenet_v3_large", tile_size=256)

    ocr_ds = _make_ocr_dataset(tmp_path / "ds_ocr")
    ocr_w = train_parseq_ocr(
        ParseqTrainConfig(
            data_dir=ocr_ds,
            out_dir=tmp_path / "run_ocr",
            pretrained_encoder=False,
            epochs=1,
            batch_size=4,
            device="cpu",
            smoke=True,
        )
    )
    ocr_onnx = tmp_path / "ext_ocr" / "parseq_ocr.onnx"
    export_parseq_onnx(ocr_w, ocr_onnx)

    port_ds = _make_port_dataset(tmp_path / "ds_port")
    port_w = train_port_head(
        PortHeadTrainConfig(
            data_dir=port_ds,
            out_dir=tmp_path / "run_port",
            pretrained=False,
            epochs=1,
            batch_size=2,
            device="cpu",
            smoke=True,
        )
    )
    port_onnx = tmp_path / "ext_port" / "port_head.onnx"
    export_port_head_onnx(port_w, port_onnx)

    models_dir = tmp_path / "bundle_out"
    manifest_path = build_model_manifest(
        models_dir,
        detector_onnx=yolo_onnx,
        wire_onnx=unet_onnx,
        ocr_onnx=ocr_onnx,
        port_head_onnx=port_onnx,
        bundle_version="m2-smoke-test",
        detector_output_format="end2end_pose",
        training_info={"smoke": True, "datasets": ["synthetic"]},
    )
    assert manifest_path == models_dir.resolve() / "manifest.yaml"
    manifest = ModelManifest.from_yaml(manifest_path)
    manifest.verify_checksums(models_dir)
    assert manifest.bundle_version == "m2-smoke-test"
    assert manifest.port_head is not None
    assert manifest.detector.metadata["output_format"] == "end2end_pose"
    assert manifest.detector.metadata["imgsz"] == 128
    assert manifest.wire_seg.metadata["tile_size"] == 256
    assert manifest.wire_seg.metadata["output_is_logits"] is True
    assert manifest.ocr.metadata["img_height"] == 32
    assert manifest.ocr.metadata["img_width"] == 128
    assert manifest.ocr.metadata["max_len"] == 24
    assert manifest.port_head.metadata["crop_size"] == 320
    assert manifest.class_names == [CLASS_ID_TO_TYPE[i].value for i in range(12)]
    assert manifest.charset == list(ENGINEERING_CHARSET)

    # Confirm detector format mismatch is caught at bundle build time.
    with pytest.raises(ValueError, match="raw_pose"):
        build_model_manifest(
            tmp_path / "bad_bundle",
            detector_onnx=yolo_onnx,
            wire_onnx=unet_onnx,
            ocr_onnx=ocr_onnx,
            detector_output_format="raw_pose",
        )

    # Confirm PipelineOrchestrator loads the verified bundle and executes cleanly end-to-end.
    orchestrator = PipelineOrchestrator.from_models_dir(models_dir)
    synthetic = np.full((260, 320, 3), 245, dtype=np.uint8)
    cv2.rectangle(synthetic, (80, 90), (240, 170), (20, 20, 20), thickness=3)
    parse_res = orchestrator.parse(synthetic)
    assert parse_res.circuit_ir is not None
    assert parse_res.erc_report is not None
    assert "detect" in parse_res.timings_ms
    assert "wire" in parse_res.timings_ms
    assert "ocr" in parse_res.timings_ms


def test_parseq_two_stream_permuted_ar_has_no_target_leakage() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")

    from training.models.parseq_ocr import ParseqEngineeringModel, sample_permuted_ar_mask

    seq_len = 8
    torch.manual_seed(0)
    for _ in range(20):
        mask, ranks = sample_permuted_ar_mask(seq_len, torch.device("cpu"), permute=True)
        assert tuple(mask.shape) == (seq_len, seq_len + 1)
        assert torch.all(mask[:, 0] == 0.0)
        for i in range(seq_len):
            for j in range(seq_len):
                val = float(mask[i, j + 1].item())
                if int(ranks[j].item()) < int(ranks[i].item()):
                    assert val == 0.0
                else:
                    assert val == float("-inf")

    model = ParseqEngineeringModel(
        pretrained_encoder=False,
        max_len=seq_len,
        decoder_layers=2,
        num_heads=6,
        dropout=0.0,
    ).eval()
    images = torch.randn(2, 3, 32, 128, dtype=torch.float32)
    targets = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 7, 0],
            [8, 9, 10, 11, 12, 13, 14, 0],
        ],
        dtype=torch.long,
    )
    torch.manual_seed(7)
    mask, ranks = sample_permuted_ar_mask(seq_len, torch.device("cpu"), permute=True)

    with torch.no_grad():
        base_logits = model(images, tgt_tokens=targets, tgt_mask=mask)
        saw_causal_effect = False
        for k in range(seq_len):
            mutated = targets.clone()
            mutated[:, k] = (mutated[:, k] + 17) % model.vocab_size
            mut_logits = model(images, tgt_tokens=mutated, tgt_mask=mask)
            for i in range(seq_len):
                diff = float((mut_logits[:, i] - base_logits[:, i]).abs().max().item())
                if int(ranks[k].item()) >= int(ranks[i].item()):
                    assert diff == 0.0, (
                        f"Target leakage detected: mutating k={k} (rank={int(ranks[k])}) "
                        f"altered i={i} (rank={int(ranks[i])}) by {diff}."
                    )
                elif diff > 0.0:
                    saw_causal_effect = True
        assert saw_causal_effect, "Earlier-ranked context tokens never influenced AR logits."


def test_port_crop_dataset_keypoint_fallback_has_no_half_pixel_bias(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from training.models.port_heatmap import PortCropDataset

    crop_size = 320
    hm_size = 80
    stride = crop_size / float(hm_size)  # 4.0 px per heatmap bin

    img_path = tmp_path / "images" / "train" / "kp.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((crop_size, crop_size, 3), 245, dtype=np.uint8), mode="RGB").save(
        img_path
    )
    keypoints = [
        [62.0, 146.0, 2],  # exact bin centers: (15.0, 36.0)
        [254.0, 146.0, 2],  # exact bin centers: (63.0, 36.0)
        [63.0, 145.0, 2],  # off-center interior point
        [0.0, 0.0, 0],  # masked inactive port
    ]
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "splits": {
                    "train": [{"image": "images/train/kp.png", "keypoints": keypoints}],
                },
            }
        ),
        encoding="utf-8",
    )

    ds = PortCropDataset(tmp_path, split="train", crop_size=crop_size, heatmap_size=hm_size)
    _img, heatmaps, active_mask = ds[0]
    assert active_mask.tolist() == [1.0, 1.0, 1.0, 0.0]

    for ch in range(3):
        hm = heatmaps[ch].numpy()
        py, px = np.unravel_index(int(np.argmax(hm)), hm.shape)
        dec_x = (px + 0.5) / hm_size * crop_size
        dec_y = (py + 0.5) / hm_size * crop_size
        assert abs(dec_x - keypoints[ch][0]) <= 0.5 * stride
        assert abs(dec_y - keypoints[ch][1]) <= 0.5 * stride


def test_export_yolo_pose_onnx_rejects_wrong_nc_or_kpt_shape(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    ultralytics = pytest.importorskip("ultralytics")
    from training.models.yolo_pose import export_yolo_pose_onnx

    # Default yolo26n-pose.yaml carries nc=80 and kpt_shape=[17, 3].
    wrong_nc_wrapper = ultralytics.YOLO("yolo26n-pose.yaml")
    wrong_nc_pt = tmp_path / "wrong_nc.pt"
    wrong_nc_wrapper.save(str(wrong_nc_pt))
    with pytest.raises(ValueError, match="nc=80"):
        export_yolo_pose_onnx(wrong_nc_pt, tmp_path / "out_nc.onnx", imgsz=128)

    # Matching nc=12 but mismatched kpt_shape=[17, 3].
    wrong_kpt_wrapper = ultralytics.YOLO("yolo26n-pose.yaml")
    wrong_kpt_wrapper.model.model[-1].nc = 12
    wrong_kpt_pt = tmp_path / "wrong_kpt.pt"
    wrong_kpt_wrapper.save(str(wrong_kpt_pt))
    with pytest.raises(ValueError, match="kpt_shape="):
        export_yolo_pose_onnx(wrong_kpt_pt, tmp_path / "out_kpt.onnx", imgsz=128)


def test_parseq_ac_space_label_round_trips_into_grammar() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from training.models.parseq_ocr import EOS_ID, VOCAB_SIZE, encode_text

    from ink2sim.stages.association.grammar import parse_engineering_label
    from ink2sim.stages.ocr.parseq_ocr import decode_parseq_logits

    assert " " in ENGINEERING_CHARSET
    for label, comp_type, expected_ac_mag in (
        ("1V AC", ComponentType.VAC, 1.0),
        ("10mA AC", ComponentType.IAC, 0.01),
    ):
        token_ids = encode_text(label, max_len=24, charset=ENGINEERING_CHARSET)
        logits = np.full((1, len(token_ids), VOCAB_SIZE), -10.0, dtype=np.float32)
        for pos, tok in enumerate(token_ids):
            logits[0, pos, tok] = 10.0
        decoded_text, _conf = decode_parseq_logits(logits, ENGINEERING_CHARSET, eos_id=EOS_ID)[0]
        assert decoded_text == label
        parsed = parse_engineering_label(decoded_text, component_hint=comp_type)
        assert parsed.ac_mag_si == pytest.approx(expected_ac_mag)



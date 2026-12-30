"""Contingency MobileNetV3 320x320 crop port-heatmap trainer and ONNX exporter."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

from training.models.parity import ParityReport, assert_onnx_parity

# Matches ink2sim.stages.detect.port_heatmap_head verbatim.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

DEFAULT_CROP_SIZE = 320
DEFAULT_HEATMAP_SIZE = 80
DEFAULT_NUM_PORTS = 4


@dataclass
class PortHeadTrainConfig:
    """Configuration for contingency 2nd-stage crop port-heatmap training."""

    data_dir: Path
    out_dir: Path
    backbone_name: str = "mobilenetv3_large_100"
    pretrained: bool = True
    crop_size: int = DEFAULT_CROP_SIZE
    heatmap_size: int = DEFAULT_HEATMAP_SIZE
    num_ports: int = DEFAULT_NUM_PORTS
    epochs: int = 30
    batch_size: int = 16
    lr: float = 1e-3
    seed: int = 42
    device: str = "auto"
    augment: bool = True
    smoke: bool = False


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(preference: str) -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if preference == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {preference!r}.")


def _assert_no_external_data(onnx_path: Path) -> None:
    sidecar = Path(f"{onnx_path}.data")
    if sidecar.exists():
        raise AssertionError(f"Unexpected external ONNX data sidecar created: {sidecar}")
    proto = onnx.load(str(onnx_path), load_external_data=False)
    for tensor in proto.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            raise AssertionError(
                f"ONNX initializer {tensor.name!r} references external data instead of single file."
            )


def normalize_crop_chw(rgb_u8: np.ndarray, *, crop_size: int = DEFAULT_CROP_SIZE) -> np.ndarray:
    """Resize RGB crop to ``crop_size`` and standardize with ImageNet mean/std."""
    ch, cw = rgb_u8.shape[:2]
    if ch == crop_size and cw == crop_size:
        resized = np.ascontiguousarray(rgb_u8)
    else:
        interp = cv2.INTER_AREA if (crop_size < ch and crop_size < cw) else cv2.INTER_LINEAR
        resized = cv2.resize(
            np.ascontiguousarray(rgb_u8),
            (int(crop_size), int(crop_size)),
            interpolation=interp,
        )
    chw = np.transpose(resized.astype(np.float32) / np.float32(255.0), (2, 0, 1))
    return np.ascontiguousarray((chw - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)


def _render_gaussian(size: int, cx: float, cy: float, sigma: float = 2.0) -> np.ndarray:
    xs = np.arange(size, dtype=np.float32)[None, :]
    ys = np.arange(size, dtype=np.float32)[:, None]
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def _augment_photometric(rgb_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply camera-like lighting, paper grid, blur, and sensor noise to a crop."""
    img = rgb_u8.astype(np.float32)
    h, w = img.shape[:2]

    # 1. Brightness / contrast jitter
    alpha = float(rng.uniform(0.78, 1.15))
    beta = float(rng.uniform(-18.0, 14.0))
    img = img * alpha + beta

    # 2. Smooth diagonal illumination gradient (50% chance)
    if float(rng.random()) < 0.50:
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        amp = float(rng.uniform(0.08, 0.22))
        proj = (xs - 0.5) * np.cos(theta) + (ys - 0.5) * np.sin(theta)
        illum = np.clip(1.0 - amp * (proj + 0.5), 0.60, 1.06)
        img = img * illum[:, :, None]

    # 3. Faint ruled / graph-paper lines (35% chance)
    if float(rng.random()) < 0.35:
        spacing = int(rng.integers(18, 36))
        strength = float(rng.uniform(0.06, 0.16))
        tint = np.array([0.55, 0.68, 0.88], dtype=np.float32)
        factor = 1.0 - strength * (1.0 - tint)
        oy = int(rng.integers(0, spacing))
        img[oy::spacing, :, :] *= factor
        if float(rng.random()) < 0.60:
            ox = int(rng.integers(0, spacing))
            img[:, ox::spacing, :] *= factor

    out = np.clip(img, 0.0, 255.0).astype(np.uint8)

    # 4. Mild optical blur (35% chance)
    if float(rng.random()) < 0.35:
        sigma = float(rng.uniform(0.35, 0.85))
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=sigma)

    # 5. Mild sensor noise (40% chance)
    if float(rng.random()) < 0.40:
        std = float(rng.uniform(2.0, 5.5))
        noise = rng.normal(0.0, std, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    return np.ascontiguousarray(out, dtype=np.uint8)


def _augment_spatial_bbox_jitter(
    rgb_u8: np.ndarray,
    keypoints: list[tuple[float, float, int]],
    crop_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[float, float, int]]]:
    """Apply mild scale/translation jitter simulating imperfect detector bounding boxes."""
    if float(rng.random()) >= 0.75:
        return rgb_u8, keypoints

    scale = float(rng.uniform(0.88, 1.12))
    max_shift = 0.06 * float(crop_size)
    tx = float(rng.uniform(-max_shift, max_shift))
    ty = float(rng.uniform(-max_shift, max_shift))

    center = (crop_size * 0.5, crop_size * 0.5)
    mat = cv2.getRotationMatrix2D(center, 0.0, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    margin = 2.0
    warped_kpts: list[tuple[float, float, int]] = []
    for kx, ky, vis in keypoints:
        if vis <= 0:
            warped_kpts.append((0.0, 0.0, 0))
            continue
        nx = float(mat[0, 0] * kx + mat[0, 1] * ky + mat[0, 2])
        ny = float(mat[1, 0] * kx + mat[1, 1] * ky + mat[1, 2])
        limit = float(crop_size) - margin
        if nx < margin or nx > limit or ny < margin or ny > limit:
            return rgb_u8, keypoints
        warped_kpts.append((nx, ny, vis))

    paper = np.percentile(rgb_u8.reshape(-1, 3), 90, axis=0)
    border_val = (int(round(paper[0])), int(round(paper[1])), int(round(paper[2])))
    warped_rgb = cv2.warpAffine(
        rgb_u8,
        mat,
        (int(crop_size), int(crop_size)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return np.ascontiguousarray(warped_rgb, dtype=np.uint8), warped_kpts


def masked_heatmap_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute MSE loss averaged strictly over active port channels (``mask == 1``)."""
    per_channel_mse = ((preds - targets) ** 2).mean(dim=(2, 3))
    mask = active_mask.to(dtype=preds.dtype)
    denom = mask.sum().clamp(min=1.0)
    return (per_channel_mse * mask).sum() / denom


class PortCropDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Loads ``manifest.json`` crop/heatmap or crop/keypoint records for ``PortHeatmapModel``."""

    def __init__(
        self,
        data_dir: Path,
        *,
        split: str = "train",
        crop_size: int = DEFAULT_CROP_SIZE,
        heatmap_size: int = DEFAULT_HEATMAP_SIZE,
        num_ports: int = DEFAULT_NUM_PORTS,
        sigma: float = 2.0,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.crop_size = int(crop_size)
        self.heatmap_size = int(heatmap_size)
        self.num_ports = int(num_ports)
        self.sigma = float(sigma)
        self.augment = bool(augment)
        self.seed = int(seed)
        self._call_count = 0

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Port-head manifest not found: {manifest_path}")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = payload.get("splits", {}).get(split, [])
        if not isinstance(records, list) or not records:
            raise ValueError(f"No {split!r} port-head samples found in {manifest_path}.")
        self.records: list[dict[str, Any]] = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        img_path = Path(rec["image"])
        if not img_path.is_absolute():
            img_path = self.data_dir / img_path
        if not img_path.is_file():
            raise FileNotFoundError(f"Port-head crop image missing: {img_path}")
        with Image.open(img_path) as img:
            rgb = np.ascontiguousarray(
                ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8
            )

        rng: np.random.Generator | None = None
        if self.augment:
            self._call_count += 1
            rng = np.random.default_rng(self.seed + index * 10007 + self._call_count * 7919)

        if "heatmaps" in rec and rec["heatmaps"] is not None:
            if rng is not None and float(rng.random()) < 0.80:
                rgb = _augment_photometric(rgb, rng)
            chw = normalize_crop_chw(rgb, crop_size=self.crop_size)
            hm_path = Path(rec["heatmaps"])
            if not hm_path.is_absolute():
                hm_path = self.data_dir / hm_path
            if not hm_path.is_file():
                raise FileNotFoundError(f"Port-head heatmap target missing: {hm_path}")
            heatmaps = np.asarray(np.load(hm_path), dtype=np.float32)
            if heatmaps.shape != (self.num_ports, self.heatmap_size, self.heatmap_size):
                expected = (self.num_ports, self.heatmap_size, self.heatmap_size)
                raise ValueError(
                    f"Expected heatmap shape {expected}, got {heatmaps.shape} at {hm_path}."
                )
            raw_mask = rec.get("mask", [1.0] * self.num_ports)
            mask = np.asarray(raw_mask, dtype=np.float32)
        else:
            kpts: list[tuple[float, float, int]] = [
                (float(kp[0]), float(kp[1]), int(kp[2]))
                for kp in rec.get("keypoints", [])[: self.num_ports]
            ]
            if rgb.shape[0] != self.crop_size or rgb.shape[1] != self.crop_size:
                interp = (
                    cv2.INTER_AREA
                    if (self.crop_size < rgb.shape[0] and self.crop_size < rgb.shape[1])
                    else cv2.INTER_LINEAR
                )
                rgb = np.ascontiguousarray(
                    cv2.resize(rgb, (self.crop_size, self.crop_size), interpolation=interp),
                    dtype=np.uint8,
                )
            if rng is not None:
                rgb, kpts = _augment_spatial_bbox_jitter(rgb, kpts, self.crop_size, rng)
                if float(rng.random()) < 0.80:
                    rgb = _augment_photometric(rgb, rng)
            chw = normalize_crop_chw(rgb, crop_size=self.crop_size)
            scale = self.heatmap_size / float(self.crop_size)
            heatmaps = np.zeros(
                (self.num_ports, self.heatmap_size, self.heatmap_size), dtype=np.float32
            )
            mask = np.zeros((self.num_ports,), dtype=np.float32)
            for ch, (kx, ky, vis) in enumerate(kpts):
                if vis > 0:
                    # Shift by -0.5 to align with CropPortHeadRefiner's (px + 0.5) / hm_w decoding.
                    heatmaps[ch] = _render_gaussian(
                        self.heatmap_size,
                        kx * scale - 0.5,
                        ky * scale - 0.5,
                        sigma=self.sigma,
                    )
                    mask[ch] = 1.0

        return (
            torch.from_numpy(chw),
            torch.from_numpy(np.ascontiguousarray(heatmaps, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)),
        )


def _conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class PortHeatmapModel(nn.Module):
    """``timm`` MobileNetV3 backbone + FPN upsampling decoder yielding ``[B, 4, 80, 80]``."""

    def __init__(
        self,
        *,
        backbone_name: str = "mobilenetv3_large_100",
        pretrained: bool = True,
        num_ports: int = DEFAULT_NUM_PORTS,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_ports = int(num_ports)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
        )
        channels = list(self.backbone.feature_info.channels())
        reductions = list(self.backbone.feature_info.reduction())
        if len(channels) < 4 or reductions[-4:] != [4, 8, 16, 32]:
            raise ValueError(
                f"Backbone {backbone_name!r} must expose stride-[4, 8, 16, 32] features, "
                f"got reductions={reductions}."
            )
        c2, c3, c4, c5 = channels[-4:]

        self.lat5 = nn.Conv2d(c5, 128, kernel_size=1)
        self.lat4 = nn.Conv2d(c4, 64, kernel_size=1)
        self.lat3 = nn.Conv2d(c3, 48, kernel_size=1)
        self.lat2 = nn.Conv2d(c2, 32, kernel_size=1)

        self.fuse4 = _conv_bn_relu(128 + 64, 128)
        self.fuse3 = _conv_bn_relu(128 + 48, 96)
        self.fuse2 = _conv_bn_relu(96 + 32, 64)
        self.head = nn.Conv2d(64, self.num_ports, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        f2, f3, f4, f5 = feats[-4:]

        p5 = self.lat5(f5)
        u4 = F.interpolate(p5, scale_factor=2.0, mode="bilinear", align_corners=False)
        p4 = self.fuse4(torch.cat([u4, self.lat4(f4)], dim=1))
        u3 = F.interpolate(p4, scale_factor=2.0, mode="bilinear", align_corners=False)
        p3 = self.fuse3(torch.cat([u3, self.lat3(f3)], dim=1))
        u2 = F.interpolate(p3, scale_factor=2.0, mode="bilinear", align_corners=False)
        p2 = self.fuse2(torch.cat([u2, self.lat2(f2)], dim=1))
        return torch.sigmoid(self.head(p2))


@torch.no_grad()
def _evaluate_val_loss(
    model: nn.Module,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    steps = 0
    for images, heatmaps, masks in val_loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        heatmaps = heatmaps.to(device, non_blocking=(device.type == "cuda"))
        masks = masks.to(device, non_blocking=(device.type == "cuda"))
        preds = model(images)
        loss = masked_heatmap_mse_loss(preds, heatmaps, masks)
        total += float(loss.item())
        steps += 1
    return total / max(1, steps)


def train_port_head(cfg: PortHeadTrainConfig) -> Path:
    """Train ``PortHeatmapModel`` with masked channel MSE loss and save the best checkpoint."""
    if cfg.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {cfg.epochs}.")
    if cfg.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {cfg.batch_size}.")
    if cfg.lr <= 0.0:
        raise ValueError(f"lr must be positive, got {cfg.lr}.")

    _seed_everything(cfg.seed)
    device = _resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PortCropDataset(
        cfg.data_dir,
        split="train",
        crop_size=cfg.crop_size,
        heatmap_size=cfg.heatmap_size,
        num_ports=cfg.num_ports,
        augment=(cfg.augment and not cfg.smoke),
        seed=cfg.seed,
    )
    val_ds = PortCropDataset(
        cfg.data_dir,
        split="val",
        crop_size=cfg.crop_size,
        heatmap_size=cfg.heatmap_size,
        num_ports=cfg.num_ports,
        augment=False,
        seed=cfg.seed,
    )
    if len(train_ds) < 2:
        raise ValueError(
            f"Port heatmap training requires at least 2 training samples for BatchNorm; "
            f"got {len(train_ds)}."
        )

    eff_batch = min(cfg.batch_size, len(train_ds))
    drop_last = len(train_ds) > eff_batch and (len(train_ds) % eff_batch == 1)
    dl_workers = 2 if (device.type == "cuda" and not cfg.smoke) else 0
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=eff_batch,
        shuffle=True,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=drop_last,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = PortHeatmapModel(
        backbone_name=cfg.backbone_name,
        pretrained=cfg.pretrained,
        num_ports=cfg.num_ports,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = -1
    best_ckpt_path = out_dir / "port_head_best.pt"
    history: list[dict[str, float | int]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for images, heatmaps, masks in train_loader:
            images = images.to(device, non_blocking=use_amp)
            heatmaps = heatmaps.to(device, non_blocking=use_amp)
            masks = masks.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(images)
                loss = masked_heatmap_mse_loss(preds, heatmaps, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        train_loss = running_loss / max(1, steps)
        val_loss = _evaluate_val_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "backbone_name": cfg.backbone_name,
                    "crop_size": cfg.crop_size,
                    "heatmap_size": cfg.heatmap_size,
                    "num_ports": cfg.num_ports,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "imagenet_mean": [0.485, 0.456, 0.406],
                    "imagenet_std": [0.229, 0.224, 0.225],
                },
                best_ckpt_path,
            )

    (out_dir / "train_metrics.json").write_text(
        json.dumps(
            {
                "backbone_name": cfg.backbone_name,
                "crop_size": cfg.crop_size,
                "heatmap_size": cfg.heatmap_size,
                "num_ports": cfg.num_ports,
                "device": str(device),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return best_ckpt_path


def export_port_head_onnx(
    checkpoint_path: Path,
    out_onnx_path: Path,
    *,
    tolerance: float = 1e-4,
) -> ParityReport:
    """Export ``PortHeatmapModel`` to single-file opset-17 ONNX and verify FP32 parity."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Port-head checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    crop_size = int(ckpt.get("crop_size", DEFAULT_CROP_SIZE))
    num_ports = int(ckpt.get("num_ports", DEFAULT_NUM_PORTS))
    model = PortHeatmapModel(
        backbone_name=str(ckpt.get("backbone_name", "mobilenetv3_large_100")),
        pretrained=False,
        num_ports=num_ports,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device="cpu", dtype=torch.float32).eval()

    onnx_file = Path(out_onnx_path)
    onnx_file.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, crop_size, crop_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_file),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["heatmaps"],
        dynamic_axes={"input": {0: "batch"}, "heatmaps": {0: "batch"}},
        dynamo=False,
    )

    _assert_no_external_data(onnx_file)
    onnx.checker.check_model(str(onnx_file))

    rng = np.random.default_rng(0)
    sample_np = rng.standard_normal((2, 3, crop_size, crop_size)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(sample_np)).cpu().numpy()

    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    ort_out = np.asarray(session.run(None, {"input": sample_np})[0], dtype=np.float32)

    return assert_onnx_parity(
        [pt_out],
        [ort_out],
        tolerance=tolerance,
        input_shape=tuple(sample_np.shape),
    )


__all__ = [
    "DEFAULT_CROP_SIZE",
    "DEFAULT_HEATMAP_SIZE",
    "DEFAULT_NUM_PORTS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PortCropDataset",
    "PortHeadTrainConfig",
    "PortHeatmapModel",
    "export_port_head_onnx",
    "masked_heatmap_mse_loss",
    "normalize_crop_chw",
    "train_port_head",
]

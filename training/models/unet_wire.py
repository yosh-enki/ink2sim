"""U-Net++ tiled wire segmentation trainer and FP32-parity ONNX exporter."""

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
import segmentation_models_pytorch as smp
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

from training.datasets.augmentations import CameraDegradationAugmenter
from training.models.parity import ParityReport, assert_onnx_parity

# Matches ink2sim.stages.wire.unet_wire_segmenter verbatim.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
_HARD_NEG_CANDIDATES = 16
# SMP 0.6 exposes MobileNetV3-Large via the timm universal encoder prefix.
_SMP_ENCODER_ALIASES: dict[str, str] = {
    "mobilenet_v3_large": "tu-mobilenetv3_large_100",
}


def resolve_smp_encoder_name(encoder_name: str) -> str:
    """Resolve friendly encoder aliases (e.g. ``mobilenet_v3_large``) to SMP names."""
    return _SMP_ENCODER_ALIASES.get(encoder_name, encoder_name)


@dataclass
class UnetTrainConfig:
    """Configuration for U-Net++ tiled stroke segmentation training."""

    data_dir: Path
    out_dir: Path
    encoder_name: str = "mobilenet_v3_large"
    encoder_weights: str | None = "imagenet"
    tile_size: int = 256
    epochs: int = 40
    batch_size: int = 16
    lr: float = 1e-3
    seed: int = 42
    device: str = "auto"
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


def normalize_rgb_chw(rgb_u8: np.ndarray) -> np.ndarray:
    """Normalize ``(H, W, 3)`` uint8 RGB to ImageNet-standardized float32 ``(3, H, W)``."""
    chw = np.transpose(rgb_u8.astype(np.float32) / np.float32(255.0), (2, 0, 1))
    return np.ascontiguousarray((chw - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)


def discover_stroke_pairs(data_dir: Path, split: str) -> list[tuple[Path, Path]]:
    """Discover ``(image_path, mask_path)`` pairs from ``manifest.json`` or direct folders."""
    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    pairs: list[tuple[Path, Path]] = []

    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits = payload.get("splits")
        if not isinstance(splits, dict):
            raise ValueError(f"Invalid U-Net manifest structure in {manifest_path}.")
        records = splits.get(split, [])
        if not isinstance(records, list):
            raise ValueError(f"Invalid split list for {split!r} in {manifest_path}.")
        for rec in records:
            img_path = Path(rec["image"])
            mask_path = Path(rec["mask"])
            if not img_path.is_absolute():
                img_path = root / img_path
            if not mask_path.is_absolute():
                mask_path = root / mask_path
            if not img_path.is_file():
                raise FileNotFoundError(f"Manifest image missing: {img_path}")
            if not mask_path.is_file():
                raise FileNotFoundError(f"Manifest mask missing: {mask_path}")
            pairs.append((img_path, mask_path))
    else:
        img_dir = root / "images" / split
        mask_dir = root / "masks" / split
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Image split directory not found: {img_dir}")
        if not mask_dir.is_dir():
            raise FileNotFoundError(f"Mask split directory not found: {mask_dir}")

        mask_by_stem: dict[str, Path] = {}
        for p in sorted(mask_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES:
                mask_by_stem[p.stem] = p

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            exact_mask = mask_dir / img_path.name
            mask_path = exact_mask if exact_mask.is_file() else mask_by_stem.get(img_path.stem)
            if mask_path is None:
                raise FileNotFoundError(
                    f"Missing matching mask for image {img_path.name!r} in {mask_dir}."
                )
            pairs.append((img_path, mask_path))

    if not pairs:
        raise ValueError(f"No {split!r} image/mask pairs found in {root}.")
    return pairs


def _pad_pair_to_tile_size(
    rgb: np.ndarray,
    mask: np.ndarray,
    tile_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = rgb.shape[:2]
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h == 0 and pad_w == 0:
        return rgb, mask
    # Mirror UnetWireSegmenter padding identically on both image and mask.
    border_type = cv2.BORDER_REPLICATE if (h == 1 or w == 1) else cv2.BORDER_REFLECT_101
    padded_rgb = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, border_type)
    padded_mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, border_type)
    return padded_rgb, padded_mask


class TiledStrokeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Samples ``tile_size×tile_size`` crops with 70% wire-centered / 30% hard-negative sampling."""

    def __init__(
        self,
        data_dir: Path,
        *,
        split: str = "train",
        tile_size: int = 256,
        is_train: bool = True,
        positive_prob: float = 0.7,
        augment: bool = False,
        augment_prob: float = 0.5,
        samples_per_image: int = 1,
        seed: int = 42,
    ) -> None:
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}.")
        if not (0.0 <= positive_prob <= 1.0):
            raise ValueError(f"positive_prob must be in [0, 1], got {positive_prob}.")
        if samples_per_image <= 0:
            raise ValueError(f"samples_per_image must be positive, got {samples_per_image}.")

        self.data_dir = Path(data_dir)
        self.split = split
        self.tile_size = tile_size
        self.is_train = is_train
        self.positive_prob = float(positive_prob)
        self.augment = augment
        self.augment_prob = float(augment_prob)
        self.samples_per_image = samples_per_image
        self._rng = np.random.default_rng(seed)
        self._augmenter = (
            CameraDegradationAugmenter(seed=seed + 1009) if (is_train and augment) else None
        )
        self.pairs = discover_stroke_pairs(self.data_dir, split)

    def __len__(self) -> int:
        return len(self.pairs) * self.samples_per_image

    def _sample_crop_origin(
        self,
        rgb: np.ndarray,
        mask_bin: np.ndarray,
    ) -> tuple[int, int]:
        h, w = mask_bin.shape[:2]
        ts = self.tile_size
        max_y = h - ts
        max_x = w - ts
        if max_y == 0 and max_x == 0:
            return (0, 0)

        if not self.is_train:
            ys, xs = np.nonzero(mask_bin)
            if len(ys) > 0:
                mean_y = float(ys.mean())
                mean_x = float(xs.mean())
                dist2 = (ys - mean_y) ** 2 + (xs - mean_x) ** 2
                idx = int(np.argmin(dist2))
                y0 = int(np.clip(int(ys[idx]) - ts // 2, 0, max_y))
                x0 = int(np.clip(int(xs[idx]) - ts // 2, 0, max_x))
                return (y0, x0)
            return (max_y // 2, max_x // 2)

        if self._rng.random() < self.positive_prob:
            ys, xs = np.nonzero(mask_bin)
            if len(ys) > 0:
                idx = int(self._rng.integers(0, len(ys)))
                jitter = ts // 4
                dy = int(self._rng.integers(-jitter, jitter + 1)) if jitter > 0 else 0
                dx = int(self._rng.integers(-jitter, jitter + 1)) if jitter > 0 else 0
                y0 = int(np.clip(int(ys[idx]) - ts // 2 + dy, 0, max_y))
                x0 = int(np.clip(int(xs[idx]) - ts // 2 + dx, 0, max_x))
                return (y0, x0)
            y0 = int(self._rng.integers(0, max_y + 1)) if max_y > 0 else 0
            x0 = int(self._rng.integers(0, max_x + 1)) if max_x > 0 else 0
            return (y0, x0)

        # Hard-negative sampling: favor empty background crops with highest texture variance.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        best_key: tuple[int, float] | None = None
        best_origin = (0, 0)
        for _ in range(_HARD_NEG_CANDIDATES):
            y0 = int(self._rng.integers(0, max_y + 1)) if max_y > 0 else 0
            x0 = int(self._rng.integers(0, max_x + 1)) if max_x > 0 else 0
            wire_pixels = int(np.count_nonzero(mask_bin[y0 : y0 + ts, x0 : x0 + ts]))
            variance = float(gray[y0 : y0 + ts, x0 : x0 + ts].var())
            key = (wire_pixels, -variance)
            if best_key is None or key < best_key:
                best_key = key
                best_origin = (y0, x0)
        return best_origin

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[index % len(self.pairs)]
        with Image.open(img_path) as img:
            rgb = np.ascontiguousarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as m_img:
            mask_raw = np.ascontiguousarray(
                ImageOps.exif_transpose(m_img).convert("L"), dtype=np.uint8
            )

        if rgb.shape[:2] != mask_raw.shape[:2]:
            raise ValueError(
                f"Image/mask dimension mismatch for {img_path.name}: "
                f"{rgb.shape[:2]} vs {mask_raw.shape[:2]}."
            )

        rgb, mask_raw = _pad_pair_to_tile_size(rgb, mask_raw, self.tile_size)
        mask_bin = (mask_raw > 127).astype(np.uint8)

        y0, x0 = self._sample_crop_origin(rgb, mask_bin)
        ts = self.tile_size
        crop_rgb = np.ascontiguousarray(rgb[y0 : y0 + ts, x0 : x0 + ts])
        crop_mask = np.ascontiguousarray(mask_bin[y0 : y0 + ts, x0 : x0 + ts])

        if self.is_train and self.augment:
            if self._rng.random() < 0.5:
                crop_rgb = np.ascontiguousarray(np.flip(crop_rgb, axis=1))
                crop_mask = np.ascontiguousarray(np.flip(crop_mask, axis=1))
            if self._rng.random() < 0.5:
                crop_rgb = np.ascontiguousarray(np.flip(crop_rgb, axis=0))
                crop_mask = np.ascontiguousarray(np.flip(crop_mask, axis=0))
            if self._augmenter is not None and self._rng.random() < self.augment_prob:
                degraded = self._augmenter.apply(crop_rgb, wire_mask=crop_mask)
                crop_rgb = np.ascontiguousarray(degraded.image_rgb, dtype=np.uint8)
                if degraded.wire_mask is not None:
                    crop_mask = np.ascontiguousarray((degraded.wire_mask > 0).astype(np.uint8))

        img_chw = normalize_rgb_chw(crop_rgb)
        mask_chw = crop_mask.astype(np.float32)[None, :, :]
        return torch.from_numpy(img_chw), torch.from_numpy(mask_chw)


class SoftDiceLoss(nn.Module):
    """Per-sample soft Dice loss operating on raw logits."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice = (2.0 * intersection + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()


class UnetWireModule(nn.Module):
    """Thin wrapper around ``smp.UnetPlusPlus`` emitting raw binary wire logits."""

    def __init__(
        self,
        encoder_name: str = "mobilenet_v3_large",
        encoder_weights: str | None = "imagenet",
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        smp_encoder = resolve_smp_encoder_name(encoder_name)
        smp_weights: str | bool | None = encoder_weights
        if smp_encoder.startswith("tu-"):
            if encoder_weights is None or encoder_weights is False:
                # SMP get_encoder checks `weights is not None`, so False must map to None.
                smp_weights = None
            elif encoder_weights is True or encoder_weights == "imagenet":
                smp_weights = True
            else:
                raise ValueError(
                    f"Unsupported encoder_weights {encoder_weights!r} for timm encoder "
                    f"{smp_encoder!r}; expected 'imagenet', bool, or None."
                )
        elif encoder_weights is False:
            smp_weights = None
        self.smp_encoder_name = smp_encoder
        self.model = smp.UnetPlusPlus(
            encoder_name=smp_encoder,
            encoder_weights=smp_weights,
            in_channels=3,
            classes=1,
            activation=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@torch.no_grad()
def _evaluate_val_iou(
    model: nn.Module,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    total_inter = 0.0
    total_union = 0.0
    for images, masks in val_loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        masks = masks.to(device, non_blocking=(device.type == "cuda"))
        logits = model(images)
        preds = (torch.sigmoid(logits) >= 0.5).to(torch.float32)
        total_inter += float((preds * masks).sum().item())
        total_union += float(((preds + masks) > 0.0).to(torch.float32).sum().item())
    if total_union == 0.0:
        return 0.0
    return total_inter / total_union


def train_unet_wire(cfg: UnetTrainConfig) -> Path:
    """Train U-Net++ wire segmenter and save the best Val Wire IoU checkpoint."""
    if cfg.tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {cfg.tile_size}.")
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

    train_ds = TiledStrokeDataset(
        cfg.data_dir,
        split="train",
        tile_size=cfg.tile_size,
        is_train=True,
        augment=not cfg.smoke,
        seed=cfg.seed,
    )
    val_ds = TiledStrokeDataset(
        cfg.data_dir,
        split="val",
        tile_size=cfg.tile_size,
        is_train=False,
        augment=False,
        seed=cfg.seed,
    )
    if len(train_ds) < 2:
        raise ValueError(
            "U-Net++ training requires at least 2 training samples due to BatchNorm layers; "
            f"got {len(train_ds)}."
        )

    effective_batch = min(cfg.batch_size, len(train_ds))
    drop_last = len(train_ds) > effective_batch and (len(train_ds) % effective_batch == 1)
    dl_workers = 2 if (device.type == "cuda" and not cfg.smoke) else 0
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=effective_batch,
        shuffle=True,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=drop_last,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UnetWireModule(
        encoder_name=cfg.encoder_name,
        encoder_weights=cfg.encoder_weights,
    ).to(device)
    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = SoftDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_iou = -1.0
    best_epoch = -1
    best_ckpt_path = out_dir / "unet_wire_best.pt"
    history: list[dict[str, float | int]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=use_amp)
            masks = masks.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        train_loss = running_loss / max(1, steps)
        val_iou = _evaluate_val_iou(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_iou": val_iou})

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "encoder_name": cfg.encoder_name,
                    "tile_size": cfg.tile_size,
                    "in_channels": 3,
                    "classes": 1,
                    "epoch": epoch,
                    "val_iou": val_iou,
                    "imagenet_mean": [0.485, 0.456, 0.406],
                    "imagenet_std": [0.229, 0.224, 0.225],
                },
                best_ckpt_path,
            )

    metrics_payload: dict[str, Any] = {
        "encoder_name": cfg.encoder_name,
        "tile_size": cfg.tile_size,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_iou": best_val_iou,
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return best_ckpt_path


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


def export_unet_onnx(
    checkpoint_path: Path,
    out_onnx_path: Path,
    *,
    encoder_name: str = "mobilenet_v3_large",
    tile_size: int = 256,
    tolerance: float = 1e-4,
) -> ParityReport:
    """Export a U-Net++ checkpoint to single-file opset-17 ONNX and verify FP32 parity."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        resolved_encoder = str(ckpt.get("encoder_name") or encoder_name)
        resolved_tile_size = int(ckpt.get("tile_size") or tile_size)
    else:
        state_dict = ckpt
        resolved_encoder = encoder_name
        resolved_tile_size = tile_size

    model = UnetWireModule(encoder_name=resolved_encoder, encoder_weights=None)
    model.load_state_dict(state_dict, strict=True)
    model.to(device="cpu", dtype=torch.float32)
    model.eval()

    onnx_file = Path(out_onnx_path)
    onnx_file.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, resolved_tile_size, resolved_tile_size, dtype=torch.float32)

    # Pass dynamo=False so PyTorch 2.5+ honors legacy dynamic_axes with zero .onnx.data sidecars.
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_file),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    _assert_no_external_data(onnx_file)
    onnx.checker.check_model(str(onnx_file))

    rng = np.random.default_rng(0)
    sample_np = rng.standard_normal((2, 3, resolved_tile_size, resolved_tile_size)).astype(
        np.float32
    )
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
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "SoftDiceLoss",
    "TiledStrokeDataset",
    "UnetTrainConfig",
    "UnetWireModule",
    "discover_stroke_pairs",
    "export_unet_onnx",
    "normalize_rgb_chw",
    "resolve_smp_encoder_name",
    "train_unet_wire",
]

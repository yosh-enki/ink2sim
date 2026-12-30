"""PARSeq-inspired ViT engineering OCR trainer and static-graph ONNX exporter."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from ink2sim.stages.ocr.parseq_ocr import decode_parseq_logits
from training.models.parity import ParityReport, assert_onnx_parity

EOS_ID = 0
CHARSET: tuple[str, ...] = ENGINEERING_CHARSET
BOS_ID = len(CHARSET) + 1
PAD_ID = len(CHARSET) + 2
VOCAB_SIZE = len(CHARSET) + 3
DEFAULT_IMG_HEIGHT = 32
DEFAULT_IMG_WIDTH = 128
DEFAULT_MAX_LEN = 24


@dataclass
class ParseqTrainConfig:
    """Configuration for PARSeq engineering OCR training."""

    data_dir: Path
    out_dir: Path
    encoder_name: str = "vit_tiny_patch16_224"
    pretrained_encoder: bool = True
    img_height: int = DEFAULT_IMG_HEIGHT
    img_width: int = DEFAULT_IMG_WIDTH
    max_len: int = DEFAULT_MAX_LEN
    decoder_layers: int = 2
    num_heads: int = 6
    dropout: float = 0.1
    epochs: int = 30
    batch_size: int = 64
    lr: float = 5e-4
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


def preprocess_ocr_crop(
    rgb_u8: np.ndarray,
    *,
    img_height: int = DEFAULT_IMG_HEIGHT,
    img_width: int = DEFAULT_IMG_WIDTH,
) -> np.ndarray:
    """Resize and normalize an RGB crop identically to ``ParseqOcrAdapter``."""
    ch, cw = rgb_u8.shape[:2]
    interp = cv2.INTER_AREA if (ch > img_height and cw > img_width) else cv2.INTER_LINEAR
    resized = cv2.resize(
        np.ascontiguousarray(rgb_u8),
        (int(img_width), int(img_height)),
        interpolation=interp,
    )
    normalized = (
        resized.astype(np.float32) / np.float32(255.0) - np.float32(0.5)
    ) / np.float32(0.5)
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)), dtype=np.float32)


def encode_text(
    text: str,
    *,
    max_len: int = DEFAULT_MAX_LEN,
    charset: Sequence[str] = ENGINEERING_CHARSET,
) -> list[int]:
    """Encode engineering label text to ``max_len`` token IDs ending with ``<eos>`` + ``<pad>``."""
    if max_len < 2:
        raise ValueError(f"max_len must be at least 2, got {max_len}.")
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}
    pad_id = len(charset) + 2

    tokens = [char_to_id[ch] for ch in text.strip() if ch in char_to_id]
    tokens = tokens[: max_len - 1]
    tokens.append(EOS_ID)
    while len(tokens) < max_len:
        tokens.append(pad_id)
    return tokens


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


class OcrCropsDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Loads Task 6 ``export_ocr_crops_dataset`` JSONL splits."""

    def __init__(
        self,
        data_dir: Path,
        *,
        split: str = "train",
        img_height: int = DEFAULT_IMG_HEIGHT,
        img_width: int = DEFAULT_IMG_WIDTH,
        max_len: int = DEFAULT_MAX_LEN,
        charset: Sequence[str] = ENGINEERING_CHARSET,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_len = int(max_len)
        self.charset = tuple(charset)
        self.augment = augment
        self._rng = np.random.default_rng(seed)

        jsonl_path = self.data_dir / "labels" / f"{split}.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"OCR labels JSONL not found: {jsonl_path}")

        records: list[tuple[Path, str]] = []
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_path = Path(row["image"])
            if not img_path.is_absolute():
                img_path = self.data_dir / img_path
            if not img_path.is_file():
                raise FileNotFoundError(f"OCR crop image missing: {img_path}")
            records.append((img_path, str(row["text"])))

        if not records:
            raise ValueError(f"No {split!r} OCR crop samples found in {jsonl_path}.")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        img_path, text = self.records[index]
        with Image.open(img_path) as img:
            rgb = np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)

        if self.augment:
            alpha = float(self._rng.uniform(0.85, 1.15))
            beta = float(self._rng.uniform(-15.0, 15.0))
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
            if self._rng.random() < 0.25:
                rgb = cv2.GaussianBlur(rgb, (3, 3), sigmaX=0.6)

        chw = preprocess_ocr_crop(rgb, img_height=self.img_height, img_width=self.img_width)
        target_ids = encode_text(text, max_len=self.max_len, charset=self.charset)
        return (
            torch.from_numpy(chw),
            torch.tensor(target_ids, dtype=torch.long),
            text,
        )


def sample_permuted_ar_mask(
    seq_len: int,
    device: torch.device,
    *,
    permute: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a ``(T, T + 1)`` two-stream PARSeq mask and its permutation ranks.

    Context columns are ``[<bos>, target_0, ..., target_{T-1}]``. Query slot ``i``
    may always attend to ``<bos>`` (column ``0``) and may attend to target column
    ``j + 1`` strictly iff ``ranks[j] < ranks[i]`` — never to ``j == i`` or any
    later-ranked target token.
    """
    order = (
        torch.randperm(seq_len, device=device) if permute else torch.arange(seq_len, device=device)
    )
    ranks = torch.argsort(order)
    # Strict < prevents self-leakage (j == i) and future-token leakage in permuted order.
    allow_targets = ranks.unsqueeze(0) < ranks.unsqueeze(1)  # [T, T]: (i, j)
    allow_bos = torch.ones((seq_len, 1), dtype=torch.bool, device=device)
    allow = torch.cat([allow_bos, allow_targets], dim=1)  # [T, T + 1]
    mask = torch.full((seq_len, seq_len + 1), float("-inf"), dtype=torch.float32, device=device)
    mask.masked_fill_(allow, 0.0)
    return mask, ranks


class _ParseqTwoStreamLayer(nn.Module):
    """Single PARSeq decoder layer shared by two-stream AR training and static inference."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ca = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        memory: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_norm = self.norm_sa(queries)
        c_norm = self.norm_sa(context)
        mask = (
            attn_mask.to(dtype=q_norm.dtype)
            if (attn_mask is not None and attn_mask.is_floating_point())
            else attn_mask
        )
        sa_out = self.self_attn(
            q_norm, c_norm, c_norm, attn_mask=mask, need_weights=False
        )[0]
        queries = queries + self.dropout(sa_out)
        ca_q = self.norm_ca(queries)
        ca_out = self.cross_attn(ca_q, memory, memory, need_weights=False)[0]
        queries = queries + self.dropout(ca_out)
        return queries + self.dropout(self.ffn(self.norm_ffn(queries)))


class ParseqEngineeringModel(nn.Module):
    """ViT patch encoder + two-stream PARSeq decoder with static single-pass ONNX inference."""

    def __init__(
        self,
        *,
        encoder_name: str = "vit_tiny_patch16_224",
        pretrained_encoder: bool = True,
        img_height: int = DEFAULT_IMG_HEIGHT,
        img_width: int = DEFAULT_IMG_WIDTH,
        max_len: int = DEFAULT_MAX_LEN,
        vocab_size: int = VOCAB_SIZE,
        bos_id: int | None = None,
        decoder_layers: int = 2,
        num_heads: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_len = int(max_len)
        self.vocab_size = int(vocab_size)
        self.bos_id = int(self.vocab_size - 2 if bos_id is None else bos_id)
        if not (0 <= self.bos_id < self.vocab_size):
            raise ValueError(f"bos_id={self.bos_id} out of range [0, {self.vocab_size - 1}].")
        self.decoder_layers = int(decoder_layers)
        self.num_heads = int(num_heads)
        self.dropout_p = float(dropout)

        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained_encoder,
            img_size=(self.img_height, self.img_width),
            patch_size=(4, 8),
            num_classes=0,
            global_pool="",
        )
        embed_dim = int(self.encoder.num_features)
        if embed_dim % self.num_heads != 0:
            raise ValueError(
                f"Encoder embed_dim={embed_dim} must be divisible by num_heads={self.num_heads}."
            )
        self.num_prefix_tokens = int(getattr(self.encoder, "num_prefix_tokens", 1))
        self.token_embed = nn.Embedding(self.vocab_size, embed_dim)
        self.pos_queries = nn.Parameter(torch.empty(1, self.max_len, embed_dim))
        self.bos_pos = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.trunc_normal_(self.pos_queries, std=0.02)
        nn.init.trunc_normal_(self.bos_pos, std=0.02)
        self.token_dropout = nn.Dropout(self.dropout_p)
        self.register_buffer("_bos_token", torch.tensor([[self.bos_id]], dtype=torch.long))

        self.decoder = nn.ModuleList(
            _ParseqTwoStreamLayer(embed_dim=embed_dim, num_heads=self.num_heads, dropout=dropout)
            for _ in range(self.decoder_layers)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, self.vocab_size)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.encoder.forward_features(images)
        return feats[:, self.num_prefix_tokens :, :]

    def forward(
        self,
        images: torch.Tensor,
        tgt_tokens: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = images.shape[0]
        memory = self.encode(images)
        queries = self.pos_queries.expand(bsz, -1, -1)
        bos_ctx = self.token_embed(self._bos_token.expand(bsz, 1)) + self.bos_pos

        if tgt_tokens is not None:
            if tgt_tokens.shape != (bsz, self.max_len):
                raise ValueError(
                    f"Expected tgt_tokens shape {(bsz, self.max_len)}, "
                    f"got {tuple(tgt_tokens.shape)}."
                )
            if tgt_mask is None or tuple(tgt_mask.shape) != (self.max_len, self.max_len + 1):
                raise ValueError(
                    f"Two-stream AR forward requires tgt_mask of shape "
                    f"{(self.max_len, self.max_len + 1)}."
                )
            # Context stays strictly unmixed across layers so no target token can leak via <bos>.
            tgt_ctx = self.token_dropout(self.token_embed(tgt_tokens) + queries)
            context = torch.cat([bos_ctx, tgt_ctx], dim=1)
            attn_mask: torch.Tensor | None = tgt_mask
        else:
            # Static parallel path: every query attends solely to <bos> and visual memory.
            context = bos_ctx
            attn_mask = None

        hidden = queries
        for layer in self.decoder:
            hidden = layer(hidden, context, memory, attn_mask=attn_mask)
        return self.head(self.norm(hidden))


@torch.no_grad()
def _evaluate_val_ocr(
    model: ParseqEngineeringModel,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]],
    criterion: nn.Module,
    charset: Sequence[str],
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    total_edits = 0
    total_chars = 0
    for images, targets, raw_texts in val_loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        targets = targets.to(device, non_blocking=(device.type == "cuda"))
        logits = model(images)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        total_loss += float(loss.item())
        total_batches += 1

        decoded = decode_parseq_logits(logits.cpu().numpy(), charset, eos_id=EOS_ID)
        for (pred_text, _conf), ref_text in zip(decoded, raw_texts, strict=True):
            ref = ref_text.strip()
            total_edits += _levenshtein(pred_text, ref)
            total_chars += max(1, len(ref))

    avg_loss = total_loss / max(1, total_batches)
    cer = float(total_edits) / float(max(1, total_chars))
    return avg_loss, cer


def train_parseq_ocr(cfg: ParseqTrainConfig) -> Path:
    """Train ``ParseqEngineeringModel`` with context-free + permuted AR objectives."""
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

    charset = tuple(ENGINEERING_CHARSET)
    bos_id = len(charset) + 1
    pad_id = len(charset) + 2
    vocab_size = len(charset) + 3

    train_ds = OcrCropsDataset(
        cfg.data_dir,
        split="train",
        img_height=cfg.img_height,
        img_width=cfg.img_width,
        max_len=cfg.max_len,
        charset=charset,
        augment=not cfg.smoke,
        seed=cfg.seed,
    )
    val_ds = OcrCropsDataset(
        cfg.data_dir,
        split="val",
        img_height=cfg.img_height,
        img_width=cfg.img_width,
        max_len=cfg.max_len,
        charset=charset,
        augment=False,
        seed=cfg.seed,
    )

    dl_workers = 2 if (device.type == "cuda" and not cfg.smoke) else 0
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]] = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]] = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = ParseqEngineeringModel(
        encoder_name=cfg.encoder_name,
        pretrained_encoder=cfg.pretrained_encoder,
        img_height=cfg.img_height,
        img_width=cfg.img_width,
        max_len=cfg.max_len,
        vocab_size=vocab_size,
        bos_id=bos_id,
        decoder_layers=cfg.decoder_layers,
        num_heads=cfg.num_heads,
        dropout=cfg.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = -1
    best_val_cer = 1.0
    best_ckpt_path = out_dir / "parseq_ocr_best.pt"
    history: list[dict[str, float | int]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for images, targets, _raw_texts in train_loader:
            images = images.to(device, non_blocking=use_amp)
            targets = targets.to(device, non_blocking=use_amp)
            seq_len = targets.shape[1]
            tgt_mask, _ranks = sample_permuted_ar_mask(seq_len, device=device, permute=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_ctx_free = model(images)
                logits_ar = model(images, tgt_tokens=targets, tgt_mask=tgt_mask)
                loss_cf = criterion(logits_ctx_free.reshape(-1, vocab_size), targets.reshape(-1))
                loss_ar = criterion(logits_ar.reshape(-1, vocab_size), targets.reshape(-1))
                loss = 0.5 * loss_cf + 0.5 * loss_ar
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        train_loss = running_loss / max(1, steps)
        val_loss, val_cer = _evaluate_val_ocr(model, val_loader, criterion, charset, device)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_cer": val_cer}
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_cer = val_cer
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "encoder_name": cfg.encoder_name,
                    "img_height": cfg.img_height,
                    "img_width": cfg.img_width,
                    "max_len": cfg.max_len,
                    "vocab_size": vocab_size,
                    "bos_id": bos_id,
                    "decoder_layers": cfg.decoder_layers,
                    "num_heads": cfg.num_heads,
                    "dropout": cfg.dropout,
                    "charset": list(charset),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_cer": val_cer,
                },
                best_ckpt_path,
            )

    (out_dir / "train_metrics.json").write_text(
        json.dumps(
            {
                "encoder_name": cfg.encoder_name,
                "img_height": cfg.img_height,
                "img_width": cfg.img_width,
                "max_len": cfg.max_len,
                "device": str(device),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_cer": best_val_cer,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return best_ckpt_path


def export_parseq_onnx(
    checkpoint_path: Path,
    out_onnx_path: Path,
    *,
    tolerance: float = 1e-4,
) -> ParityReport:
    """Export ``ParseqEngineeringModel`` to static-graph opset-17 ONNX and verify FP32 parity."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"PARSeq checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    model = ParseqEngineeringModel(
        encoder_name=str(ckpt.get("encoder_name", "vit_tiny_patch16_224")),
        pretrained_encoder=False,
        img_height=int(ckpt.get("img_height", DEFAULT_IMG_HEIGHT)),
        img_width=int(ckpt.get("img_width", DEFAULT_IMG_WIDTH)),
        max_len=int(ckpt.get("max_len", DEFAULT_MAX_LEN)),
        vocab_size=int(ckpt.get("vocab_size", VOCAB_SIZE)),
        bos_id=int(ckpt["bos_id"]) if "bos_id" in ckpt else None,
        decoder_layers=int(ckpt.get("decoder_layers", 2)),
        num_heads=int(ckpt.get("num_heads", 6)),
        dropout=float(ckpt.get("dropout", 0.1)),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device="cpu", dtype=torch.float32).eval()

    onnx_file = Path(out_onnx_path)
    onnx_file.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, model.img_height, model.img_width, dtype=torch.float32)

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
    sample_np = rng.uniform(-1.0, 1.0, size=(2, 3, model.img_height, model.img_width)).astype(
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
    "BOS_ID",
    "CHARSET",
    "DEFAULT_IMG_HEIGHT",
    "DEFAULT_IMG_WIDTH",
    "DEFAULT_MAX_LEN",
    "EOS_ID",
    "OcrCropsDataset",
    "PAD_ID",
    "VOCAB_SIZE",
    "ParseqEngineeringModel",
    "ParseqTrainConfig",
    "encode_text",
    "export_parseq_onnx",
    "preprocess_ocr_crop",
    "sample_permuted_ar_mask",
    "train_parseq_ocr",
]

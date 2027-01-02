"""PARSeq-inspired ViT engineering OCR trainer and static-graph ONNX exporter.

Supports both the frozen ``O0`` baseline (ImageNet ``vit_tiny_patch16_224``, 2-layer
decoder, stretch resize, 1-pass NAR) and Track O upgrades:
- ``O1``: Official ``baudm/parseq`` / ``parseq_tiny`` pretrained STR weights (Apache-2.0)
  transferred verbatim (encoder + decoder + 69/74 engineering characters) with
  differential LR and linear warmup.
- ``O2``: Shared canonical aspect-ratio-preserving pad preprocessing via
  ``ink2sim.stages.ocr.parseq_ocr.preprocess_ocr_crop``.
- ``O3``: Handwritten & camera crop augmentation profiles.
- ``O4``: Static 2-pass NAR -> 1-Step Cloze Refinement exported cleanly to opset-17 ONNX.
- ``O5``: Train-only extra JSONL scaling (Circuit1K + handwritten-font synthetic crops).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from PIL import Image
from timm.models.vision_transformer import VisionTransformer
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from ink2sim.stages.ocr.parseq_ocr import (
    OcrCropPadMode,
    decode_parseq_logits,
    preprocess_ocr_crop,
)
from training.models.parity import ParityReport, assert_onnx_parity

EOS_ID = 0
CHARSET: tuple[str, ...] = ENGINEERING_CHARSET
BOS_ID = len(CHARSET) + 1
PAD_ID = len(CHARSET) + 2
VOCAB_SIZE = len(CHARSET) + 3
DEFAULT_IMG_HEIGHT = 32
DEFAULT_IMG_WIDTH = 128
DEFAULT_MAX_LEN = 24

StrPreset = Literal["none", "parseq_tiny", "parseq"]
OcrAugProfile = Literal["none", "basic", "handwritten_camera"]
SelectBestBy = Literal["val_loss", "val_cer"]

# Official baudm/parseq (Apache-2.0) 94-character training charset (`configs/charset/94_full.yaml`).
BAUDM_PARSEQ_CHARSET_94: str = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)
BAUDM_PARSEQ_URLS: dict[str, str] = {
    "parseq": "https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt",
    "parseq_tiny": "https://github.com/baudm/parseq/releases/download/v1.0.0/parseq_tiny-e7a21b54.pt",
}
_STR_PRESET_SPECS: dict[str, dict[str, int]] = {
    "parseq": {
        "embed_dim": 384,
        "enc_depth": 12,
        "enc_num_heads": 6,
        "dec_depth": 1,
        "dec_num_heads": 12,
    },
    "parseq_tiny": {
        "embed_dim": 192,
        "enc_depth": 12,
        "enc_num_heads": 3,
        "dec_depth": 1,
        "dec_num_heads": 6,
    },
}


@dataclass
class ParseqTrainConfig:
    """Configuration for PARSeq engineering OCR training."""

    data_dir: Path
    out_dir: Path
    encoder_name: str = "vit_tiny_patch16_224"
    pretrained_encoder: bool = True
    str_preset: StrPreset = "none"
    load_pretrained_str: bool = True
    pretrained_str_weights: Path | None = None
    img_height: int = DEFAULT_IMG_HEIGHT
    img_width: int = DEFAULT_IMG_WIDTH
    max_len: int = DEFAULT_MAX_LEN
    decoder_layers: int = 2
    num_heads: int = 6
    dropout: float = 0.1
    refine_iters: int = 0
    crop_pad_mode: OcrCropPadMode = "stretch"
    aug_profile: OcrAugProfile = "basic"
    extra_train_jsonls: tuple[Path, ...] = ()
    epochs: int = 30
    batch_size: int = 64
    lr: float = 5e-4
    encoder_lr_scale: float = 1.0
    warmup_epochs: int = 0
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    select_best_by: SelectBestBy = "val_loss"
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


def _resolve_jsonl_image_path(raw_image: str, jsonl_path: Path, fallback_root: Path) -> Path:
    img_path = Path(raw_image)
    if img_path.is_absolute():
        return img_path
    # Standard layout: <root>/labels/<split>.jsonl -> resolve relative to <root> first.
    candidates = [
        jsonl_path.parent.parent / img_path,
        jsonl_path.parent / img_path,
        fallback_root / img_path,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _apply_basic_crop_aug(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    alpha = float(rng.uniform(0.85, 1.15))
    beta = float(rng.uniform(-15.0, 15.0))
    out = np.clip(rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.6)
    return out


class OcrCropsDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Loads Task 6 ``export_ocr_crops_dataset`` JSONL splits with optional train-only extras."""

    def __init__(
        self,
        data_dir: Path,
        *,
        split: str = "train",
        img_height: int = DEFAULT_IMG_HEIGHT,
        img_width: int = DEFAULT_IMG_WIDTH,
        max_len: int = DEFAULT_MAX_LEN,
        charset: Sequence[str] = ENGINEERING_CHARSET,
        crop_pad_mode: OcrCropPadMode = "stretch",
        augment: bool = False,
        aug_profile: OcrAugProfile = "basic",
        extra_jsonls: Sequence[Path] = (),
        dataset_filter: str | None = None,
        seed: int = 42,
    ) -> None:
        if extra_jsonls and split != "train":
            raise ValueError(
                f"extra_jsonls is only allowed for split='train' to keep val/test frozen; "
                f"got split={split!r}."
            )
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_len = int(max_len)
        self.charset = tuple(charset)
        self.crop_pad_mode: OcrCropPadMode = crop_pad_mode
        self.augment = augment
        self.aug_profile: OcrAugProfile = aug_profile if augment else "none"
        self._rng = np.random.default_rng(seed)
        self._custom_augmenter: Any | None = None
        if self.aug_profile == "handwritten_camera":
            from training.datasets.ocr_augmentations import OcrCropAugmenter

            self._custom_augmenter = OcrCropAugmenter(
                profile="handwritten_camera", seed=seed
            )

        jsonl_paths: list[Path] = [self.data_dir / "labels" / f"{split}.jsonl"]
        jsonl_paths.extend(Path(p) for p in extra_jsonls)

        records: list[tuple[Path, str]] = []
        dataset_names: list[str] = []
        for jsonl_path in jsonl_paths:
            if not jsonl_path.is_file():
                raise FileNotFoundError(f"OCR labels JSONL not found: {jsonl_path}")
            for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                ds_name = str(row.get("dataset_name") or "unknown")
                if dataset_filter is not None and ds_name != dataset_filter:
                    continue
                img_path = _resolve_jsonl_image_path(
                    str(row["image"]), jsonl_path, self.data_dir
                )
                if not img_path.is_file():
                    raise FileNotFoundError(f"OCR crop image missing: {img_path}")
                records.append((img_path, str(row["text"])))
                dataset_names.append(ds_name)

        if not records:
            raise ValueError(
                f"No {split!r} OCR crop samples found in {[str(p) for p in jsonl_paths]}."
            )
        self.records = records
        self.dataset_names = dataset_names

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        img_path, text = self.records[index]
        with Image.open(img_path) as img:
            rgb = np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)

        if self.aug_profile == "basic":
            rgb = _apply_basic_crop_aug(rgb, self._rng)
        elif self._custom_augmenter is not None:
            rgb = self._custom_augmenter.apply(rgb)

        chw = preprocess_ocr_crop(
            rgb,
            img_height=self.img_height,
            img_width=self.img_width,
            pad_mode=self.crop_pad_mode,
        )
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


def build_cloze_attn_mask(
    tokens: torch.Tensor,
    *,
    num_heads: int,
    eos_id: int = EOS_ID,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build static ONNX-compatible ``(B * H, T, T)`` additive cloze attention mask.

    ``tokens`` has shape ``(B, T)`` representing ``[tok_0, ..., tok_{T-1}]`` (context is
    ``[<bos>, tok_0, ..., tok_{T-2}]`` of length ``T``). Query ``i`` may attend to ``<bos>``
    (column ``0``) and all other context positions ``c != i + 1`` strictly before the first
    ``<eos>`` token — preventing self-leakage and post-EOS noise propagation.
    """
    bsz, seq_len = tokens.shape
    device = tokens.device

    # Context columns: [bos_placeholder=-1, tok_0, ..., tok_{T-2}]
    bos_col = torch.full((bsz, 1), -1, dtype=tokens.dtype, device=device)
    ctx_tokens = torch.cat([bos_col, tokens[:, :-1]], dim=1)  # [B, T]
    is_eos = (ctx_tokens == eos_id).to(torch.int64)
    eos_blocked = torch.cumsum(is_eos, dim=1) > 0  # [B, T]; col 0 is always False

    # Self-mask: block col j == i + 1 (query i's own token in ctx_tokens).
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)  # [T, 1]
    c_idx = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, T]
    self_blocked = c_idx == (q_idx + 1)  # [T, T]

    blocked = self_blocked.unsqueeze(0) | eos_blocked.unsqueeze(1)  # [B, T, T]
    mask_val = -1e4 if dtype == torch.float16 else -1e9
    zero = torch.zeros((), dtype=dtype, device=device)
    neg = torch.full((), mask_val, dtype=dtype, device=device)
    mask_bt = torch.where(blocked, neg, zero)  # [B, T, T]
    return (
        mask_bt.unsqueeze(1)
        .expand(bsz, int(num_heads), seq_len, seq_len)
        .reshape(bsz * int(num_heads), seq_len, seq_len)
    )


class _ParseqTwoStreamLayer(nn.Module):
    """Single PARSeq decoder layer shared by two-stream AR/cloze training and static inference."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float,
        *,
        separate_stream_norms: bool = False,
    ) -> None:
        super().__init__()
        self.separate_stream_norms = bool(separate_stream_norms)
        if self.separate_stream_norms:
            self.norm_q = nn.LayerNorm(embed_dim)
            self.norm_c = nn.LayerNorm(embed_dim)
        else:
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
        if self.separate_stream_norms:
            q_norm = self.norm_q(queries)
            c_norm = self.norm_c(context)
        else:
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
    """ViT patch encoder + two-stream PARSeq decoder with optional 2-pass cloze refinement."""

    def __init__(
        self,
        *,
        encoder_name: str = "vit_tiny_patch16_224",
        pretrained_encoder: bool = True,
        str_preset: StrPreset = "none",
        load_pretrained_str: bool = False,
        pretrained_str_weights: Path | None = None,
        target_charset: Sequence[str] = ENGINEERING_CHARSET,
        img_height: int = DEFAULT_IMG_HEIGHT,
        img_width: int = DEFAULT_IMG_WIDTH,
        max_len: int = DEFAULT_MAX_LEN,
        vocab_size: int = VOCAB_SIZE,
        bos_id: int | None = None,
        decoder_layers: int = 2,
        num_heads: int = 6,
        dropout: float = 0.1,
        refine_iters: int = 0,
    ) -> None:
        super().__init__()
        if str_preset not in ("none", "parseq_tiny", "parseq"):
            raise ValueError(
                f"Unsupported str_preset {str_preset!r}; "
                "expected 'none', 'parseq_tiny', or 'parseq'."
            )
        if refine_iters < 0:
            raise ValueError(f"refine_iters must be non-negative, got {refine_iters}.")

        self.str_preset: StrPreset = str_preset
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.max_len = int(max_len)
        self.vocab_size = int(vocab_size)
        self.bos_id = int(self.vocab_size - 2 if bos_id is None else bos_id)
        if not (0 <= self.bos_id < self.vocab_size):
            raise ValueError(f"bos_id={self.bos_id} out of range [0, {self.vocab_size - 1}].")
        self.dropout_p = float(dropout)
        self.refine_iters = int(refine_iters)

        if str_preset == "none":
            self.encoder_name = encoder_name
            self.decoder_layers = int(decoder_layers)
            self.num_heads = int(num_heads)
            self.separate_stream_norms = False
            self.scale_token_embed = False
            self.use_bos_pos = True
            self.encoder: nn.Module = timm.create_model(
                encoder_name,
                pretrained=pretrained_encoder,
                img_size=(self.img_height, self.img_width),
                patch_size=(4, 8),
                num_classes=0,
                global_pool="",
            )
            embed_dim = int(self.encoder.num_features)
            self.num_prefix_tokens = int(getattr(self.encoder, "num_prefix_tokens", 1))
        else:
            spec = _STR_PRESET_SPECS[str_preset]
            self.encoder_name = f"baudm_{str_preset}"
            embed_dim = spec["embed_dim"]
            self.decoder_layers = spec["dec_depth"]
            self.num_heads = spec["dec_num_heads"]
            self.separate_stream_norms = True
            self.scale_token_embed = True
            self.use_bos_pos = False
            self.encoder = VisionTransformer(
                img_size=(self.img_height, self.img_width),
                patch_size=(4, 8),
                in_chans=3,
                embed_dim=embed_dim,
                depth=spec["enc_depth"],
                num_heads=spec["enc_num_heads"],
                mlp_ratio=4.0,
                qkv_bias=True,
                num_classes=0,
                global_pool="",
                class_token=False,
            )
            self.num_prefix_tokens = 0

        self.embed_dim = embed_dim
        if embed_dim % self.num_heads != 0:
            raise ValueError(
                f"Encoder embed_dim={embed_dim} must be divisible by num_heads={self.num_heads}."
            )

        self.token_embed = nn.Embedding(self.vocab_size, embed_dim)
        self.pos_queries = nn.Parameter(torch.empty(1, self.max_len, embed_dim))
        nn.init.trunc_normal_(self.pos_queries, std=0.02)
        if self.use_bos_pos:
            self.bos_pos: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, embed_dim))
            nn.init.trunc_normal_(self.bos_pos, std=0.02)
        else:
            self.register_parameter("bos_pos", None)
        self.token_dropout = nn.Dropout(self.dropout_p)
        self.register_buffer("_bos_token", torch.tensor([[self.bos_id]], dtype=torch.long))

        # Precomputed [1, T, T] boolean self-block mask for static ONNX cloze refinement.
        q_idx = torch.arange(self.max_len, dtype=torch.long).unsqueeze(1)
        c_idx = torch.arange(self.max_len, dtype=torch.long).unsqueeze(0)
        self.register_buffer("_cloze_self_block", (c_idx == (q_idx + 1)).unsqueeze(0))

        self.decoder = nn.ModuleList(
            _ParseqTwoStreamLayer(
                embed_dim=embed_dim,
                num_heads=self.num_heads,
                dropout=dropout,
                separate_stream_norms=self.separate_stream_norms,
            )
            for _ in range(self.decoder_layers)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, self.vocab_size)

        self.transfer_summary: dict[str, Any] | None = None
        if str_preset != "none" and load_pretrained_str:
            src_sd = load_baudm_parseq_state_dict(
                str_preset, weights_path=pretrained_str_weights
            )
            self.transfer_summary = load_baudm_parseq_weights(
                self, src_sd, target_charset=target_charset
            )

    def _embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        emb = self.token_embed(tokens)
        if self.scale_token_embed:
            return emb * math.sqrt(self.embed_dim)
        return emb

    def _make_bos_context(self, bsz: int) -> torch.Tensor:
        bos_ctx = self._embed_tokens(self._bos_token.expand(bsz, 1))
        if self.bos_pos is not None:
            bos_ctx = bos_ctx + self.bos_pos
        return bos_ctx

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.encoder.forward_features(images)
        if self.num_prefix_tokens > 0:
            return feats[:, self.num_prefix_tokens :, :]
        return feats

    def _run_decoder(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        memory: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden = queries
        for layer in self.decoder:
            hidden = layer(hidden, context, memory, attn_mask=attn_mask)
        return self.head(self.norm(hidden))

    def _build_cloze_mask_for_ctx(
        self,
        pred_tokens: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build ONNX-friendly ``(B * H, T, T)`` mask for ``[<bos>, pred_0, ..., pred_{T-2}]``."""
        bsz = pred_tokens.shape[0]
        device = pred_tokens.device
        # Column 0 is <bos> (never EOS); columns 1..T-1 are pred_tokens[:, :T-1].
        zeros_col = torch.zeros((bsz, 1), dtype=torch.int64, device=device)
        is_eos = (pred_tokens == EOS_ID).to(torch.int64)
        eos_flags = torch.cat([zeros_col, is_eos], dim=1)  # [B, T]
        eos_blocked = torch.cumsum(eos_flags, dim=1) > 0  # [B, T]
        blocked = self._cloze_self_block | eos_blocked.unsqueeze(1)  # [B, T, T]
        mask_val = -1e4 if dtype == torch.float16 else -1e9
        zero = torch.zeros((), dtype=dtype, device=device)
        neg = torch.full((), mask_val, dtype=dtype, device=device)
        mask_bt = torch.where(blocked, neg, zero)
        return (
            mask_bt.unsqueeze(1)
            .expand(bsz, self.num_heads, self.max_len, self.max_len)
            .reshape(bsz * self.num_heads, self.max_len, self.max_len)
        )

    def forward_cloze_teacher(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        *,
        memory: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced cloze refinement pass with strict zero self-leakage and EOS masking."""
        bsz = images.shape[0]
        if targets.shape != (bsz, self.max_len):
            raise ValueError(
                f"Expected targets shape {(bsz, self.max_len)}, got {tuple(targets.shape)}."
            )
        mem = self.encode(images) if memory is None else memory
        queries = self.pos_queries.expand(bsz, -1, -1)
        bos_ctx = self._make_bos_context(bsz)
        prev_tokens = targets[:, :-1]
        char_ctx = self._embed_tokens(prev_tokens) + queries[:, :-1, :]
        context = self.token_dropout(torch.cat([bos_ctx, char_ctx], dim=1))
        cloze_mask = self._build_cloze_mask_for_ctx(prev_tokens, dtype=queries.dtype)
        return self._run_decoder(self.token_dropout(queries), context, mem, attn_mask=cloze_mask)

    def forward_from_memory(
        self,
        memory: torch.Tensor,
        tgt_tokens: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = memory.shape[0]
        queries = self.pos_queries.expand(bsz, -1, -1)
        bos_ctx = self._make_bos_context(bsz)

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
            tgt_ctx = self._embed_tokens(tgt_tokens) + queries
            context = self.token_dropout(torch.cat([bos_ctx, tgt_ctx], dim=1))
            return self._run_decoder(self.token_dropout(queries), context, memory, tgt_mask)

        # Pass 1 (Static NAR): every query attends solely to <bos> and visual memory.
        logits = self._run_decoder(queries, bos_ctx, memory, attn_mask=None)

        # Pass 2+ (Static Iterative Cloze Refinement, O4): refine using Pass-1 neighbor tokens.
        for _ in range(self.refine_iters):
            # Restrict Pass-1 argmax to [<eos>, *charset] so <bos>/<pad> are never fed as context.
            pred_prev = logits[:, :-1, : self.bos_id].argmax(dim=-1)
            char_ctx = self._embed_tokens(pred_prev) + queries[:, :-1, :]
            context = torch.cat([bos_ctx, char_ctx], dim=1)
            cloze_mask = self._build_cloze_mask_for_ctx(pred_prev, dtype=queries.dtype)
            logits = self._run_decoder(queries, context, memory, attn_mask=cloze_mask)

        return logits

    def forward(
        self,
        images: torch.Tensor,
        tgt_tokens: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_from_memory(
            self.encode(images), tgt_tokens=tgt_tokens, tgt_mask=tgt_mask
        )


def load_baudm_parseq_state_dict(
    preset: StrPreset,
    *,
    weights_path: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Load official ``baudm/parseq`` (Apache-2.0) weights from disk or verified release URL."""
    if weights_path is not None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Pretrained STR weights not found: {path}")
        raw = torch.load(path, map_location="cpu", weights_only=True)
    else:
        url = BAUDM_PARSEQ_URLS.get(preset)
        if url is None:
            raise ValueError(f"No pretrained URL configured for str_preset={preset!r}.")
        raw = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected state_dict mapping, got {type(raw).__name__}.")
    return {str(k): v for k, v in raw.items() if isinstance(v, torch.Tensor)}


def load_baudm_parseq_weights(
    model: ParseqEngineeringModel,
    source_state_dict: dict[str, torch.Tensor],
    *,
    target_charset: Sequence[str] = ENGINEERING_CHARSET,
) -> dict[str, Any]:
    """Transfer ``baudm/parseq`` encoder, decoder, pos_queries, and 69/74 charset weights."""
    if model.str_preset == "none":
        raise ValueError(
            "load_baudm_parseq_weights requires str_preset='parseq' or 'parseq_tiny'."
        )
    if model.decoder_layers != 1 or not model.separate_stream_norms:
        raise ValueError("Target model must have 1-layer separate-stream-norm PARSeq decoder.")

    mapped: dict[str, torch.Tensor] = {}
    for k, v in source_state_dict.items():
        if k.startswith("encoder."):
            mapped[k] = v

    decoder_key_map = {
        "decoder.layers.0.self_attn.in_proj_weight": "decoder.0.self_attn.in_proj_weight",
        "decoder.layers.0.self_attn.in_proj_bias": "decoder.0.self_attn.in_proj_bias",
        "decoder.layers.0.self_attn.out_proj.weight": "decoder.0.self_attn.out_proj.weight",
        "decoder.layers.0.self_attn.out_proj.bias": "decoder.0.self_attn.out_proj.bias",
        "decoder.layers.0.cross_attn.in_proj_weight": "decoder.0.cross_attn.in_proj_weight",
        "decoder.layers.0.cross_attn.in_proj_bias": "decoder.0.cross_attn.in_proj_bias",
        "decoder.layers.0.cross_attn.out_proj.weight": "decoder.0.cross_attn.out_proj.weight",
        "decoder.layers.0.cross_attn.out_proj.bias": "decoder.0.cross_attn.out_proj.bias",
        "decoder.layers.0.linear1.weight": "decoder.0.ffn.0.weight",
        "decoder.layers.0.linear1.bias": "decoder.0.ffn.0.bias",
        "decoder.layers.0.linear2.weight": "decoder.0.ffn.3.weight",
        "decoder.layers.0.linear2.bias": "decoder.0.ffn.3.bias",
        "decoder.layers.0.norm_q.weight": "decoder.0.norm_q.weight",
        "decoder.layers.0.norm_q.bias": "decoder.0.norm_q.bias",
        "decoder.layers.0.norm_c.weight": "decoder.0.norm_c.weight",
        "decoder.layers.0.norm_c.bias": "decoder.0.norm_c.bias",
        "decoder.layers.0.norm1.weight": "decoder.0.norm_ca.weight",
        "decoder.layers.0.norm1.bias": "decoder.0.norm_ca.bias",
        "decoder.layers.0.norm2.weight": "decoder.0.norm_ffn.weight",
        "decoder.layers.0.norm2.bias": "decoder.0.norm_ffn.bias",
        "decoder.norm.weight": "norm.weight",
        "decoder.norm.bias": "norm.bias",
    }
    for src_k, dst_k in decoder_key_map.items():
        if src_k in source_state_dict:
            mapped[dst_k] = source_state_dict[src_k]

    if "pos_queries" in source_state_dict:
        src_pq = source_state_dict["pos_queries"]
        if src_pq.shape[1] < model.max_len:
            raise ValueError(
                f"Source pos_queries length {src_pq.shape[1]} < target max_len {model.max_len}."
            )
        mapped["pos_queries"] = src_pq[:, : model.max_len, :].clone()

    # Load backbone + decoder + pos_queries strictly (excluding vocab-resized embed/head/buffers).
    model_sd = model.state_dict()
    missing_core = [
        k
        for k in model_sd
        if k not in mapped
        and k
        not in {
            "token_embed.weight",
            "head.weight",
            "head.bias",
            "_bos_token",
            "_cloze_self_block",
        }
    ]
    if missing_core:
        raise ValueError(
            f"Incomplete baudm/parseq checkpoint transfer; missing core keys: {missing_core[:8]}"
        )
    model.load_state_dict(mapped, strict=False)

    # Transfer overlapping vocabulary rows for token_embed and head.
    src_char_to_id = {ch: idx + 1 for idx, ch in enumerate(BAUDM_PARSEQ_CHARSET_94)}
    src_bos_id = len(BAUDM_PARSEQ_CHARSET_94) + 1  # 95
    src_pad_id = len(BAUDM_PARSEQ_CHARSET_94) + 2  # 96
    dst_bos_id = len(target_charset) + 1
    dst_pad_id = len(target_charset) + 2

    src_emb = source_state_dict["text_embed.embedding.weight"]
    src_head_w = source_state_dict["head.weight"]
    src_head_b = source_state_dict["head.bias"]

    matched_chars = 0
    new_chars: list[str] = []
    with torch.no_grad():
        emb_std = float(src_emb.std().item()) or 0.02
        head_std = float(src_head_w.std().item()) or 0.02
        head_mean_b = float(src_head_b[1:].mean().item())

        nn.init.trunc_normal_(model.token_embed.weight, std=emb_std)
        nn.init.trunc_normal_(model.head.weight, std=head_std)
        model.head.bias.fill_(head_mean_b)

        # Special tokens: <eos>=0, <bos>, <pad>
        model.token_embed.weight[EOS_ID].copy_(src_emb[0])
        model.token_embed.weight[dst_bos_id].copy_(src_emb[src_bos_id])
        model.token_embed.weight[dst_pad_id].copy_(src_emb[src_pad_id])
        model.head.weight[EOS_ID].copy_(src_head_w[0])
        model.head.bias[EOS_ID].copy_(src_head_b[0])
        # Suppress unused <bos>/<pad> prediction logits cleanly.
        model.head.weight[dst_bos_id].zero_()
        model.head.weight[dst_pad_id].zero_()
        model.head.bias[dst_bos_id].fill_(-10.0)
        model.head.bias[dst_pad_id].fill_(-10.0)

        for idx, ch in enumerate(target_charset):
            dst_id = idx + 1
            src_id = src_char_to_id.get(ch)
            if src_id is not None:
                model.token_embed.weight[dst_id].copy_(src_emb[src_id])
                model.head.weight[dst_id].copy_(src_head_w[src_id])
                model.head.bias[dst_id].copy_(src_head_b[src_id])
                matched_chars += 1
            else:
                new_chars.append(ch)

    return {
        "preset": model.str_preset,
        "transferred_tensors": len(mapped) + 3,
        "matched_chars": matched_chars,
        "new_chars": new_chars,
        "missing_keys": missing_core,
    }


def build_parseq_optimizer_param_groups(
    model: ParseqEngineeringModel,
    *,
    base_lr: float,
    encoder_lr_scale: float = 1.0,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Build AdamW param groups with differential encoder LR and no-decay on norm/bias/embed."""
    if base_lr <= 0.0:
        raise ValueError(f"base_lr must be positive, got {base_lr}.")
    if encoder_lr_scale <= 0.0:
        raise ValueError(f"encoder_lr_scale must be positive, got {encoder_lr_scale}.")

    enc_decay: list[nn.Parameter] = []
    enc_no_decay: list[nn.Parameter] = []
    dec_decay: list[nn.Parameter] = []
    dec_no_decay: list[nn.Parameter] = []

    no_decay_tokens = ("bias", "norm", "pos_embed", "cls_token", "pos_queries", "bos_pos", "embed")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_enc = name.startswith("encoder.")
        is_no_decay = param.ndim <= 1 or any(tok in name for tok in no_decay_tokens)
        if is_enc:
            (enc_no_decay if is_no_decay else enc_decay).append(param)
        else:
            (dec_no_decay if is_no_decay else dec_decay).append(param)

    groups: list[dict[str, Any]] = []
    enc_lr = float(base_lr) * float(encoder_lr_scale)
    dec_lr = float(base_lr)
    for params, lr_val, wd_val in (
        (enc_decay, enc_lr, float(weight_decay)),
        (enc_no_decay, enc_lr, 0.0),
        (dec_decay, dec_lr, float(weight_decay)),
        (dec_no_decay, dec_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr_val, "weight_decay": wd_val})
    return groups


@torch.no_grad()
def _evaluate_val_ocr(
    model: ParseqEngineeringModel,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]],
    criterion: nn.Module,
    charset: Sequence[str],
    device: torch.device,
    *,
    dataset_names: Sequence[str] | None = None,
) -> tuple[float, float, float, dict[str, dict[str, float | int]]]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    total_edits = 0
    total_chars = 0
    total_wrong_words = 0
    total_samples = 0

    by_ds_edits: dict[str, int] = defaultdict(int)
    by_ds_chars: dict[str, int] = defaultdict(int)
    by_ds_wrong: dict[str, int] = defaultdict(int)
    by_ds_count: dict[str, int] = defaultdict(int)

    cursor = 0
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
            edits = _levenshtein(pred_text, ref)
            chars = max(1, len(ref))
            wrong = int(pred_text != ref)
            total_edits += edits
            total_chars += chars
            total_wrong_words += wrong
            total_samples += 1

            if dataset_names is not None and cursor < len(dataset_names):
                ds_name = dataset_names[cursor]
                by_ds_edits[ds_name] += edits
                by_ds_chars[ds_name] += chars
                by_ds_wrong[ds_name] += wrong
                by_ds_count[ds_name] += 1
            cursor += 1

    avg_loss = total_loss / max(1, total_batches)
    cer = float(total_edits) / float(max(1, total_chars))
    wer = float(total_wrong_words) / float(max(1, total_samples))
    per_ds: dict[str, dict[str, float | int]] = {}
    for ds_name in sorted(by_ds_count):
        cnt = by_ds_count[ds_name]
        per_ds[ds_name] = {
            "count": cnt,
            "cer": float(by_ds_edits[ds_name]) / float(max(1, by_ds_chars[ds_name])),
            "wer": float(by_ds_wrong[ds_name]) / float(max(1, cnt)),
        }
    return avg_loss, cer, wer, per_ds


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup = max(0, min(int(warmup_epochs), max(0, epochs - 1)))
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    def _lr_lambda(epoch_idx: int) -> float:
        # epoch_idx runs 0 .. epochs-1 on initial/stepped calls.
        if epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup + 1)
        progress = float(epoch_idx - warmup) / float(max(1, epochs - warmup))
        return max(1e-3, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def train_parseq_ocr(cfg: ParseqTrainConfig) -> Path:
    """Train ``ParseqEngineeringModel`` with context-free, permuted AR, and optional cloze loss."""
    if cfg.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {cfg.epochs}.")
    if cfg.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {cfg.batch_size}.")
    if cfg.lr <= 0.0:
        raise ValueError(f"lr must be positive, got {cfg.lr}.")
    if cfg.select_best_by not in ("val_loss", "val_cer"):
        raise ValueError(
            f"Unsupported select_best_by {cfg.select_best_by!r}; expected 'val_loss' or 'val_cer'."
        )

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
        crop_pad_mode=cfg.crop_pad_mode,
        augment=not cfg.smoke and cfg.aug_profile != "none",
        aug_profile=cfg.aug_profile,
        extra_jsonls=cfg.extra_train_jsonls,
        seed=cfg.seed,
    )
    val_ds = OcrCropsDataset(
        cfg.data_dir,
        split="val",
        img_height=cfg.img_height,
        img_width=cfg.img_width,
        max_len=cfg.max_len,
        charset=charset,
        crop_pad_mode=cfg.crop_pad_mode,
        augment=False,
        aug_profile="none",
        seed=cfg.seed,
    )

    dl_workers = min(6, os.cpu_count() or 2) if (device.type == "cuda" and not cfg.smoke) else 0
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]] = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(dl_workers > 0),
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]] = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=dl_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(dl_workers > 0),
    )

    model = ParseqEngineeringModel(
        encoder_name=cfg.encoder_name,
        pretrained_encoder=cfg.pretrained_encoder,
        str_preset=cfg.str_preset,
        load_pretrained_str=cfg.load_pretrained_str,
        pretrained_str_weights=cfg.pretrained_str_weights,
        target_charset=charset,
        img_height=cfg.img_height,
        img_width=cfg.img_width,
        max_len=cfg.max_len,
        vocab_size=vocab_size,
        bos_id=bos_id,
        decoder_layers=cfg.decoder_layers,
        num_heads=cfg.num_heads,
        dropout=cfg.dropout,
        refine_iters=cfg.refine_iters,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    if cfg.encoder_lr_scale == 1.0 and cfg.str_preset == "none":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
    else:
        param_groups = build_parseq_optimizer_param_groups(
            model,
            base_lr=cfg.lr,
            encoder_lr_scale=cfg.encoder_lr_scale,
            weight_decay=cfg.weight_decay,
        )
        optimizer = torch.optim.AdamW(param_groups)

    scheduler = _build_lr_scheduler(
        optimizer, epochs=cfg.epochs, warmup_epochs=cfg.warmup_epochs
    )

    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = float("inf")
    best_val_loss = float("inf")
    best_val_cer = 1.0
    best_val_wer = 1.0
    best_epoch = -1
    best_per_ds: dict[str, dict[str, float | int]] = {}
    best_ckpt_path = out_dir / "parseq_ocr_best.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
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
                # Share visual encoder memory across context-free, AR, and cloze passes.
                memory = model.encode(images)
                logits_ctx_free = model.forward_from_memory(memory)
                logits_ar = model.forward_from_memory(
                    memory, tgt_tokens=targets, tgt_mask=tgt_mask
                )
                loss_cf = criterion(logits_ctx_free.reshape(-1, vocab_size), targets.reshape(-1))
                loss_ar = criterion(logits_ar.reshape(-1, vocab_size), targets.reshape(-1))
                if cfg.refine_iters > 0:
                    logits_cloze = model.forward_cloze_teacher(images, targets, memory=memory)
                    loss_cloze = criterion(
                        logits_cloze.reshape(-1, vocab_size), targets.reshape(-1)
                    )
                    loss = (loss_cf + loss_ar + loss_cloze) / 3.0
                else:
                    loss = 0.5 * loss_cf + 0.5 * loss_ar
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        train_loss = running_loss / max(1, steps)
        val_loss, val_cer, val_wer, per_ds = _evaluate_val_ocr(
            model, val_loader, criterion, charset, device, dataset_names=val_ds.dataset_names
        )
        ep_sec = time.perf_counter() - ep_t0
        cghd_cer = per_ds.get("cghd", {}).get("cer")
        dig_cer = per_ds.get("digitize_hcd", {}).get("cer")
        cghd_s = f"{cghd_cer:.4f}" if isinstance(cghd_cer, float) else "n/a"
        dig_s = f"{dig_cer:.4f}" if isinstance(dig_cer, float) else "n/a"
        print(
            f"[ep {epoch:02d}/{cfg.epochs:02d}] "
            f"loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_cer={val_cer:.4f} val_wer={val_wer:.4f} "
            f"cghd={cghd_s} dig={dig_s} ({ep_sec:.1f}s)",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_cer": val_cer,
                "val_wer": val_wer,
                "per_dataset_val": per_ds,
            }
        )

        cur_score = val_cer if cfg.select_best_by == "val_cer" else val_loss
        is_better = (cur_score < best_score) or (
            cur_score == best_score and val_loss < best_val_loss
        )
        if is_better:
            best_score = cur_score
            best_val_loss = val_loss
            best_val_cer = val_cer
            best_val_wer = val_wer
            best_epoch = epoch
            best_per_ds = per_ds
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "encoder_name": model.encoder_name,
                    "str_preset": model.str_preset,
                    "img_height": cfg.img_height,
                    "img_width": cfg.img_width,
                    "max_len": cfg.max_len,
                    "vocab_size": vocab_size,
                    "bos_id": bos_id,
                    "decoder_layers": model.decoder_layers,
                    "num_heads": model.num_heads,
                    "dropout": cfg.dropout,
                    "refine_iters": model.refine_iters,
                    "crop_pad_mode": cfg.crop_pad_mode,
                    "aug_profile": cfg.aug_profile,
                    "charset": list(charset),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_cer": val_cer,
                    "val_wer": val_wer,
                    "per_dataset_val": per_ds,
                },
                best_ckpt_path,
            )

    (out_dir / "train_metrics.json").write_text(
        json.dumps(
            {
                "encoder_name": model.encoder_name,
                "str_preset": model.str_preset,
                "crop_pad_mode": cfg.crop_pad_mode,
                "aug_profile": cfg.aug_profile,
                "refine_iters": model.refine_iters,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "img_height": cfg.img_height,
                "img_width": cfg.img_width,
                "max_len": cfg.max_len,
                "device": str(device),
                "select_best_by": cfg.select_best_by,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_cer": best_val_cer,
                "best_val_wer": best_val_wer,
                "best_per_dataset_val": best_per_ds,
                "transfer_summary": model.transfer_summary,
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
    str_preset: StrPreset = str(ckpt.get("str_preset", "none"))  # type: ignore[assignment]
    model = ParseqEngineeringModel(
        encoder_name=str(ckpt.get("encoder_name", "vit_tiny_patch16_224")),
        pretrained_encoder=False,
        str_preset=str_preset,
        load_pretrained_str=False,
        img_height=int(ckpt.get("img_height", DEFAULT_IMG_HEIGHT)),
        img_width=int(ckpt.get("img_width", DEFAULT_IMG_WIDTH)),
        max_len=int(ckpt.get("max_len", DEFAULT_MAX_LEN)),
        vocab_size=int(ckpt.get("vocab_size", VOCAB_SIZE)),
        bos_id=int(ckpt["bos_id"]) if "bos_id" in ckpt else None,
        decoder_layers=int(ckpt.get("decoder_layers", 2)),
        num_heads=int(ckpt.get("num_heads", 6)),
        dropout=float(ckpt.get("dropout", 0.1)),
        refine_iters=int(ckpt.get("refine_iters", 0)),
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
    "BAUDM_PARSEQ_CHARSET_94",
    "BAUDM_PARSEQ_URLS",
    "BOS_ID",
    "CHARSET",
    "DEFAULT_IMG_HEIGHT",
    "DEFAULT_IMG_WIDTH",
    "DEFAULT_MAX_LEN",
    "EOS_ID",
    "OcrAugProfile",
    "OcrCropsDataset",
    "PAD_ID",
    "ParseqEngineeringModel",
    "ParseqTrainConfig",
    "SelectBestBy",
    "StrPreset",
    "VOCAB_SIZE",
    "build_cloze_attn_mask",
    "build_parseq_optimizer_param_groups",
    "encode_text",
    "export_parseq_onnx",
    "load_baudm_parseq_state_dict",
    "load_baudm_parseq_weights",
    "preprocess_ocr_crop",
    "sample_permuted_ar_mask",
    "train_parseq_ocr",
]

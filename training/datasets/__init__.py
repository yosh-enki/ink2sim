"""Harmonized dataset schema, leakage guard, harmonizers, exporters, and CLI."""

from training.datasets.augmentations import AugmentedSample, CameraDegradationAugmenter
from training.datasets.cghd import harmonize_cghd
from training.datasets.circuit1k import CIRCUIT1K_CAVEATS, harmonize_circuit1k
from training.datasets.digitize_hcd import harmonize_digitize_hcd
from training.datasets.port_crops import (
    build_port_crops_dataset,
    resolve_digitize_port_root,
    strip_green_bbox_overlay,
)
from training.datasets.prepare_all import prepare_all
from training.datasets.schema import (
    DataLeakageError,
    HarmonizedSample,
    export_eval_manifest,
    export_ocr_crops_dataset,
    export_unet_wire_dataset,
    export_yolo_pose_dataset,
    map_external_class,
    validate_drafter_disjoint,
)
from training.datasets.synthetic_dataset import (
    SYNTHETIC_TEMPLATE_SPLITS,
    build_template_disjoint_synthetic,
)

__all__ = [
    "CIRCUIT1K_CAVEATS",
    "SYNTHETIC_TEMPLATE_SPLITS",
    "AugmentedSample",
    "CameraDegradationAugmenter",
    "DataLeakageError",
    "HarmonizedSample",
    "build_port_crops_dataset",
    "build_template_disjoint_synthetic",
    "export_eval_manifest",
    "export_ocr_crops_dataset",
    "export_unet_wire_dataset",
    "export_yolo_pose_dataset",
    "harmonize_cghd",
    "harmonize_circuit1k",
    "harmonize_digitize_hcd",
    "map_external_class",
    "prepare_all",
    "resolve_digitize_port_root",
    "strip_green_bbox_overlay",
    "validate_drafter_disjoint",
]

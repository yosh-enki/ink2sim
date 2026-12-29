"""Stage 3 wire segmentation adapters."""

from ink2sim.stages.wire.ip_wire_extractor import ClassicalIpWireExtractor
from ink2sim.stages.wire.unet_wire_segmenter import (
    UnetWireSegmenter,
    compute_four_origin_tile_coords,
)

__all__ = [
    "ClassicalIpWireExtractor",
    "UnetWireSegmenter",
    "compute_four_origin_tile_coords",
]

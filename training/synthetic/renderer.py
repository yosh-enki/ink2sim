"""Clean & camera-degraded synthetic schematic renderer (Classical IP augmentations)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import RawDetection
from training.synthetic.templates import (
    CROSS_HALF_HOP,
    CROSS_HALF_PLUS,
    JUNCTION_HALF,
    CircuitTemplateInstance,
    ComponentSpec,
    CrossoverSpec,
    LabelSide,
    component_bbox_and_ports,
)

_INK_COLOR = (20, 20, 20)
_BG_COLOR = 255
_WIRE_THICKNESS = 3
_SYMBOL_THICKNESS = 3
_DOT_RADIUS = 6
_HOP_ARC_RADIUS = 11
_FONT_SIZE = 16
_TEXT_PAD_PX = 4
_TEXT_GAP_PX = 10
_FONT_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
)


@dataclass
class RenderStyle:
    """Visual style parameters controlling pen color, paper tint, stroke width, curves, and font."""

    ink_color: tuple[int, int, int] = _INK_COLOR
    bg_color: tuple[int, int, int] = (_BG_COLOR, _BG_COLOR, _BG_COLOR)
    wire_thickness: int = _WIRE_THICKNESS
    symbol_thickness: int = _SYMBOL_THICKNESS
    jitter_amp: float | None = None
    wire_curve_amp: float = 0.0
    font_path: Path | None = None
    font_size: int = _FONT_SIZE


@dataclass
class RenderedCircuit:
    """Rasterized RGB schematic, binary wire mask, and aligned detection/text annotations."""

    image_rgb: np.ndarray
    wire_mask: np.ndarray
    detections: list[RawDetection]
    texts: list[TextDetection]


def _load_font(
    size: int = _FONT_SIZE,
    font_path: Path | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path is not None and Path(font_path).is_file():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    for candidate in _FONT_CANDIDATES:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _jitter_polyline(
    pts: list[tuple[float, float]],
    rng: random.Random,
    *,
    amplitude: float,
    curve_amp: float = 0.0,
    step_px: float = 14.0,
) -> np.ndarray:
    """Subdivide segments with bounded perpendicular hand-drawn jitter/curve (endpoints fixed)."""
    if (amplitude <= 0.0 and curve_amp <= 0.0) or len(pts) < 2:
        return np.array([(int(round(x)), int(round(y))) for x, y in pts], dtype=np.int32)

    out: list[tuple[int, int]] = [(int(round(pts[0][0])), int(round(pts[0][1])))]
    for (x1, y1), (x2, y2) in zip(pts, pts[1:], strict=False):
        dx = x2 - x1
        dy = y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len <= step_px:
            out.append((int(round(x2)), int(round(y2))))
            continue
        nx, ny = -dy / seg_len, dx / seg_len
        n_steps = max(2, int(round(seg_len / step_px)))
        bow = rng.uniform(-curve_amp, curve_amp) if curve_amp > 0.0 else 0.0
        for k in range(1, n_steps):
            t = k / n_steps
            offset = (rng.uniform(-amplitude, amplitude) if amplitude > 0.0 else 0.0) + (
                bow * math.sin(math.pi * t)
            )
            px = x1 + dx * t + nx * offset
            py = y1 + dy * t + ny * offset
            out.append((int(round(px)), int(round(py))))
        out.append((int(round(x2)), int(round(y2))))
    return np.array(out, dtype=np.int32)


def _draw_polyline(
    canvas: np.ndarray,
    pts: list[tuple[float, float]],
    rng: random.Random,
    *,
    thickness: int,
    jitter_amp: float,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    curve_amp: float = 0.0,
    wire_mask: np.ndarray | None = None,
) -> None:
    arr = _jitter_polyline(pts, rng, amplitude=jitter_amp, curve_amp=curve_amp)
    cv2.polylines(
        canvas,
        [arr],
        isClosed=False,
        color=ink_color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )
    if wire_mask is not None:
        mask_u8 = np.zeros(wire_mask.shape, dtype=np.uint8)
        cv2.polylines(
            mask_u8,
            [arr],
            isClosed=False,
            color=255,
            thickness=thickness,
            lineType=cv2.LINE_8,
        )
        wire_mask |= mask_u8 > 0


def _split_horizontal_segment_at_hops(
    p1: tuple[int, int], p2: tuple[int, int], hops: list[CrossoverSpec]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Carve hop-arc openings out of straight horizontal wire segments crossing ``hops``."""
    x1, y1 = p1
    x2, y2 = p2
    if y1 != y2 or not hops:
        return [((float(x1), float(y1)), (float(x2), float(y2)))]

    left = float(min(x1, x2))
    right = float(max(x1, x2))
    y = float(y1)
    cuts: list[tuple[float, float]] = []
    for hop in hops:
        if hop.style == "hop_arc" and abs(hop.y - y) <= 1.0:
            if left + _HOP_ARC_RADIUS < hop.x < right - _HOP_ARC_RADIUS:
                cuts.append((hop.x - _HOP_ARC_RADIUS, hop.x + _HOP_ARC_RADIUS))
    if not cuts:
        return [((float(x1), float(y1)), (float(x2), float(y2)))]

    cuts.sort()
    pieces: list[tuple[tuple[float, float], tuple[float, float]]] = []
    cursor = left
    for cut_l, cut_r in cuts:
        if cut_l > cursor:
            pieces.append(((cursor, y), (cut_l, y)))
        cursor = max(cursor, cut_r)
    if right > cursor:
        pieces.append(((cursor, y), (right, y)))
    return pieces


def _draw_hop_arc(
    canvas: np.ndarray,
    wire_mask: np.ndarray,
    crossover: CrossoverSpec,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    thickness: int = _WIRE_THICKNESS,
) -> None:
    """Draw a semicircular hop-arc jumping over the vertical wire at ``crossover``."""
    angles = np.linspace(math.pi, 0.0, 21)
    arc_pts = np.array(
        [
            (
                int(round(crossover.x + _HOP_ARC_RADIUS * math.cos(a))),
                int(round(crossover.y - _HOP_ARC_RADIUS * math.sin(a))),
            )
            for a in angles
        ],
        dtype=np.int32,
    )
    cv2.polylines(
        canvas,
        [arc_pts],
        isClosed=False,
        color=ink_color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )
    mask_u8 = np.zeros(wire_mask.shape, dtype=np.uint8)
    cv2.polylines(
        mask_u8,
        [arc_pts],
        isClosed=False,
        color=255,
        thickness=thickness,
        lineType=cv2.LINE_8,
    )
    wire_mask |= mask_u8 > 0


def _local_to_world(
    cx: float, cy: float, u: float, v: float, orientation: str
) -> tuple[float, float]:
    """Map local ``(u along axis, v perp)`` coordinates into image ``(x, y)``."""
    if orientation == "h":
        return (cx + u, cy + v)
    return (cx + v, cy + u)


def _draw_resistor(
    canvas: np.ndarray,
    comp: ComponentSpec,
    rng: random.Random,
    jitter_amp: float,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    thickness: int = _SYMBOL_THICKNESS,
) -> None:
    cx, cy = float(comp.cx), float(comp.cy)
    orient = comp.orientation
    if comp.resistor_style == "iec":
        _draw_polyline(
            canvas,
            [_local_to_world(cx, cy, -36, 0, orient), _local_to_world(cx, cy, -24, 0, orient)],
            rng,
            thickness=thickness,
            jitter_amp=jitter_amp * 0.4,
            ink_color=ink_color,
        )
        _draw_polyline(
            canvas,
            [_local_to_world(cx, cy, 24, 0, orient), _local_to_world(cx, cy, 36, 0, orient)],
            rng,
            thickness=thickness,
            jitter_amp=jitter_amp * 0.4,
            ink_color=ink_color,
        )
        rect_pts = [
            _local_to_world(cx, cy, -24, -12, orient),
            _local_to_world(cx, cy, 24, -12, orient),
            _local_to_world(cx, cy, 24, 12, orient),
            _local_to_world(cx, cy, -24, 12, orient),
            _local_to_world(cx, cy, -24, -12, orient),
        ]
        _draw_polyline(
            canvas,
            rect_pts,
            rng,
            thickness=thickness,
            jitter_amp=jitter_amp * 0.4,
            ink_color=ink_color,
        )
        return

    # IEEE 6-peak zigzag resistor
    local_pts: list[tuple[float, float]] = [(-36, 0), (-26, 0)]
    step = 52.0 / 12.0
    for idx in range(1, 12, 2):
        u = -26.0 + idx * step
        v = -13.0 if ((idx // 2) % 2 == 0) else 13.0
        local_pts.append((u, v))
    local_pts.extend([(26, 0), (36, 0)])
    world_pts = [_local_to_world(cx, cy, u, v, orient) for u, v in local_pts]
    _draw_polyline(
        canvas,
        world_pts,
        rng,
        thickness=thickness,
        jitter_amp=jitter_amp * 0.4,
        ink_color=ink_color,
    )


def _draw_inductor(
    canvas: np.ndarray,
    comp: ComponentSpec,
    rng: random.Random,
    jitter_amp: float,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    thickness: int = _SYMBOL_THICKNESS,
) -> None:
    cx, cy = float(comp.cx), float(comp.cy)
    orient = comp.orientation
    # 4 prominent semicircular coils bulging cleanly to negative v side
    local_pts: list[tuple[float, float]] = [(-36, 0), (-28, 0)]
    coil_radius = 7.0
    for k in range(4):
        center_u = -28.0 + coil_radius * (2 * k + 1)
        for angle in np.linspace(math.pi, 0.0, 11):
            u = center_u + coil_radius * math.cos(angle)
            v = -11.5 * math.sin(angle)
            local_pts.append((float(u), float(v)))
    local_pts.append((36, 0))
    world_pts = [_local_to_world(cx, cy, u, v, orient) for u, v in local_pts]
    _draw_polyline(
        canvas,
        world_pts,
        rng,
        thickness=thickness,
        jitter_amp=jitter_amp * 0.3,
        ink_color=ink_color,
    )


def _draw_capacitor(
    canvas: np.ndarray,
    comp: ComponentSpec,
    rng: random.Random,
    jitter_amp: float,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    thickness: int = _SYMBOL_THICKNESS,
) -> None:
    cx, cy = float(comp.cx), float(comp.cy)
    orient = comp.orientation
    gap = 7.0
    plate_half = 15.0
    for pts in (
        [(-36, 0), (-gap, 0)],
        [(gap, 0), (36, 0)],
        [(-gap, -plate_half), (-gap, plate_half)],
        [(gap, -plate_half), (gap, plate_half)],
    ):
        _draw_polyline(
            canvas,
            [_local_to_world(cx, cy, u, v, orient) for u, v in pts],
            rng,
            thickness=thickness,
            jitter_amp=jitter_amp * 0.3,
            ink_color=ink_color,
        )


def _draw_sine_wave(
    canvas: np.ndarray,
    center: tuple[float, float],
    half_width: float,
    amplitude: float,
    rng: random.Random,
    jitter_amp: float,
    thickness: int = 2,
    ink_color: tuple[int, int, int] = _INK_COLOR,
) -> None:
    scx, scy = center
    pts = [
        (
            scx - half_width + 2.0 * half_width * t,
            scy - amplitude * math.sin(2.0 * math.pi * t),
        )
        for t in np.linspace(0.0, 1.0, 19)
    ]
    _draw_polyline(
        canvas, pts, rng, thickness=thickness, jitter_amp=jitter_amp * 0.25, ink_color=ink_color
    )


def _draw_source(
    canvas: np.ndarray,
    comp: ComponentSpec,
    rng: random.Random,
    jitter_amp: float,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    thickness: int = _SYMBOL_THICKNESS,
) -> None:
    cx, cy = float(comp.cx), float(comp.cy)
    orient = comp.orientation
    radius = 19

    # Short leads touching exact bbox edges (±36) and circle perimeter (±19).
    for pts in ([(-36, 0), (-radius, 0)], [(radius, 0), (36, 0)]):
        _draw_polyline(
            canvas,
            [_local_to_world(cx, cy, u, v, orient) for u, v in pts],
            rng,
            thickness=thickness,
            jitter_amp=jitter_amp * 0.25,
            ink_color=ink_color,
        )
    cv2.circle(
        canvas,
        (int(round(cx)), int(round(cy))),
        radius,
        color=ink_color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )

    inner_thick = max(2, thickness - 1)
    if comp.type == ComponentType.VDC:
        sign_dir = 1.0 if comp.flip_polarity else -1.0
        plus_c = _local_to_world(cx, cy, sign_dir * 8.0, 0.0, orient)
        minus_c = _local_to_world(cx, cy, -sign_dir * 9.0, 0.0, orient)
        # Bold '+' near pos port, bold '-' near neg port.
        cv2.line(
            canvas,
            (int(round(plus_c[0] - 5)), int(round(plus_c[1]))),
            (int(round(plus_c[0] + 5)), int(round(plus_c[1]))),
            ink_color,
            inner_thick,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (int(round(plus_c[0])), int(round(plus_c[1] - 5))),
            (int(round(plus_c[0])), int(round(plus_c[1] + 5))),
            ink_color,
            inner_thick,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (int(round(minus_c[0] - 5)), int(round(minus_c[1]))),
            (int(round(minus_c[0] + 5)), int(round(minus_c[1]))),
            ink_color,
            inner_thick,
            cv2.LINE_AA,
        )
    elif comp.type == ComponentType.VAC:
        _draw_sine_wave(
            canvas,
            (cx, cy),
            half_width=10.0,
            amplitude=6.5,
            rng=rng,
            jitter_amp=jitter_amp,
            thickness=inner_thick,
            ink_color=ink_color,
        )
    elif comp.type in (ComponentType.IDC, ComponentType.IAC):
        # Arrow points from slot 0 (tail) toward slot 1 (head).
        dir_sign = -1.0 if comp.flip_polarity else 1.0
        v_shift = -4.0 if comp.type == ComponentType.IAC else 0.0
        tail = _local_to_world(cx, cy, -dir_sign * 11.0, v_shift, orient)
        head = _local_to_world(cx, cy, dir_sign * 11.0, v_shift, orient)
        cv2.line(
            canvas,
            (int(round(tail[0])), int(round(tail[1]))),
            (int(round(head[0])), int(round(head[1]))),
            ink_color,
            inner_thick,
            cv2.LINE_AA,
        )
        dx = head[0] - tail[0]
        dy = head[1] - tail[1]
        norm = math.hypot(dx, dy)
        ux, uy = dx / norm, dy / norm
        px, py = -uy, ux
        tri = np.array(
            [
                (int(round(head[0])), int(round(head[1]))),
                (int(round(head[0] - 8 * ux + 5 * px)), int(round(head[1] - 8 * uy + 5 * py))),
                (int(round(head[0] - 8 * ux - 5 * px)), int(round(head[1] - 8 * uy - 5 * py))),
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, tri, ink_color, lineType=cv2.LINE_AA)
        if comp.type == ComponentType.IAC:
            wave_c = _local_to_world(cx, cy, 0.0, 6.5, orient)
            _draw_sine_wave(
                canvas,
                wave_c,
                half_width=5.5,
                amplitude=3.0,
                rng=rng,
                jitter_amp=jitter_amp,
                thickness=inner_thick,
                ink_color=ink_color,
            )


def _draw_gnd(
    canvas: np.ndarray,
    comp: ComponentSpec,
    rng: random.Random,
    jitter_amp: float,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    thickness: int = _SYMBOL_THICKNESS,
) -> None:
    cx, cy = float(comp.cx), float(comp.cy)
    stem = [(cx, cy), (cx, cy + 9.0)]
    tri = [(cx - 14.0, cy + 9.0), (cx + 14.0, cy + 9.0), (cx, cy + 25.0), (cx - 14.0, cy + 9.0)]
    _draw_polyline(
        canvas, stem, rng, thickness=thickness, jitter_amp=jitter_amp * 0.25, ink_color=ink_color
    )
    _draw_polyline(
        canvas, tri, rng, thickness=thickness, jitter_amp=jitter_amp * 0.25, ink_color=ink_color
    )


def _draw_component_symbol(
    canvas: np.ndarray,
    comp: ComponentSpec,
    rng: random.Random,
    jitter_amp: float,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
    thickness: int = _SYMBOL_THICKNESS,
) -> None:
    if comp.type == ComponentType.RESISTOR:
        _draw_resistor(canvas, comp, rng, jitter_amp, ink_color=ink_color, thickness=thickness)
    elif comp.type == ComponentType.INDUCTOR:
        _draw_inductor(canvas, comp, rng, jitter_amp, ink_color=ink_color, thickness=thickness)
    elif comp.type == ComponentType.CAPACITOR:
        _draw_capacitor(canvas, comp, rng, jitter_amp, ink_color=ink_color, thickness=thickness)
    elif comp.type in (ComponentType.VDC, ComponentType.VAC, ComponentType.IDC, ComponentType.IAC):
        _draw_source(canvas, comp, rng, jitter_amp, ink_color=ink_color, thickness=thickness)
    elif comp.type == ComponentType.GND:
        _draw_gnd(canvas, comp, rng, jitter_amp, ink_color=ink_color, thickness=thickness)


def _place_text_bbox(
    comp_bbox: tuple[float, float, float, float],
    side: LabelSide,
    text_w: int,
    text_h: int,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = comp_bbox
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    box_w = text_w + 2 * _TEXT_PAD_PX
    box_h = text_h + 2 * _TEXT_PAD_PX

    if side == "above":
        bx1 = cx - box_w * 0.5
        by2 = y1 - _TEXT_GAP_PX
        by1 = by2 - box_h
    elif side == "below":
        bx1 = cx - box_w * 0.5
        by1 = y2 + _TEXT_GAP_PX
    elif side == "left":
        bx2 = x1 - _TEXT_GAP_PX
        bx1 = bx2 - box_w
        by1 = cy - box_h * 0.5
    else:  # "right"
        bx1 = x2 + _TEXT_GAP_PX
        by1 = cy - box_h * 0.5

    bx1 = max(2.0, min(float(width - box_w - 2), bx1))
    by1 = max(2.0, min(float(height - box_h - 2), by1))
    return (bx1, by1, bx1 + box_w, by1 + box_h)


def _render_labels(
    canvas: np.ndarray,
    instance: CircuitTemplateInstance,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    ink_color: tuple[int, int, int] = _INK_COLOR,
) -> tuple[np.ndarray, list[TextDetection], list[RawDetection]]:
    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)
    texts: list[TextDetection] = []
    text_dets: list[RawDetection] = []

    for comp in instance.components:
        if comp.type == ComponentType.GND or comp.label_sides is None:
            continue
        comp_bbox, _ = component_bbox_and_ports(comp)
        ref_side, val_side = comp.label_sides
        entries: list[tuple[str, LabelSide]] = [(comp.refdes, ref_side)]
        if comp.display_value is not None:
            entries.append((comp.display_value, val_side))

        for label_text, side in entries:
            glyph_box = draw.textbbox((0, 0), label_text, font=font)
            tw = max(1, glyph_box[2] - glyph_box[0])
            th = max(1, glyph_box[3] - glyph_box[1])
            tb = _place_text_bbox(comp_bbox, side, tw, th, instance.width, instance.height)
            draw_x = tb[0] + _TEXT_PAD_PX - glyph_box[0]
            draw_y = tb[1] + _TEXT_PAD_PX - glyph_box[1]
            draw.text((draw_x, draw_y), label_text, fill=ink_color, font=font)
            texts.append(TextDetection(raw_text=label_text, bbox=tb, confidence=1.0))
            text_dets.append(
                RawDetection(type=ComponentType.TEXT, bbox=tb, confidence=1.0, keypoints=[])
            )

    return np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8)), texts, text_dets


def _transform_bbox(
    bbox: tuple[float, float, float, float],
    rot_mat: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float64
    )
    transformed = corners @ rot_mat.T
    nx1 = float(np.clip(transformed[:, 0].min(), 0.0, float(width)))
    ny1 = float(np.clip(transformed[:, 1].min(), 0.0, float(height)))
    nx2 = float(np.clip(transformed[:, 0].max(), 0.0, float(width)))
    ny2 = float(np.clip(transformed[:, 1].max(), 0.0, float(height)))
    return (nx1, ny1, max(nx1 + 1.0, nx2), max(ny1 + 1.0, ny2))


def _transform_point(
    x: float, y: float, rot_mat: np.ndarray, width: int, height: int
) -> tuple[float, float]:
    pt = np.array([x, y, 1.0], dtype=np.float64)
    out = rot_mat @ pt
    return (
        float(np.clip(out[0], 0.0, float(width))),
        float(np.clip(out[1], 0.0, float(height))),
    )


def _apply_camera_degradation(
    canvas: np.ndarray,
    wire_mask: np.ndarray,
    detections: list[RawDetection],
    texts: list[TextDetection],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, list[RawDetection], list[TextDetection]]:
    """Apply faint grid lines, illumination shadow, ±4° rotation, and Gaussian blur/noise."""
    height, width = canvas.shape[:2]
    work = canvas.astype(np.float32)

    # 1. Faint graph-paper grid lines (kept bright so Classical IP thresholding rejects them).
    grid_intensity = float(rng.randint(228, 238))
    grid_step = 32
    work[::grid_step, :, :] = np.minimum(work[::grid_step, :, :], grid_intensity)
    work[:, ::grid_step, :] = np.minimum(work[:, ::grid_step, :], grid_intensity)

    # 2. Smooth diagonal illumination shadow gradient.
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    angle = rng.uniform(0.0, 2.0 * math.pi)
    grad = (xx / max(1, width - 1)) * math.cos(angle) + (yy / max(1, height - 1)) * math.sin(angle)
    grad = (grad - grad.min()) / max(1e-6, grad.max() - grad.min())
    min_gain = rng.uniform(0.78, 0.88)
    gain = (min_gain + (1.0 - min_gain) * grad)[:, :, None]
    work = work * gain

    # 3. Slight camera tilt (±4°) applied identically to RGB, wire mask, and all GT boxes/ports.
    rot_deg = rng.uniform(-4.0, 4.0)
    rot_mat = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), rot_deg, 1.0)
    rotated_rgb = cv2.warpAffine(
        np.clip(work, 0.0, 255.0).astype(np.uint8),
        rot_mat,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=(255, 255, 255),
    )
    rotated_mask = cv2.warpAffine(
        wire_mask.astype(np.uint8) * 255,
        rot_mat,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    ) > 0

    new_dets: list[RawDetection] = []
    for det in detections:
        nb = _transform_bbox(det.bbox, rot_mat, width, height)
        nkp = [
            (*_transform_point(kx, ky, rot_mat, width, height), vis)
            for kx, ky, vis in det.keypoints
        ]
        new_dets.append(
            RawDetection(type=det.type, bbox=nb, confidence=det.confidence, keypoints=nkp)
        )
    new_texts = [
        TextDetection(
            raw_text=t.raw_text,
            bbox=_transform_bbox(t.bbox, rot_mat, width, height),
            confidence=t.confidence,
        )
        for t in texts
    ]

    # 4. Mild optical blur and sensor noise.
    blurred = cv2.GaussianBlur(rotated_rgb, (3, 3), sigmaX=0.45)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.normal(0.0, 3.5, size=blurred.shape).astype(np.float32)
    degraded_rgb = np.ascontiguousarray(
        np.clip(blurred.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    )
    return degraded_rgb, np.ascontiguousarray(rotated_mask, dtype=bool), new_dets, new_texts


def render_template(
    instance: CircuitTemplateInstance,
    rng: random.Random,
    *,
    degraded: bool = False,
    style: RenderStyle | None = None,
) -> RenderedCircuit:
    """Rasterize a ``CircuitTemplateInstance`` into an RGB image, wire mask, and GT annotations."""
    active_style = style if style is not None else RenderStyle()
    ink_color = active_style.ink_color
    bg_color = active_style.bg_color
    wire_thickness = max(1, int(active_style.wire_thickness))
    symbol_thickness = max(1, int(active_style.symbol_thickness))
    wire_curve_amp = max(0.0, float(active_style.wire_curve_amp))
    jitter_amp = (
        float(active_style.jitter_amp)
        if active_style.jitter_amp is not None
        else (1.1 if degraded else 0.0)
    )

    canvas = np.empty((instance.height, instance.width, 3), dtype=np.uint8)
    canvas[:, :, 0] = bg_color[0]
    canvas[:, :, 1] = bg_color[1]
    canvas[:, :, 2] = bg_color[2]
    wire_mask = np.zeros((instance.height, instance.width), dtype=bool)

    # 1. Draw wires (carving horizontal hop-arc openings at hop_arc crossovers).
    hop_crossovers = [c for c in instance.crossovers if c.style == "hop_arc"]
    for wire in instance.wires:
        pts = wire.points
        for p1, p2 in zip(pts, pts[1:], strict=False):
            for seg_a, seg_b in _split_horizontal_segment_at_hops(p1, p2, hop_crossovers):
                _draw_polyline(
                    canvas,
                    [seg_a, seg_b],
                    rng,
                    thickness=wire_thickness,
                    jitter_amp=jitter_amp,
                    ink_color=ink_color,
                    curve_amp=wire_curve_amp,
                    wire_mask=wire_mask,
                )
    for xo in hop_crossovers:
        _draw_hop_arc(canvas, wire_mask, xo, ink_color=ink_color, thickness=wire_thickness)

    # 2. Draw solder-dot junctions.
    for junc in instance.junctions:
        if junc.draw_dot:
            cv2.circle(canvas, (junc.x, junc.y), _DOT_RADIUS, ink_color, -1, cv2.LINE_AA)
            dot_u8 = np.zeros(wire_mask.shape, dtype=np.uint8)
            cv2.circle(dot_u8, (junc.x, junc.y), _DOT_RADIUS, 255, -1, cv2.LINE_8)
            wire_mask |= dot_u8 > 0

    # 3. Draw schematic symbols and build non-text detections.
    detections: list[RawDetection] = []
    for comp in instance.components:
        _draw_component_symbol(
            canvas,
            comp,
            rng,
            jitter_amp,
            ink_color=ink_color,
            thickness=symbol_thickness,
        )
        bbox, kps = component_bbox_and_ports(comp)
        detections.append(
            RawDetection(type=comp.type, bbox=bbox, confidence=1.0, keypoints=kps)
        )

    for junc in instance.junctions:
        if junc.draw_dot:
            detections.append(
                RawDetection(
                    type=ComponentType.JUNCTION,
                    bbox=(
                        float(junc.x - JUNCTION_HALF),
                        float(junc.y - JUNCTION_HALF),
                        float(junc.x + JUNCTION_HALF),
                        float(junc.y + JUNCTION_HALF),
                    ),
                    confidence=1.0,
                    keypoints=[],
                )
            )

    for xo in instance.crossovers:
        half = float(CROSS_HALF_HOP if xo.style == "hop_arc" else CROSS_HALF_PLUS)
        detections.append(
            RawDetection(
                type=ComponentType.CROSSOVER,
                bbox=(
                    float(xo.x) - half,
                    float(xo.y) - half,
                    float(xo.x) + half,
                    float(xo.y) + half,
                ),
                confidence=1.0,
                keypoints=[],
            )
        )

    # 4. Draw Unicode-safe text labels and append matching ComponentType.TEXT detections.
    font = _load_font(active_style.font_size, font_path=active_style.font_path)
    canvas, texts, text_dets = _render_labels(canvas, instance, font, ink_color=ink_color)
    detections.extend(text_dets)

    # 5. Optional realistic camera/hand-drawn degradations.
    if degraded:
        canvas, wire_mask, detections, texts = _apply_camera_degradation(
            canvas, wire_mask, detections, texts, rng
        )

    return RenderedCircuit(
        image_rgb=np.ascontiguousarray(canvas, dtype=np.uint8),
        wire_mask=np.ascontiguousarray(wire_mask, dtype=bool),
        detections=detections,
        texts=texts,
    )


__all__ = ["RenderStyle", "RenderedCircuit", "render_template"]

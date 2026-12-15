"""Trace a flat-colour model into stacked, seam-free vector shapes.

Colours paint back to front. Each colour's shape is its own pixels plus a
narrow band tucked under the colours painted after it, so every visible edge
is drawn once, by the upper shape, at the sub-pixel position the source's
anti-aliasing gives, and no background can show between two shapes.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from vectorizer.domain.settings import AutomaticQuality, TraceSettings
from vectorizer.errors import TraceError
from vectorizer.jobs.progress import (
    STAGE_COLORS,
    STAGE_CONTOURS,
    STAGE_CURVES,
    STAGE_SVG,
    ProgressCallback,
)
from vectorizer.raster.color import srgb_u8_to_oklab
from vectorizer.raster.components import dilate, erode
from vectorizer.raster.flat_model import (
    EMPTY,
    FlatModel,
    build_flat_model,
    build_model,
    posterize_model,
)
from vectorizer.svg.parse import parse_svg_document
from vectorizer.vectorize.backend import TraceResult
from vectorizer.vectorize.contour_np import ring_area, trace_rings_with_hardness
from vectorizer.vectorize.fit_np import (
    FittedRing,
    circle_ring,
    fit_circle,
    fit_ring,
    path_data,
)

# Larger rasters are traced on a box-reduced copy and scaled back.
MAX_WORKING_SIDE = 2400
# How far (px) a shape reaches under the shapes painted above it.
_UNDERLAP = 2
# A colour whose pixels are mostly thinner than three pixels is line work.
_STROKE_SHARE = 0.35
_MIN_RING_AREA = 0.35
# How readily small low-contrast regions dissolve into their surroundings.
_SPECK_SCALE = {
    AutomaticQuality.FAST: 2.0,
    AutomaticQuality.BALANCED: 1.0,
    AutomaticQuality.HIGH: 0.5,
}
_FIT_TOLERANCE = {
    AutomaticQuality.FAST: 0.5,
    AutomaticQuality.BALANCED: 0.3,
    AutomaticQuality.HIGH: 0.2,
}


class ContinuousToneError(TraceError):
    """The image is a photograph or gradient field, not flat artwork."""


class RegionTracer:
    name = "regions"
    description = (
        "Flat-colour tracer. Finds the artwork's colours, reads edge positions "
        "from anti-aliasing, and stacks shapes so no seams show."
    )

    def trace(
        self,
        image: Image.Image,
        settings: TraceSettings,
        *,
        content: str = "auto",
        on_progress: ProgressCallback | None = None,
    ) -> TraceResult:
        """Trace `image` (already preprocessed RGBA).

        `content` is "flat" (artwork with flat colours), "photo" (continuous
        tone, reduced to a few colours), "auto" to decide from the image, or
        "flat-only" to decide and raise `ContinuousToneError` for photographs.
        """
        report = on_progress or (lambda _stage, _fraction: None)
        validated = settings.validated()
        source = image.convert("RGBA")
        out_w, out_h = source.size
        if out_w <= 0 or out_h <= 0:
            raise TraceError("Cannot trace an empty image.")
        started = time.perf_counter()
        report(STAGE_COLORS, 0.05)
        working = source
        scale = 1.0
        if max(out_w, out_h) > MAX_WORKING_SIDE:
            ratio = MAX_WORKING_SIDE / float(max(out_w, out_h))
            size = (max(1, round(out_w * ratio)), max(1, round(out_h * ratio)))
            working = source.resize(size, Image.Resampling.BOX)
            scale = out_w / float(size[0])
        rgba = np.asarray(working, dtype=np.uint8)
        tones = _posterize_colors(validated)
        quality = AutomaticQuality(validated.automatic_quality)
        if content == "photo":
            model = posterize_model(rgba, tones)
        elif content == "flat":
            model = build_flat_model(
                rgba, max_colors=_color_limit(validated), detail=_SPECK_SCALE[quality]
            )
        elif content == "flat-only":
            model, stats = build_model(
                rgba,
                max_colors=_color_limit(validated),
                posterize_colors=0,
                detail=_SPECK_SCALE[quality],
            )
            content = "flat"
        else:
            model, stats = build_model(
                rgba,
                max_colors=_color_limit(validated),
                posterize_colors=tones,
                detail=_SPECK_SCALE[quality],
            )
            content = "photo" if stats.continuous_tone else "flat"
        if model is None:
            raise ContinuousToneError("The image is continuous tone.")
        if validated.palette:
            model = snap_model_to_palette(model, validated.palette)
        report(STAGE_CONTOURS, 0.35)
        keep_shadow = content == "flat" and validated.preserve_transparency and not validated.palette
        svg = model_to_svg(
            model,
            validated,
            output_size=(out_w, out_h),
            rgba=rgba if keep_shadow else None,
            scale=scale,
            soften=content == "photo",
            on_progress=report,
        )
        report(STAGE_SVG, 0.97)
        document = parse_svg_document(svg, backend_name=self.name)
        warnings: list[str] = []
        if document.path_count == 0:
            warnings.append("Tracing produced no paths.")
        return TraceResult(
            document=document,
            elapsed_seconds=time.perf_counter() - started,
            settings=validated,
            backend_name=self.name,
            warnings=tuple(warnings),
        )


def _color_limit(settings: TraceSettings) -> int:
    if settings.target_colors > 0:
        return int(settings.target_colors)
    return {
        AutomaticQuality.FAST: 32,
        AutomaticQuality.BALANCED: 64,
        AutomaticQuality.HIGH: 96,
    }[AutomaticQuality(settings.automatic_quality)]


def _posterize_colors(settings: TraceSettings) -> int:
    if settings.target_colors > 0:
        return int(settings.target_colors)
    return {
        AutomaticQuality.FAST: 12,
        AutomaticQuality.BALANCED: 24,
        AutomaticQuality.HIGH: 40,
    }[AutomaticQuality(settings.automatic_quality)]


def snap_model_to_palette(model: FlatModel, palette: tuple[str, ...]) -> FlatModel:
    """Replace the model's colours with the nearest entries of a fixed palette."""
    from vectorizer.raster.color import hex_to_rgb

    target = np.asarray([hex_to_rgb(color) for color in palette], dtype=np.uint8)
    if len(target) == 0 or len(model.palette) == 0:
        return model
    own = srgb_u8_to_oklab(model.palette.reshape(1, -1, 3))[0]
    fixed = srgb_u8_to_oklab(target.reshape(1, -1, 3))[0]
    nearest = ((own[:, None, :] - fixed[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    remap = np.concatenate([nearest.astype(np.int16), [EMPTY]])
    labels = remap[model.labels]
    partner = remap[model.partner]
    cover = np.where(labels == partner, 1.0, model.cover).astype(np.float32)
    return replace(model, palette=target, labels=labels, partner=partner, cover=cover)


def paint_order(model: FlatModel) -> list[int]:
    """Colour indices back to front.

    Large areas go first so small shapes sit on top. Line work goes directly
    above the largest colour: a thin stroke between two fills can only be
    seam-free when it lies under both, with each fill drawing its own edge.
    """
    count = len(model.palette)
    if count == 0:
        return []
    labels = model.labels
    area = np.bincount(labels[labels >= 0], minlength=count)
    order = [int(i) for i in np.argsort(-area, kind="stable") if area[i] > 0]
    if len(order) < 3:
        return order
    strokes = []
    for color in order[1:]:
        own = labels == color
        thick = dilate(erode(own, 1), 1)
        if 1.0 - float((own & thick).sum()) / float(area[color]) >= _STROKE_SHARE:
            strokes.append(color)
    if not strokes:
        return order
    rest = [color for color in order[1:] if color not in strokes]
    return [order[0], *strokes, *rest]


def model_to_svg(
    model: FlatModel,
    settings: TraceSettings,
    *,
    output_size: tuple[int, int],
    rgba: np.ndarray | None = None,
    scale: float = 1.0,
    soften: bool = False,
    on_progress: ProgressCallback | None = None,
) -> str:
    """Build the SVG document for a labelled model."""
    report = on_progress or (lambda _stage, _fraction: None)
    out_w, out_h = output_size
    height, width = model.labels.shape
    decimals = max(1, min(4, int(settings.path_precision)))
    if scale > 1.5:
        decimals = max(1, decimals - 1)
    quality = AutomaticQuality(settings.automatic_quality)
    # Contour smoothness 50 keeps the quality's tolerance; 0 halves it and
    # 100 doubles it.
    tolerance = _FIT_TOLERANCE[quality] * 2.0 ** ((int(settings.contour_smoothness) - 50) / 50.0)
    corner = float(settings.corner_threshold) if settings.corner_threshold else 42.0
    corner = max(25.0, min(75.0, corner))
    # Coverage read from a noisy source wobbles; fit as if the contour were
    # that much of a staircase.
    jitter = min(0.35, 0.05 * model.noise)
    parts: list[str] = []
    if rgba is not None:
        model, shadow = _split_flat_shadow(model, rgba, scale, decimals, tolerance, corner)
        if shadow:
            parts.append(shadow)
    order = paint_order(model)
    rank_of = np.full(len(model.palette) + 1, -1, dtype=np.int32)
    for position, color in enumerate(order):
        rank_of[color] = position
    rank = rank_of[model.labels]  # EMPTY (-1) indexes the trailing -1
    total = max(1, len(order))
    for position, color in enumerate(order):
        report(
            STAGE_CONTOURS if position < total // 2 else STAGE_CURVES,
            0.35 + 0.6 * position / total,
        )
        own = model.labels == color
        ys, xs = np.nonzero(own)
        if ys.size == 0:
            continue
        pad = _UNDERLAP + 3
        y0, y1 = max(0, int(ys.min()) - pad), min(height, int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(width, int(xs.max()) + pad + 1)
        window = (slice(y0, y1), slice(x0, x1))
        own_c = own[window]
        rank_c = rank[window]
        below = rank_c < position
        above = rank_c > position
        # Tuck under later shapes, but stay a pixel clear of anything painted
        # earlier (or transparent) so this colour never peeks out past them.
        band = dilate(own_c, _UNDERLAP) & above & ~dilate(below, 1)
        inside = own_c | band
        labels_c = model.labels[window]
        partner_c = model.partner[window]
        cover_c = model.cover[window]
        field = np.where(
            own_c,
            cover_c,
            np.where((partner_c == color) & ~own_c, 1.0 - cover_c, 0.0),
        ).astype(np.float32)
        field[band] = 1.0
        if soften:
            field = _soften(field)
        rings = trace_rings_with_hardness(inside, field)
        if not rings:
            continue
        rings = _drop_covered_holes(rings, below, inside.shape)
        # A piece of the tucked band cut off from the colour itself is
        # covered completely and would only add a hidden path.
        rings = [
            (ring, stair)
            for ring, stair in rings
            if ring_area(ring) < 0
            or _hidden_share(ring, labels_c, color) < 0.98
            or _encloses(ring, own_c)
        ]
        # Expected distance of each contour point from the true edge.
        rings = [(ring, np.maximum(0.5 * stair, jitter)) for ring, stair in rings]
        fill = "#%02x%02x%02x" % tuple(int(v) for v in model.palette[color])
        groups = _group_rings(rings)
        for group in groups:
            element = _emit_group(
                group,
                fill=fill,
                offset=(x0, y0),
                scale=scale,
                tolerance=tolerance,
                corner=corner,
                decimals=decimals,
                parameterized=settings.parameterized_shapes,
                labels=labels_c,
                color=color,
                canvas=(out_w, out_h),
            )
            if element:
                parts.append(element)
    body = "\n  ".join(parts)
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" '
        f'viewBox="0 0 {out_w} {out_h}">\n  {body}\n</svg>\n'
    )


def _split_flat_shadow(
    model: FlatModel,
    rgba: np.ndarray,
    scale: float,
    decimals: int,
    tolerance: float,
    corner: float,
) -> tuple[FlatModel, str]:
    """Keep flat, near-black shadows separate from the adjoining opaque ink."""
    alpha = rgba[..., 3]
    fringe = (model.labels == EMPTY) & (model.partner >= 0) & (alpha >= 16) & (alpha < 128)
    if not fringe.any():
        return model, ""

    dark = rgba[..., :3].max(axis=2) <= 24
    seeds = fringe & dark & ~dilate(dark & (alpha >= 128))
    levels = np.where(seeds, alpha, 0)
    plateau = np.zeros(alpha.shape, dtype=bool)
    # A run at constant opacity is evidence of a shadow, not merely AA on dark ink.
    mid = levels[:, 1:-1]
    plateau[:, 1:-1] = (mid > 0) & (mid == levels[:, :-2]) & (mid == levels[:, 2:])
    mid = levels[1:-1, :]
    plateau[1:-1, :] |= (mid > 0) & (mid == levels[:-2, :]) & (mid == levels[2:, :])
    if np.count_nonzero(plateau) < 8:
        return model, ""

    fringe &= dilate(plateau, 2)
    ink = model.palette[model.partner[fringe]].astype(np.float32)
    rgb = rgba[..., :3][fringe].astype(np.float32)
    observed_alpha = alpha[fringe].astype(np.float32) / 255.0
    # In source-over, premultiplied RGB over a black shadow comes only from
    # the ink. Recover its coverage and put the remaining alpha in the shadow.
    ink_share = np.clip(
        (rgb * ink).sum(axis=1) / np.maximum((ink * ink).sum(axis=1), 1.0), 0.0, 1.0
    )
    ink_alpha = observed_alpha * ink_share
    shadow_alpha = (observed_alpha - ink_alpha) / (1.0 - ink_alpha)
    opacity = float(np.median(shadow_alpha[plateau[fringe]]))
    if opacity <= 0.0:
        return model, ""
    field = np.zeros(alpha.shape, dtype=np.float32)
    field[fringe] = np.minimum(shadow_alpha / opacity, 1.0)
    # Tuck the shadow behind fully opaque adjacent pixels, never into clear space.
    field[dilate(field >= 0.5) & (alpha == 255)] = 1.0
    fitted = []
    for ring, stair in trace_rings_with_hardness(field >= 0.5, field):
        if abs(ring_area(ring)) < _MIN_RING_AREA:
            continue
        path = fit_ring(ring, tolerance=tolerance, corner_degrees=corner, noise=0.5 * stair)
        if path is not None:
            fitted.append(_transform(path, np.zeros(2), scale))
    if not fitted:
        return model, ""

    cover = model.cover.copy()
    cover[fringe] = 1.0 - ink_alpha
    d = path_data(fitted, decimals=decimals)
    svg = f'<path d="{d}" fill="#000000" fill-opacity="{_num(opacity, 4)}" fill-rule="evenodd"/>'
    return replace(model, cover=cover), svg


def _soften(field: np.ndarray) -> np.ndarray:
    """[1, 2, 1] blur both ways: turns label stairs into a coverage ramp."""
    padded = np.pad(field, 1, mode="edge")
    rows = 0.25 * padded[:-2, 1:-1] + 0.5 * padded[1:-1, 1:-1] + 0.25 * padded[2:, 1:-1]
    padded = np.pad(rows, 1, mode="edge")
    return (
        0.25 * padded[1:-1, :-2] + 0.5 * padded[1:-1, 1:-1] + 0.25 * padded[1:-1, 2:]
    ).astype(np.float32)


def _polygon_mask(ring: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, int, int]:
    """Rasterize a ring over its bounding box; returns (mask, y0, x0)."""
    x0 = max(0, int(math.floor(ring[:, 0].min())))
    y0 = max(0, int(math.floor(ring[:, 1].min())))
    x1 = min(shape[1], int(math.ceil(ring[:, 0].max())) + 1)
    y1 = min(shape[0], int(math.ceil(ring[:, 1].max())) + 1)
    canvas = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
    # Pixel (row, col) has its centre at (col + 0.5, row + 0.5).
    points = [(float(x) - x0 - 0.5, float(y) - y0 - 0.5) for x, y in ring]
    ImageDraw.Draw(canvas).polygon(points, fill=1)
    return np.asarray(canvas, dtype=bool), y0, x0


def _encloses(ring: np.ndarray, mask: np.ndarray) -> bool:
    """True when the ring's interior holds a pixel of `mask`."""
    inner, y0, x0 = _polygon_mask(ring, mask.shape)
    return bool((mask[y0 : y0 + inner.shape[0], x0 : x0 + inner.shape[1]] & inner).any())


def _drop_covered_holes(
    rings: list[tuple[np.ndarray, np.ndarray]],
    below: np.ndarray,
    shape: tuple[int, int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fill holes that only contain shapes painted later.

    Such a hole is hidden entirely, so the shape can run straight under it
    (a disc on a disc instead of a ring around a disc).
    """
    areas = [ring_area(ring) for ring, _hard in rings]
    holes = [i for i, area in enumerate(areas) if area < 0]
    if not holes:
        return rings
    dropped = np.zeros(len(rings), dtype=bool)
    first = np.asarray([ring[0] for ring, _hard in rings])
    for index in sorted(holes, key=lambda i: areas[i]):
        if dropped[index]:
            continue
        mask, y0, x0 = _polygon_mask(rings[index][0], shape)
        if mask.size == 0 or not mask.any():
            continue
        region = below[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]]
        if (region & mask).any():
            continue
        dropped[index] = True
        # Everything nested in a filled hole is covered too.
        px = np.floor(first[:, 0] - x0).astype(np.int64)
        py = np.floor(first[:, 1] - y0).astype(np.int64)
        ok = (px >= 0) & (py >= 0) & (px < mask.shape[1]) & (py < mask.shape[0])
        nested = np.zeros(len(rings), dtype=bool)
        nested[ok] = mask[py[ok], px[ok]]
        nested[index] = True
        smaller = np.abs(np.asarray(areas)) < abs(areas[index])
        dropped |= nested & smaller
        dropped[index] = True
    return [ring for ring, gone in zip(rings, dropped) if not gone]


def _group_rings(
    rings: list[tuple[np.ndarray, np.ndarray]],
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """One group per outer ring with the holes directly inside it."""
    areas = np.asarray([ring_area(ring) for ring, _hard in rings])
    outer = [i for i in range(len(rings)) if areas[i] >= _MIN_RING_AREA]
    holes = [i for i in range(len(rings)) if areas[i] <= -_MIN_RING_AREA]
    if not outer:
        return []
    if not holes:
        return [[rings[i]] for i in outer]
    if len(outer) == 1:
        return [[rings[outer[0]], *[rings[i] for i in holes]]]
    boxes = np.asarray(
        [
            (r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max())
            for r, _hard in rings
        ]
    )
    by_size = sorted(outer, key=lambda i: areas[i])
    members: dict[int, list[int]] = {i: [] for i in outer}
    for hole in holes:
        point = rings[hole][0][0]
        box = boxes[hole]
        for candidate in by_size:
            if areas[candidate] <= -areas[hole]:
                continue
            cbox = boxes[candidate]
            if box[0] < cbox[0] or box[1] < cbox[1] or box[2] > cbox[2] or box[3] > cbox[3]:
                continue
            if _contains(rings[candidate][0], point):
                members[candidate].append(hole)
                break
    return [[rings[i], *[rings[h] for h in members[i]]] for i in outer]


def _contains(ring: np.ndarray, point: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    x1, y1 = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    straddle = (y1 > y) != (y2 > y)
    if not straddle.any():
        return False
    cross = x1[straddle] + (y - y1[straddle]) * (x2[straddle] - x1[straddle]) / (
        y2[straddle] - y1[straddle]
    )
    return bool(np.count_nonzero(cross > x) % 2)


def _hidden_share(ring: np.ndarray, labels: np.ndarray, color: int) -> float:
    """Share of ring vertices that do not touch a pixel of `color` (underlap)."""
    height, width = labels.shape
    col = np.floor(ring[:, 0] - 0.5).astype(np.int64)
    row = np.floor(ring[:, 1] - 0.5).astype(np.int64)
    touch = np.zeros(len(ring), dtype=bool)
    for dy in (0, 1):
        for dx in (0, 1):
            r = np.clip(row + dy, 0, height - 1)
            c = np.clip(col + dx, 0, width - 1)
            touch |= labels[r, c] == color
    return 1.0 - float(touch.mean())


def _emit_group(
    group: list[tuple[np.ndarray, np.ndarray]],
    *,
    fill: str,
    offset: tuple[int, int],
    scale: float,
    tolerance: float,
    corner: float,
    decimals: int,
    parameterized: bool,
    labels: np.ndarray,
    color: int,
    canvas: tuple[int, int],
) -> str:
    shift = np.asarray(offset, dtype=np.float64)
    fitted: list[FittedRing] = []
    for ring, noise in group:
        # Edges tucked under another shape are never seen; fit them loosely.
        hidden = _hidden_share(ring, labels, color) >= 0.98
        ring_tol = tolerance * (3.0 if hidden else 1.0)
        if parameterized and not hidden:
            circle = fit_circle(ring, tolerance=max(ring_tol, 1.1 * float(noise.mean()) + 0.05))
            if circle is not None:
                cx, cy, radius = circle
                if len(group) == 1:
                    return (
                        f'<circle cx="{_num((cx + shift[0]) * scale, decimals)}" '
                        f'cy="{_num((cy + shift[1]) * scale, decimals)}" '
                        f'r="{_num(radius * scale, decimals)}" fill="{fill}"/>'
                    )
                fitted.append(_transform(circle_ring(cx, cy, radius), shift, scale))
                continue
        result = fit_ring(ring, tolerance=ring_tol, corner_degrees=corner, noise=noise)
        if result is None:
            continue
        fitted.append(_transform(result, shift, scale))
    if not fitted:
        return ""
    if parameterized and len(fitted) == 1:
        rect = _as_rect(fitted[0])
        if rect is not None:
            x, y, w, h = rect
            # The full canvas is the background; keep it as a plain rectangle.
            if abs(x) < 0.05 and abs(y) < 0.05 and abs(w - canvas[0]) < 0.05 and abs(h - canvas[1]) < 0.05:
                x, y, w, h = 0.0, 0.0, float(canvas[0]), float(canvas[1])
            return (
                f'<rect x="{_num(x, decimals)}" y="{_num(y, decimals)}" '
                f'width="{_num(w, decimals)}" height="{_num(h, decimals)}" fill="{fill}"/>'
            )
    d = path_data(fitted, decimals=decimals)
    rule = ' fill-rule="evenodd"' if len(fitted) > 1 else ""
    return f'<path d="{d}" fill="{fill}"{rule}/>'


def _num(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _transform(ring: FittedRing, shift: np.ndarray, scale: float) -> FittedRing:
    sx, sy = float(shift[0]), float(shift[1])

    def move(values: tuple[float, ...]) -> tuple[float, ...]:
        if len(values) == 7:
            radius = values[0] * scale
            return (radius, radius, 0.0, values[3], values[4], (values[5] + sx) * scale, (values[6] + sy) * scale)
        return tuple(
            (value + (sx if i % 2 == 0 else sy)) * scale for i, value in enumerate(values)
        )

    x, y = ring.start
    start = ((x + sx) * scale, (y + sy) * scale)
    return FittedRing(start=start, segments=tuple(move(seg) for seg in ring.segments))


def _as_rect(ring: FittedRing) -> tuple[float, float, float, float] | None:
    """`(x, y, w, h)` when the ring is four axis-aligned straight sides."""
    if len(ring.segments) != 4 or any(len(seg) != 2 for seg in ring.segments):
        return None
    points = [ring.start, *ring.segments[:3]]
    xs = sorted(p[0] for p in points)
    ys = sorted(p[1] for p in points)
    slack = 0.06
    if xs[1] - xs[0] > slack or xs[3] - xs[2] > slack or ys[1] - ys[0] > slack or ys[3] - ys[2] > slack:
        return None
    for a, b in zip(points, points[1:] + points[:1]):
        if abs(a[0] - b[0]) > slack and abs(a[1] - b[1]) > slack:
            return None
    x, y = 0.5 * (xs[0] + xs[1]), 0.5 * (ys[0] + ys[1])
    w, h = 0.5 * (xs[2] + xs[3]) - x, 0.5 * (ys[2] + ys[3]) - y
    if w <= 0.5 or h <= 0.5:
        return None
    return x, y, w, h

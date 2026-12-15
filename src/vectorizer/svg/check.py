"""Result check: visual deviation from the original plus structural hints."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from vectorizer.domain.document import VectorDocument
from vectorizer.raster.color import srgb_u8_to_lab
from vectorizer.svg.cutline import strip_cut_contour
from vectorizer.svg.render import render_svg_rgba

# CIELAB / 100 distance treated as a visible difference (just-noticeable is ~0.02).
VISIBLE_DIFFERENCE = 0.06
NODE_WARNING = 50_000
_HEAT_RGB = np.array([229.0, 57.0, 53.0], dtype=np.float32) / 255.0


@dataclass(frozen=True)
class Finding:
    severity: str  # "ok", "info", or "warning"
    template: str
    params: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class QualityReport:
    heatmap: np.ndarray
    deviation_share: float
    mean_difference: float
    path_count: int
    node_count: int
    color_count: int
    open_outlines: int
    duplicate_shapes: int
    tiny_shapes: int
    background_shape: bool
    transparent_paint: bool
    findings: tuple[Finding, ...]


def check_result(
    document: VectorDocument, original: Image.Image, *, max_side: int = 1024
) -> QualityReport:
    base = strip_cut_contour(document)
    deviation, mean_difference, heatmap = _compare(base, original, max_side=max_side)
    stats = _geometry(base)
    from vectorizer.export.svg import document_has_transparent_paint

    transparent = document_has_transparent_paint(base)
    findings = _findings(deviation, stats, transparent)
    return QualityReport(
        heatmap=heatmap,
        deviation_share=deviation,
        mean_difference=mean_difference,
        path_count=base.path_count,
        node_count=stats["nodes"],
        color_count=stats["colors"],
        open_outlines=stats["open"],
        duplicate_shapes=stats["duplicates"],
        tiny_shapes=stats["tiny"],
        background_shape=bool(stats["background"]),
        transparent_paint=transparent,
        findings=findings,
    )


def _compare(
    document: VectorDocument, original: Image.Image, *, max_side: int
) -> tuple[float, float, np.ndarray]:
    source = original.convert("RGBA")
    scale = min(1.0, max_side / float(max(source.width, source.height)))
    width = max(1, int(round(source.width * scale)))
    height = max(1, int(round(source.height * scale)))
    if (width, height) != source.size:
        source = source.resize((width, height), Image.Resampling.LANCZOS)
    src = np.asarray(source, dtype=np.float32) / 255.0
    view_box = document.view_box or (0.0, 0.0, float(document.width), float(document.height))
    vec = render_svg_rgba(document.raw_svg, width, height, view_box=view_box).astype(np.float32) / 255.0

    # Composite both onto the original's own background so a knocked-out
    # background (transparent in the result) does not count as a deviation.
    over_white = src[..., :3] * src[..., 3:] + (1.0 - src[..., 3:])
    border = np.concatenate(
        (over_white[0], over_white[-1], over_white[:, 0], over_white[:, -1]), axis=0
    )
    background = np.median(border, axis=0).astype(np.float32)
    src_rgb = src[..., :3] * src[..., 3:] + background * (1.0 - src[..., 3:])
    vec_rgb = vec[..., :3] * vec[..., 3:] + background * (1.0 - vec[..., 3:])
    # CIELAB rather than OKLab: OKLab's cube root makes #000000 against
    # #050505 look like a visible difference.
    delta = srgb_u8_to_lab(src_rgb * 255.0) - srgb_u8_to_lab(vec_rgb * 255.0)
    distance = np.sqrt(np.sum(delta * delta, axis=-1))

    # Erode the mask so 1-px anti-aliasing fringes along every edge do not count.
    visible = Image.fromarray(((distance > VISIBLE_DIFFERENCE) * 255).astype(np.uint8))
    solid = np.asarray(visible.filter(ImageFilter.MinFilter(3))) > 0
    deviation = float(solid.mean())

    gray = src_rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    base = (0.55 + 0.45 * gray)[..., None].repeat(3, axis=-1)
    strength = np.clip((distance - 0.03) / 0.2, 0.0, 1.0) * np.where(solid, 1.0, 0.25)
    rgb = base * (1.0 - strength[..., None]) + _HEAT_RGB * strength[..., None]
    heatmap = np.empty((height, width, 4), dtype=np.uint8)
    heatmap[..., :3] = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    heatmap[..., 3] = 255
    return deviation, float(distance.mean()), heatmap


def _geometry(document: VectorDocument) -> dict[str, int]:
    from vectorizer.export.dxf import sample_path_subpaths

    vx, vy, vw, vh = document.view_box or (0.0, 0.0, float(document.width), float(document.height))
    tiny_limit = max(1.0, (max(vw, vh) / 400.0) ** 2)
    nodes = open_count = tiny = background = 0
    seen: set[tuple[str, str, str]] = set()
    duplicates = 0
    colors: set[str] = set()
    for group in document.groups:
        for path in group.paths:
            fill = path.fill.color.lower() if path.fill else ""
            if fill:
                colors.add(fill)
            key = (path.d.strip(), path.transform or "", fill)
            if key in seen:
                duplicates += 1
            seen.add(key)
            rings = sample_path_subpaths(path.d, curve_segments=1)
            nodes += sum(len(ring) for ring, _closed in rings)
            for ring, closed in rings:
                if not closed and len(ring) > 2 and math.dist(ring[0], ring[-1]) > 1e-6:
                    open_count += 1
            points = [point for ring, _closed in rings for point in ring]
            if not fill or not points:
                continue
            largest = max((_area(ring) for ring, _closed in rings), default=0.0)
            if largest < tiny_limit:
                tiny += 1
            tx, ty = _translate(path.transform)
            xs = [x + tx for x, _y in points]
            ys = [y + ty for _x, y in points]
            if (
                min(xs) <= vx + vw * 0.01
                and max(xs) >= vx + vw * 0.99
                and min(ys) <= vy + vh * 0.01
                and max(ys) >= vy + vh * 0.99
            ):
                background += 1
    return {
        "nodes": nodes,
        "open": open_count,
        "tiny": tiny,
        "duplicates": duplicates,
        "background": background,
        "colors": len(colors),
    }


def _findings(deviation: float, stats: dict[str, int], transparent: bool) -> tuple[Finding, ...]:
    share = f"{deviation * 100.0:.1f}\u00a0%"
    out: list[Finding] = []
    if deviation < 0.005:
        out.append(Finding("ok", "The result matches the original closely ({share} of the area differs visibly).", {"share": share}))
    elif deviation < 0.03:
        out.append(Finding("info", "Small deviations in {share} of the area. Check the red spots.", {"share": share}))
    else:
        out.append(
            Finding(
                "warning",
                "Visible deviations in {share} of the area. Try a higher quality, more colors, or another image type.",
                {"share": share},
            )
        )
    if stats["tiny"]:
        out.append(Finding("warning", "{count} tiny shapes (speckles). A stronger speckle filter removes them.", {"count": stats["tiny"]}))
    if stats["open"]:
        out.append(Finding("warning", "{count} open outlines. Cutters and lasers may not close them.", {"count": stats["open"]}))
    if stats["duplicates"]:
        out.append(Finding("warning", "{count} duplicate shapes. They would be cut or engraved twice.", {"count": stats["duplicates"]}))
    if stats["background"]:
        out.append(
            Finding(
                "warning",
                "A filled shape covers the whole canvas. If it is the background, remove it before adding a cut contour.",
            )
        )
    if stats["nodes"] > NODE_WARNING:
        out.append(Finding("warning", "Very complex result ({count} nodes). Editors and plotters may be slow; lower the node budget.", {"count": stats["nodes"]}))
    if transparent:
        out.append(Finding("info", "Some colors are partly transparent. PDF, EPS, and DXF ignore transparency."))
    if not any(item.severity == "warning" for item in out[1:]):
        out.append(Finding("ok", "No structural problems found."))
    return tuple(out)


def _area(ring: list[tuple[float, float]]) -> float:
    if len(ring) < 3:
        return 0.0
    total = 0.0
    x0, y0 = ring[-1]
    for x1, y1 in ring:
        total += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return abs(total) * 0.5


def _translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return 0.0, 0.0
    match = re.search(r"translate\(\s*([-\d.eE+]+)(?:[,\s]+([-\d.eE+]+))?\s*\)", transform)
    if not match:
        return 0.0, 0.0
    return float(match.group(1)), float(match.group(2) or 0.0)

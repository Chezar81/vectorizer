"""Cut contour: one outer outline per motif part, offset by a distance.

The outline is computed on a rendered alpha mask, dilated with a round disk,
so offsets get rounded corners. Holes and islands inside holes are absorbed by
their outer outline. Parts whose offsets touch merge into one outline.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import numpy as np

from vectorizer.domain.document import VectorDocument
from vectorizer.errors import SvgParseError
from vectorizer.svg.parse import parse_svg_document
from vectorizer.svg.render import render_svg_rgba
from vectorizer.vectorize.curves import fit_closed_contour, segments_to_path_d
from vectorizer.vectorize.iso_contour import marching_squares

CUT_CLASS = "cut-contour"
CUT_GROUP_ID = "cut-contour"
# Original "viewBox|width|height" before the canvas grew to fit the contour.
CANVAS_ATTR = "data-vectorizer-canvas"
DEFAULT_CUT_COLOR = "#ff00ff"
_RENDER_SIDE = 2048
_MIN_AREA_PX = 2.0


def is_cut_element(element: ET.Element) -> bool:
    return CUT_CLASS in (element.get("class") or "").split()


def has_cut_contour(document: VectorDocument) -> bool:
    if CUT_CLASS not in document.raw_svg:
        return False
    root = _root(document)
    return any(is_cut_element(element) for element in root.iter())


def strip_cut_contour(document: VectorDocument) -> VectorDocument:
    """Drop the cut contour and restore the original canvas."""
    if CUT_CLASS not in document.raw_svg and CANVAS_ATTR not in document.raw_svg:
        return document
    root = _root(document)
    _remove_cut_elements(root)
    _restore_canvas(root)
    return parse_svg_document(serialize_svg(root), backend_name=document.backend_name)


def canvas_svg(document: VectorDocument) -> str:
    """SVG on the original image canvas so previews stay aligned with the bitmap."""
    if CANVAS_ATTR not in document.raw_svg:
        return document.raw_svg
    root = _root(document)
    _restore_canvas(root)
    return serialize_svg(root)


def add_cut_contour(
    document: VectorDocument,
    offset: float,
    *,
    color: str = DEFAULT_CUT_COLOR,
    render_side: int = _RENDER_SIDE,
) -> VectorDocument | None:
    """Return the document with a fresh cut contour, or None if nothing is visible.

    `offset` is in document units (image pixels). An existing contour is replaced.
    """
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("The cut contour distance must be zero or positive.")
    base = strip_cut_contour(document)
    vx, vy, vw, vh = base.view_box or (0.0, 0.0, float(base.width), float(base.height))
    if vw <= 0 or vh <= 0:
        raise ValueError("The document has invalid dimensions.")
    scale = max(1, int(render_side)) / max(vw, vh)
    width = max(1, int(round(vw * scale)))
    height = max(1, int(round(vh * scale)))
    sx = width / vw
    sy = height / vh
    alpha = render_svg_rgba(base.raw_svg, width, height, view_box=(vx, vy, vw, vh))[..., 3]
    field = alpha.astype(np.float32) / 255.0
    radius = float(offset) * (sx + sy) * 0.5
    pad = int(math.ceil(radius)) + 2
    field = np.pad(field, pad)
    if radius >= 0.5:
        field = _dilate(field, radius)
    rings = _outer_rings(marching_squares(field, level=0.5))
    if not rings:
        return None

    tolerance = max(0.2, 0.75 / min(sx, sy))
    paths: list[str] = []
    min_x, min_y = vx, vy
    max_x, max_y = vx + vw, vy + vh
    for ring in rings:
        points = [(vx + (x - pad + 0.5) / sx, vy + (y - pad + 0.5) / sy) for x, y in ring]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        min_x, max_x = min(min_x, *xs), max(max_x, *xs)
        min_y, max_y = min(min_y, *ys), max(max_y, *ys)
        segments = fit_closed_contour(points, tolerance=tolerance, corner_degrees=50.0)
        d = segments_to_path_d(segments, decimals=3) if segments else ""
        if not d:
            d = "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in points[:-1]) + " Z"
        paths.append(d)

    root = _root(base)
    namespace = _namespace(root)
    if min_x < vx or min_y < vy or max_x > vx + vw or max_y > vy + vh:
        margin = 1.0
        _grow_canvas(
            root,
            base,
            (min_x - margin, min_y - margin, max_x - min_x + 2 * margin, max_y - min_y + 2 * margin),
        )
    group = ET.SubElement(root, _tag("g", namespace))
    group.set("id", CUT_GROUP_ID)
    group.set("class", CUT_CLASS)
    for index, d in enumerate(paths, start=1):
        element = ET.SubElement(group, _tag("path", namespace))
        element.set("id", f"cut-contour-{index}")
        element.set("class", CUT_CLASS)
        element.set("d", d)
        element.set("fill", "none")
        element.set("stroke", color)
        element.set("stroke-width", "1")
        element.set("vector-effect", "non-scaling-stroke")
    return parse_svg_document(serialize_svg(root), backend_name=base.backend_name)


def _dilate(field: np.ndarray, radius: float) -> np.ndarray:
    """Convolve with an anti-aliased disk. The pad keeps FFT wrap-around out of the result."""
    r = int(math.ceil(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = np.clip(radius + 0.5 - np.hypot(xx, yy), 0.0, 1.0).astype(np.float32)
    kernel = np.zeros(field.shape, dtype=np.float32)
    kernel[: 2 * r + 1, : 2 * r + 1] = disk
    kernel = np.roll(kernel, (-r, -r), axis=(0, 1))
    spectrum = np.fft.rfft2(field) * np.fft.rfft2(kernel)
    return np.fft.irfft2(spectrum, s=field.shape).astype(np.float32)


def _outer_rings(contours: list[list[tuple[float, float]]]) -> list[np.ndarray]:
    """Keep rings that are not inside a larger ring (drops holes and islands in holes)."""
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        ring = np.asarray(contour, dtype=np.float64)
        if len(ring) < 4:
            continue
        x, y = ring[:, 0], ring[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        if area >= _MIN_AREA_PX:
            candidates.append((area, ring))
    candidates.sort(key=lambda item: -item[0])
    kept: list[np.ndarray] = []
    for _area, ring in candidates:
        px, py = float(ring[0, 0]), float(ring[0, 1])
        if not any(_contains(outer, px, py) for outer in kept):
            kept.append(ring)
    return kept


def _contains(ring: np.ndarray, x: float, y: float) -> bool:
    xs, ys = ring[:, 0], ring[:, 1]
    x0, y0 = np.roll(xs, 1), np.roll(ys, 1)
    crosses = (ys > y) != (y0 > y)
    denom = np.where(y0 - ys == 0, 1e-12, y0 - ys)
    x_hit = (x0 - xs) * (y - ys) / denom + xs
    return bool(np.count_nonzero(crosses & (x < x_hit)) % 2)


def _grow_canvas(
    root: ET.Element, base: VectorDocument, box: tuple[float, float, float, float]
) -> None:
    _vx, _vy, vw, vh = base.view_box or (0.0, 0.0, float(base.width), float(base.height))
    root.set(
        CANVAS_ATTR,
        "|".join((root.get("viewBox") or "", root.get("width") or "", root.get("height") or "")),
    )
    root.set("viewBox", " ".join(f"{value:.6g}" for value in box))
    root.set("width", _scaled_length(root.get("width"), base.width, box[2] / vw))
    root.set("height", _scaled_length(root.get("height"), base.height, box[3] / vh))


def _scaled_length(value: str | None, fallback: float, factor: float) -> str:
    match = re.fullmatch(r"\s*([-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Z%]*)\s*", value or "")
    number, unit = (float(match.group(1)), match.group(2)) if match else (float(fallback), "")
    return f"{number * factor:.6g}{unit}"


def _remove_cut_elements(root: ET.Element) -> None:
    for parent in list(root.iter()):
        for child in list(parent):
            if is_cut_element(child):
                parent.remove(child)


def _restore_canvas(root: ET.Element) -> None:
    stored = root.get(CANVAS_ATTR)
    if stored is None:
        return
    parts = stored.split("|")
    for name, value in zip(("viewBox", "width", "height"), parts + ["", "", ""]):
        if value:
            root.set(name, value)
        elif name in root.attrib:
            del root.attrib[name]
    del root.attrib[CANVAS_ATTR]


def _root(document: VectorDocument) -> ET.Element:
    try:
        return ET.fromstring(document.raw_svg)
    except ET.ParseError as exc:
        raise SvgParseError(f"Cannot edit SVG: {exc}") from exc


def _namespace(root: ET.Element) -> str | None:
    if root.tag.startswith("{") and "}" in root.tag:
        return root.tag[1:].split("}", 1)[0]
    return None


def _tag(name: str, namespace: str | None) -> str:
    return f"{{{namespace}}}{name}" if namespace else name


def serialize_svg(root: ET.Element) -> str:
    namespace = _namespace(root)
    if namespace:
        ET.register_namespace("", namespace)
    text = ET.tostring(root, encoding="unicode")
    if not text.lstrip().startswith("<?xml"):
        text = '<?xml version="1.0" encoding="UTF-8"?>\n' + text
    return text

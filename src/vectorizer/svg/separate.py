"""Split a vector result into one document per fill color (plus the cut contour)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from vectorizer.domain.document import VectorDocument
from vectorizer.domain.settings import DxfCurveMode, normalize_hex
from vectorizer.errors import ExportError, SvgParseError
from vectorizer.svg.cutline import is_cut_element, serialize_svg
from vectorizer.svg.parse import parse_svg_document

CUT_KEY = "cut-contour"
SEPARATION_FORMATS = ("svg", "pdf", "dxf")
_DRAWABLE = {"path", "circle", "rect", "ellipse", "polygon", "polyline"}
_CONTAINERS = {"g", "a", "switch"}


@dataclass(frozen=True)
class ColorLayer:
    key: str
    shape_count: int


def color_layers(document: VectorDocument) -> list[ColorLayer]:
    """Fill colors in paint order; the cut contour (if any) comes last."""
    counts: dict[str, int] = {}
    for _element, _parent, key in _drawables(_root(document)):
        if key is not None:
            counts[key] = counts.get(key, 0) + 1
    keys = [key for key in counts if key != CUT_KEY]
    if CUT_KEY in counts:
        keys.append(CUT_KEY)
    return [ColorLayer(key, counts[key]) for key in keys]


def isolate_layer(document: VectorDocument, key: str) -> VectorDocument:
    """Keep only shapes of one layer. The canvas stays identical for registration."""
    root = _root(document)
    kept = 0
    for element, parent, element_key in _drawables(root):
        if element_key == key:
            kept += 1
        else:
            parent.remove(element)
    if kept == 0:
        raise ExportError(f"The result has no shapes for layer {key}.")
    removed = True
    while removed:
        removed = False
        for parent in list(root.iter()):
            for child in list(parent):
                if _local(child.tag) in _CONTAINERS and len(child) == 0:
                    parent.remove(child)
                    removed = True
    return parse_svg_document(serialize_svg(root), backend_name=document.backend_name)


def layer_file_label(key: str) -> str:
    if key == CUT_KEY:
        return CUT_KEY
    label = re.sub(r"[^0-9A-Za-z]+", "-", key).strip("-")
    return label or "color"


def separation_paths(
    directory: str | Path, stem: str, keys: list[str], fmt: str
) -> list[Path]:
    if fmt not in SEPARATION_FORMATS:
        raise ExportError(f"Unsupported separation format: {fmt}")
    folder = Path(directory)
    safe_stem = re.sub(r'[\\/:*?"<>|]+', "_", stem).strip() or "vectorizer"
    return [
        folder / f"{safe_stem}-{index:02d}-{layer_file_label(key)}.{fmt}"
        for index, key in enumerate(keys, start=1)
    ]


def export_color_separations(
    document: VectorDocument,
    keys: list[str],
    directory: str | Path,
    stem: str,
    fmt: str,
    *,
    width_mm: float | None = None,
    dxf_curve_mode: DxfCurveMode | str = DxfCurveMode.LINES,
) -> list[Path]:
    """Write one file per selected layer. Every file uses the same canvas and size."""
    from vectorizer.export.dxf import export_dxf
    from vectorizer.export.pdf import export_pdf
    from vectorizer.export.svg import export_svg

    if not keys:
        raise ExportError("Select at least one color to export.")
    destinations = separation_paths(directory, stem, keys, fmt)
    layers = [isolate_layer(document, key) for key in keys]
    written: list[Path] = []
    for layer, dest in zip(layers, destinations):
        if fmt == "svg":
            written.append(export_svg(layer, dest, width_mm=width_mm))
        elif fmt == "pdf":
            written.append(export_pdf(layer, dest, width_mm=width_mm))
        else:
            written.append(
                export_dxf(layer, dest, curve_mode=dxf_curve_mode, width_mm=width_mm)
            )
    return written


def _drawables(root: ET.Element) -> list[tuple[ET.Element, ET.Element, str | None]]:
    found: list[tuple[ET.Element, ET.Element, str | None]] = []

    def walk(parent: ET.Element, fill: str | None, cut: bool) -> None:
        for child in list(parent):
            tag = _local(child.tag)
            own = _own_fill(child)
            child_fill = own if own is not None else fill
            child_cut = cut or is_cut_element(child)
            if tag in _DRAWABLE:
                found.append((child, parent, CUT_KEY if child_cut else _fill_key(child_fill)))
            elif tag in _CONTAINERS:
                walk(child, child_fill, child_cut)

    # SVG paints shapes without a fill attribute black.
    walk(root, _own_fill(root) or "#000000", False)
    return found


def _own_fill(element: ET.Element) -> str | None:
    style = element.get("style") or ""
    match = re.search(r"(?:^|;)\s*fill\s*:\s*([^;]+)", style)
    if match:
        return match.group(1).strip()
    value = element.get("fill")
    return value.strip() if value else None


def _fill_key(fill: str | None) -> str | None:
    if fill is None:
        return None
    text = fill.strip().lower()
    if text in {"none", "transparent", ""}:
        return None
    try:
        return normalize_hex(text)
    except ValueError:
        return text


def _root(document: VectorDocument) -> ET.Element:
    try:
        return ET.fromstring(document.raw_svg)
    except ET.ParseError as exc:
        raise SvgParseError(f"Cannot split SVG: {exc}") from exc


def _local(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag.split("}", 1)[1]
    return tag

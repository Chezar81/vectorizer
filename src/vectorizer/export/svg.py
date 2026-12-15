"""SVG export writes backend geometry, not a rasterized preview."""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

from vectorizer.domain.document import VectorDocument
from vectorizer.domain.settings import HierarchyMode, SvgPaintStyle, TraceSettings
from vectorizer.errors import ExportError
from vectorizer.export.size import svg_with_physical_size
from vectorizer.svg.edit import apply_paint_style

_DRAWABLE = {"path", "circle", "rect", "ellipse", "polygon", "polyline"}


def _local(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _ns_tag(name: str, namespace: str | None) -> str:
    if namespace:
        return f"{{{namespace}}}{name}"
    return name


def document_has_transparent_paint(document: VectorDocument) -> bool:
    """True when a fill uses partial alpha. Holes and `fill="none"` do not count.

    EPS, PDF, and DXF drop that alpha. Callers should suggest a PNG preview.
    """
    for group in document.groups:
        for path in group.paths:
            fill = path.fill
            if fill is None:
                continue
            if fill.opacity < 0.999:
                return True
            color = fill.color.strip().lower()
            if color in {"transparent"} or color.startswith("rgba("):
                return True
            if color.startswith("#") and len(color) >= 9 and color[7:9] != "ff":
                return True
    return False


def group_svg_by_fill(svg_text: str) -> str:
    """Group consecutive same-fill shapes without changing SVG paint order."""
    if not svg_text or not svg_text.strip():
        return svg_text
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return svg_text
    namespace = None
    if root.tag.startswith("{") and "}" in root.tag:
        namespace = root.tag[1:].split("}", 1)[0]
    children = list(root)
    if not any(_local(child.tag) in _DRAWABLE for child in children):
        return svg_text
    if any(_local(element.tag) == "style" for element in root.iter()):
        return svg_text
    existing_ids = {element.get("id") for element in root.iter()}
    root[:] = []
    current: ET.Element | None = None
    current_key: str | None = None
    group_index = 0
    for element in children:
        if _local(element.tag) not in _DRAWABLE:
            root.append(element)
            current = None
            current_key = None
            continue
        fill = (element.get("fill") or "").strip()
        key = fill.lower() if fill else "(unfilled)"
        if current is None or key != current_key:
            group_index += 1
            current = ET.SubElement(root, _ns_tag("g", namespace))
            safe = "".join(ch if ch.isalnum() else "-" for ch in key).strip("-") or "none"
            group_id = f"fill-{safe[:48]}-{group_index}"
            while group_id in existing_ids:
                group_id += "-"
            existing_ids.add(group_id)
            current.set("id", group_id)
            if key.startswith("#"):
                current.set("fill", key)
            current_key = key
        current.append(element)
    if namespace:
        ET.register_namespace("", namespace)
    svg = ET.tostring(root, encoding="unicode")
    if not svg.lstrip().startswith("<?xml"):
        svg = '<?xml version="1.0" encoding="UTF-8"?>\n' + svg
    return svg


def export_svg(
    document: VectorDocument,
    destination: str | Path,
    *,
    paint_style: SvgPaintStyle | str = SvgPaintStyle.FILL,
    gap_filler_width: float = 2.0,
    gap_filler_non_scaling: bool = True,
    settings: TraceSettings | None = None,
    width_mm: float | None = None,
) -> Path:
    path = Path(destination)
    if path.exists() and path.is_dir():
        raise ExportError(f"Refusing to overwrite a directory: {path}")
    style = SvgPaintStyle(paint_style)
    width = gap_filler_width
    non_scaling = gap_filler_non_scaling
    working = document
    if settings is not None:
        style = settings.svg_paint_style
        width = settings.gap_filler_width
        non_scaling = settings.gap_filler_non_scaling
        if HierarchyMode(settings.hierarchical) == HierarchyMode.CUTOUT:
            grouped = group_svg_by_fill(document.raw_svg)
            if grouped != document.raw_svg:
                working = replace(document, raw_svg=grouped)
    svg = apply_paint_style(
        working,
        style,
        gap_filler_width=width,
        gap_filler_non_scaling=non_scaling,
    ).raw_svg
    if not svg.strip():
        raise ExportError("There is no vector document to export.")
    if width_mm is not None:
        svg = svg_with_physical_size(replace(working, raw_svg=svg), width_mm)
    payload = svg.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".vectorizer-", suffix=".svg", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception as exc:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise ExportError(f"Could not write SVG: {exc}") from exc
    return path

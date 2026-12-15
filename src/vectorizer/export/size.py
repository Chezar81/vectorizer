"""Physical dimensions for vector exports."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from vectorizer.domain.document import VectorDocument
from vectorizer.errors import ExportError


def physical_size(document: VectorDocument, width_mm: float) -> tuple[float, float]:
    if not math.isfinite(width_mm) or width_mm <= 0:
        raise ExportError("The target width must be a positive number.")
    if document.view_box is not None:
        _, _, width, height = document.view_box
    else:
        width, height = document.width, document.height
    if not all(math.isfinite(value) and value > 0 for value in (width, height)):
        raise ExportError("The document has invalid dimensions.")
    return width_mm, width_mm * height / width


def svg_with_physical_size(document: VectorDocument, width_mm: float) -> str:
    width, height = physical_size(document, width_mm)
    try:
        root = ET.fromstring(document.raw_svg)
    except ET.ParseError as exc:
        raise ExportError(f"Cannot set SVG dimensions: {exc}") from exc
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ExportError("The vector document has no SVG root.")
    if root.get("viewBox") is None:
        root.set("viewBox", f"0 0 {document.width:.12g} {document.height:.12g}")
    root.set("width", f"{width:.12g}mm")
    root.set("height", f"{height:.12g}mm")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)

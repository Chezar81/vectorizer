"""Rasterize SVG text into numpy arrays for analysis (not for export)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

from vectorizer.errors import SvgParseError


def render_svg_rgba(
    svg_text: str,
    width: int,
    height: int,
    *,
    view_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Return straight (non-premultiplied) RGBA uint8 with shape (height, width, 4).

    `view_box` overrides the SVG's own viewBox, so a caller can render exactly
    the original image area of a document whose canvas was enlarged.
    """
    renderer = QSvgRenderer(QByteArray(svg_text.encode("utf-8")))
    if not renderer.isValid():
        raise SvgParseError("The SVG could not be rendered.")
    if view_box is not None:
        renderer.setViewBox(QRectF(*view_box))
    width = max(1, int(width))
    height = max(1, int(height))
    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, width, height))
    painter.end()
    stride = image.bytesPerLine()
    buffer = np.frombuffer(image.constBits(), dtype=np.uint8, count=stride * height)
    rows = buffer.reshape(height, stride)[:, : width * 4]
    return rows.reshape(height, width, 4).copy()

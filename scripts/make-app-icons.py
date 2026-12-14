#!/usr/bin/env python3
"""Generate app and desktop icon variants from the approved 1024px PNG."""

from __future__ import annotations

import base64
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ICONS = ROOT / "src" / "vectorizer" / "resources" / "icons"
HICOLOR = ROOT / "packaging" / "icons" / "hicolor"
SIZES = (16, 24, 32, 48, 64, 128, 256, 512)


def main() -> None:
    with Image.open(ICONS / "vectorizer.png") as source:
        if source.size != (1024, 1024):
            raise ValueError("The source icon must be 1024x1024 pixels")
        base = source.convert("RGBA")

    for size in SIZES:
        image = base.resize((size, size), Image.Resampling.LANCZOS)
        destination = HICOLOR / f"{size}x{size}" / "apps" / "vectorizer.png"
        image.save(destination)
        if size == 256:
            image.save(ICONS / "vectorizer-256.png")

    encoded = base64.b64encode(
        (HICOLOR / "512x512" / "apps" / "vectorizer.png").read_bytes()
    ).decode("ascii")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 512 512" '
        'role="img" aria-label="Vectorizer">\n'
        f'  <image width="512" height="512" xlink:href="data:image/png;base64,{encoded}"/>\n'
        "</svg>\n"
    )
    (ICONS / "vectorizer.svg").write_text(svg, encoding="utf-8")
    (HICOLOR / "scalable" / "apps" / "vectorizer.svg").write_text(
        svg, encoding="utf-8"
    )


if __name__ == "__main__":
    main()

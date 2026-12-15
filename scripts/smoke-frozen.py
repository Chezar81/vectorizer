#!/usr/bin/env python3
"""Verify that a packaged Vectorizer executable can trace a raster to SVG."""

import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw


def main(executable: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="vectorizer-smoke-") as directory:
        source = Path(directory) / "logo.png"
        output = source.with_suffix(".svg")
        image = Image.new("RGB", (768, 768), "#6f91a8")
        draw = ImageDraw.Draw(image)
        draw.ellipse((100, 100, 664, 664), fill="#ebb81a")
        draw.rectangle((268, 268, 496, 496), fill="#ffffff")
        image.resize((192, 192), Image.Resampling.LANCZOS).save(source)
        subprocess.run(
            [str(executable.resolve(strict=True)), str(source), "-o", str(output)],
            check=True,
            timeout=90,
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        )
        ns = "{http://www.w3.org/2000/svg}"
        root = ET.parse(output).getroot()
        geometry = {ns + "path", ns + "circle", ns + "rect"}
        shapes = [node for node in root.iter() if node.tag in geometry]
        if root.tag != ns + "svg" or len(shapes) < 3:
            raise SystemExit("Packaged executable did not trace the three-part logo.")
        print("Packaged executable produced SVG geometry.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} <packaged executable>")
    main(Path(sys.argv[1]))

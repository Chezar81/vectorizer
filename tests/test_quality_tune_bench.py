from __future__ import annotations

import numpy as np

from scripts.quality_tune_bench import _composite_on_white


def test_white_compositing_handles_premultiplied_render_pixels() -> None:
    source = np.asarray([[[200, 0, 0, 128]]], dtype=np.float32)
    rendered = np.asarray([[[100, 0, 0, 128]]], dtype=np.float32)

    source_rgb = _composite_on_white(source)
    rendered_rgb = _composite_on_white(rendered, premultiplied=True)

    assert np.allclose(source_rgb, rendered_rgb, atol=0.5)

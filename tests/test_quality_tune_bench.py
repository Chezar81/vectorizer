from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.quality_tune_bench import (
    _composite_on_white,
    _reconstruction_errors,
    _rmse_metrics,
)
from vectorizer.domain.settings import AutomaticQuality, EdgeTreatment
from vectorizer.raster.analyzer import analyze_image
from vectorizer.raster.loader import load_image
from vectorizer.vectorize.dispatch import trace_prepared


def test_white_compositing_handles_premultiplied_render_pixels() -> None:
    source = np.asarray([[[200, 0, 0, 128]]], dtype=np.float32)
    rendered = np.asarray([[[100, 0, 0, 128]]], dtype=np.float32)

    source_rgb = _composite_on_white(source)
    rendered_rgb = _composite_on_white(rendered, premultiplied=True)

    assert np.allclose(source_rgb, rendered_rgb, atol=0.5)


def test_reconstruction_detects_transparency_hidden_by_white_background() -> None:
    source = np.asarray([[[255, 255, 255, 0]]], dtype=np.float32)
    rendered = np.asarray([[[255, 255, 255, 255]]], dtype=np.float32)

    metrics = _reconstruction_errors(source, rendered)

    assert metrics["rmse"] == 0
    assert metrics["rmse_black"] == 255
    assert metrics["alpha_rmse"] == 255


@pytest.mark.parametrize("name", ["transparent.png", "disconnected.png", "mono_logo.png"])
def test_automatic_two_color_art_retains_color_and_alpha(fixtures, name: str) -> None:
    image = load_image(fixtures[name]).image
    analysis = analyze_image(image)
    result = trace_prepared(
        image, analysis.suggested, content_kind=analysis.content_kind.value
    )
    metrics = _rmse_metrics(image, result.document.raw_svg)

    assert metrics is not None
    assert metrics["rmse"] < 1
    assert metrics["rmse_black"] < 1
    assert metrics["alpha_rmse"] < 1


def test_automatic_keeps_light_mark_on_dark_background() -> None:
    image = Image.new("RGB", (96, 96), "black")
    ImageDraw.Draw(image).ellipse((20, 20, 75, 75), fill="white")
    analysis = analyze_image(image)
    result = trace_prepared(
        image, analysis.suggested, content_kind=analysis.content_kind.value
    )
    metrics = _rmse_metrics(image, result.document.raw_svg)

    assert metrics is not None
    assert metrics["rmse"] < 1
    assert metrics["alpha_rmse"] == 0


def test_automatic_keeps_full_bleed_colored_logo_background() -> None:
    background = (113, 143, 164)
    image = Image.new("RGB", (192, 192), background)
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 171, 171), fill=(242, 184, 20))
    draw.ellipse((35, 35, 155, 155), fill="white")
    draw.rectangle((90, 90, 170, 170), fill=background)

    analysis = analyze_image(image)
    result = trace_prepared(
        image, analysis.suggested, content_kind=analysis.content_kind.value
    )
    metrics = _rmse_metrics(image, result.document.raw_svg)

    assert not analysis.suggested.remove_background
    assert metrics is not None
    assert metrics["rmse"] < 5
    assert metrics["alpha_rmse"] == 0

    removed = trace_prepared(
        image, replace(analysis.suggested, remove_background=True),
        content_kind=analysis.content_kind.value,
    )
    removed_metrics = _rmse_metrics(image, removed.document.raw_svg)
    assert removed_metrics is not None
    assert removed_metrics["alpha_rmse"] > 100


def test_automatic_blended_artwork_preserves_contour_detail() -> None:
    image = Image.new("RGBA", (768, 768), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((6, 6, 761, 761), fill=(96, 132, 205, 255))
    draw.ellipse((84, 84, 684, 684), fill=(245, 110, 40, 255))
    draw.polygon([(384, 130), (610, 578), (158, 578)], fill="white")
    image = image.resize((256, 256), Image.Resampling.LANCZOS)

    analysis = analyze_image(image)
    assert analysis.suggested.edge_treatment == EdgeTreatment.BLENDED
    result = trace_prepared(
        image, analysis.suggested, content_kind=analysis.content_kind.value
    )
    metrics = _rmse_metrics(image, result.document.raw_svg)

    assert metrics is not None
    assert metrics["rmse"] < 4.8
    assert metrics["rmse_black"] < 4.8
    assert metrics["alpha_rmse"] < 3

    fast = analyze_image(image, quality=AutomaticQuality.FAST).suggested
    high = analyze_image(image, quality=AutomaticQuality.HIGH).suggested
    assert fast.contour_smoothness == 50
    assert high.contour_smoothness < analysis.suggested.contour_smoothness

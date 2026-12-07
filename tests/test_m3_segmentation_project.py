from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vectorizer.domain.settings import ColorMode, PathFitMode, TraceSettings
from vectorizer.jobs.runner import run_trace_sync
from vectorizer.project.io import ProjectData, load_project, save_project
from vectorizer.raster.loader import load_image
from vectorizer.segmentation.build import build_segmentation
from vectorizer.segmentation.history import SegmentationHistory
from vectorizer.segmentation.map import SegmentationMap
from vectorizer.segmentation.ops import brush_stroke, flood_fill, remove_small_regions


def test_build_and_flood_fill_changes_map(fixtures: dict[str, Path]) -> None:
    source = load_image(fixtures["disconnected.png"]).image
    seg = build_segmentation(source, TraceSettings(target_colors=4))
    before = seg.to_png_bytes()
    # Find an opaque pixel.
    px = next(
        (x, y)
        for y in range(seg.size[1])
        for x in range(seg.size[0])
        if seg.pixel(x, y)[3] > 0
    )
    edited = flood_fill(seg, px[0], px[1], (255, 0, 0, 255))
    assert edited.to_png_bytes() != before
    assert edited.pixel(px[0], px[1])[:3] == (255, 0, 0)


def test_flood_fill_matches_four_connected_reference() -> None:
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 3, size=(31, 47), dtype=np.uint8)
    labels[3:25, 4:40] = 1
    labels[10:20, 20] = 2
    rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
    rgba[..., 0] = labels
    rgba[..., 3] = 255
    source = SegmentationMap(Image.fromarray(rgba))
    expected = rgba.copy()
    color = (9, 8, 7, 128)
    pending = deque([(4, 3)])
    while pending:
        x, y = pending.popleft()
        if not (0 <= x < labels.shape[1] and 0 <= y < labels.shape[0]):
            continue
        if tuple(expected[y, x]) != (1, 0, 0, 255):
            continue
        expected[y, x] = color
        pending.extend(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))

    filled = flood_fill(source, 4, 3, color)

    np.testing.assert_array_equal(np.asarray(filled.image), expected)
    np.testing.assert_array_equal(np.asarray(source.image), rgba)


def test_flood_fill_crosses_chunk_boundaries_and_hardens_soft_source() -> None:
    image = Image.new("RGBA", (1200, 3), (10, 20, 30, 255))
    image.putpixel((600, 1), (0, 0, 0, 0))
    soft = Image.new("RGBA", image.size, (100, 110, 120, 255))
    source = SegmentationMap(image, soft_source=soft)

    filled = flood_fill(source, 0, 1, (1, 2, 3, 255))

    assert filled.pixel(1199, 1) == (1, 2, 3, 255)
    assert filled.pixel(600, 1) == (0, 0, 0, 0)
    assert filled.soft_source is not None
    assert filled.soft_source.getpixel((1199, 1)) == (1, 2, 3, 255)
    assert filled.soft_source.getpixel((600, 1)) == (100, 110, 120, 255)
    assert source.soft_source is not None
    assert source.soft_source.getpixel((0, 1)) == (100, 110, 120, 255)


def test_flood_fill_handles_fragmented_connected_region() -> None:
    y, x = np.indices((50, 80))
    connected = (y % 2 == 0) | (x % 2 == 0)
    rgba = np.zeros((50, 80, 4), dtype=np.uint8)
    rgba[..., 0] = connected
    rgba[..., 3] = 255
    source = SegmentationMap(Image.fromarray(rgba))

    filled = flood_fill(source, 0, 0, (9, 8, 7, 255))

    expected = rgba.copy()
    expected[connected] = (9, 8, 7, 255)
    np.testing.assert_array_equal(np.asarray(filled.image), expected)


def test_harden_soft_only_updates_changed_rgba_pixels() -> None:
    before = Image.new("RGBA", (3, 1), (10, 20, 30, 255))
    hard = before.copy()
    hard.putpixel((1, 0), (10, 20, 30, 128))
    hard.putpixel((2, 0), (11, 20, 30, 255))
    soft = Image.new("RGBA", (3, 1), (70, 80, 90, 100))
    seg = SegmentationMap(hard, soft_source=soft)

    seg.harden_soft_where_changed(before)

    assert seg.soft_source is not None
    assert seg.soft_source.getpixel((0, 0)) == (70, 80, 90, 100)
    assert seg.soft_source.getpixel((1, 0)) == (10, 20, 30, 128)
    assert seg.soft_source.getpixel((2, 0)) == (11, 20, 30, 255)


def test_remove_small_regions(fixtures: dict[str, Path]) -> None:
    image = Image.new("RGBA", (40, 40), (255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 5, 30, 30), fill=(0, 0, 0, 255))
    draw.point((38, 38), fill=(0, 0, 0, 255))
    seg = build_segmentation(image, TraceSettings(target_colors=2, remove_background=False))
    cleaned = remove_small_regions(seg, min_pixels=5)
    assert cleaned.pixel(38, 38)[3] == 0
    assert cleaned.pixel(10, 10)[3] == 255


def test_undo_redo_memory_bound(fixtures: dict[str, Path]) -> None:
    source = load_image(fixtures["mono_logo.png"]).image
    seg = build_segmentation(source, TraceSettings(target_colors=2))
    history = SegmentationHistory(seg, max_bytes=2_000_000, max_steps=5)
    for i in range(8):
        edited = brush_stroke(history.current(), [(10 + i, 10)], (10, 20, 30, 255), radius=2)
        history.commit(edited)
    assert history.depth <= 5
    assert history.can_undo
    restored = history.undo()
    assert restored is not None
    assert history.can_redo
    history.redo()


def test_segmentation_edits_affect_retrace(fixtures: dict[str, Path]) -> None:
    source = load_image(fixtures["disconnected.png"]).image
    settings = TraceSettings(
        colormode=ColorMode.COLOR,
        mode=PathFitMode.POLYGON,
        filter_speckle=0,
        target_colors=4,
        apply_preprocess=True,
    ).validated()
    baseline = run_trace_sync(source, settings)

    seg = build_segmentation(source, settings)
    # Paint a large new region that must appear as an extra/different path set.
    edited = brush_stroke(
        seg,
        [(20, 10), (70, 10), (70, 40), (20, 40), (20, 10)],
        (200, 20, 20, 255),
        radius=3,
    )
    retrace_settings = TraceSettings(
        colormode=ColorMode.COLOR,
        mode=PathFitMode.POLYGON,
        filter_speckle=0,
        apply_preprocess=False,
    ).validated()
    edited_result = run_trace_sync(edited.image, retrace_settings)
    # Edits must change exported SVG content.
    assert edited_result.document.raw_svg != baseline.document.raw_svg
    assert "#c81414" in edited_result.document.raw_svg.lower() or edited_result.document.path_count != baseline.document.path_count


def test_project_round_trip(fixtures: dict[str, Path], tmp_path: Path) -> None:
    source = load_image(fixtures["aa_logo.png"]).image
    settings = TraceSettings(filter_speckle=3, target_colors=6).validated()
    seg = build_segmentation(source, settings)
    result = run_trace_sync(source, settings)
    dest = tmp_path / "demo.vproj"
    save_project(
        dest,
        ProjectData(
            source=source,
            settings=settings,
            segmentation=seg,
            result_svg=result.document.raw_svg,
            source_name="aa_logo.png",
            notes=("fixture",),
        ),
    )
    loaded = load_project(dest)
    assert loaded.source.size == source.size
    assert loaded.settings.filter_speckle == 3
    assert loaded.segmentation is not None
    assert loaded.segmentation.size == source.size
    assert loaded.result_svg and "<path" in loaded.result_svg
    assert loaded.document is not None
    assert loaded.document.path_count >= 1


def test_project_rejects_path_traversal(tmp_path: Path, fixtures: dict[str, Path]) -> None:
    import io
    import json
    import zipfile

    from vectorizer.errors import ProjectError
    import pytest

    bad = tmp_path / "evil.vproj"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema": 1,
                    "format": "vectorizer-project",
                    "source": "../evil.png",
                    "settings": TraceSettings().to_json(),
                }
            ),
        )
        buf = io.BytesIO()
        Image.new("RGBA", (4, 4), (0, 0, 0, 255)).save(buf, format="PNG")
        zf.writestr("../evil.png", buf.getvalue())
    with pytest.raises(ProjectError):
        load_project(bad)

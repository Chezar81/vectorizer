from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

from vectorizer.gui.canvas import ImageCanvas
from vectorizer.gui.main_window import MainWindow
from vectorizer.gui.theme import apply_theme
from vectorizer.jobs.runner import run_trace_sync
from vectorizer.domain.settings import (
    AutomaticQuality, ColorMode, PathFitMode, TraceSettings, WorkflowMode,
)
from vectorizer.raster.loader import load_image
from vectorizer.resources import icon_path


@pytest.fixture(scope="module")
def qapp(tmp_path_factory) -> QApplication:
    from vectorizer.presets import set_presets_dir_override

    set_presets_dir_override(tmp_path_factory.mktemp("presets"))
    app = QApplication.instance()
    if app is None:
        app = QApplication(["vectorizer-tests"])
    assert isinstance(app, QApplication)
    apply_theme(app, dark=True)
    apply_theme(app, dark=False)
    return app


def _wait_for_preparation(window: MainWindow, timeout_ms: int = 30000) -> None:
    import time

    deadline = time.monotonic() + timeout_ms / 1000
    while window._preparing_image and time.monotonic() < deadline:
        QTest.qWait(10)
    assert not window._preparing_image


def test_main_window_smoke(qapp: QApplication, fixtures: dict[str, Path]) -> None:
    window = MainWindow()
    window.show()
    qapp.processEvents()
    assert window.isVisible()
    window.panel.set_settings(TraceSettings(workflow=WorkflowMode.BASIC))
    window.open_path(fixtures["mono_logo.png"])
    _wait_for_preparation(window)
    assert window._loaded is not None
    assert window.preview_tabs.count() == 4
    from vectorizer.gui.i18n import t

    assert window.preview_tabs.tabText(2) == t("Compare")
    assert window.preview_tabs.tabText(3) == t("Segmentation")
    assert window.compare_host.current_mode() == window.compare_host.MODE_SIDE
    assert window._preview_stack.currentWidget() is window.preview_tabs
    assert window.panel.vectorize_btn.isEnabled()
    assert window.seg_editor.has_map()
    assert window.undo_act is not None
    assert not window.undo_act.isEnabled()
    assert window.panel.width() == 420
    assert window.panel.minimumWidth() == window.panel.maximumWidth() == 420
    assert not window.windowIcon().isNull()
    assert not window.original_canvas.file_drop_enabled()
    window.close()


def test_large_result_palette_remains_selectable_and_recolorable(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QColorDialog
    from vectorizer.gui.settings_panel import SettingsPanel

    panel = SettingsPanel()
    colors = [f"#{i:06x}" for i in range(4000)]
    colors[0] = "#f01234"
    colors.insert(2, "not-a-color")
    panel.set_palette(colors)
    assert panel.palette_list.count() == 4000
    panel.show()
    panel.palette_list.setCurrentRow(0)
    qapp.processEvents()
    first = panel.palette_list.item(0)
    rect = panel.palette_list.visualItemRect(first)
    rendered = panel.palette_list.viewport().grab().toImage()
    assert rendered.pixelColor(rect.left() + 10, rect.center().y()) == QColor("#f01234")
    item = panel.palette_list.item(3999)
    assert item is not None
    assert item.data(Qt.ItemDataRole.UserRole) == "#000f9f"
    assert panel.palette_list.itemWidget(item) is None
    assert item.background().color() == QColor("#000f9f")
    selected: list[dict] = []
    panel.palette_recolor_requested.connect(selected.append)
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: QColor("#aabbcc"))
    panel.palette_list.setCurrentRow(3999)
    panel._recolor_selected()
    assert selected == [{"#000f9f": "#aabbcc"}]
    panel.close()


def test_image_preparation_keeps_ui_responsive_and_discards_stale_results(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    from PIL import Image
    from PySide6.QtCore import QTimer
    from vectorizer.gui import main_window as main_mod
    from vectorizer.raster.analyzer import analyze_image
    from vectorizer.raster.palette import PaletteSuggestions
    from vectorizer.segmentation.map import SegmentationMap

    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(first)
    Image.new("RGBA", (8, 8), (0, 0, 255, 255)).save(second)
    analysis = analyze_image(Image.new("RGBA", (8, 8), "white"))
    started = Event()
    release = Event()
    finished = Event()
    analyzed: list[tuple[int, int, int, int]] = []

    def suggestions(image, *, ignore_rgb=None):
        if image.getpixel((0, 0))[0] == 255:
            started.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release image preparation")
            finished.set()
        return PaletteSuggestions(best=2, palettes={2: ("#000000", "#ffffff")})

    monkeypatch.setattr(main_mod, "suggest_palettes", suggestions)

    def analyze(image, quality):
        analyzed.append(image.getpixel((0, 0)))
        return analysis

    monkeypatch.setattr(main_mod, "analyze_image", analyze)
    monkeypatch.setattr(
        main_mod, "build_segmentation", lambda image, settings: SegmentationMap(image.copy())
    )
    window = MainWindow()
    window.show()
    try:
        window.open_path(first)
        assert started.wait(5)
        first_future = window._preparation_future
        assert first_future is not None
        ticks: list[bool] = []
        QTimer.singleShot(0, lambda: ticks.append(True))
        QTest.qWait(20)
        assert ticks
        assert not window.panel.vectorize_btn.isEnabled()

        window.open_path(second)
        _wait_for_preparation(window)
        assert window._loaded is not None
        assert window._loaded.source_path == second
        current = window.seg_editor.current_map()
        assert current is not None and current.pixel(0, 0) == (0, 0, 255, 255)
        release.set()
        assert finished.wait(5)
        first_future.result(timeout=5)
        QTest.qWait(50)
        assert window._loaded.source_path == second
        assert analyzed == [(0, 0, 255, 255)]
        current = window.seg_editor.current_map()
        assert current is not None and current.pixel(0, 0) == (0, 0, 255, 255)
    finally:
        release.set()
        window.close()


def test_image_preparation_reports_background_errors(
    qapp: QApplication, fixtures: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from vectorizer.gui import main_window as main_mod

    def fail(*args, **kwargs):
        raise ValueError("preparation failed")

    monkeypatch.setattr(main_mod, "suggest_palettes", fail)
    window = MainWindow()
    errors: list[str] = []
    monkeypatch.setattr(window, "_error", errors.append)
    window.open_path(fixtures["mono_logo.png"])
    _wait_for_preparation(window)
    assert errors == ["preparation failed"]
    assert window.panel.isEnabled()
    window.close()


def test_quality_changes_reuse_analysis_and_palette(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    from PIL import Image
    from PySide6.QtCore import QTimer
    from vectorizer.gui import main_window as main_mod
    from vectorizer.raster.analyzer import analyze_image
    from vectorizer.raster.palette import PaletteSuggestions
    from vectorizer.segmentation.map import SegmentationMap

    image = Image.new("RGBA", (8, 8), "white")
    path = tmp_path / "image.png"
    image.save(path)
    analyses = {
        quality: analyze_image(image, quality=quality)
        for quality in AutomaticQuality
    }
    calls: list[AutomaticQuality] = []
    palette_calls: list[object] = []
    started = Event()
    release = Event()
    cycle_started = Event()
    cycle_release = Event()

    def analyze(_image, *, quality):
        calls.append(quality)
        if quality == AutomaticQuality.HIGH:
            started.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release quality analysis")
        if quality == AutomaticQuality.FAST:
            cycle_started.set()
            if not cycle_release.wait(10):
                raise TimeoutError("Test did not release detail analysis")
        return analyses[quality]

    def suggestions(_image, *, ignore_rgb=None):
        palette_calls.append(ignore_rgb)
        return PaletteSuggestions(best=2, palettes={2: ("#000000", "#ffffff")})

    monkeypatch.setattr(main_mod, "analyze_image", analyze)
    monkeypatch.setattr(main_mod, "suggest_palettes", suggestions)
    monkeypatch.setattr(
        main_mod, "build_segmentation", lambda source, settings: SegmentationMap(source.copy())
    )
    window = MainWindow()
    window.panel.set_settings(
        TraceSettings(workflow=WorkflowMode.AUTOMATIC, automatic_quality=AutomaticQuality.BALANCED)
    )
    try:
        window.open_path(path)
        _wait_for_preparation(window)
        high = window.panel.auto_quality.findData(AutomaticQuality.HIGH)
        window.panel.auto_quality.setCurrentIndex(high)
        assert started.wait(5)
        ticks: list[bool] = []
        QTimer.singleShot(0, lambda: ticks.append(True))
        QTest.qWait(20)
        assert ticks
        release.set()
        _wait_for_preparation(window)
        assert window.panel.settings().automatic_quality == AutomaticQuality.HIGH
        palette_count = len(palette_calls)
        balanced = window.panel.auto_quality.findData(AutomaticQuality.BALANCED)
        window.panel.auto_quality.setCurrentIndex(balanced)
        _wait_for_preparation(window)
        assert calls == [AutomaticQuality.BALANCED, AutomaticQuality.HIGH]
        assert len(palette_calls) == palette_count
        assert window.panel.settings().automatic_quality == AutomaticQuality.BALANCED
        window.panel.auto_quality.setCurrentIndex(high)
        _wait_for_preparation(window)
        traced: list[AutomaticQuality] = []
        monkeypatch.setattr(
            window, "vectorize", lambda: traced.append(window.panel.settings().automatic_quality)
        )
        window._cycle_detail()
        assert cycle_started.wait(5)
        assert not traced
        cycle_release.set()
        _wait_for_preparation(window)
        assert traced == [AutomaticQuality.FAST]
    finally:
        release.set()
        cycle_release.set()
        window.close()


def test_project_restores_saved_segmentation_without_rebuilding(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image
    from vectorizer.gui import main_window as main_mod
    from vectorizer.project.io import ProjectData, save_project
    from vectorizer.raster.analyzer import analyze_image
    from vectorizer.raster.palette import PaletteSuggestions
    from vectorizer.segmentation.map import SegmentationMap

    image = Image.new("RGBA", (8, 8), "white")
    seg = SegmentationMap(Image.new("RGBA", (8, 8), (1, 2, 3, 255)))
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><path d="M0 0 L8 0 L8 8 Z"/></svg>'
    path = save_project(
        tmp_path / "project.vproj",
        ProjectData(image, TraceSettings(workflow=WorkflowMode.BASIC), seg, svg),
    )
    analysis = analyze_image(image)
    monkeypatch.setattr(main_mod, "analyze_image", lambda source, quality: analysis)
    monkeypatch.setattr(
        main_mod,
        "suggest_palettes",
        lambda source, ignore_rgb=None: PaletteSuggestions(2, {2: ("#000000", "#ffffff")}),
    )

    def unexpected_rebuild(*args, **kwargs):
        raise AssertionError("Saved segmentation should not be rebuilt")

    monkeypatch.setattr(main_mod, "build_segmentation", unexpected_rebuild)
    window = MainWindow()
    try:
        window.open_project(path)
        _wait_for_preparation(window)
        current = window.seg_editor.current_map()
        assert current is not None and current.pixel(0, 0) == (1, 2, 3, 255)
        assert window.current_result() is not None
        assert window.current_result().document.path_count == 1
    finally:
        window.close()


def test_post_trace_segmentation_rebuild_does_not_block_ui(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    from PIL import Image
    from PySide6.QtCore import QTimer
    from vectorizer.gui import main_window as main_mod
    from vectorizer.raster.analyzer import analyze_image
    from vectorizer.raster.palette import PaletteSuggestions
    from vectorizer.segmentation.map import SegmentationMap

    image = Image.new("RGBA", (8, 8), "white")
    path = tmp_path / "image.png"
    image.save(path)
    analysis = analyze_image(image)
    monkeypatch.setattr(main_mod, "analyze_image", lambda source, quality: analysis)
    monkeypatch.setattr(
        main_mod,
        "suggest_palettes",
        lambda source, ignore_rgb=None: PaletteSuggestions(2, {2: ("#000000", "#ffffff")}),
    )
    started = Event()
    release = Event()
    block = False

    def build(source, settings):
        if block:
            started.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release segmentation rebuild")
        return SegmentationMap(source.copy())

    monkeypatch.setattr(main_mod, "build_segmentation", build)
    window = MainWindow()
    try:
        window.open_path(path)
        _wait_for_preparation(window)
        result = run_trace_sync(
            image, TraceSettings(colormode=ColorMode.BINARY, mode=PathFitMode.POLYGON)
        )
        block = True
        window._apply_result(result, rebuild_segmentation=True, history_label="Vectorize")
        assert started.wait(5)
        ticks: list[bool] = []
        QTimer.singleShot(0, lambda: ticks.append(True))
        QTest.qWait(20)
        assert ticks
        assert not window.seg_editor.isEnabled()
        assert not window.undo_act.isEnabled()
        release.set()
        _wait_for_preparation(window)
        assert window.seg_editor.isEnabled()
        assert window.seg_editor.has_map()
        assert window.undo_act.isEnabled()
        from PySide6.QtWidgets import QMessageBox

        monkeypatch.setattr(
            QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes
        )
        started.clear()
        release.clear()
        window.rebuild_segmentation()
        assert started.wait(5)
        assert not window.seg_editor.isEnabled()
        release.set()
        _wait_for_preparation(window)
        assert window.preview_tabs.currentWidget() is window.seg_editor
    finally:
        release.set()
        window.close()


def test_gui_trace_completes_after_background_preparation(
    qapp: QApplication, fixtures: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    window = MainWindow()
    errors: list[str] = []
    monkeypatch.setattr(window, "_error", errors.append)
    window.show()
    try:
        window.panel.set_settings(TraceSettings(workflow=WorkflowMode.BASIC))
        window.open_path(fixtures["mono_logo.png"])
        _wait_for_preparation(window)
        assert "128×128" in window._status_info.text()
        window.vectorize()
        deadline = time.monotonic() + 30
        while (window.runner.busy or window._preparing_image) and time.monotonic() < deadline:
            QTest.qWait(20)
        assert not errors
        assert not window.runner.busy and not window._preparing_image
        assert window.current_result() is not None
        assert window.seg_editor.has_map()
    finally:
        window.close()


def test_empty_canvas_accepts_file_drop(qapp: QApplication) -> None:
    window = MainWindow()
    assert window._loaded is None
    assert window.original_canvas.file_drop_enabled()
    assert window._preview_stack.currentWidget() is window.welcome
    assert not window.panel.vectorize_btn.isEnabled()
    assert not window.vec_act.isEnabled()
    assert not window.export_svg_act.isEnabled()
    window.close()


def test_default_geometry_follows_golden_ratio(qapp: QApplication) -> None:
    from PySide6.QtCore import QSettings

    from vectorizer.gui.main_window import (
        GOLDEN_RATIO,
        MIN_CANVAS_WIDTH,
        SCREEN_MARGIN,
        SIDEBAR_WIDTH,
    )

    # Even with a stale saved geometry, startup must use the designed default.
    store = QSettings("Vectorizer", "Vectorizer")
    store.setValue("ui/geometry", b"stale")
    store.sync()
    window = MainWindow()
    assert window._pending_default_geometry
    window.show()
    qapp.processEvents()
    assert not window._pending_default_geometry
    ratio = window.width() / max(window.height(), 1)
    assert abs(ratio - GOLDEN_RATIO) < 0.05, (window.width(), window.height(), ratio)
    # Floors apply fully when the screen is large enough; offscreen (800×800)
    # may scale down and only needs a usable canvas slot beside the sidebar.
    screen = window.screen() or qapp.primaryScreen()
    avail_w = screen.availableGeometry().width() if screen is not None else 0
    if avail_w >= SIDEBAR_WIDTH + MIN_CANVAS_WIDTH + 2 * SCREEN_MARGIN:
        assert window.width() >= SIDEBAR_WIDTH + MIN_CANVAS_WIDTH - 40
    assert window.width() - SIDEBAR_WIDTH >= 200
    window.close()
    assert store.value("ui/geometry") is None


def test_bundled_app_icon_files() -> None:
    assert icon_path("vectorizer.png").is_file()
    assert icon_path("vectorizer-256.png").is_file()
    assert icon_path("vectorizer.svg").is_file()


def test_session_undo_after_apply_result(qapp: QApplication, fixtures: dict[str, Path]) -> None:
    window = MainWindow()
    window.panel.set_settings(TraceSettings(workflow=WorkflowMode.BASIC))
    window.open_path(fixtures["mono_logo.png"])
    _wait_for_preparation(window)
    image = load_image(fixtures["mono_logo.png"]).image
    result = run_trace_sync(
        image,
        TraceSettings(colormode=ColorMode.BINARY, mode=PathFitMode.POLYGON).validated(),
    )
    window._apply_result(result, rebuild_segmentation=False, history_label="Vectorize")
    qapp.processEvents()
    assert window.current_result() is not None
    assert window.undo_act.isEnabled()
    assert window.export_svg_act.isEnabled()
    window.undo()
    qapp.processEvents()
    assert window.current_result() is None
    assert window.redo_act.isEnabled()
    window.redo()
    qapp.processEvents()
    assert window.current_result() is not None
    window.close()




def test_view_menu_appearance_override(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    from vectorizer.gui import i18n as i18n_mod
    from vectorizer.gui import theme as theme_mod
    from vectorizer.gui.i18n import LANG_EN, set_language, t

    monkeypatch.setattr(i18n_mod, "load_language", lambda: set_language(LANG_EN, persist=False))
    set_language(LANG_EN, persist=False)
    saved: list[str] = []
    monkeypatch.setattr(theme_mod, "appearance_mode", lambda: "system")
    monkeypatch.setattr(theme_mod, "set_appearance_mode", lambda mode: saved.append(mode) or mode)
    monkeypatch.setattr(theme_mod, "apply_appearance", lambda _app: saved.append("apply"))

    window = MainWindow()
    assert window._appearance_actions["system"].isChecked()
    assert window._appearance_actions["system"].text() == t("&System setting")
    assert window._appearance_actions["light"].text() == t("&Light mode")
    assert window._appearance_actions["dark"].text() == t("&Dark mode")
    assert not window._appearance_actions["light"].isChecked()

    window._appearance_actions["dark"].trigger()
    qapp.processEvents()
    assert saved == ["dark", "apply"]
    assert window._appearance_actions["dark"].isChecked()
    assert not window._appearance_actions["system"].isChecked()
    window.close()


def test_vector_canvas_renders_real_svg(qapp: QApplication, fixtures: dict[str, Path]) -> None:
    image = load_image(fixtures["mono_logo.png"]).image
    result = run_trace_sync(
        image,
        TraceSettings(colormode=ColorMode.BINARY, mode=PathFitMode.POLYGON).validated(),
    )
    canvas = ImageCanvas()
    canvas.show()
    qapp.processEvents()
    assert canvas.show_svg(result.document.raw_svg) is True
    assert canvas._svg_renderer is not None
    assert canvas._svg_renderer.isValid()
    canvas.close()

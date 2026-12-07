from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from vectorizer.gui.i18n import (
    LANG_DE,
    LANG_EN,
    current_language,
    load_language,
    set_language,
    t,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["vectorizer-i18n-tests"])
    assert isinstance(app, QApplication)
    return app


def test_translate_switches_and_falls_back(qapp: QApplication) -> None:
    set_language(LANG_EN, persist=False)
    assert t("&File") == "&File"
    set_language(LANG_DE, persist=False)
    assert t("&File") == "&Datei"
    assert t("Unknown string xyz") == "Unknown string xyz"
    set_language(LANG_EN, persist=False)


def test_german_welcome_steps_align_wrapped_text_with_bullets(
    qapp: QApplication,
) -> None:
    from PySide6.QtCore import Qt

    from vectorizer.gui.welcome import WelcomeView

    previous_language = current_language()
    try:
        set_language(LANG_DE, persist=False)
        view = WelcomeView()
        view.resize(632, 570)
        view.show()
        qapp.processEvents()

        assert view._step_labels[1].height() > view._step_labels[1].fontMetrics().height()
        assert all(
            label.alignment() & Qt.AlignmentFlag.AlignTop
            for label in view._step_labels
        )
        view.close()
    finally:
        set_language(previous_language, persist=False)


def test_language_persists_across_load(qapp: QApplication, tmp_path, monkeypatch) -> None:
    from vectorizer.gui import i18n as i18n_mod

    ini = str(tmp_path / "vectorizer-ui.ini")

    def _isolated_settings() -> QSettings:
        return QSettings(ini, QSettings.Format.IniFormat)

    monkeypatch.setattr(i18n_mod, "_ui_settings", _isolated_settings)
    set_language(LANG_DE, persist=True)
    set_language(LANG_EN, persist=False)  # in-memory only
    assert current_language() == LANG_EN
    restored = load_language()
    assert restored == LANG_DE
    assert current_language() == LANG_DE
    assert t("Vectorize") == "Vektorisieren"
    set_language(LANG_EN, persist=True)


def test_main_window_language_switch(qapp: QApplication, tmp_path, monkeypatch) -> None:
    from vectorizer.gui import i18n as i18n_mod
    from vectorizer.gui.main_window import MainWindow
    from vectorizer.presets import set_presets_dir_override

    ini = str(tmp_path / "vectorizer-ui.ini")

    def _isolated_settings() -> QSettings:
        return QSettings(ini, QSettings.Format.IniFormat)

    # MainWindow.load_language() reads QSettings. Keep that off the user config,
    # which may already be German, and so later switches do not overwrite it.
    monkeypatch.setattr(i18n_mod, "_ui_settings", _isolated_settings)
    set_presets_dir_override(tmp_path / "presets-i18n")
    set_language(LANG_EN, persist=True)
    window = MainWindow()
    assert window.panel.vectorize_btn.text() == "Vectorize"
    assert window._settings_menu.title() == "&Settings"
    assert window._appearance_actions["system"].text() == "&System setting"
    assert window._appearance_actions["light"].text() == "&Light mode"
    assert window._appearance_actions["dark"].text() == "&Dark mode"
    assert any(a.menu() is window.language_menu for a in window._settings_menu.actions())
    assert not any(a.menu() is window.language_menu for a in window._view_menu.actions())
    window._set_ui_language(LANG_DE)
    assert window._file_menu.title() == "&Datei"
    assert window._settings_menu.title() == "&Einstellungen"
    assert window.language_menu.title() == "&Sprache"
    assert window.panel.vectorize_btn.text() == "Vektorisieren"
    assert window._appearance_actions["system"].text() == "&Systemeinstellung"
    assert window._appearance_actions["light"].text() == "&Heller Modus"
    assert window._appearance_actions["dark"].text() == "&Dunkler Modus"
    assert window.preview_tabs.tabText(3) == "Segmentierung"
    window._set_ui_language(LANG_EN)
    assert window.panel.vectorize_btn.text() == "Vectorize"
    window.close()

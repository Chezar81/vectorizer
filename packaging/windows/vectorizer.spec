# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Vectorizer.exe (run on Windows only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis

if sys.platform != "win32":
    raise SystemExit("packaging/windows/vectorizer.spec must be built on Windows.")

ROOT = Path(SPECPATH).resolve().parents[1]
SRC = ROOT / "src"
ENTRY = Path(SPECPATH) / "entry.py"
ICON = Path(SPECPATH) / "Vectorizer.ico"

_helpers_path = ROOT / "packaging" / "pyi_helpers.py"
_spec = importlib.util.spec_from_file_location("vectorizer_pyi_helpers", _helpers_path)
_helpers = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_helpers)

pyside_datas, pyside_binaries, pyside_hidden = _helpers.collect_pyside6_trimmed()
vtracer_datas, vtracer_binaries, vtracer_hidden = _helpers.collect_vtracer_all()

a = Analysis(
    [str(ENTRY)],
    pathex=[str(SRC)],
    binaries=[*pyside_binaries, *vtracer_binaries],
    datas=[*pyside_datas, *vtracer_datas, *_helpers.package_datas()],
    hiddenimports=[
        *pyside_hidden,
        *vtracer_hidden,
        "vectorizer",
        "vectorizer.cli",
        "vectorizer.jobs.trace_worker",
        "vectorizer.gui.app",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=list(_helpers.EXCLUDED_MODULES),
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Vectorizer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON) if ICON.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Vectorizer",
)

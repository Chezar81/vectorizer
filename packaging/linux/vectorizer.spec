# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Linux onedir tree used by the .deb."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis

if sys.platform != "linux":
    raise SystemExit("packaging/linux/vectorizer.spec must be built on Linux.")

ROOT = Path(SPECPATH).resolve().parents[1]
SRC = ROOT / "src"
ENTRY = Path(SPECPATH) / "entry.py"

# System GIO modules (e.g. GVfs) need the host GLib stack, including its
# dependencies: a bundled libmount can break even with the system libgio.
HOST_GLIB_LIBRARY_STEMS = {
    "libgio-2.0", "libglib-2.0", "libgmodule-2.0", "libgobject-2.0", "libgthread-2.0",
    "libatomic", "libblkid", "libffi", "libmount", "libpcre2-8", "libselinux", "libz",
}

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
    name="vectorizer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=True,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.zipfiles,
    [
        entry
        for entry in a.binaries + a.datas
        if Path(entry[0]).name.partition(".so")[0] not in HOST_GLIB_LIBRARY_STEMS
    ],
    strip=True,
    upx=False,
    upx_exclude=[],
    name="vectorizer",
)

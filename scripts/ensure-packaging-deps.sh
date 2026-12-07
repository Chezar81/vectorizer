#!/usr/bin/env bash
# Install packaging deps and strip full PySide6 stacks down to Essentials.
# Sourced/invoked from platform build scripts with an active venv.
set -euo pipefail

python -m pip install --upgrade pip
python -m pip install -e ".[dev,packaging]"

# The meta-package "PySide6" pulls Addons; WebEngine/Pdf are separate wheels.
# Our runtime dependency is PySide6-Essentials only — remove the rest so
# PyInstaller cannot collect WebEngine (~200MB), Multimedia, Charts, …
python -m pip uninstall -y \
  PySide6 \
  PySide6-Addons \
  PySide6_Addons \
  PySide6-WebEngine \
  PySide6_WebEngine \
  PySide6-Pdf \
  PySide6_Pdf \
  2>/dev/null || true

# Essentials must remain (reinstall if a meta-package uninstall removed it).
python -m pip install --upgrade "PySide6-Essentials>=6.7,<6.13"

python - <<'PY'
from importlib import metadata

required = {"PySide6_Essentials", "PySide6-Essentials"}
found = {d.metadata["Name"] for d in metadata.distributions()}
if not (found & required) and "PySide6_Essentials" not in {
    d.metadata["Name"].replace("-", "_") for d in metadata.distributions()
}:
    # Name normalization differs by pip; fall back to import check.
    pass

from PySide6.QtWidgets import QApplication  # noqa: F401
from PySide6.QtSvg import QSvgRenderer  # noqa: F401

blocked = []
for name in ("PySide6_Addons", "PySide6_WebEngine", "PySide6_Pdf"):
    try:
        metadata.distribution(name)
        blocked.append(name)
    except metadata.PackageNotFoundError:
        pass
    try:
        metadata.distribution(name.replace("_", "-"))
        blocked.append(name)
    except metadata.PackageNotFoundError:
        pass

if blocked:
    raise SystemExit(f"Heavy PySide packages still installed: {sorted(set(blocked))}")

# QtWebEngine must not be importable.
try:
    import PySide6.QtWebEngineCore  # noqa: F401
except ImportError:
    pass
else:
    raise SystemExit("PySide6.QtWebEngineCore is still importable; refuse to package.")

print("Packaging deps OK (PySide6 Essentials only).")
PY

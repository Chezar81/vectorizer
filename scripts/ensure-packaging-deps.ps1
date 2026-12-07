# Install packaging deps and strip full PySide6 stacks down to Essentials.
param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

& $Python -m pip install --upgrade pip
& $Python -m pip install -e ".[dev,packaging]"

# Remove meta/Addons/WebEngine/Pdf so PyInstaller cannot collect them.
$heavy = @(
    "PySide6",
    "PySide6-Addons",
    "PySide6_Addons",
    "PySide6-WebEngine",
    "PySide6_WebEngine",
    "PySide6-Pdf",
    "PySide6_Pdf"
)
foreach ($pkg in $heavy) {
    & $Python -m pip uninstall -y $pkg 2>$null | Out-Null
}

& $Python -m pip install --upgrade "PySide6-Essentials>=6.7,<6.13"

& $Python -c @"
from importlib import metadata
from PySide6.QtWidgets import QApplication
from PySide6.QtSvg import QSvgRenderer

blocked = []
for name in ('PySide6_Addons', 'PySide6_WebEngine', 'PySide6_Pdf'):
    for candidate in (name, name.replace('_', '-')):
        try:
            metadata.distribution(candidate)
            blocked.append(candidate)
        except metadata.PackageNotFoundError:
            pass
if blocked:
    raise SystemExit(f'Heavy PySide packages still installed: {sorted(set(blocked))}')
try:
    import PySide6.QtWebEngineCore
except ImportError:
    pass
else:
    raise SystemExit('PySide6.QtWebEngineCore is still importable; refuse to package.')
print('Packaging deps OK (PySide6 Essentials only).')
"@

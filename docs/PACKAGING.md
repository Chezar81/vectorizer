# Packaging

## Ready now (user-local)

### Virtualenv + editable install

```bash
cd "/path/to/Vectorizer"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
vectorizer
```

### One-shot user launcher + icon + menu starter

```bash
./scripts/install-user.sh
```

This writes:

- `~/.local/bin/vectorizer` → project `.venv` (also sets `LD_LIBRARY_PATH` for bundled libs)
- `~/.local/share/applications/vectorizer.desktop` (Cinnamon / Mint menu)
- `~/.local/share/icons/hicolor/*/apps/vectorizer.png` (+ scalable SVG)
- `~/Desktop/vectorizer.desktop` when a Desktop folder exists

No administrator privileges. Ensure `~/.local/bin` is on your `PATH` for the
shell command; the menu entry uses an absolute path and does not need that.

The approved 1024px app icon is `src/vectorizer/resources/icons/vectorizer.png`.
After changing it, run `python scripts/make-app-icons.py` to regenerate the
bundled and Linux icon variants. The SVG fallbacks embed the same raster artwork;
they are not editable vector drawings. Windows and macOS build scripts generate
their icon containers from the resulting 512px PNG.

### Wheel

```bash
./scripts/build-wheel.sh
# or: python -m build --wheel
```

Install the resulting `dist/vectorizer-*.whl` into a venv with `pip install`.

## Optional system dependency

| Tool | Used for | Required? |
| --- | --- | --- |
| Inkscape | EPS export | Optional. Detected at runtime; EPS UI disabled if missing. |

DXF export is native and does **not** require Inkscape.

## Windows EXE

Self-contained `Vectorizer.exe` (PyInstaller onedir, shipped as a zip). **Must be
built on Windows.**

```powershell
.\scripts\build-windows-exe.ps1
```

Output: `dist/Vectorizer-<version>-windows-x64.zip` (contains `Vectorizer\Vectorizer.exe`).

Or run the **Build Windows EXE** GitHub Action. It smoke-tests raster-to-SVG
conversion from the extracted ZIP before uploading the artifact.

## Linux .deb

Self-contained amd64 package (PyInstaller onedir under `/opt/vectorizer`):

```bash
./scripts/build-linux-deb.sh
```

Output: `dist/vectorizer_<version>_amd64.deb`

For a packaging-only update, use `DEB_REVISION=1 ./scripts/build-linux-deb.sh`
to append `-1` to the Debian package version without changing the app version.

```bash
sudo apt install ./dist/vectorizer_<version>_amd64.deb
# remove later:
sudo apt remove vectorizer
```

Requires `dpkg-deb` (Debian / Ubuntu / Mint). The package bundles Python and Qt,
but uses the system GLib/GIO stack so desktop modules such as GVfs can load
against the libraries they were built for. APT installs GLib and Qt's X11
cursor library if needed. Inkscape remains optional for EPS only.

Build release packages on the oldest supported Linux base (Ubuntu 24.04 for
Mint 22.x). Bundling Python does not remove the minimum system glibc version
required by the build.

## macOS DMG

A self-contained `.app` + installer DMG is built with PyInstaller. **This must run
on macOS** (PyInstaller does not cross-compile from Linux).

### On a Mac

```bash
./scripts/build-macos-dmg.sh
```

Outputs:

- `dist/Vectorizer.app`
- `dist/Vectorizer-<version>-macos.dmg`

Install by opening the DMG and dragging **Vectorizer** into **Applications**.

The app is not notarized. If Gatekeeper blocks it, review the download and
follow [Apple's instructions for opening an app from an unidentified
developer](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unidentified-developer-mh40616/mac).

Optional nicer DMG layout: `brew install create-dmg` (the script falls back to
`hdiutil`).

### From Linux / CI

Push a `v*` tag or run the **Build macOS DMG** GitHub Action
(`.github/workflows/build-macos-dmg.yml`). The workflow builds for Apple
Silicon (arm64), verifies the version and architecture in the mounted DMG,
and smoke-tests raster-to-SVG conversion before uploading the artifact.

```bash
# Local check that the script refuses cross-builds:
./scripts/build-macos-dmg.sh
# → exits with a clear error on non-Darwin hosts
```

Regenerate the `.icns` icon anytime with:

```bash
python scripts/make-icns.py
```

## Keeping the binary small

Self-contained builds used to balloon past ~800 MB unpacked (~230 MB `.deb`)
because the packaging venv had full `PySide6` + Addons + WebEngine, and the
specs used `collect_all("PySide6")`.

Current packaging:

1. Build scripts run `scripts/ensure-packaging-deps.sh` (or `.ps1`) so only
   **PySide6-Essentials** is installed — WebEngine / Addons / Pdf are removed.
2. Specs share `packaging/pyi_helpers.py`, which collects PySide6 then drops
   QML/Quick, Multimedia, designer tools, stubs, translations, and unused
   plugin groups. The GUI only needs QtCore / Gui / Widgets / Svg.

On Linux this lands around **~250 MB unpacked / ~70 MB `.deb`** (was ~800 MB /
~230 MB). Windows zip and macOS DMG should shrink similarly after a clean
rebuild. Do not reinstall the `PySide6` meta-package into the packaging venv.

## AppImage / Flatpak

**Not claimed ready.** Do not publish an AppImage until an actual artifact is built
**and launched** on Linux Mint, then re-tested for open → trace → SVG/PDF export.

Checklist before claiming AppImage readiness:

1. Bundle Python 3.12+, PySide6-Essentials, Pillow, VTracer.
2. Launch on Mint 22.x Cinnamon (`xcb`; may need `libxcb-cursor0`).
3. Verify tracing, SVG preview, PDF, batch, and project round-trip.
4. Document bundled third-party licenses.

## What not to do

- Do not `sudo pip install`.
- Do not rename SVG/PDF to `.ai`.
- Do not ship without `docs/THIRD_PARTY_LICENSES.md`.
- Do not expect a DMG to build on Linux; use a Mac or the GitHub Action.

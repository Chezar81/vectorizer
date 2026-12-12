<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="src/vectorizer/resources/icons/wordmark-dark.png">
    <img alt="Vectorizer" src="src/vectorizer/resources/icons/wordmark.png" width="480">
  </picture>
</h1>

Independent, offline raster-to-vector desktop application for **Linux**,
**macOS**, and **Windows**. It imports a bitmap, classifies the content in
**Automatic** mode (logos, line art, cartoons, gradients, photos, …), traces
it into editable SVG paths, lets you inspect and correct segmentation, and
exports SVG / PDF / PNG / DXF (plus optional EPS). No account, telemetry, or
cloud required.

**Author:** Christoph Rupprich.

Current milestone: **4** — batch processing, optional EPS, native DXF, user packaging.

## Download

Pre-built installers are on the
[**GitHub Releases**](https://github.com/Chezar81/vectorizer/releases/latest)
page (currently [v0.6.3](https://github.com/Chezar81/vectorizer/releases/tag/v0.6.3)):

| Platform | File | How to install |
| --- | --- | --- |
| **macOS** (Apple Silicon) | `Vectorizer-*-macos-arm64.dmg` | Open the DMG and drag **Vectorizer** into Applications. First launch of an unsigned build: right-click → **Open**. |
| **Windows** (x64) | `Vectorizer-*-windows-x64.zip` | Unzip and run **`Vectorizer.exe`**. Windows may warn about an unrecognized app (unsigned build). |
| **Linux** (amd64) | `vectorizer_*_amd64.deb` | `sudo apt install ./vectorizer_*_amd64.deb` — remove later with `sudo apt remove vectorizer`. |

The same release also offers a source archive and a pip wheel if you prefer to
run from a virtualenv (see **Setup** below).

## Environment

Developed and tested on:

- Linux Mint 22.3 (Zena), Cinnamon, Ubuntu noble base
- Desktop theme: **Mint-Y-Aqua** (accent `#1f9ede`)
- Python 3.12.3 from the system interpreter
- CPU processing works without a GPU; CUDA acceleration is optional
- No cloud APIs, accounts, telemetry, or runtime downloads

## Setup (project-local virtualenv)

Do not install into system Python.

```bash
cd "/path/to/Vectorizer"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Or install a user launcher, app icon, and menu/desktop starter (no sudo):

```bash
./scripts/install-user.sh
```

Afterwards open **Vectorizer** from the application menu (or the Desktop shortcut).
The shell command `vectorizer` works when `~/.local/bin` is on your `PATH`.

## Run

```bash
source .venv/bin/activate
vectorizer
```

Or without activating the venv (after `install-user.sh`):

```bash
vectorizer
```

Headless single file:

```bash
python -m vectorizer path/to/logo.png -o path/to/logo.svg
```

Batch (sequential):

```bash
python -m vectorizer --batch path/to/images --outdir path/to/out --formats svg,pdf,dxf
```

### GUI workflow

1. Open an image (or a `.vproj` project). **Automatic** mode classifies content
   (logo, line art, photo, …) and tunes tracing + preprocess for you.
2. Vectorize (F5); edit **Segmentation** and retrace (F6) if needed.
3. Export SVG / PDF / PNG / DXF; EPS if Inkscape is installed.
4. **File → Batch process…** for folders (shared settings, collision policy, summary).

## Optional system tools

| Tool | Purpose |
| --- | --- |
| Inkscape | EPS export only (detected at runtime; UI disables if missing) |

DXF does not need Inkscape. See `docs/DXF_NOTES.md`.

## Hardware acceleration

Preferences → Performance offers Automatic, CPU only, Prefer GPU, and CPU +
GPU. Automatic uses a tested CUDA device when CuPy is available; otherwise
processing uses the CPU. CPU only skips GPU detection. Detecting CUDA devices
may wake a sleeping GPU. Hardware can be re-detected in Preferences after a
driver or device change.
NVIDIA devices are checked through CUDA/CuPy; Linux also reports AMD and Intel
DRM devices when available, and macOS reports graphics devices via
`system_profiler`. Detection may be incomplete on unsupported configurations.

The optional CUDA path accelerates nearest-palette colour calculations on
images of at least 400,000 pixels. Contour tracing, VTracer, and the rest of
the pipeline still use the CPU in every mode. The threshold is a heuristic,
not a performance guarantee; GPU acceleration does not increase tracing
quality. CUDA errors fall back to CPU and are reported in trace warnings.
Batch processing remains sequential.

For a source/virtualenv installation, install a CuPy package compatible with
the NVIDIA driver and CUDA runtime separately (see the
[CuPy installation guide](https://docs.cupy.dev/en/stable/install.html)).
The standard installers do not bundle CuPy. AMD and Apple GPU compute backends
are not implemented; these systems use the CPU.

## Tests

```bash
source .venv/bin/activate
QT_QPA_PLATFORM=offscreen python -m pytest
```

## Packaging (developers)

See `docs/PACKAGING.md` for building packages yourself.

- **End users:** prefer the [Release downloads](#download) above.
- **Linux:** `.deb` via `./scripts/build-linux-deb.sh`; user launcher via
  `./scripts/install-user.sh`. AppImage is **not** claimed ready.
- **macOS:** `./scripts/build-macos-dmg.sh` on a Mac, or the **Build macOS DMG**
  GitHub Action.
- **Windows:** `.\scripts\build-windows-exe.ps1` on Windows, or the
  **Build Windows EXE** GitHub Action.

## Support

If you find Vectorizer useful, you can support its continued development and
future open-source tools through [GitHub Sponsors](https://github.com/sponsors/Chezar81)
or by buying me a coffee. Thank you for your support!

<a href="https://buymeacoffee.com/chezar81">
  <img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" width="160">
</a>

## License

Application code: MIT (see `LICENSE`).
Third-party notices: `docs/THIRD_PARTY_LICENSES.md`.

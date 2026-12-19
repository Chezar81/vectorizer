<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="src/vectorizer/resources/icons/wordmark-dark.png">
    <img alt="Vectorizer" src="src/vectorizer/resources/icons/wordmark.png" width="480">
  </picture>
</h1>

Turn raster images into editable vector artwork on **Linux**, **macOS**, and
**Windows**. Vectorizer runs locally, without an account, telemetry, or a cloud
service.

- **Automatic tracing** reconstructs flat logos, icons, and line art from image
  colors and subpixel edges. Gradients and photos use separate tracing methods.
- **Inspect and correct** the trace with a side-by-side comparison, editable
  segmentation, and a result check that highlights deviations.
- **Prepare artwork for output** with millimeter sizing, cut contours, and
  color separations. Export SVG, PDF, PNG, or DXF (EPS with Inkscape), or
  process a folder in batch.

**Author:** Christoph Rupprich.

## Download

Get the latest installers and release notes from
[**GitHub Releases**](https://github.com/Chezar81/vectorizer/releases/latest):

| Platform | File | How to install |
| --- | --- | --- |
| **macOS** (Apple Silicon) | `Vectorizer-*-macos-arm64.dmg` | Open the DMG and drag **Vectorizer** into Applications. If Gatekeeper blocks the first launch, see [macOS installation notes](docs/PACKAGING.md#macos-dmg). |
| **Windows** (x64) | `Vectorizer-*-windows-x64.zip` | Unzip and run **`Vectorizer.exe`**. Windows may warn about an unrecognized app (unsigned build). |
| **Linux** (amd64) | `vectorizer_*_amd64.deb` | `sudo apt install ./vectorizer_*_amd64.deb` — remove later with `sudo apt remove vectorizer`. |

The same release also offers a source archive and a pip wheel if you prefer to
run from a virtualenv (see **Setup** below).

## Environment

Current development and test environment:

- Linux Mint 27 (Adrien) with Cinnamon, based on Ubuntu 26.04 (Resolute)
- GTK theme: **Mint-Y-Aqua**
- Python 3.14.4 in a project-local virtual environment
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

For photos, including photos with overlaid lettering, try **High detail** in
Automatic mode to keep more shades and smaller shapes. The result is editable
vector artwork, not a lossless copy of the photo.

The SVG, PDF, and DXF export dialogs optionally set a physical output size in
millimeters, with width and height linked. Without this option the existing
format-specific default dimensions are preserved. PNG remains pixel-based.
PDF page dimensions are rounded by Qt to whole points (approximately 0.35 mm).

**Tools → Check result…** (Ctrl+K) shows a heatmap of areas where the vector
result visibly differs from the original, together with hints about speckles,
open or duplicate outlines, a full-canvas background shape, and complexity.

**Tools → Add cut contour…** draws one outer outline per motif part at a
chosen distance (in image pixels) for cutting plotters and stickers. Holes are
ignored; parts closer than twice the distance merge. The canvas grows when the
contour extends past the image. The contour is exported with SVG, PDF, and DXF
and can be removed again.

**File → Export colors separately…** writes one SVG, PDF, or DXF file per fill
color (plus the cut contour), all on the same canvas so they stay in register.
With *Stacked layers*, lower colors continue under upper ones; trace with
*Cutout mosaic* for separations without overlap.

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
  <img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" width="320">
</a>

## License

Application code: MIT (see `LICENSE`).
Third-party notices: `docs/THIRD_PARTY_LICENSES.md`.

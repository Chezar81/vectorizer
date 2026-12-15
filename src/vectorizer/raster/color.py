"""Perceptual color helpers used by palette constraint and blend tracing."""

from __future__ import annotations

import numpy as np

from vectorizer.domain.settings import normalize_hex


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    text = normalize_hex(value)[1:]
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (int(c) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def srgb_u8_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) to OKLab float32. Public-domain OKLab (Ottosson)."""
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    r = linear[..., 0]
    g = linear[..., 1]
    b = linear[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.clip(l, 0.0, None))
    m_ = np.cbrt(np.clip(m, 0.0, None))
    s_ = np.cbrt(np.clip(s, 0.0, None))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack((L, A, B), axis=-1).astype(np.float32)


def srgb_u8_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (..., 3) to CIELAB / 100 (D65), so a just-visible step is ~0.02.

    CIELAB is linear near black. OKLab's cube root is not, and stretches the
    difference between two near-black inks until each looks like a colour of
    its own.
    """
    value = np.asarray(rgb, dtype=np.float32) / 255.0
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    x = (0.4124564 * linear[..., 0] + 0.3575761 * linear[..., 1] + 0.1804375 * linear[..., 2]) / 0.95047
    y = 0.2126729 * linear[..., 0] + 0.7151522 * linear[..., 1] + 0.0721750 * linear[..., 2]
    z = (0.0193339 * linear[..., 0] + 0.1191920 * linear[..., 1] + 0.9503041 * linear[..., 2]) / 1.08883

    def curve(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(np.maximum(t, 0.0)), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = curve(x), curve(y), curve(z)
    light = 1.16 * fy - 0.16
    # Hue differences between very dark colours are barely visible; without
    # this, chroma bleeding into a black outline reads as several inks.
    chroma = np.minimum(1.0, 0.35 + 1.6 * np.maximum(light, 0.0))
    return np.stack(
        (light, 5.0 * (fx - fy) * chroma, 2.0 * (fy - fz) * chroma), axis=-1
    ).astype(np.float32)


def nearest_oklab(
    pixels: np.ndarray,
    palette: np.ndarray,
    *,
    chroma_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (index HxW int16, squared-distance HxW float32) to the nearest palette row.

    `chroma_weight` > 1 emphasises OKLab a/b (hue/chroma) over L. Cel cartoons
    need this so pink walls do not collapse onto nearby orange fills.

    Large rasters may use an optional CUDA path when the active compute plan
    enables GPU raster work; otherwise this stays on numpy (identical algorithm).
    """
    from vectorizer.hardware.accel import nearest_oklab_accelerated

    accelerated = nearest_oklab_accelerated(
        pixels, palette, chroma_weight=chroma_weight
    )
    if accelerated is not None:
        return accelerated

    height, width, _ = pixels.shape
    flat = np.ascontiguousarray(pixels, dtype=np.float32).reshape(-1, 3)
    pal = np.ascontiguousarray(palette, dtype=np.float32)
    n_pixels = flat.shape[0]
    n_palette = pal.shape[0]
    index = np.empty(n_pixels, dtype=np.int16)
    dist = np.empty(n_pixels, dtype=np.float32)
    if n_palette == 0:
        index.fill(0)
        dist.fill(0.0)
        return index.reshape(height, width), dist.reshape(height, width)
    weight = np.asarray(
        [1.0, max(1.0, float(chroma_weight)), max(1.0, float(chroma_weight))],
        dtype=np.float32,
    )
    # Keep the (pixels × palette × 3) temporary under ~24 MiB of float32.
    chunk = max(1, min(200_000, (6_000_000 // max(1, n_palette))))
    for start in range(0, n_pixels, chunk):
        block = flat[start : start + chunk]
        delta = (block[:, None, :] - pal[None, :, :]) * weight
        squared = np.einsum("nkc,nkc->nk", delta, delta, optimize=True)
        best = squared.argmin(axis=1)
        rows = np.arange(best.shape[0])
        index[start : start + chunk] = best.astype(np.int16, copy=False)
        dist[start : start + chunk] = squared[rows, best]
    return index.reshape(height, width), dist.reshape(height, width)


def project_coverage(origin: np.ndarray, color_a: np.ndarray, color_b: np.ndarray) -> float:
    """Fraction of `color_a` in `origin` along the OKLab segment A→B. 1 means pure A."""
    ab = color_b - color_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return 1.0
    along = float(np.dot(origin - color_a, ab) / denom)
    return float(min(1.0, max(0.0, 1.0 - along)))

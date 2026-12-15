"""Flat-colour model of artwork: palette, per-pixel labels, and edge coverage.

Flat colours are found from interior pixels only, so anti-aliased edges never
vote. Every edge pixel is then explained as a mix of two colours: the flat
regions next to it, or one of them and a thin feature (outline, glyph stroke,
hairline) that has no interior of its own. The mix ratio is the share of the
pixel each colour covers, which is what places contours inside a pixel.
Mixing is solved in gamma-encoded sRGB because that is where rasterizers and
image scalers blend.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from vectorizer.raster.color import srgb_u8_to_lab as _to_lab
from vectorizer.raster.components import (
    NEIGHBORS4,
    component_stats,
    dilate,
    erode,
    label_components,
    shift,
)

EMPTY = -1
_NONE = -2
# Alpha at or above this is a solid pixel; below `_CLEAR_ALPHA` it is empty.
_SOLID_ALPHA = 250
_CLEAR_ALPHA = 8
# Glassy icon bodies sit a little under full alpha and are still flat fill.
_BODY_ALPHA = 200
# How far (px) an edge pixel looks for the flat regions it blends between.
_REACH = 5
_MAX_FLAT_COLORS = 96
_MAX_THIN_COLORS = 12
_LUMA = np.asarray([0.299, 0.587, 0.114], dtype=np.float32)


@dataclass(frozen=True)
class FlatModel:
    """Palette-labelled raster with sub-pixel coverage.

    `labels` holds the colour covering most of each pixel (`EMPTY` for
    transparent), `partner` the other colour mixed into it (equal to `labels`
    when the pixel is pure), and `cover` the share that `labels` covers.
    """

    palette: np.ndarray
    labels: np.ndarray
    partner: np.ndarray
    cover: np.ndarray
    noise: float
    flat_share: float
    interior_share: float
    hard_share: float

    def field(self, color: int) -> np.ndarray:
        """Share of every pixel covered by `color` (float32, 0–1)."""
        own = self.labels == color
        other = (self.partner == color) & ~own
        return np.where(own, self.cover, np.where(other, 1.0 - self.cover, 0.0)).astype(
            np.float32
        )


@dataclass(frozen=True)
class FlatStats:
    """How well flat colours describe an image (decides artwork vs photo)."""

    noise: float
    interior_share: float
    flat_share: float
    color_count: int
    colors_for_95: int
    # Share of smooth area whose colour drifts steadily (gradients, shading).
    ramp_share: float
    pixel_count: int = 0

    @property
    def continuous_tone(self) -> bool:
        """True for photographs and gradient-filled images.

        Flat artwork keeps its colours constant away from edges; continuous
        tone either drifts everywhere or has hardly any calm area at all.
        """
        # Dense patterns and textures leave little calm area as well; the
        # posterizing engines keep their fine detail better. (A small icon
        # is mostly edge without being busy.)
        if self.interior_share < (0.6 if self.pixel_count >= 100_000 else 0.3):
            return True
        if self.ramp_share >= 0.5:
            return True
        if self.colors_for_95 > 40 and (self.ramp_share >= 0.1 or self.noise >= 4.0):
            return True
        return self.ramp_share >= 0.25 and self.color_count >= 56


def measure_flatness(rgba: np.ndarray) -> FlatStats:
    """Cheap probe: flat-colour statistics without building labels."""
    probe = _Probe(rgba)
    clusters = probe.flat_clusters()
    return probe.stats(clusters)


def build_model(
    rgba: np.ndarray,
    *,
    max_colors: int = 64,
    posterize_colors: int = 24,
    detail: float = 1.0,
) -> tuple[FlatModel | None, FlatStats]:
    """Model `rgba` as flat artwork, or posterize it when it is continuous tone.

    With `posterize_colors` 0 a continuous-tone image yields no model.
    """
    probe = _Probe(rgba)
    clusters = probe.flat_clusters()
    stats = probe.stats(clusters)
    if stats.continuous_tone:
        if posterize_colors <= 0:
            return None, stats
        return posterize_model(rgba, posterize_colors), stats
    model = build_flat_model(
        rgba, max_colors=max_colors, detail=detail, _probed=(probe, clusters, stats)
    )
    return model, stats


def build_flat_model(
    rgba: np.ndarray,
    *,
    max_colors: int = 64,
    min_energy: float | None = None,
    detail: float = 1.0,
    _probed: tuple | None = None,
) -> FlatModel:
    """Label `rgba` (H, W, 4 uint8) with its flat colours and edge coverage.

    `min_energy` is the smallest area × colour contrast (CIELAB / 100) a
    region needs to survive; None scales it with the measured image noise
    times `detail` (below 1 keeps smaller regions, above 1 drops more).
    """
    if _probed is None:
        probe = _Probe(rgba)
        clusters = probe.flat_clusters()
        stats = probe.stats(clusters)
    else:
        probe, clusters, stats = _probed
    palette = clusters.colors[: max(1, max_colors)]
    core = probe.core_labels(clusters, len(palette))
    labels, partner, cover, palette = _explain_edges(probe, core, palette, max_colors)
    labels, partner, cover = _apply_alpha(probe, labels, partner, cover)
    _promote_ridges(labels, partner, cover)
    # Textured or compressed art is full of small patches a shade off their
    # surroundings; the cleaner the source, the smaller a region may be.
    if min_energy is None:
        min_energy = (0.25 + 1.2 * probe.noise) * detail
    palette_lab = _to_lab(palette.reshape(1, -1, 3))[0]
    _absorb_weak_regions(
        labels,
        partner,
        cover,
        palette_lab,
        float(min_energy),
        min_faint_energy=(0.02 + 0.35 * probe.noise) * detail,
        max_area=int(400 * max(1.0, detail)),
    )
    _bridge_diagonals(labels, partner, cover)
    labels, partner, palette = _compact(labels, partner, palette)
    boundary_h = labels[:, 1:] != labels[:, :-1]
    boundary_v = labels[1:] != labels[:-1]
    crisp = cover >= 0.97
    hard = int((boundary_h & crisp[:, 1:] & crisp[:, :-1]).sum()) + int(
        (boundary_v & crisp[1:] & crisp[:-1]).sum()
    )
    total = int(boundary_h.sum()) + int(boundary_v.sum())
    return FlatModel(
        palette=palette,
        labels=labels,
        partner=partner,
        cover=cover,
        noise=probe.noise,
        flat_share=stats.flat_share,
        interior_share=stats.interior_share,
        hard_share=hard / total if total else 0.0,
    )


def posterize_model(
    rgba: np.ndarray,
    colors: int,
    *,
    min_energy: float = 1.5,
    smooth: int = 5,
) -> FlatModel:
    """Hard-labelled model for continuous-tone images (photos, soft gradients).

    The image is median-smoothed, clustered into `colors` OKLab means, and
    labelled by nearest mean. Edges carry no coverage; the tracer smooths them.
    """
    height, width = rgba.shape[:2]
    alpha = rgba[..., 3]
    rgb = np.ascontiguousarray(rgba[..., :3])
    if smooth >= 3:
        rgb = np.asarray(
            Image.fromarray(rgb, "RGB").filter(ImageFilter.MedianFilter(int(smooth) | 1)),
            dtype=np.uint8,
        )
    solid = alpha >= 128
    lab = _to_lab(rgb)
    centres = _kmeans(lab[solid], max(2, int(colors)))
    labels = np.full((height, width), EMPTY, dtype=np.int16)
    flat_lab = lab[solid]
    index = np.empty(flat_lab.shape[0], dtype=np.int16)
    for begin in range(0, flat_lab.shape[0], 262_144):
        block = flat_lab[begin : begin + 262_144]
        dist = (
            (block * block).sum(axis=1)[:, None]
            - 2.0 * block @ centres.T
            + (centres * centres).sum(axis=1)[None, :]
        )
        index[begin : begin + 262_144] = dist.argmin(axis=1)
    labels[solid] = index
    palette = np.zeros((len(centres), 3), dtype=np.uint8)
    solid_rgb = rgb[solid]
    for k in range(len(centres)):
        members = solid_rgb[index == k]
        if len(members):
            palette[k] = np.clip(members.mean(axis=0) + 0.5, 0, 255).astype(np.uint8)
    partner = labels.copy()
    cover = np.ones((height, width), dtype=np.float32)
    palette_lab = _to_lab(palette.reshape(1, -1, 3))[0]
    _absorb_weak_regions(labels, partner, cover, palette_lab, float(min_energy))
    labels, partner, palette = _compact(labels, partner, palette)
    return FlatModel(
        palette=palette,
        labels=labels,
        partner=partner,
        cover=cover,
        noise=0.0,
        flat_share=0.0,
        interior_share=0.0,
        hard_share=1.0,
    )


@dataclass(frozen=True)
class _Clusters:
    colors: np.ndarray  # (k, 3) uint8, heaviest first
    weights: np.ndarray  # (k,) interior pixels per colour
    member: np.ndarray  # cluster index per unique interior colour (-1 = none)
    inverse: np.ndarray  # unique-colour index per interior pixel
    radius: float


class _Probe:
    """Per-image measurements shared by the model builders."""

    def __init__(self, rgba: np.ndarray) -> None:
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        self.rgb = np.ascontiguousarray(rgba[..., :3])
        self.alpha = rgba[..., 3]
        self.height, self.width = self.alpha.shape
        high, low = _extremes3(self.rgb)
        self._spread = (high.astype(np.int16) - low).max(axis=2)
        # Pixel noise: how far each pixel sits from the mean of its four
        # neighbours (zero on flat colour and on linear ramps).
        wide = np.pad(self.rgb.astype(np.int16), ((1, 1), (1, 1), (0, 0)), mode="edge")
        around = wide[:-2, 1:-1] + wide[2:, 1:-1] + wide[1:-1, :-2] + wide[1:-1, 2:]
        deviation = (np.abs(4 * wide[1:-1, 1:-1] - around).max(axis=2)) * (0.25 / 0.9)
        alpha_high, alpha_low = _extremes3(self.alpha[..., None])
        # Opaque, or an even translucent plateau (not a feathered edge).
        self._alpha_calm = (alpha_low[..., 0] >= _SOLID_ALPHA) | (
            (alpha_low[..., 0] >= _BODY_ALPHA)
            & (alpha_high[..., 0].astype(np.int16) - alpha_low[..., 0] <= 6)
        )
        self.solid = self.alpha >= _SOLID_ALPHA
        self.visible = self.alpha >= _CLEAR_ALPHA
        self.opaque_count = max(1, int((self.alpha >= _BODY_ALPHA).sum()))
        calm = self.solid & (self._spread <= 48)
        self._set_noise(float(deviation[calm].mean()) if calm.any() else 0.0)
        self._ramp, self.ramp_share = self._find_ramps()

    def _find_ramps(self) -> tuple[np.ndarray, float]:
        """Pixels deep inside smooth areas whose colour drifts steadily.

        Compares 5×5 means 16 px apart, so only calm areas at least that wide
        are judged; the share is relative to those.
        """
        # A 21×21 box mean of the mask is 255 only where the whole box is set.
        deep = np.asarray(
            Image.fromarray(self.interior.astype(np.uint8) * 255, "L").filter(
                ImageFilter.BoxBlur(10)
            )
        ) == 255
        total = int(deep.sum())
        if total < 256 or min(self.height, self.width) < 40:
            return np.zeros(deep.shape, dtype=bool), 0.0
        mean = np.asarray(
            Image.fromarray(self.rgb, "RGB").filter(ImageFilter.BoxBlur(2)), dtype=np.int16
        )
        drift = np.zeros(deep.shape, dtype=np.int16)
        drift[:, 8:-8] = np.abs(mean[:, 16:] - mean[:, :-16]).max(axis=2)
        drift[8:-8, :] = np.maximum(
            drift[8:-8, :], np.abs(mean[16:, :] - mean[:-16, :]).max(axis=2)
        )
        ramp = deep & (drift >= 2.0 + 0.5 * self.noise)
        return ramp, float(ramp.sum()) / total

    def _set_noise(self, noise: float) -> None:
        self.noise = min(12.0, float(noise))
        self.interior = (self._spread <= 6.0 + 5.0 * self.noise) & self._alpha_calm
        # Colour tolerance for "same flat colour" (CIELAB / 100) and for a
        # pixel sitting on a mixing line (sRGB levels).
        self.radius = 0.012 + 0.011 * self.noise
        self.mix_tolerance = 10.0 + 4.0 * self.noise

    def flat_clusters(self) -> _Clusters:
        clusters, spread, purity = self._cluster_interior()
        # Compressed or generated art has little pixel noise but its flat
        # areas still wander by several levels: texture everywhere, or block
        # ringing beside edges. That wander sets every colour tolerance.
        # (A gradient also spreads its clusters; that is not noise.)
        wander = spread if purity < 0.5 and self.ramp_share < 0.2 else 0.0
        wander = min(3.0, max(wander, self._edge_wander(clusters)))
        if wander > self.noise + 0.25:
            self._set_noise(wander)
            clusters, _spread, _purity = self._cluster_interior()
        return self._drop_fringe_colors(clusters)

    def _edge_wander(self, clusters: _Clusters) -> float:
        """RMS distance (levels) from flat colours in the band beside edges."""
        if len(clusters.colors) == 0:
            return 0.0
        edge = self._spread > 60
        if not edge.any():
            return 0.0
        # Locally calm pixels only: outlines and their blends are detail, not wander.
        band = dilate(edge, 5) & ~dilate(edge, 1) & self.solid & (self._spread <= 12)
        if self.ramp_share > 0.0:
            band &= ~dilate(self._ramp, 6)
        pixels = self.rgb[band]
        if len(pixels) < 64:
            return 0.0
        pixels = pixels[:: max(1, len(pixels) // 40_000)].astype(np.float32)
        # Only well-established colours count: ringing shades form small
        # clusters of their own and would otherwise explain themselves.
        major = clusters.weights >= max(64, 0.003 * self.opaque_count)
        if not major.any():
            return 0.0
        centres = clusters.colors[major].astype(np.float32)
        dist = (
            (pixels * pixels).sum(axis=1)[:, None]
            - 2.0 * pixels @ centres.T
            + (centres * centres).sum(axis=1)[None, :]
        ).min(axis=1)
        # Clean artwork is exact here, so even the upper tail is zero; ringing
        # and texture lift it by a few levels.
        upper, top = np.sqrt(np.maximum(np.percentile(dist, (75, 90)), 0.0) / 3.0)
        return float(max(upper, 0.6 * top))

    def _cluster_interior(self) -> tuple[_Clusters, float, float]:
        pixels = self.rgb[self.interior]
        if len(pixels) == 0:
            empty = _Clusters(
                colors=np.zeros((0, 3), dtype=np.uint8),
                weights=np.zeros(0, dtype=np.int64),
                member=np.zeros(0, dtype=np.int32),
                inverse=np.zeros(0, dtype=np.int64),
                radius=self.radius,
            )
            return empty, 0.0, 1.0
        colors, counts, inverse, exact = _unique_colors(pixels)
        centres, weights, member = _leader_clusters(
            colors,
            counts,
            radius=self.radius,
            limit=_MAX_FLAT_COLORS,
            min_weight=int(max(16, 3e-5 * self.opaque_count) * (1.0 + self.noise)),
        )
        if self.noise >= 1.0:
            centres, weights, member = _merge_satellites(
                centres, weights, member, 2.5 * self.radius
            )
        spread, purity = 0.0, 1.0
        placed = member >= 0
        if placed.any():
            delta = colors[placed] - centres[member[placed]].astype(np.float64)
            weight = counts[placed].astype(np.float64)
            spread = float(np.sqrt((weight * (delta * delta).sum(axis=1)).sum() / weight.sum() / 3.0))
            purity = float(weight[exact[placed]].sum() / weight.sum())
        clusters = _Clusters(
            colors=centres, weights=weights, member=member, inverse=inverse, radius=self.radius
        )
        return clusters, spread, purity

    def _drop_fringe_colors(self, clusters: _Clusters) -> _Clusters:
        """Remove "colours" that are only the blur between two real ones.

        Chroma subsampling and soft scaling leave a band along an edge that is
        flat enough to look like a colour of its own. Such a band is never
        thicker than a few pixels and its colour lies between its two
        neighbours; a real thin stripe is not a blend of what surrounds it.
        """
        count = len(clusters.colors)
        if count < 3:
            return clusters
        core = self.core_labels(clusters, count)
        colors = clusters.colors.astype(np.float32)
        drop: list[int] = []
        for index in range(count - 1, 0, -1):
            own = core == index
            ys, xs = np.nonzero(own)
            if ys.size == 0:
                continue
            y0, y1 = max(0, int(ys.min()) - 5), min(self.height, int(ys.max()) + 6)
            x0, x1 = max(0, int(xs.min()) - 5), min(self.width, int(xs.max()) + 6)
            window = own[y0:y1, x0:x1]
            if erode(window, 2).any():
                continue
            near = dilate(window, 4)
            around = core[y0:y1, x0:x1][near & ~window]
            around = around[(around >= 0) & (around != index)]
            if around.size == 0:
                continue
            tally = np.bincount(around, minlength=count)
            sides = [int(i) for i in np.argsort(-tally)[:3] if tally[i] > 0 and i not in drop]
            if _is_blend(colors[index], [colors[i] for i in sides], self.mix_tolerance):
                drop.append(index)
        if not drop:
            return clusters
        keep = np.asarray([i for i in range(count) if i not in drop])
        remap = np.full(count, -1, dtype=np.int32)
        remap[keep] = np.arange(len(keep), dtype=np.int32)
        member = np.where(clusters.member >= 0, remap[np.maximum(clusters.member, 0)], -1)
        return _Clusters(
            colors=clusters.colors[keep],
            weights=clusters.weights[keep],
            member=member.astype(np.int32),
            inverse=clusters.inverse,
            radius=clusters.radius,
        )

    def stats(self, clusters: _Clusters) -> FlatStats:
        interior = int(self.interior.sum())
        weights = clusters.weights
        covered = np.cumsum(weights)
        need = 0.95 * interior
        colors_for_95 = int(np.searchsorted(covered, need) + 1) if interior else 0
        if interior and (len(covered) == 0 or covered[-1] < need):
            colors_for_95 = _MAX_FLAT_COLORS + 1
        return FlatStats(
            noise=self.noise,
            interior_share=interior / self.opaque_count,
            flat_share=float(weights.sum()) / self.opaque_count,
            color_count=int(len(weights)),
            colors_for_95=colors_for_95,
            ramp_share=self.ramp_share,
            pixel_count=self.height * self.width,
        )

    def core_labels(self, clusters: _Clusters, keep: int) -> np.ndarray:
        """Palette index for interior pixels of a kept colour, else `_NONE`."""
        core = np.full((self.height, self.width), _NONE, dtype=np.int16)
        if clusters.inverse.size:
            member = clusters.member.copy()
            member[member >= keep] = -1
            assigned = member[clusters.inverse]
            values = np.where(assigned >= 0, assigned, _NONE).astype(np.int16)
            core[self.interior] = values
        return core


def _is_blend(color: np.ndarray, sides: list[np.ndarray], tolerance: float) -> bool:
    """True when `color` sits between two of `sides` (loosely, in sRGB)."""
    for i in range(len(sides)):
        for j in range(i + 1, len(sides)):
            ab = sides[j] - sides[i]
            denom = float(ab @ ab)
            if denom < 1.0:
                continue
            along = float((color - sides[i]) @ ab) / denom
            if not 0.08 <= along <= 0.92:
                continue
            off = color - (sides[i] + ab * along)
            # Subsampled chroma drifts off the straight mixing line.
            if float(np.sqrt(off @ off)) <= max(tolerance, 0.3 * math.sqrt(denom)):
                return True
    return False


def _extremes3(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3×3 maximum and minimum per channel of an (H, W, C) uint8 array."""
    wide = np.pad(values, ((1, 1), (1, 1), (0, 0)), mode="edge")
    rows_hi = np.maximum(np.maximum(wide[:-2], wide[1:-1]), wide[2:])
    rows_lo = np.minimum(np.minimum(wide[:-2], wide[1:-1]), wide[2:])
    high = np.maximum(np.maximum(rows_hi[:, :-2], rows_hi[:, 1:-1]), rows_hi[:, 2:])
    low = np.minimum(np.minimum(rows_lo[:, :-2], rows_lo[:, 1:-1]), rows_lo[:, 2:])
    return high, low


def _unique_colors(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Histogram colours at 6 bits a channel.

    Returns `(colors, counts, inverse, exact)`: the mean colour and pixel
    count of each occupied bin, the bin index of every pixel, and whether all
    of a bin's pixels are one identical colour (true throughout clean art, so
    its bin means are the exact source colours).
    """
    key = (
        ((pixels[:, 0].astype(np.int64) >> 2) << 12)
        | ((pixels[:, 1].astype(np.int64) >> 2) << 6)
        | (pixels[:, 2].astype(np.int64) >> 2)
    )
    size = 1 << 18
    hits = np.bincount(key, minlength=size)
    used = np.flatnonzero(hits)
    lookup = np.zeros(size, dtype=np.int32)
    lookup[used] = np.arange(len(used), dtype=np.int32)
    counts = hits[used]
    values = pixels.astype(np.float64)
    sums = np.column_stack([np.bincount(key, weights=values[:, c], minlength=size)[used] for c in range(3)])
    squares = np.bincount(key, weights=(values * values).sum(axis=1), minlength=size)[used]
    means = sums / counts[:, None]
    variance = squares / counts - (means * means).sum(axis=1)
    return means, counts, lookup[key], variance < 1e-3


def _leader_clusters(
    colors: np.ndarray,
    counts: np.ndarray,
    *,
    radius: float,
    limit: int,
    min_weight: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy mode clustering: the most common colour claims its CIELAB ball."""
    lab = _to_lab(colors.reshape(1, -1, 3))[0].astype(np.float64)
    member = np.full(len(colors), -1, dtype=np.int32)
    remaining = counts.astype(np.float64).copy()
    centres: list[np.ndarray] = []
    weights: list[int] = []
    for _ in range(limit):
        seed = int(np.argmax(remaining))
        if remaining[seed] <= 0:
            break
        delta = lab - lab[seed]
        dist2 = (delta * delta).sum(axis=1)
        claim = (member < 0) & (dist2 <= radius * radius)
        weight = int(counts[claim].sum())
        remaining[claim] = 0.0
        if weight < min_weight:
            # Too small to be a flat colour of its own; leave it unassigned.
            member[claim] = -2
            continue
        tight = claim & (dist2 <= 0.25 * radius * radius)
        tight_weight = counts[tight].astype(np.float64)
        if counts[seed] >= 0.6 * tight_weight.sum():
            centre = colors[seed]
        else:
            centre = (colors[tight] * tight_weight[:, None]).sum(axis=0) / tight_weight.sum()
        member[claim] = len(centres)
        centres.append(np.clip(np.rint(centre), 0, 255))
        weights.append(weight)
    member[member == -2] = -1
    if not centres:
        return np.zeros((0, 3), dtype=np.uint8), np.zeros(0, dtype=np.int64), member
    order = np.argsort(-np.asarray(weights), kind="stable")
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order))
    member = np.where(member >= 0, rank[np.maximum(member, 0)], -1).astype(np.int32)
    return (
        np.asarray(centres)[order].astype(np.uint8),
        np.asarray(weights, dtype=np.int64)[order],
        member,
    )


def _merge_satellites(
    centres: np.ndarray, weights: np.ndarray, member: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold small clusters into a far larger colour close by.

    In compressed or textured art a patch a few levels off a big flat colour
    is ringing or shading noise, not another ink. Clusters come heaviest first.
    """
    count = len(centres)
    if count < 2:
        return centres, weights, member
    lab = _to_lab(centres.reshape(1, -1, 3))[0].astype(np.float64)
    target = np.arange(count)
    total = weights.astype(np.float64).copy()
    for index in range(count - 1, 0, -1):
        dist = np.sqrt(((lab[:index] - lab[index]) ** 2).sum(axis=1))
        ok = (dist <= reach) & (total[:index] >= 30.0 * total[index]) & (target[:index] == np.arange(index))
        if not ok.any():
            continue
        home = int(np.flatnonzero(ok)[np.argmin(dist[ok])])
        target[index] = home
        total[home] += total[index]
    for index in range(count):
        target[index] = target[target[index]]
    keep = np.flatnonzero(target == np.arange(count))
    remap = np.full(count, -1, dtype=np.int32)
    remap[keep] = np.arange(len(keep), dtype=np.int32)
    final = remap[target]
    merged = np.bincount(final, weights=weights.astype(np.float64), minlength=len(keep))
    order = np.argsort(-merged, kind="stable")
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order))
    new_member = np.where(member >= 0, rank[final[np.maximum(member, 0)]], -1).astype(np.int32)
    return centres[keep][order], merged[order].astype(np.int64), new_member


def _nearest_two(core: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest and second-nearest (distinct) core labels within `reach` px."""
    first = core.copy()
    second = np.full_like(core, _NONE)
    for _ in range(reach):
        near = [(shift(first, dy, dx, _NONE), shift(second, dy, dx, _NONE)) for dy, dx in NEIGHBORS4]
        grown = first.copy()
        for cand, _unused in near:
            take = (grown == _NONE) & (cand != _NONE)
            grown[take] = cand[take]
        other = second.copy()
        for cand_a, cand_b in near:
            for cand in (cand_a, cand_b):
                take = (other == _NONE) & (cand != _NONE) & (cand != grown)
                other[take] = cand[take]
        first, second = grown, other
    return first, second


def _project(
    x: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Share of `b` in `x` along segment a→b, and the distance off that segment."""
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-6)
    t = np.clip(((x - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
    off = x - (a + ab * t[:, None])
    return t, np.sqrt((off * off).sum(axis=1))


def _explain_edges(
    probe: _Probe,
    core: np.ndarray,
    palette: np.ndarray,
    max_colors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label every visible pixel; returns (labels, partner, cover, palette)."""
    height, width = core.shape
    count = len(palette)
    void = np.int16(count)  # pseudo-label for transparency while propagating
    seeds = core.copy()
    seeds[~probe.visible] = void
    first, second = _nearest_two(seeds, _REACH)

    labels = np.where(core >= 0, core, _NONE).astype(np.int16)
    partner = labels.copy()
    cover = np.ones((height, width), dtype=np.float32)

    todo = probe.visible & (core < 0)
    ys, xs = np.nonzero(todo)
    probe.sealed = np.zeros((height, width), dtype=bool)
    if ys.size == 0:
        return labels, partner, cover, palette
    x = probe.rgb[ys, xs].astype(np.float32)
    a = first[ys, xs]
    b = second[ys, xs]
    pal = palette.astype(np.float32)
    has_a = (a >= 0) & (a < count)
    has_b = (b >= 0) & (b < count)
    ca = pal[np.where(has_a, a, 0)] if count else np.zeros_like(x)
    cb = pal[np.where(has_b, b, 0)] if count else np.zeros_like(x)
    inf = np.float32(1e9)
    off_a = np.where(has_a, np.sqrt(((x - ca) ** 2).sum(axis=1)), inf)
    off_b = np.where(has_b, np.sqrt(((x - cb) ** 2).sum(axis=1)), inf)
    share, off_mix = _project(x, ca, cb)
    off_mix = np.where(has_a & has_b, off_mix, inf)
    best = np.minimum(np.minimum(off_a, off_b), off_mix)
    explained = best <= probe.mix_tolerance
    # A translucent edge pixel's colour is often blended toward a matte and
    # says little; its alpha is the coverage. It takes the flat colour beside
    # it and never founds a colour of its own.
    sheer = (probe.alpha[ys, xs] < _SOLID_ALPHA) & (has_a | has_b)
    if sheer.any():
        explained = explained | sheer
        off_mix = np.where(sheer, inf, off_mix)

    # Pixels that are one or a blend of the two flat colours beside them.
    mix = explained & (off_mix < inf) & (off_mix <= np.minimum(off_a, off_b))
    pure_a = explained & ~mix & (off_a <= off_b)
    pure_b = explained & ~mix & ~pure_a
    lab_out = np.full(ys.shape, _NONE, dtype=np.int16)
    par_out = np.full(ys.shape, _NONE, dtype=np.int16)
    cov_out = np.ones(ys.shape, dtype=np.float32)
    # A translucent sliver between two opaque colours, away from any real
    # transparency, is their anti-aliased edge stored in the alpha channel:
    # the pixel's own colour covers `alpha` of it, the other colour the rest.
    if sheer.any():
        clear = probe.alpha < 128
        open_area = dilate(erode(clear, 1), 3)
        seal = sheer & has_a & has_b & ~open_area[ys, xs]
        if seal.any():
            own_is_a = off_a <= off_b
            part = probe.alpha[ys, xs].astype(np.float32) / 255.0
            share = np.where(seal, np.where(own_is_a, 1.0 - part, part), share)
            mix = mix | seal
            pure_a = pure_a & ~seal
            pure_b = pure_b & ~seal
            probe.sealed[ys[seal], xs[seal]] = True
    lab_out[pure_a] = a[pure_a]
    par_out[pure_a] = a[pure_a]
    lab_out[pure_b] = b[pure_b]
    par_out[pure_b] = b[pure_b]
    major_b = mix & (share >= 0.5)
    major_a = mix & ~major_b
    lab_out[major_a] = a[major_a]
    par_out[major_a] = b[major_a]
    cov_out[major_a] = 1.0 - share[major_a]
    lab_out[major_b] = b[major_b]
    par_out[major_b] = a[major_b]
    cov_out[major_b] = share[major_b]

    rest = ~explained
    if rest.any():
        ry, rx = ys[rest], xs[rest]
        rgb_rest = x[rest]
        a_rest = np.where(has_a[rest], a[rest], _NONE)
        b_rest = np.where(has_b[rest], b[rest], _NONE)
        ground = np.where(a_rest >= 0, a_rest, b_rest)
        ground_rgb = pal[np.maximum(ground, 0)] if count else np.zeros_like(rgb_rest)
        depth = np.where(
            ground >= 0, np.sqrt(((rgb_rest - ground_rgb) ** 2).sum(axis=1)), 1e3
        ).astype(np.float32)
        depth_map = np.full((height, width), -1.0, dtype=np.float32)
        depth_map[ry, rx] = depth
        # A thin feature shows its purest colour where it differs most from
        # the flat region around it.
        peak_dy = np.zeros(ry.shape, dtype=np.int64)
        peak_dx = np.zeros(ry.shape, dtype=np.int64)
        peak_depth = depth.copy()
        is_peak = np.ones(ry.shape, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny = np.clip(ry + dy, 0, height - 1)
                nx = np.clip(rx + dx, 0, width - 1)
                other = depth_map[ny, nx]
                if dy == 0 or dx == 0:
                    is_peak &= other <= depth
                better = other > peak_depth
                peak_depth = np.where(better, other, peak_depth)
                peak_dy = np.where(better, dy, peak_dy)
                peak_dx = np.where(better, dx, peak_dx)
        peak_rgb = probe.rgb[
            np.clip(ry + peak_dy, 0, height - 1), np.clip(rx + peak_dx, 0, width - 1)
        ].astype(np.float32)

        palette = _add_thin_colors(
            probe, palette, rgb_rest[is_peak], a_rest[is_peak], b_rest[is_peak], max_colors
        )
        pal = palette.astype(np.float32)
        total = len(pal)
        if total == 0:
            # No flat or thin colour at all: fall back to the pixel's own colour.
            palette = np.clip(np.rint(rgb_rest.mean(axis=0, keepdims=True)), 0, 255).astype(np.uint8)
            pal = palette.astype(np.float32)
            total = 1

        best_off = np.full(ry.shape, inf, dtype=np.float32)
        best_bg = np.full(ry.shape, _NONE, dtype=np.int16)
        best_fg = np.zeros(ry.shape, dtype=np.int16)
        best_t = np.ones(ry.shape, dtype=np.float32)
        limit = 1.5 * probe.mix_tolerance
        for bg in (a_rest, b_rest):
            has_bg = bg >= 0
            if not has_bg.any():
                continue
            bg_rgb = pal[np.maximum(bg, 0)]
            pick = np.full(ry.shape, -1, dtype=np.int16)
            reach = np.full(ry.shape, -1.0, dtype=np.float32)
            for index in range(total):
                target = np.broadcast_to(pal[index], bg_rgb.shape)
                ab = target - bg_rgb
                denom = np.maximum((ab * ab).sum(axis=1), 1e-6)
                along = ((peak_rgb - bg_rgb) * ab).sum(axis=1) / denom
                off = peak_rgb - (bg_rgb + ab * np.clip(along, 0.0, 1.0)[:, None])
                off = np.sqrt((off * off).sum(axis=1))
                ok = has_bg & (bg != index) & (off <= limit) & (along >= 0.3) & (along <= 1.15)
                take = ok & (along > reach)
                pick[take] = index
                reach[take] = along[take]
            found = pick >= 0
            if not found.any():
                continue
            fg_rgb = pal[np.maximum(pick, 0)]
            t, off = _project(rgb_rest, bg_rgb, fg_rgb)
            take = found & (off < best_off)
            best_off[take] = off[take]
            best_bg[take] = bg[take]
            best_fg[take] = pick[take]
            best_t[take] = t[take]
        loose = best_off > 2.5 * probe.mix_tolerance
        # Between two flat regions but off their mixing line (chroma bleed):
        # still their edge. Luma survives compression at full resolution, so
        # it gives the mix ratio when the two colours differ in brightness.
        between = loose & (a_rest >= 0) & (b_rest >= 0)
        if between.any():
            pa = pal[a_rest[between]]
            pb = pal[b_rest[between]]
            sub = rgb_rest[between]
            share, _off = _project(sub, pa, pb)
            luma_a, luma_b, luma_x = pa @ _LUMA, pb @ _LUMA, sub @ _LUMA
            span = luma_b - luma_a
            by_luma = np.abs(span) >= 25.0
            share = np.where(
                by_luma,
                np.clip((luma_x - luma_a) / np.where(by_luma, span, 1.0), 0.0, 1.0),
                share,
            )
            best_bg[between] = a_rest[between]
            best_fg[between] = b_rest[between]
            best_t[between] = share
        # Anything still unexplained takes the nearest palette colour outright.
        stray = loose & ~between
        if stray.any():
            sub = rgb_rest[stray]
            dist = (
                (sub * sub).sum(axis=1)[:, None]
                - 2.0 * sub @ pal.T
                + (pal * pal).sum(axis=1)[None, :]
            )
            nearest = dist.argmin(axis=1).astype(np.int16)
            best_fg[stray] = nearest
            best_bg[stray] = nearest
            best_t[stray] = 1.0
        fg_major = best_t >= 0.5
        rest_index = np.flatnonzero(rest)
        lab_out[rest_index] = np.where(fg_major, best_fg, best_bg)
        par_out[rest_index] = np.where(fg_major, best_bg, best_fg)
        cov_out[rest_index] = np.where(fg_major, best_t, 1.0 - best_t)

    labels[ys, xs] = lab_out
    partner[ys, xs] = par_out
    cover[ys, xs] = cov_out
    return labels, partner, cover, palette


def _add_thin_colors(
    probe: _Probe,
    palette: np.ndarray,
    peaks: np.ndarray,
    side_a: np.ndarray,
    side_b: np.ndarray,
    max_colors: int,
) -> np.ndarray:
    """Append colours that only occur in thin features (no flat interior).

    `side_a` / `side_b` are the flat colours next to each peak pixel.
    """
    room = min(_MAX_THIN_COLORS, max_colors - len(palette))
    if room <= 0 or len(peaks) == 0:
        return palette
    coarse = (
        ((peaks[:, 0].astype(np.uint32) >> 3) << 10)
        | ((peaks[:, 1].astype(np.uint32) >> 3) << 5)
        | (peaks[:, 2].astype(np.uint32) >> 3)
    )
    keys, inverse, counts = np.unique(coarse, return_inverse=True, return_counts=True)
    means = np.column_stack(
        [np.bincount(inverse, weights=peaks[:, c], minlength=len(keys)) for c in range(3)]
    ) / counts[:, None]
    floor = max(8, int(1.5e-5 * probe.opaque_count))
    centres, weights, member = _leader_clusters(
        means,
        counts,
        radius=1.5 * probe.radius,
        limit=4 * _MAX_THIN_COLORS,
        min_weight=floor,
    )
    if len(centres) == 0:
        return palette
    known = palette.astype(np.float32)
    known_lab = (
        _to_lab(palette.reshape(1, -1, 3))[0]
        if len(palette)
        else np.zeros((0, 3), dtype=np.float32)
    )
    cand = centres.astype(np.float32)
    cand_lab = _to_lab(centres.reshape(1, -1, 3))[0]
    owner = member[inverse]
    # Textured or compressed art: a thin "colour" close to a known one is that
    # colour with bleed from its neighbour.
    same = (2.5 if probe.noise >= 1.0 else 1.2) * probe.radius
    added: list[int] = []
    for i in range(len(cand)):
        if len(added) >= room:
            break
        if len(known_lab):
            near = np.sqrt(((known_lab - cand_lab[i]) ** 2).sum(axis=1)).min()
            if near <= same:
                continue
        if any(np.sqrt(((cand_lab[j] - cand_lab[i]) ** 2).sum()) <= same for j in added):
            continue
        # Blur between the two flat regions the peaks sit between.
        mine = owner == i
        sides = np.concatenate([side_a[mine], side_b[mine]])
        sides = sides[sides >= 0]
        if sides.size and len(known):
            tally = np.bincount(sides, minlength=len(known))
            top = [int(k) for k in np.argsort(-tally)[:2] if tally[k] >= 0.2 * mine.sum()]
            if len(top) == 2 and _is_blend(cand[i], [known[k] for k in top], probe.mix_tolerance):
                continue
        # A peak that lies between a flat colour and another colour is that
        # colour at partial coverage (a hairline, a spike tip), not a new ink.
        # A real in-between ink (grey rules beside black type) differs by
        # being one exact colour: its peaks pile up instead of spreading
        # along the mixing line.
        ends = [cand[j] for j in range(len(cand)) if j != i and weights[j] >= 0.25 * weights[i]]
        ends.extend(known)
        blend = False
        for start in known:
            for end in ends:
                ab = end - start
                denom = float(ab @ ab)
                if denom < 1.0:
                    continue
                along = float((cand[i] - start) @ ab) / denom
                if not 0.03 <= along <= 0.97:
                    continue
                off = cand[i] - (start + ab * along)
                if float(np.sqrt(off @ off)) > probe.mix_tolerance:
                    continue
                rel = means - start
                t = (rel @ ab) / denom
                stray = rel - np.outer(np.clip(t, 0.0, 1.0), ab)
                on_line = (np.sqrt((stray * stray).sum(axis=1)) <= probe.mix_tolerance) & (
                    t > 0.03
                ) & (t < 0.97)
                line_weight = float(counts[on_line].sum())
                piled = weights[i] >= 0.4 * line_weight and weights[i] >= 3 * floor
                if not piled:
                    blend = True
                    break
            if blend:
                break
        if not blend:
            added.append(i)
    if not added:
        return palette
    return np.vstack([palette, centres[added]]).astype(np.uint8)


def _apply_alpha(
    probe: _Probe, labels: np.ndarray, partner: np.ndarray, cover: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold transparency into the labels: alpha is coverage against empty."""
    alpha = probe.alpha.astype(np.float32) / 255.0
    soft = probe.visible & ~probe.solid & ~probe.interior & ~probe.sealed
    # Unlabelled leftovers (no colour found) become empty.
    lost = probe.visible & (labels < 0)
    if lost.any():
        soft = soft & ~lost
    faint = soft & (alpha < 0.5)
    strong = soft & ~faint
    partner[faint] = labels[faint]
    cover[faint] = 1.0 - alpha[faint]
    labels[faint] = EMPTY
    # Mostly opaque edge pixel of one colour: alpha is its coverage. A pixel
    # that is already a two-colour mix keeps that mix.
    plain = strong & (cover >= 0.9)
    partner[plain] = EMPTY
    cover[plain] = alpha[plain]
    gone = ~probe.visible | lost
    labels[gone] = EMPTY
    partner[gone] = EMPTY
    cover[gone] = 1.0
    return labels, partner, cover


def _coverage_of(
    target: np.ndarray, labels: np.ndarray, partner: np.ndarray, cover: np.ndarray
) -> np.ndarray:
    return np.where(
        labels == target, cover, np.where(partner == target, 1.0 - cover, 0.0)
    ).astype(np.float32)


def _promote_ridges(labels: np.ndarray, partner: np.ndarray, cover: np.ndarray) -> None:
    """Keep hairlines whose coverage is split between two pixels.

    A stroke under one pixel wide that straddles a pixel boundary covers less
    than half of each pixel; labelling by majority alone would break it into
    dashes. The stronger pixel of such a pair joins the stroke.
    """
    minor = 1.0 - cover
    candidate = (partner != labels) & (partner >= 0) & (minor >= 0.2)
    if not candidate.any():
        return
    # The rest of the stroke lies across it: above/below or left/right. A
    # blurred source spreads it over both neighbours.
    peak = np.zeros(cover.shape, dtype=np.float32)
    promote = np.zeros(cover.shape, dtype=bool)
    for axis in (((1, 0), (-1, 0)), ((0, 1), (0, -1))):
        strongest = np.zeros(cover.shape, dtype=np.float32)
        mass = minor.astype(np.float32).copy()
        for dy, dx in axis:
            near = _coverage_of(
                partner,
                shift(labels, dy, dx, _NONE),
                shift(partner, dy, dx, _NONE),
                shift(cover, dy, dx, 1.0),
            )
            strongest = np.maximum(strongest, near)
            mass += near
        peak = np.maximum(peak, strongest)
        promote |= (minor >= strongest) & (mass >= 0.5)
    promote &= candidate & (peak < 0.97)
    if not promote.any():
        return
    old = labels[promote]
    labels[promote] = partner[promote]
    partner[promote] = old
    cover[promote] = minor[promote]


def _bridge_diagonals(labels: np.ndarray, partner: np.ndarray, cover: np.ndarray) -> None:
    """Make thin strokes edge-connected where they step diagonally.

    Two stroke pixels that touch only at a corner leave it open whether the
    stroke or the colour around it runs through. Where one of the other two
    pixels holds part of the stroke, it joins the stroke, so both colours
    agree on the topology and the stroke stays in one piece.
    """
    height, width = labels.shape
    if height < 4 or width < 4:
        return
    for flip in (False, True):
        lab = labels[:, ::-1] if flip else labels
        par = partner[:, ::-1] if flip else partner
        cov = cover[:, ::-1] if flip else cover
        a, b = lab[:-1, :-1], lab[1:, 1:]
        c, d = lab[:-1, 1:], lab[1:, :-1]
        saddle = (a == b) & (a >= 0) & (c != a) & (d != a)
        ys, xs = np.nonzero(saddle)
        if ys.size == 0:
            continue
        color = lab[ys, xs]
        # The thin colour is the one with fewer pixels around the corner.
        own = np.zeros(ys.shape, dtype=np.int32)
        rival = np.zeros(ys.shape, dtype=np.int32)
        rival_color = lab[ys, xs + 1]
        for dy in range(-1, 3):
            for dx in range(-1, 3):
                value = lab[np.clip(ys + dy, 0, height - 1), np.clip(xs + dx, 0, width - 1)]
                own += value == color
                rival += value == rival_color
        share_c = _coverage_of(color, lab[ys, xs + 1], par[ys, xs + 1], cov[ys, xs + 1])
        share_d = _coverage_of(color, lab[ys + 1, xs], par[ys + 1, xs], cov[ys + 1, xs])
        use_c = share_c >= share_d
        share = np.where(use_c, share_c, share_d)
        go = (own <= rival) & (share >= 0.12)
        if not go.any():
            continue
        ty = np.where(use_c, ys, ys + 1)[go]
        tx = np.where(use_c, xs + 1, xs)[go]
        par[ty, tx] = lab[ty, tx]
        lab[ty, tx] = color[go]
        cov[ty, tx] = share[go]


def _absorb_weak_regions(
    labels: np.ndarray,
    partner: np.ndarray,
    cover: np.ndarray,
    palette_lab: np.ndarray,
    min_energy: float,
    *,
    min_faint_energy: float = 0.0,
    max_area: int = 400,
) -> None:
    """Dissolve regions too small and too faint to be seen into a neighbour.

    A region survives when area × colour contrast to its main neighbour reaches
    `min_energy`: a 4 px white glint in a black pupil stays, a speck one shade
    off its surroundings goes. `min_faint_energy` bounds area × contrast²,
    which removes the larger low-contrast blotches of block compression.
    """
    if min_energy <= 0:
        return
    for _ in range(4):
        ids, count = label_components(labels)
        area, value = component_stats(ids, count, labels)
        small = (area <= max_area) & (value >= 0)
        if not small.any():
            return
        pair_region: list[np.ndarray] = []
        pair_other: list[np.ndarray] = []
        for dy, dx in NEIGHBORS4:
            other = shift(ids, dy, dx, -1)
            edge = (other != ids) & (other >= 0) & small[ids]
            pair_region.append(ids[edge])
            pair_other.append(other[edge])
        region = np.concatenate(pair_region).astype(np.int64)
        other = np.concatenate(pair_other).astype(np.int64)
        # Only a larger neighbour may take a region: two specks side by side
        # would otherwise swap colours forever.
        bigger = area[other] > area[region]
        region, other = region[bigger], other[bigger]
        if region.size == 0:
            return
        keys = np.unique(region * count + other)
        key_region = keys // count
        key_other = keys % count
        # The most similar neighbour takes the region; next to transparency
        # the contrast counts as full.
        pair_contrast = np.ones(len(keys), dtype=np.float64)
        colored = value[key_other] >= 0
        if colored.any():
            delta = palette_lab[value[key_region[colored]]] - palette_lab[value[key_other[colored]]]
            pair_contrast[colored] = np.sqrt((delta * delta).sum(axis=1))
        order = np.lexsort((pair_contrast, key_region))
        first = np.ones(len(order), dtype=bool)
        first[1:] = key_region[order][1:] != key_region[order][:-1]
        winner = order[first]
        target = np.full(count, _NONE, dtype=np.int64)
        target[key_region[winner]] = value[key_other[winner]]
        contrast = np.ones(count, dtype=np.float64)
        contrast[key_region[winner]] = pair_contrast[winner]
        weak = (area * contrast < min_energy) | (area * contrast * contrast < min_faint_energy)
        weak &= small & (target != _NONE)
        if not weak.any():
            return
        hit = weak[ids]
        new = target[ids[hit]].astype(np.int16)
        labels[hit] = new
        partner[hit] = new
        cover[hit] = 1.0


def _compact(
    labels: np.ndarray, partner: np.ndarray, palette: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop palette colours no pixel uses and renumber the rest."""
    used = np.zeros(len(palette) + 1, dtype=bool)
    used[np.unique(labels[labels >= 0])] = True
    remap = np.full(len(palette) + 2, EMPTY, dtype=np.int16)
    keep = np.flatnonzero(used[: len(palette)])
    remap[keep] = np.arange(len(keep), dtype=np.int16)
    new_labels = remap[labels]
    new_partner = remap[partner]
    # A partner colour that vanished leaves the pixel pure.
    orphan = (partner >= 0) & (new_partner < 0)
    new_partner[orphan] = new_labels[orphan]
    return new_labels, new_partner, palette[keep]


def _kmeans(points: np.ndarray, k: int, *, rounds: int = 8, sample: int = 120_000) -> np.ndarray:
    """Deterministic k-means (farthest-point seeding) on a pixel sample."""
    if len(points) == 0:
        return np.zeros((1, 3), dtype=np.float32)
    step = max(1, len(points) // sample)
    data = points[::step].astype(np.float64)
    k = max(1, min(k, len(data)))
    centres = [data.mean(axis=0)]
    dist = ((data - centres[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        centres.append(data[int(np.argmax(dist))])
        dist = np.minimum(dist, ((data - centres[-1]) ** 2).sum(axis=1))
    centre = np.asarray(centres)
    for _ in range(rounds):
        d = (
            (data * data).sum(axis=1)[:, None]
            - 2.0 * data @ centre.T
            + (centre * centre).sum(axis=1)[None, :]
        )
        assign = d.argmin(axis=1)
        counts = np.bincount(assign, minlength=len(centre))
        sums = np.column_stack(
            [np.bincount(assign, weights=data[:, c], minlength=len(centre)) for c in range(3)]
        )
        filled = counts > 0
        centre[filled] = sums[filled] / counts[filled, None]
    return centre.astype(np.float32)

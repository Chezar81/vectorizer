"""Content-aware analysis that drives Automatic mode.

This is not a proprietary tracer. It classifies the raster, estimates geometry-
friendly parameters, and suggests preprocess steps that make VTracer produce
cleaner, more editable vectors — the same decisions a skilled operator would
make by eye.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageStat

from vectorizer.domain.settings import (
    AutomaticQuality,
    ColorMode,
    EdgeTreatment,
    HierarchyMode,
    PathFitMode,
    TraceSettings,
    WorkflowMode,
    artwork_input_width_px,
)
from vectorizer.raster.palette import suggest_palettes


class TransparencyRecommendation(str, Enum):
    """What to do with an existing alpha channel. Not a knockout."""

    NONE = "none"
    LEAVE = "leave"
    FLATTEN_WHITE = "flatten_white"
    FLATTEN_CUSTOM = "flatten_custom"


@dataclass(frozen=True)
class TransparencyAdvice:
    """1-bit mask versus true transparent anti-aliasing, plus a flatten hint."""

    hard_mask: bool = False
    recommendation: TransparencyRecommendation = TransparencyRecommendation.NONE
    blend_rgb: tuple[int, int, int] | None = None
    note: str = ""


class ContentKind(str, Enum):
    """Coarse content class used to pick a tracing recipe."""

    BINARY_MARK = "binary_mark"
    FLAT_LOGO = "flat_logo"
    PIXEL_ART = "pixel_art"
    LINE_ART = "line_art"
    ILLUSTRATION = "illustration"
    PHOTO = "photo"
    GRADIENT = "gradient"


@dataclass(frozen=True)
class ImageMetrics:
    width: int
    height: int
    pixel_count: int
    unique_colors: int | None
    unique_colors_exact: bool
    has_alpha: bool
    opaque_ratio: float
    edge_density: float
    noise_score: float
    fill_ratio: float
    corner_sharpness: float
    background_rgb: tuple[int, int, int] | None
    background_confidence: float
    border_match_ratio: float
    palette_estimate: int
    minority_ratio: float
    foreground_coverage: float
    # Share of pixels that sit near a small solid palette (anti-aliased logos
    # have huge unique-color counts but still score high here).
    flat_mass: float
    # Dark ink-like outline energy — high for cel cartoons, low for photos.
    ink_outline_score: float
    # Share of locally flat pixels that still drift over a few dozen pixels.
    # High for smooth gradients that a 12-color probe mistakes for flat art.
    slow_ramp: float
    # Share of the probe covered by nearly uniform neighborhoods.
    flat_interior_share: float
    # Share of near-neutral pixels that are close to black or white.
    binary_tone_fraction: float
    # Exact two-color images may contain colored or mid-tone inks.
    two_color_has_non_binary_ink: bool


@dataclass(frozen=True)
class ImageAnalysis:
    width: int
    height: int
    unique_colors: int | None
    has_alpha: bool
    opaque_ratio: float
    suggested: TraceSettings
    photo_like: bool
    content_kind: ContentKind
    metrics: ImageMetrics
    notes: tuple[str, ...]
    transparency: TransparencyAdvice = TransparencyAdvice()


def _photo_shape_budget(kind: ContentKind, treatment: EdgeTreatment) -> bool:
    """Photographs spend quality on shape count, not on blend width."""
    if kind in {ContentKind.PHOTO, ContentKind.GRADIENT}:
        return True
    return treatment == EdgeTreatment.PHOTO


def _resolve_treatment(kind: ContentKind, treatment: EdgeTreatment) -> EdgeTreatment:
    if treatment != EdgeTreatment.AUTO:
        return treatment
    if kind in {ContentKind.PHOTO, ContentKind.GRADIENT}:
        return EdgeTreatment.PHOTO
    if kind in {ContentKind.PIXEL_ART, ContentKind.BINARY_MARK, ContentKind.LINE_ART}:
        return EdgeTreatment.HARD
    return EdgeTreatment.BLENDED


def apply_automatic_quality(
    settings: TraceSettings,
    quality: AutomaticQuality,
    *,
    photo_like: bool = False,
    content_kind: ContentKind | None = None,
) -> TraceSettings:
    """Refine a content recipe for Fast / Balanced / High.

    Balanced is the recipe itself (about 2 px of blend for uncertain artwork,
    a medium shape budget for photos). Fast and High do not share one global
    "more iterations" delta:

    - Blended / hard artwork: step the input noise floor toward ~1 px (high)
      or wider than the recipe (fast). Fringe absorption width is applied
      later from `automatic_quality` in the blend tracer.
    - Photographs: change the output shape budget (`target_colors`,
      `filter_speckle`, `layer_difference`) only.
    """
    quality = AutomaticQuality(quality)
    base = settings.validated()
    kind = content_kind or (ContentKind.PHOTO if photo_like else ContentKind.ILLUSTRATION)
    treatment = _resolve_treatment(kind, base.edge_treatment)
    tuned = replace(base, automatic_quality=quality, workflow=WorkflowMode.AUTOMATIC)
    if quality == AutomaticQuality.BALANCED:
        return tuned.validated()

    if _photo_shape_budget(kind, treatment):
        return _apply_photo_shape_budget(tuned, quality, kind).validated()
    return _apply_artwork_noise(tuned, quality, treatment).validated()


def _apply_artwork_noise(
    base: TraceSettings,
    quality: AutomaticQuality,
    treatment: EdgeTreatment,
) -> TraceSettings:
    """Step filter_speckle toward the artwork input width. Leave fit knobs."""
    speckle = int(base.filter_speckle)
    width = artwork_input_width_px(quality)
    if quality == AutomaticQuality.HIGH:
        # Toward ~1 px. A recipe that already keeps hairlines (0) stays there.
        if speckle > width:
            speckle = max(width, speckle - 2)
    elif quality == AutomaticQuality.FAST:
        # Wider than the ~2 px medium. Hard recipes that disable speckle
        # (pixel art, sharp ink) stay at 0 so strokes are not deleted.
        if speckle <= 0 and treatment == EdgeTreatment.HARD:
            speckle = 0
        elif speckle <= 0:
            speckle = 2
        else:
            speckle = min(64, speckle + 2)
    return replace(base, filter_speckle=int(speckle))


def _apply_photo_shape_budget(
    base: TraceSettings,
    quality: AutomaticQuality,
    kind: ContentKind,
) -> TraceSettings:
    """Fewer / more shapes. Does not retune artwork blend width or iterations.

    Cel illustrations that only borrow the photo tracer keep target_colors at
    the recipe value (usually 0); speckle and layer difference still move.
    """
    keep_colors = kind == ContentKind.ILLUSTRATION
    colors = int(base.target_colors)
    speckle = int(base.filter_speckle)
    layer = int(base.layer_difference)
    if quality == AutomaticQuality.FAST:
        if not keep_colors:
            colors = 16 if colors <= 0 else max(8, int(round(colors * 0.65)))
        speckle = min(64, speckle + 4)
        layer = min(128, layer + 8)
    else:
        if not keep_colors and colors > 0:
            colors = min(64, colors + 12)
        speckle = max(0, speckle - 2)
        # Stay positive: a zero layer difference shreds flat regions.
        layer = max(4, layer - 4)
    return replace(
        base,
        target_colors=int(colors),
        filter_speckle=int(speckle),
        layer_difference=int(layer),
    )


def analyze_image(
    image: Image.Image,
    *,
    quality: AutomaticQuality = AutomaticQuality.BALANCED,
) -> ImageAnalysis:
    # Match preprocess: scrub chroma-key fringe, then detect true black-matte icons.
    from vectorizer.raster.preprocess import scrub_chroma_key_alpha, solidify_black_matte

    scrubbed = scrub_chroma_key_alpha(image)
    transparency = _transparency_advice(scrubbed)
    image = solidify_black_matte(scrubbed)
    metrics = _compute_metrics(image)
    kind = _classify(metrics)
    photo_like = kind in {ContentKind.PHOTO, ContentKind.GRADIENT}
    base = _settings_for_kind(kind, metrics)
    treatment = _edge_for_kind(kind, metrics)
    palette: tuple[str, ...] = ()
    # Automatic photo tracing and segmentation use the full-resolution
    # quantizer, not the small artwork palette suggested from a thumbnail.
    if kind != ContentKind.PHOTO and treatment in {
        EdgeTreatment.BLENDED,
        EdgeTreatment.PHOTO,
    }:
        # Only drop the paper color from the palette when knock-out will clear it;
        # otherwise white must stay so the blend tracer can keep paper as a fill.
        ignore = (
            metrics.background_rgb
            if base.remove_background and metrics.background_confidence >= 0.7
            else None
        )
        suggestions = suggest_palettes(image, ignore_rgb=ignore)
        count = suggestions.best
        ink_heavy = metrics.ink_outline_score >= 0.008
        # Cel / multi-fill scenes need more than 16 inks so teal phones and
        # orange chairs stay distinct.
        palette_cap = 32 if (kind == ContentKind.ILLUSTRATION and ink_heavy) else 16
        if treatment == EdgeTreatment.PHOTO and not (
            kind == ContentKind.ILLUSTRATION and ink_heavy
        ):
            # Gradients / un-inked artwork: keep the palette editable.
            # Never hard-cap at 12 — that merges walls/floors into white/olive.
            ink_budget = max(suggestions.best, min(16, max(12, metrics.palette_estimate)))
            count = min(16, ink_budget)
            if count not in suggestions.palettes:
                count = min(
                    suggestions.palettes,
                    key=lambda n: (abs(n - count), -n),
                )
        elif treatment == EdgeTreatment.PHOTO and kind == ContentKind.ILLUSTRATION:
            # Cel scenes routed to VTracer still need the rich illustration
            # palette (walls, furniture, accents, ink) — the photo 16-cap
            # merged couch shadows and purple tables into muddy midtones.
            ink_budget = max(
                2,
                metrics.palette_estimate,
                min(palette_cap, max(16 if ink_heavy else 8, suggestions.best)),
            )
            count = min(palette_cap, max(count, ink_budget))
            if count not in suggestions.palettes:
                count = min(
                    suggestions.palettes,
                    key=lambda n: (abs(n - count), -n),
                )
        else:
            # Blended artwork: prefer the solid-ink estimate over AA fringe colors.
            ink_budget = max(2, metrics.palette_estimate)
            if base.remove_background and metrics.background_rgb is not None:
                # Paper is knocked out, so it should not consume a palette slot.
                ink_budget = max(2, ink_budget - 1)
            # Illustrations need headroom so large scene colours survive.
            if kind == ContentKind.ILLUSTRATION:
                scene_floor = 16 if ink_heavy else 8
                ink_budget = max(
                    ink_budget,
                    min(palette_cap, max(scene_floor, suggestions.best)),
                )
            # Flat logos: do not force a 5-colour floor. AA mixes (pale blue
            # between a blue tile and a white mark) were promoted into real
            # inks and traced as 1 px rings. Crisp marks follow the
            # reconstruction count; glossy icons keep a richer budget.
            if kind == ContentKind.FLAT_LOGO:
                soft_logo = metrics.flat_mass < 0.85
                near_binary = (
                    soft_logo
                    and metrics.palette_estimate <= 4
                    and metrics.corner_sharpness >= 0.65
                )
                if near_binary:
                    # Black canvases dominate the 12-colour probe (estimate→2)
                    # while AA greys on the glyph still need ladder slots.
                    logo_target = max(2, metrics.palette_estimate)
                    unique = metrics.unique_colors or 0
                    if unique >= 8 and metrics.palette_estimate <= 3:
                        logo_target = max(
                            logo_target,
                            min(12, max(suggestions.best, 8)),
                        )
                elif soft_logo:
                    logo_target = min(
                        12,
                        max(4, suggestions.best, min(12, metrics.palette_estimate)),
                    )
                else:
                    # suggestions.best often stops at 2 and folds a third solid
                    # (white play button, red needle, orange shade) into the
                    # dominant ink. Ask for two extra slots; mix-pruning drops
                    # the ones that are only anti-aliased rims.
                    logo_target = max(2, min(8, metrics.palette_estimate + 2))
                ink_budget = logo_target
                count = logo_target
            else:
                count = (
                    min(count, ink_budget)
                    if kind != ContentKind.ILLUSTRATION
                    else min(palette_cap, max(count, ink_budget))
                )
            # Snap to a palette we actually built.
            if count not in suggestions.palettes:
                count = min(
                    suggestions.palettes,
                    key=lambda n: (abs(n - count), -n),
                )
        palette = suggestions.palettes.get(count, ())
        cel_flats = False
        used_soft_ramp = False
        cutout_badge = (
            metrics.has_alpha
            and metrics.opaque_ratio < 0.92
            and metrics.opaque_ratio >= 0.50
            and ink_heavy
        )
        if kind == ContentKind.ILLUSTRATION and ink_heavy:
            # Cel scenes on the VTracer path: pick inks from flat interiors so
            # small distinct fills (white sails, gold frames) keep a slot and
            # brown outline fringe does not.
            from vectorizer.raster.palette import cel_fill_palette

            flats = cel_fill_palette(image, max_colors=31, thin_strip_residuals=True)
            if len(flats) >= 6:
                cel_flats = True
                palette = (
                    flats if base.remove_background else _fold_background_into(flats, metrics)
                )
                palette_cap = 32
        elif (
            treatment == EdgeTreatment.BLENDED
            and cutout_badge
            and kind in {ContentKind.FLAT_LOGO, ContentKind.ILLUSTRATION}
        ):
            # Transparent crests/badges: AA fringe invents greys/yellows that
            # soft-iso then paints as white slivers between ink and fill.
            # Flat-interior voting keeps the true solids (olive/grey/gold/red).
            from vectorizer.raster.palette import cel_fill_palette

            flats = cel_fill_palette(image, max_colors=14, min_share=0.0003)
            if len(flats) >= 4 and _flats_cover_cutout(image, flats):
                cel_flats = True
                palette = flats
                palette_cap = 16
        elif (
            treatment == EdgeTreatment.BLENDED
            and kind == ContentKind.FLAT_LOGO
            and ink_heavy
            and metrics.palette_estimate <= 10
        ):
            # Simple inked marks (a rooster, a crest) lose red/orange when the
            # quantizer spends slots on AA browns. Flat interiors recover them.
            from vectorizer.raster.palette import cel_fill_palette

            flats = cel_fill_palette(image, max_colors=8, min_share=0.0004)
            if len(flats) >= 3:
                cel_flats = True
                palette = flats
                palette_cap = 12
        elif (
            treatment == EdgeTreatment.BLENDED
            and kind == ContentKind.FLAT_LOGO
            and metrics.flat_mass < 0.85
            and not ink_heavy
        ):
            # Glossy app icons (sheens, lit propellers): stepped ramps from
            # smooth interiors instead of AA blend colours; High gets the
            # finest steps so the sheen does not posterize into shards.
            from vectorizer.raster.palette import soft_ramp_palette

            ramp_colors = {
                AutomaticQuality.FAST: 12,
                AutomaticQuality.BALANCED: 16,
                AutomaticQuality.HIGH: 24,
            }[AutomaticQuality(quality)]
            ramps = soft_ramp_palette(image, max_colors=ramp_colors, accents=palette)
            if len(ramps) >= max(4, len(palette) // 2):
                used_soft_ramp = True
                palette = ramps
                palette_cap = max(palette_cap, ramp_colors)
        # When the scene fill stays in the output, pin the exact detected
        # background colour so walls/skies cannot collapse to near-white.
        if (
            palette
            and not cel_flats
            and not base.remove_background
            and metrics.background_rgb is not None
            and metrics.background_confidence >= 0.45
        ):
            from vectorizer.domain.settings import normalize_hex
            from vectorizer.raster.color import rgb_to_hex

            bg_hex = normalize_hex(rgb_to_hex(metrics.background_rgb))
            if bg_hex not in palette:
                palette = (bg_hex, *palette)[:palette_cap]
            else:
                # Move it to the front so underlays / paint order prefer it.
                palette = (bg_hex, *[c for c in palette if c != bg_hex])
        # Keep a dedicated dark ink slot for cel outlines when present.
        if (
            palette
            and ink_heavy
            and kind in {ContentKind.ILLUSTRATION, ContentKind.FLAT_LOGO}
        ):
            palette = _ensure_dark_ink(palette, image, max_colors=palette_cap)
        # Never keep chroma-key magenta in a preserve-transparency palette.
        if palette and metrics.has_alpha and base.preserve_transparency:
            from vectorizer.raster.color import hex_to_rgb as _hex_to_rgb

            cleaned_pal = []
            for color in palette:
                r, g, b = _hex_to_rgb(color)
                if r >= 200 and b >= 200 and g <= 80:
                    continue
                cleaned_pal.append(color)
            if cleaned_pal:
                palette = tuple(cleaned_pal)
        # Do not median-refine the whole palette here: averaging JPEG shadow
        # into orange couches turns them muddy brown. Chroma-aware snap at
        # label time is enough to keep pink walls off salmon fills.
        # Do not area-thin-prune here. Box-downsampling makes solid marks
        # (play buttons, lion orange, rooster navy) look like 1 px rims and
        # the pruner deletes them. Flat logos drop only true AA mixes.
        if (
            palette
            and treatment == EdgeTreatment.BLENDED
            and kind == ContentKind.FLAT_LOGO
            and not cel_flats
            and not used_soft_ramp
        ):
            from vectorizer.raster.palette import prune_aa_fringe

            palette = prune_aa_fringe(image, palette)
    # Keep blended contours detailed except in Fast, where compact paths take
    # priority. Balanced retains a little more smoothing than High.
    retain_blend_detail = (
        treatment == EdgeTreatment.BLENDED and quality != AutomaticQuality.FAST
    )
    contour_smoothness = base.contour_smoothness
    if retain_blend_detail:
        contour_smoothness = 0 if quality == AutomaticQuality.HIGH else 10
    base = replace(
        base,
        edge_treatment=treatment,
        palette=palette,
        contour_smoothness=contour_smoothness,
        node_budget=100 if retain_blend_detail else base.node_budget,
    )
    suggested = apply_automatic_quality(
        base, quality, photo_like=photo_like, content_kind=kind
    )
    notes = _build_notes(kind, metrics, quality, suggested, transparency)

    return ImageAnalysis(
        width=metrics.width,
        height=metrics.height,
        unique_colors=metrics.unique_colors,
        has_alpha=metrics.has_alpha,
        opaque_ratio=metrics.opaque_ratio,
        suggested=suggested,
        photo_like=photo_like,
        content_kind=kind,
        metrics=metrics,
        notes=tuple(notes),
        transparency=transparency,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _compute_metrics(image: Image.Image) -> ImageMetrics:
    rgba = image.convert("RGBA")
    width, height = rgba.size
    pixel_count = max(1, width * height)

    alpha = rgba.getchannel("A")
    extrema = alpha.getextrema()
    has_alpha = bool(extrema and extrema[0] < 255)
    hist = alpha.histogram()
    opaque_pixels = sum(hist[128:]) if len(hist) == 256 else pixel_count
    opaque_ratio = opaque_pixels / float(pixel_count)

    rgb = rgba.convert("RGB")
    unique, exact = _estimate_unique_colors(rgb)
    bg_rgb, bg_conf, border_match = _detect_background(rgba)
    edge_density = _edge_density(rgb, alpha if has_alpha else None)
    noise_score = _noise_score(rgb, unique_colors=unique)
    fill_ratio, foreground_coverage = _foreground_geometry(
        rgb,
        alpha if has_alpha else None,
        background_rgb=bg_rgb,
    )
    corner_sharpness = _corner_sharpness(rgb)
    minority_ratio = _minority_color_ratio(rgb, unique)
    flat_mass, palette_estimate = _flat_mass_and_palette(rgb, unique, exact)
    ink_outline_score = _ink_outline_score(rgb, alpha if has_alpha else None)
    slow_ramp, flat_interior_share = _tone_structure(rgb)
    binary_tone_fraction = _binary_tone_fraction(rgb)
    colors = rgb.getcolors(maxcolors=2) if exact and unique is not None and unique <= 2 else None
    two_color_has_non_binary_ink = bool(
        colors
        and any(
            max(color) - min(color) > 6
            or 24 < 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2] < 231
            for _, color in colors
        )
    )

    return ImageMetrics(
        width=width,
        height=height,
        pixel_count=pixel_count,
        unique_colors=unique,
        unique_colors_exact=exact,
        has_alpha=has_alpha,
        opaque_ratio=opaque_ratio,
        edge_density=edge_density,
        noise_score=noise_score,
        fill_ratio=fill_ratio,
        corner_sharpness=corner_sharpness,
        background_rgb=bg_rgb,
        background_confidence=bg_conf,
        border_match_ratio=border_match,
        palette_estimate=palette_estimate,
        minority_ratio=minority_ratio,
        foreground_coverage=foreground_coverage,
        flat_mass=flat_mass,
        ink_outline_score=ink_outline_score,
        slow_ramp=slow_ramp,
        flat_interior_share=flat_interior_share,
        binary_tone_fraction=binary_tone_fraction,
        two_color_has_non_binary_ink=two_color_has_non_binary_ink,
    )


def _estimate_unique_colors(rgb: Image.Image) -> tuple[int | None, bool]:
    """Return (count, exact). Exact fails gracefully on continuous-tone images."""
    colors = rgb.getcolors(maxcolors=8192)
    if colors is not None:
        return len(colors), True
    # Approximate on a downscaled copy so multi-megapixel photos stay cheap.
    probe = rgb
    w, h = probe.size
    if max(w, h) > 384:
        scale = 384 / float(max(w, h))
        probe = probe.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
    quantized = probe.quantize(
        colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    # Histogram over palette indices avoids materializing a Python set of every pixel.
    approx = sum(1 for freq in quantized.histogram() if freq > 0)
    # If we saturated the 128-slot palette, treat as "many".
    if approx >= 120:
        return None, False
    return max(approx, 64), False


def _edge_density(rgb: Image.Image, alpha: Image.Image | None) -> float:
    gray = rgb.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    if alpha is not None:
        # Ignore fully transparent regions so hollow icons are not under-estimated.
        edges = ImageChops.multiply(edges, alpha.point(lambda a: 255 if a >= 128 else 0))
    stat = ImageStat.Stat(edges)
    mean = float(stat.mean[0]) if stat.mean else 0.0
    return max(0.0, min(1.0, mean / 64.0))


def _noise_score(rgb: Image.Image, *, unique_colors: int | None) -> float:
    """High-frequency residual after a light blur. Photos/JPEG score higher.

    Limited-palette art has hard edges that look "noisy" to a blur residual;
    clamp those so pixel art and logos are not misclassified as photos.
    """
    if unique_colors is not None and unique_colors <= 24:
        return min(0.22, unique_colors / 120.0)

    gray = rgb.convert("L")
    # Downscale large images so analysis stays cheap and stable.
    w, h = gray.size
    if max(w, h) > 512:
        scale = 512 / float(max(w, h))
        gray = gray.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
    blurred = gray.filter(ImageFilter.GaussianBlur(radius=1.2))
    residual = ImageChops.difference(gray, blurred)
    stat = ImageStat.Stat(residual)
    mean = float(stat.mean[0]) if stat.mean else 0.0
    return max(0.0, min(1.0, mean / 18.0))


def _foreground_geometry(
    rgb: Image.Image,
    alpha: Image.Image | None,
    *,
    background_rgb: tuple[int, int, int] | None,
) -> tuple[float, float]:
    """Return (fill_ratio, foreground_coverage).

    `fill_ratio` is high for solid shapes and lower when foreground is mostly
    edge. `foreground_coverage` is the share of pixels that are not background.
    Thin line art has very low coverage; chunky pixel art / logos do not.
    """
    gray = rgb.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_mask = edges.point(lambda v: 255 if v > 24 else 0)
    pixel_count = max(1, gray.size[0] * gray.size[1])

    if alpha is not None:
        opaque = alpha.point(lambda a: 255 if a >= 128 else 0)
    else:
        opaque = Image.new("L", gray.size, 255)

    if background_rgb is not None:
        tr, tg, tb = background_rgb
        tol = 22
        r, g, b = rgb.split()
        near = ImageChops.multiply(
            ImageChops.multiply(
                r.point(lambda v, t=tr, o=tol: 255 if abs(v - t) <= o else 0),
                g.point(lambda v, t=tg, o=tol: 255 if abs(v - t) <= o else 0),
            ),
            b.point(lambda v, t=tb, o=tol: 255 if abs(v - t) <= o else 0),
        )
        fg = ImageChops.multiply(opaque, ImageChops.invert(near))
    else:
        fg = opaque

    fg_count = ImageStat.Stat(fg).sum[0] / 255.0
    coverage = max(0.0, min(1.0, fg_count / float(pixel_count)))
    if fg_count < 1:
        return 0.0, coverage
    fg_edges = ImageChops.multiply(fg, edge_mask)
    edge_count = ImageStat.Stat(fg_edges).sum[0] / 255.0
    fill_ratio = max(0.0, min(1.0, 1.0 - (edge_count / fg_count)))
    return fill_ratio, coverage


def _minority_color_ratio(rgb: Image.Image, unique: int | None) -> float:
    """Share of the least-used color when the palette is tiny (hole heuristic)."""
    if unique is None or unique > 4:
        return 0.0
    colors = rgb.getcolors(maxcolors=64)
    if not colors:
        return 0.0
    total = sum(count for count, _pixel in colors) or 1
    smallest = min(count for count, _pixel in colors)
    return smallest / float(total)


def _tone_structure(rgb: Image.Image) -> tuple[float, float]:
    """Return the shares of slow ramps and nearly uniform interiors.

    A topographic wash or a full-bleed blue ramp is flat inside a 5×5 window,
    so `flat_mass` treats it as solid ink and the blend tracer emits rectangles.
    Hard logos rarely drift away from edges; photos have fewer uniform interiors.
    """
    probe = _analysis_probe(rgb, max_side=256)
    hi = np.asarray(probe.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
    lo = np.asarray(probe.filter(ImageFilter.MinFilter(5)), dtype=np.int16)
    local = (hi - lo).max(axis=2)
    flat_share = float((local <= 6).mean())
    height, width = local.shape
    if height < 48 or width < 48:
        return 0.0, flat_share
    arr = np.asarray(probe, dtype=np.int16)
    shift = 40
    vertical = np.abs(arr[shift:, :, :] - arr[:-shift, :, :]).max(axis=2)
    horizontal = np.abs(arr[:, shift:, :] - arr[:, :-shift, :]).max(axis=2)
    delta = np.zeros((height, width), dtype=np.int16)
    delta[shift // 2 : shift // 2 + vertical.shape[0], : vertical.shape[1]] = np.maximum(
        delta[shift // 2 : shift // 2 + vertical.shape[0], : vertical.shape[1]],
        vertical,
    )
    delta[: horizontal.shape[0], shift // 2 : shift // 2 + horizontal.shape[1]] = np.maximum(
        delta[: horizontal.shape[0], shift // 2 : shift // 2 + horizontal.shape[1]],
        horizontal,
    )
    slow = (local <= 10) & (delta >= 18) & (delta <= 120)
    return float(slow.mean()), flat_share


def _binary_tone_fraction(rgb: Image.Image) -> float:
    probe = _analysis_probe(rgb, max_side=256)
    channels = np.asarray(probe, dtype=np.int16)
    chroma = channels.max(axis=2) - channels.min(axis=2)
    luma = (
        0.299 * channels[..., 0]
        + 0.587 * channels[..., 1]
        + 0.114 * channels[..., 2]
    )
    near_ink_or_paper = (luma <= 24.0) | (luma >= 231.0)
    return float(((chroma <= 6) & near_ink_or_paper).mean())


def _corner_sharpness(rgb: Image.Image) -> float:
    """Higher when edges are crisp (logos) vs soft (photos / heavy AA)."""
    gray = rgb.convert("L")
    w, h = gray.size
    if max(w, h) > 384:
        scale = 384 / float(max(w, h))
        gray = gray.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
    edges = gray.filter(ImageFilter.FIND_EDGES)
    # Contrast of the edge map: sharp art concentrates energy in high bins.
    hist = edges.histogram()
    total = sum(hist) or 1
    strong = sum(hist[80:]) / total
    mid = sum(hist[20:80]) / total
    if strong + mid < 1e-6:
        return 0.0
    return max(0.0, min(1.0, strong / (strong + mid + 1e-6)))


def _ink_outline_score(rgb: Image.Image, alpha: Image.Image | None = None) -> float:
    """Share of dark outline pixels abutting much brighter fills.

    Cel cartoons score high (brown/black ink between flat colours). Photographs
    with large dark regions score near zero because their dark neighbours are
    also dark. Transparent pixels (black RGB, drop shadows) are not ink.
    """
    gray = rgb.convert("L")
    w, h = gray.size
    if max(w, h) > 512:
        scale = 512 / float(max(w, h))
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        gray = gray.resize(size, Image.Resampling.BOX)
        if alpha is not None:
            alpha = alpha.resize(size, Image.Resampling.BOX)
    arr = np.asarray(gray, dtype=np.int16)
    padded = np.pad(arr, 1, mode="edge")
    neigh_max = np.maximum.reduce(
        [
            padded[:-2, 1:-1],
            padded[2:, 1:-1],
            padded[1:-1, :-2],
            padded[1:-1, 2:],
            padded[:-2, :-2],
            padded[:-2, 2:],
            padded[2:, :-2],
            padded[2:, 2:],
        ]
    )
    contrast = neigh_max - arr
    # Dark-ish ink (including brown) with a substantially brighter neighbour.
    outline = (arr <= 100) & (contrast >= 45)
    if alpha is not None:
        outline &= np.asarray(alpha, dtype=np.uint8) >= 128
    return float(outline.mean())


def _detect_background(
    rgba: Image.Image,
) -> tuple[tuple[int, int, int] | None, float, float]:
    """Consensus background from corners, with border-mode fallback for scenes.

    Living-room / cel scenes often put a floor colour in the bottom corners
    while the wall (true scene fill) dominates the top and side borders. When
    corner agreement is weak, prefer the dominant opaque border colour.
    """
    w, h = rgba.size
    if w < 4 or h < 4:
        return None, 0.0, 0.0

    patch = max(2, min(12, min(w, h) // 8))
    samples: list[tuple[int, int, int]] = []
    for x0, y0 in (
        (0, 0),
        (w - patch, 0),
        (0, h - patch),
        (w - patch, h - patch),
    ):
        crop = rgba.crop((x0, y0, x0 + patch, y0 + patch))
        pixels = (
            crop.get_flattened_data()
            if hasattr(crop, "get_flattened_data")
            else crop.getdata()
        )
        for pixel in pixels:
            r, g, b, a = pixel
            if a < 128:
                continue
            samples.append((r, g, b))

    if len(samples) < 8:
        # Mostly transparent — no opaque background to knock out.
        return None, 0.0, 0.0

    # Median of corner samples is robust to a few foreground pixels.
    rs = sorted(p[0] for p in samples)
    gs = sorted(p[1] for p in samples)
    bs = sorted(p[2] for p in samples)
    mid = len(samples) // 2
    corner_bg = (rs[mid], gs[mid], bs[mid])

    # Corner consensus: fraction of samples near the median.
    tol = 18
    near = sum(
        1
        for r, g, b in samples
        if abs(r - corner_bg[0]) <= tol
        and abs(g - corner_bg[1]) <= tol
        and abs(b - corner_bg[2]) <= tol
    )
    corner_agreement = near / float(len(samples))
    border_match = _border_match_ratio(rgba, corner_bg, tol=tol)
    confidence = 0.55 * corner_agreement + 0.45 * border_match

    if corner_agreement >= 0.72 and border_match >= 0.35:
        return corner_bg, confidence, border_match

    # Scene fallback: dominant colour along the full border ring (walls beat
    # floors that only occupy the bottom edge).
    border_bg = _dominant_border_color(rgba, tol=tol)
    if border_bg is not None:
        border_match_b = _border_match_ratio(rgba, border_bg, tol=tol)
        if border_match_b >= max(border_match, 0.28):
            # Mild confidence: enough to pin the palette / underlay, not enough
            # to auto-knock the fill out of a cel scene.
            return border_bg, min(0.82, 0.4 + 0.5 * border_match_b), border_match_b

    if corner_agreement < 0.72:
        return corner_bg, confidence * 0.5, border_match
    return corner_bg, confidence, border_match


def _dominant_border_color(
    rgba: Image.Image,
    *,
    tol: int,
) -> tuple[int, int, int] | None:
    """Mode of quantized opaque border pixels."""
    w, h = rgba.size
    step = max(1, max(w, h) // 256)
    arr = np.asarray(rgba, dtype=np.uint8)
    xs = list(range(0, w, step))
    ys = list(range(step, h - step, step))
    samples: list[np.ndarray] = [arr[0, xs], arr[h - 1, xs]]
    if ys:
        samples.append(arr[ys, 0])
        samples.append(arr[ys, w - 1])
    ring = np.concatenate(samples, axis=0)
    opaque = ring[:, 3] >= 128
    if not np.any(opaque):
        return None
    pixels = ring[opaque, :3].astype(np.int16)
    # Bucket to keep JPEG fringe from splitting one wall colour into many bins.
    buckets = (pixels // 8) * 8 + 4
    # Count unique rows.
    flat = buckets[:, 0].astype(np.int32) * 65536 + buckets[:, 1].astype(np.int32) * 256 + buckets[:, 2]
    values, counts = np.unique(flat, return_counts=True)
    key = int(values[int(np.argmax(counts))])
    return ((key >> 16) & 255, (key >> 8) & 255, key & 255)


def _border_match_ratio(
    rgba: Image.Image,
    color: tuple[int, int, int],
    *,
    tol: int,
) -> float:
    w, h = rgba.size
    tr, tg, tb = color
    # Sample the outer ring without walking every pixel on huge images.
    step = max(1, max(w, h) // 256)
    arr = np.asarray(rgba, dtype=np.uint8)
    xs = list(range(0, w, step))
    ys = list(range(step, h - step, step))
    samples: list[np.ndarray] = [
        arr[0, xs],
        arr[h - 1, xs],
    ]
    if ys:
        samples.append(arr[ys, 0])
        samples.append(arr[ys, w - 1])
    ring = np.concatenate(samples, axis=0)
    opaque = ring[:, 3] >= 128
    if not np.any(opaque):
        return 0.0
    pixels = ring[opaque, :3].astype(np.int16)
    near = (
        (np.abs(pixels[:, 0] - tr) <= tol)
        & (np.abs(pixels[:, 1] - tg) <= tol)
        & (np.abs(pixels[:, 2] - tb) <= tol)
    )
    return float(near.mean())


def _analysis_probe(rgb: Image.Image, *, max_side: int = 256) -> Image.Image:
    w, h = rgb.size
    if max(w, h) <= max_side:
        return rgb
    scale = max_side / float(max(w, h))
    return rgb.resize(
        (max(1, int(w * scale)), max(1, int(h * scale))),
        Image.Resampling.BOX,
    )


def _flat_mass_and_palette(
    rgb: Image.Image,
    unique: int | None,
    exact: bool,
) -> tuple[float, int]:
    """Return (flat_mass, effective_palette_size).

    Anti-aliased logos inflate unique-color counts into the hundreds while still
    reconstructing cleanly from a handful of solid inks. `flat_mass` is the
    share of probe pixels whose OKLab distance to a 12-color MAXCOVERAGE
    palette stays within the blend-tracer "stable" band.
    """
    from vectorizer.raster.color import nearest_oklab, srgb_u8_to_oklab

    probe = _analysis_probe(rgb, max_side=256)
    method = getattr(Image.Quantize, "MAXCOVERAGE", Image.Quantize.MEDIANCUT)
    probe_arr = np.asarray(probe, dtype=np.uint8)
    probe_lab = srgb_u8_to_oklab(probe_arr)

    def _palette_colors(count: int) -> list[tuple[int, int, int]]:
        try:
            quantized = probe.quantize(
                colors=max(2, count), method=method, dither=Image.Dither.NONE
            )
        except Exception:
            quantized = probe.quantize(
                colors=max(2, count),
                method=Image.Quantize.MEDIANCUT,
                dither=Image.Dither.NONE,
            )
        palette = quantized.getpalette() or []
        colors: list[tuple[int, int, int]] = []
        for index, freq in enumerate(quantized.histogram()):
            if freq <= 0 or index * 3 + 2 >= len(palette):
                continue
            colors.append(
                (
                    int(palette[index * 3]),
                    int(palette[index * 3 + 1]),
                    int(palette[index * 3 + 2]),
                )
            )
        return colors

    colors12 = _palette_colors(12)
    if not colors12:
        fallback = max(2, unique or 24)
        return 0.0, fallback
    index, dist = nearest_oklab(
        probe_lab, srgb_u8_to_oklab(np.asarray(colors12, dtype=np.uint8))
    )
    flat_mass = float((dist <= 0.0025).mean())
    assigned = np.asarray(colors12, dtype=np.int16)[index]
    mean12 = float(np.abs(probe_arr.astype(np.int16) - assigned).mean())

    # Tiny exact palettes are trusted directly (pixel art, binary marks).
    if exact and unique is not None and unique <= 32 and flat_mass >= 0.98:
        return flat_mass, max(2, unique)

    candidates = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48)
    best = candidates[-1]
    for n in candidates:
        colors = _palette_colors(n)
        if not colors:
            continue
        _idx, _dist = nearest_oklab(
            probe_lab, srgb_u8_to_oklab(np.asarray(colors, dtype=np.uint8))
        )
        restored = np.asarray(colors, dtype=np.int16)[_idx]
        mean = float(np.abs(probe_arr.astype(np.int16) - restored).mean())
        best = n
        # Prefer the smallest palette that still reconstructs the solids; AA
        # fringe keeps mean error a bit above zero even on perfect logos.
        if mean <= 10.0 or (flat_mass >= 0.92 and mean <= max(12.0, mean12 + 1.0)):
            break
    if unique is None and flat_mass < 0.75:
        return flat_mass, max(best, 24)
    if unique is not None and unique <= best:
        return flat_mass, max(2, unique)
    return flat_mass, max(2, best)


# ---------------------------------------------------------------------------
# Classification + settings
# ---------------------------------------------------------------------------


def _edge_for_kind(kind: ContentKind, m: ImageMetrics) -> EdgeTreatment:
    """Blended artwork keeps anti-alias coverage. Hard edges and photos do not."""
    if kind == ContentKind.PIXEL_ART:
        return EdgeTreatment.HARD
    if kind in {ContentKind.PHOTO, ContentKind.GRADIENT}:
        return EdgeTreatment.PHOTO
    if kind == ContentKind.BINARY_MARK and m.corner_sharpness >= 0.45:
        return EdgeTreatment.HARD
    # 0.55 left crisp line drawings on the blend path, which turned strokes
    # into stacked compound fills. Hard snap once corners are merely decent.
    if kind == ContentKind.LINE_ART and m.corner_sharpness >= 0.38:
        return EdgeTreatment.HARD
    # Flat, sharp poster art: hard VTracer snap beats soft blend iso on RMSE
    # for saturated regions, isoluminant panels, and discrete overlaps.
    # Soft AA logos with a tiny solid palette still hard-snap (RMSE≪blend);
    # only leave blend when the solid palette is richer / less poster-like.
    clean_flat = (
        (m.unique_colors is not None and m.unique_colors <= 48)
        or (
            m.unique_colors is None
            and m.noise_score < 0.15
            and m.palette_estimate <= 20
        )
        or (
            m.flat_mass >= 0.88
            and m.palette_estimate <= 8
            and m.corner_sharpness >= 0.55
        )
    )
    if (
        kind in {ContentKind.ILLUSTRATION, ContentKind.FLAT_LOGO}
        and m.flat_mass >= 0.72
        and m.corner_sharpness >= 0.42
        and clean_flat
        and not (m.has_alpha and m.opaque_ratio < 0.92)
        # Ink-outlined multi-colour cels stay on blend/photo; near-binary
        # posters (≤2 solid inks) may hard-snap even with a light ink score.
        # Soft AI flats (uniq unknown, mid ink fringe) also hard-snap — cel
        # JPEGs report a high unique-colour count and stay out.
        and (
            m.ink_outline_score < 0.008
            or (m.palette_estimate <= 2 and m.flat_mass >= 0.88)
            or (
                m.unique_colors is None
                and m.flat_mass >= 0.85
                and m.corner_sharpness >= 0.65
                and m.ink_outline_score < 0.012
                and m.palette_estimate <= 12
                and m.noise_score < 0.20
            )
        )
    ):
        return EdgeTreatment.HARD
    # Dense patterns / stipple: posterize via VTracer instead of cel-boundary
    # ink stacking (algo_improve Cursor/09 — photo_tc16 beat cel_boundary).
    if kind == ContentKind.ILLUSTRATION and _dense_ink_pattern(m):
        return EdgeTreatment.PHOTO
    # Busy megapixel cel/JPEG (flat_mass often 0.6–0.8, rich palette) → VTracer.
    # Simple flat cartoons (flat_mass≈0.99, tiny palette) stay on blend.
    # Transparent badges stay blended — VTracer has no alpha channel.
    if (
        kind == ContentKind.ILLUSTRATION
        and m.ink_outline_score >= 0.008
        and (m.width * m.height) >= 180_000
        and (m.flat_mass < 0.85 or m.palette_estimate >= 12)
        and not (m.has_alpha and m.opaque_ratio < 0.92)
    ):
        return EdgeTreatment.PHOTO
    if kind == ContentKind.ILLUSTRATION and _exact_flat(m):
        return EdgeTreatment.HARD
    if kind == ContentKind.ILLUSTRATION and _rich_soft_flat(m):
        return EdgeTreatment.PHOTO
    # Logos / smaller illustrations keep the blend iso-contour path.
    return EdgeTreatment.BLENDED


def _dense_ink_pattern(m: ImageMetrics) -> bool:
    return (
        m.edge_density >= 0.45
        and m.ink_outline_score >= 0.05
        and not (m.has_alpha and m.opaque_ratio < 0.92)
    )


def _exact_flat(m: ImageMetrics) -> bool:
    """A handful of exact solids with no AA ramp (similar-hue panels).

    The blend palette merged near-identical hues (algo_improve 03); a hard
    trace keeps every solid exactly.
    """
    return (
        m.unique_colors is not None
        and m.unique_colors <= 24
        and m.flat_mass >= 0.9
        and m.ink_outline_score < 0.008
        and not (m.has_alpha and m.opaque_ratio < 0.92)
    )


def _rich_soft_flat(m: ImageMetrics) -> bool:
    """Un-inked flat scenes with more solids than the 16-ink blend palette.

    Landscapes and swatch boards lost whole tiles/rings to palette merges on
    the blend path (algo_improve 08, (6)); posterizing keeps each solid.
    """
    return (
        m.ink_outline_score < 0.008
        and m.palette_estimate >= 20
        and m.flat_mass >= 0.45
        and m.edge_density < 0.30
        and not (m.has_alpha and m.opaque_ratio < 0.92)
    )


def _fold_background_into(
    palette: tuple[str, ...],
    metrics: ImageMetrics,
    *,
    tol: int = 10,
) -> tuple[str, ...]:
    """Put the scene-background ink first without adding a near-twin.

    The detected background is a bucket centre (#fcccd4); the flat palette
    already holds the true wall median (#ffcbd5). Inserting both splits one
    wall into two interleaved fills, so prefer the palette's own colour.
    """
    from vectorizer.domain.settings import normalize_hex
    from vectorizer.raster.color import hex_to_rgb, rgb_to_hex

    if metrics.background_rgb is None or metrics.background_confidence < 0.45:
        return palette
    bg = metrics.background_rgb
    for i, color in enumerate(palette):
        r, g, b = hex_to_rgb(color)
        if max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) <= tol:
            return (color, *palette[:i], *palette[i + 1 :])
    return (normalize_hex(rgb_to_hex(bg)), *palette)


def _near_black_opaque_share(image: Image.Image, *, luma_max: float = 45.0) -> float:
    """Share of opaque pixels that are near-black (real ink / dark fills)."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.int16)
    opaque = rgba[..., 3] >= 128
    total = int(opaque.sum())
    if total < 16:
        return 0.0
    luma = (
        0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]
    )
    return float(((luma <= luma_max) & opaque).sum()) / float(total)


def _ensure_dark_ink(
    palette: tuple[str, ...],
    image: Image.Image,
    *,
    max_colors: int = 24,
) -> tuple[str, ...]:
    """Guarantee a near-black ink slot for cel outlines.

    JPEG cel art often browns true black strokes. Sampling the *median* outline
    pixel yields muddy brown (#724241) that then eats orange couches. Use the
    darkest outline percentile instead, and never accept an ink lighter than
    luma 45. The palette is always cleaned of stroke impostors, even when a
    near-black ink is already present.
    """
    from vectorizer.raster.color import hex_to_rgb

    def _luma(hex_color: str) -> float:
        r, g, b = hex_to_rgb(hex_color)
        return 0.299 * r + 0.587 * g + 0.114 * b

    existing = [c for c in palette if _luma(c) <= 45]
    if existing:
        ink = min(existing, key=_luma)
    else:
        # Dropbox-style logos have dark-blue AA fringe but no real black ink.
        # `_sample_dark_ink` falls back to synthetic #1a0a00 and paints false
        # black rings — only invent a slot when the raster actually has mass.
        if _near_black_opaque_share(image) < 0.004:
            return palette
        ink = _sample_dark_ink(image)
    # Drop muddy-brown stroke impostors: JPEG outline pixels otherwise snap to
    # them and break the black line work. High-chroma oranges (couch shadows
    # like #b35427, sat > 110), dark hues (purple shelf, teal floor shadow) and
    # neutral greys (metal hoops, tyres) are real fills and stay.
    cleaned: list[str] = []
    ink_luma = _luma(ink)
    for color in palette:
        if color == ink:
            continue
        r, g, b = hex_to_rgb(color)
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        sat = max(r, g, b) - min(r, g, b)
        if luma <= 45 and sat <= 48:
            # Charcoal fields (heraldic halves, dark panels) are fills, not
            # stroke fringe: keep them when they own a large flat interior.
            if luma - ink_luma >= 22 and _flat_fill_share(image, (r, g, b)) >= 0.02:
                cleaned.append(color)
            continue
        brown = r >= g - 2 and g >= b - 2 and r - b >= 24
        if 40 < luma <= 130 and sat <= 85 and brown:
            continue
        cleaned.append(color)
    palette = tuple(cleaned) if cleaned else palette
    if len(palette) < max_colors:
        return palette + (ink,)
    if len(palette) <= 1:
        return (ink,)
    replace_at = max(range(1, len(palette)), key=lambda i: _luma(palette[i]))
    return tuple(ink if i == replace_at else c for i, c in enumerate(palette))


def _flats_cover_cutout(image: Image.Image, flats: tuple[str, ...]) -> bool:
    """True when nearly every locally flat opaque pixel sits on one of `flats`.

    Gradient app icons also have flat-looking 5×5 patches, but those drift off
    any small solid palette — they must keep the richer posterize budget.
    """
    from vectorizer.raster.color import hex_to_rgb, nearest_oklab, srgb_u8_to_oklab

    if not flats or len(flats) > 12:
        return False
    rgba = image.convert("RGBA")
    w, h = rgba.size
    if max(w, h) > 512:
        scale = 512 / float(max(w, h))
        rgba = rgba.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BOX
        )
    arr = np.asarray(rgba, dtype=np.uint8)
    rgb_img = Image.fromarray(np.ascontiguousarray(arr[..., :3]), "RGB")
    hi = np.asarray(rgb_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
    lo = np.asarray(rgb_img.filter(ImageFilter.MinFilter(5)), dtype=np.int16)
    flat = ((hi - lo).max(axis=2) <= 16) & (arr[..., 3] >= 250)
    if int(flat.sum()) < 256:
        return False
    pal_lab = srgb_u8_to_oklab(np.asarray([hex_to_rgb(c) for c in flats], dtype=np.uint8))
    _index, dist = nearest_oklab(srgb_u8_to_oklab(arr[..., :3]), pal_lab)
    return float((dist[flat] <= 0.0012).mean()) >= 0.97


def _flat_fill_share(image: Image.Image, rgb: tuple[int, int, int], *, tol: int = 10) -> float:
    """Share of opaque probe pixels that are `rgb` inside a flat 5×5 patch."""
    rgba = image.convert("RGBA")
    w, h = rgba.size
    if max(w, h) > 256:
        scale = 256 / float(max(w, h))
        rgba = rgba.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.NEAREST
        )
    arr = np.asarray(rgba, dtype=np.int16)
    opaque = arr[..., 3] >= 128
    if not np.any(opaque):
        return 0.0
    rgb_img = rgba.convert("RGB")
    hi = np.asarray(rgb_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
    lo = np.asarray(rgb_img.filter(ImageFilter.MinFilter(5)), dtype=np.int16)
    flat = (hi - lo).max(axis=2) <= 12
    near = (np.abs(arr[..., :3] - np.asarray(rgb, dtype=np.int16)).max(axis=2) <= tol)
    return float((near & flat & opaque).sum()) / float(opaque.sum())


def _sample_dark_ink(image: Image.Image) -> str:
    """Darkest-quartile outline colour, forced to cel black when too light."""
    from vectorizer.domain.settings import normalize_hex
    from vectorizer.raster.color import rgb_to_hex

    probe = _analysis_probe(image.convert("RGB"), max_side=256)
    arr = np.asarray(probe, dtype=np.int16)
    gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(
        np.float32
    )
    padded = np.pad(gray, 1, mode="edge")
    neigh_max = np.maximum.reduce(
        [
            padded[:-2, 1:-1],
            padded[2:, 1:-1],
            padded[1:-1, :-2],
            padded[1:-1, 2:],
        ]
    )
    # Prefer true stroke pixels: dark + high local contrast.
    outline = (gray <= 70.0) & ((neigh_max - gray) >= 45.0)
    if np.count_nonzero(outline) < 16:
        # Fall back to globally darkest opaque pixels.
        thr = float(np.percentile(gray, 1.0))
        outline = gray <= thr
    fallback = normalize_hex("#1a0a00")
    if not np.any(outline):
        return fallback
    dark = arr[outline]
    # Darkest quartile of outline samples — not the brown JPEG fringe median.
    lumas = (0.299 * dark[:, 0] + 0.587 * dark[:, 1] + 0.114 * dark[:, 2]).astype(
        np.float32
    )
    keep = lumas <= float(np.percentile(lumas, 25.0))
    sample = dark[keep] if np.any(keep) else dark
    median = np.median(sample, axis=0)
    r, g, b = (int(median[0]), int(median[1]), int(median[2]))
    if 0.299 * r + 0.587 * g + 0.114 * b > 45:
        return fallback
    return normalize_hex(rgb_to_hex((r, g, b)))


def _classify(m: ImageMetrics) -> ContentKind:
    min_side = min(m.width, m.height)
    unique = m.unique_colors
    # Effective ink count: prefer the reconstruction palette when anti-aliasing
    # or JPEG fringe inflates the raw unique-color tally.
    effective = m.palette_estimate
    if unique is not None:
        effective = min(effective, unique) if unique <= 48 else effective

    if unique is not None and unique <= 2:
        return ContentKind.BINARY_MARK

    # Anti-aliased monochrome marks can have thousands of exact edge colours.
    # A tiny solid palette and mostly neutral black/white tones still call for
    # binary tracing, rather than treating those edge shades as separate inks.
    if (
        not m.has_alpha
        and m.binary_tone_fraction >= 0.70
        and m.palette_estimate <= 4
        and m.corner_sharpness >= 0.55
        and m.noise_score < 0.45
    ):
        return ContentKind.BINARY_MARK

    # Thin strokes before pixel-art. Anti-aliasing pushes unique colors well
    # past 16; that gate turned line drawings into blended compound paths.
    limited_line = (unique is not None and unique <= 48) or (
        m.palette_estimate <= 8
        and m.flat_mass >= 0.80
        and (unique is None or unique <= 400)
    )
    thin_strokes = m.foreground_coverage < 0.20 or (
        m.fill_ratio < 0.58 and m.edge_density > 0.16
    )
    if (
        limited_line
        and m.noise_score < 0.40
        and m.edge_density > 0.12
        and thin_strokes
        # Binary-ish strokes on a full white field report fill_ratio≈1.0;
        # still treat them as line art when foreground coverage is tiny.
        and (m.fill_ratio < 0.75 or m.foreground_coverage < 0.08)
        and m.foreground_coverage < 0.45
        and (m.ink_outline_score < 0.04 or m.foreground_coverage < 0.08)
    ):
        return ContentKind.LINE_ART

    if (
        unique is not None
        and unique <= 16
        and min_side <= 128
        and m.corner_sharpness > 0.45
        and m.noise_score < 0.35
        and m.foreground_coverage >= 0.14
    ):
        return ContentKind.PIXEL_ART

    # Smooth ramps look "flat" to a 12-color probe (high flat_mass) and were
    # traced as stacked rectangles. A local neighbourhood stays flat while the
    # colour still drifts across the frame — that is a gradient, not a logo.
    # Alpha cutouts (map badges, OpenCPN-style marks) keep sharp glyphs that
    # GradientTracer shreds — those stay on the logo/blend + soft_ramp path.
    #
    # Discrete multi-panel flats (isoluminant charts, flat landscapes, soft
    # overlaps) also raise slow_ramp because colours change across ~40 px, but
    # GradientTracer then collapses them. Require a soft, mid flat_mass field —
    # high flat_mass + decent corners is illustration, not a mesh gradient.
    alpha_cutout_mark = bool(
        m.has_alpha and 0.50 <= m.opaque_ratio < 0.95
    )
    if (
        m.slow_ramp >= 0.12
        and m.flat_mass < 0.55
        and effective >= 8
        # Busy marks on a ramp (white waves, ink, high edge density) are not
        # a single gradient field — GradientTracer drops the mark.
        and m.noise_score < 0.22
        and m.corner_sharpness < 0.48
        and m.ink_outline_score < 0.008
        and m.edge_density < 0.14
        and m.fill_ratio >= 0.70
        and not alpha_cutout_mark
        # Limited unique colours with mid flat_mass are multi-region posters
        # (landscapes, panels), not a single continuous wash.
        and not (
            m.flat_mass >= 0.40
            and m.corner_sharpness >= 0.40
            and unique is not None
            and unique <= 128
        )
    ):
        return ContentKind.GRADIENT

    # Cel / cartoon with ink outlines — check before flat-logo so large scenes
    # with pink walls do not get the aggressive logo speckle recipe.
    # Rich cel JPEGs can defeat the 12-colour probe even if their fills are
    # uniform. Conversely, lettering and shadows in a photo can look like ink
    # edges without the flat interiors that support a cel classification.
    ink_on_texture = (
        not m.has_alpha
        and (unique is None or unique > 256)
        and m.flat_interior_share < 0.25
        and not _dense_ink_pattern(m)
    )
    strong_ink = m.ink_outline_score >= 0.012 and not ink_on_texture
    # Near-black canvas + sparse opaque mark is a logo/icon, not a cel scene.
    logo_matte = (
        m.background_rgb is not None
        and max(m.background_rgb) <= 40
        and m.background_confidence >= 0.7
        and m.opaque_ratio >= 0.85
    )
    cel_like = (
        not logo_matte
        and not ink_on_texture
        and m.ink_outline_score >= 0.008
        and m.corner_sharpness >= 0.40
        and m.fill_ratio >= 0.40
        and m.noise_score < 0.60
        and (m.flat_mass >= 0.40 or strong_ink)
    )

    # Smooth gradients: many unique colours but a tiny reconstruction palette
    # and near-zero noise. Must beat the flat-logo `flat_mass≥0.95` clause,
    # which otherwise posterizes ramps into a handful of <rect>s.
    if (
        (unique is None or unique > 48)
        and m.noise_score < 0.28
        and m.corner_sharpness < 0.35
        and m.edge_density < 0.35
        and not cel_like
    ):
        return ContentKind.GRADIENT

    # Flat logos: either a hard limited palette, or a small solid palette with
    # anti-aliased / JPEG fringe that looks like "many colors". Large multi-
    # colour scenes with ink outlines are illustrations, not logos.
    # True gradients are caught earlier (low corner_sharpness); AA logos often
    # report unique=None from fringe but keep high corners + flat_mass.
    if (
        not cel_like
        and m.corner_sharpness >= 0.35
        and m.noise_score < 0.45
        and m.fill_ratio >= 0.35
        and (
            logo_matte
            or (unique is not None and unique <= 32 and m.pixel_count <= 250_000)
            or (m.flat_mass >= 0.90 and effective <= 8 and m.pixel_count <= 500_000)
            or (m.flat_mass >= 0.95 and effective <= 8)
        )
    ):
        return ContentKind.FLAT_LOGO

    # Glossy app icons (propellers, sheens) are not photographs. A mid flat_mass
    # and low ink means soft_ramp should posterize the gradients, not VTracer.
    # Continuous-tone photo probes (thousands of unique colours) must not land
    # here — they share mid flat_mass after a 12-colour probe.
    if (
        not cel_like
        and 0.55 <= m.flat_mass < 0.90
        and m.ink_outline_score < 0.008
        and m.corner_sharpness >= 0.45
        and m.noise_score < 0.30
        and m.fill_ratio >= 0.70
        and m.pixel_count <= 500_000
        and effective <= 24
        and (unique is None or unique <= 512)
    ):
        return ContentKind.FLAT_LOGO

    # Transparent cutout badges/crests with a limited solid palette are logos,
    # not megapixel cel scenes — keep them on the blend/logo recipe so alpha
    # stays empty and thin ink rings are not VTracer-posterized.
    # Require real flat mass: soft photographic cutouts (flat_mass~0.3) used to
    # land here with effective=32 and explode into fringe rings.
    if (
        m.has_alpha
        and 0.55 <= m.opaque_ratio <= 0.92
        and effective <= 14
        and m.flat_mass >= 0.55
        and m.corner_sharpness >= 0.40
        and m.noise_score < 0.45
        and m.fill_ratio >= 0.40
    ):
        return ContentKind.FLAT_LOGO

    # Cel / cartoon / poster art: flat fills + dark ink outlines beat the
    # unique-color explosion from JPEG/AA fringe. Do not use mid flat_mass
    # alone — photographic probes often land around 0.6–0.7.
    # Continuous-tone photos can look "flat" after aggressive quantization;
    # require ink / limited unique colours before trusting mid flat_mass.
    # Exception: uniq=None with a small reconstruction palette + high flat
    # mass is discrete poster art (AI flats, isoluminant panels), not a photo.
    discrete_flat = (
        m.flat_mass >= 0.75
        and effective <= 24
        and m.corner_sharpness >= 0.40
        and m.noise_score < 0.35
    )
    continuous_tone = (unique is None or unique > 256) and not discrete_flat
    if (
        m.noise_score < 0.60
        and m.corner_sharpness >= 0.25
        and (
            cel_like
            or discrete_flat
            or (
                strong_ink
                and m.fill_ratio >= 0.55
                and m.corner_sharpness >= 0.35
            )
            or (unique is not None and unique <= 96)
            or (m.flat_mass >= 0.82 and effective <= 48 and not continuous_tone)
            or (
                m.flat_mass >= 0.70
                and m.fill_ratio >= 0.45
                and m.corner_sharpness >= 0.35
                and effective <= 64
                and not continuous_tone
            )
            # Soft flat landscapes / organic poster art: mid flat_mass, low ink,
            # limited palette — prefer illustration over GradientTracer/photo.
            or (
                0.35 <= m.flat_mass < 0.75
                and effective <= 48
                and m.ink_outline_score < 0.015
                and m.corner_sharpness >= 0.35
                and m.noise_score < 0.25
                and m.fill_ratio >= 0.55
                and (unique is None or unique <= 512)
            )
        )
    ):
        return ContentKind.ILLUSTRATION

    # Continuous tone leftover (early gradient gate already caught clean ramps).
    # Only soft, low-flat fields stay on GradientTracer; stepped ramps and
    # multi-region flats posterize more faithfully through the photo path.
    if (
        m.noise_score < 0.28
        and m.corner_sharpness < 0.3
        and m.edge_density < 0.35
        and m.flat_mass < 0.45
    ):
        return ContentKind.GRADIENT
    return ContentKind.PHOTO


def _prune_fringe_palette(
    image: Image.Image,
    palette: tuple[str, ...],
    *,
    preserve_dark_ink: bool = False,
    flat_mass: float = 0.0,
    min_share: float = 0.0025,
    max_thin: float = 0.92,
) -> tuple[str, ...]:
    """Drop palette slots that only cover AA fringe or near-empty snaps.

    Soft iso-contours paint every kept colour. Ghost greys/yellows that win
    only along 1-px rims become hundreds of micro-subpaths; remove them here
    before blend tracing.

    Hard nearest-colour under-counts soft AA logo inks (they lose to the paper
    colour). On high flat_mass logos only drop *empty* slots; never thin-prune.
    """
    from vectorizer.raster.color import hex_to_rgb, nearest_oklab, srgb_u8_to_oklab

    if len(palette) <= 2:
        return palette
    rgba = np.asarray(image.convert("RGBA"))
    rgb = rgba[..., :3]
    alpha = rgba[..., 3] >= 8
    opaque = int(alpha.sum())
    if opaque < 16:
        return palette
    labs = srgb_u8_to_oklab(
        np.asarray([hex_to_rgb(c) for c in palette], dtype=np.uint8)
    )
    # Downsample large rasters — pruning only needs area/thin ratios.
    h, w = rgb.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / float(max(h, w))
        small = image.convert("RGBA").resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.BOX,
        )
        arr = np.asarray(small)
        rgb = arr[..., :3]
        alpha = arr[..., 3] >= 8
        opaque = int(alpha.sum())
        if opaque < 16:
            return palette
    idx, _ = nearest_oklab(rgb, labs)
    idx = np.where(alpha, idx, -1)
    # Clean AA logos: only remove colours that win zero opaque pixels.
    conservative = flat_mass >= 0.88
    keep: list[str] = []
    for i, color in enumerate(palette):
        mask = idx == i
        area = int(mask.sum())
        share = area / float(opaque)
        if area <= 0:
            if preserve_dark_ink:
                r, g, b = hex_to_rgb(color)
                if 0.299 * r + 0.587 * g + 0.114 * b <= 42:
                    keep.append(color)
            continue
        if conservative:
            keep.append(color)
            continue
        if share < min_share:
            if preserve_dark_ink:
                r, g, b = hex_to_rgb(color)
                if 0.299 * r + 0.587 * g + 0.114 * b <= 42:
                    keep.append(color)
            continue
        # Opening residual: pixels with no same-label 3×3 core.
        pad = np.pad(mask, 1, constant_values=False)
        core = (
            pad[1:-1, 1:-1]
            & pad[:-2, 1:-1]
            & pad[2:, 1:-1]
            & pad[1:-1, :-2]
            & pad[1:-1, 2:]
        )
        thin_ratio = float((mask & ~core).sum()) / float(area)
        if thin_ratio >= max_thin and share < 0.04:
            if preserve_dark_ink:
                r, g, b = hex_to_rgb(color)
                if 0.299 * r + 0.587 * g + 0.114 * b <= 42:
                    keep.append(color)
            continue
        keep.append(color)
    if len(keep) < 2:
        # Fall back to the largest areas so tracing still has contrast.
        areas = [(int((idx == i).sum()), palette[i]) for i in range(len(palette))]
        areas.sort(reverse=True)
        keep = [c for _, c in areas[: max(2, min(4, len(palette)))]]
    return tuple(keep)


def _settings_for_kind(kind: ContentKind, m: ImageMetrics) -> TraceSettings:
    """Balanced recipe for `kind`.

    Fast / High do not rebuild this. `apply_automatic_quality` refines it:
    blended and hard artwork step the noise floor around ~1 px / ~2 px / wider,
    and photographs change the shape budget (colors, speckle, layer difference).
    """
    area_scale = _speckle_scale(m.pixel_count)
    bg = m.background_rgb or (255, 255, 255)
    remove_bg = _should_remove_background(kind, m)
    # Median smoothing only for genuinely grainy photos. Line sheets, dot
    # grids and pattern boards also score as "noisy", and a 3×3 median erases
    # their 1–2 px strokes (algo_improve: (2) 9.5→1.7, da328 23→7 RMSE).
    smooth = (
        m.noise_score >= 0.48
        and m.edge_density < 0.30
        and m.ink_outline_score < 0.05
        and kind in {ContentKind.PHOTO, ContentKind.GRADIENT, ContentKind.ILLUSTRATION}
    )

    if kind == ContentKind.BINARY_MARK:
        mode = PathFitMode.POLYGON if min(m.width, m.height) <= 256 else PathFitMode.SPLINE
        # Two distinct colors are not necessarily black and white. Binary
        # VTracer also treats transparent pixels as ink rather than an alpha mask.
        dark_background = (
            m.background_rgb is not None
            and max(m.background_rgb) < 128
            and m.background_confidence >= 0.78
            and m.border_match_ratio >= 0.55
        )
        use_color = m.has_alpha or m.two_color_has_non_binary_ink or dark_background
        # Nested holes / rings: both ink and paper occupy meaningful area.
        # Also honor true alpha silhouettes that are not full-bleed.
        hierarchical = (
            HierarchyMode.CUTOUT
            if (
                (0.08 <= m.minority_ratio <= 0.45 and m.fill_ratio > 0.2)
                or (m.has_alpha and 0.12 <= m.opaque_ratio <= 0.88 and m.fill_ratio > 0.25)
            )
            else HierarchyMode.STACKED
        )
        return TraceSettings(
            workflow=WorkflowMode.AUTOMATIC,
            colormode=ColorMode.COLOR if use_color else ColorMode.BINARY,
            hierarchical=hierarchical,
            mode=mode,
            # Exactly two colours means no AA/JPEG specks to filter; a floor
            # only deletes real dots and hatching (algo_improve 01: 24→0 RMSE).
            filter_speckle=(
                1
                if (m.unique_colors is not None and m.unique_colors <= 2)
                else max(
                    0,
                    int(2 * area_scale)
                    if min(m.width, m.height) < 128
                    else int(4 * area_scale),
                )
            ),
            color_precision=8 if use_color else 6,
            layer_difference=16,
            corner_threshold=50 if m.corner_sharpness > 0.5 else 60,
            length_threshold=3.8,
            max_iterations=10,
            splice_threshold=40,
            path_precision=3,
            preserve_transparency=m.has_alpha,
            remove_background=remove_bg,
            background_r=bg[0],
            background_g=bg[1],
            background_b=bg[2],
            background_tolerance=_bg_tolerance(m, binary=True),
            target_colors=0,
            smooth_noise=False,
        ).validated()

    if kind == ContentKind.PIXEL_ART:
        return TraceSettings(
            workflow=WorkflowMode.AUTOMATIC,
            colormode=ColorMode.COLOR,
            hierarchical=HierarchyMode.STACKED,
            mode=PathFitMode.PIXEL,
            filter_speckle=0 if m.noise_score < 0.25 else 1,
            color_precision=8,
            layer_difference=8,
            corner_threshold=30,
            length_threshold=3.5,
            max_iterations=8,
            splice_threshold=30,
            path_precision=2,
            preserve_transparency=m.has_alpha,
            remove_background=remove_bg and not m.has_alpha,
            background_r=bg[0],
            background_g=bg[1],
            background_b=bg[2],
            background_tolerance=_bg_tolerance(m),
            target_colors=0 if (m.unique_colors or 0) <= 16 else min(32, m.palette_estimate),
            smooth_noise=False,
        ).validated()

    if kind == ContentKind.LINE_ART:
        return TraceSettings(
            workflow=WorkflowMode.AUTOMATIC,
            colormode=ColorMode.BINARY if (m.unique_colors or 99) <= 4 else ColorMode.COLOR,
            hierarchical=HierarchyMode.STACKED,
            mode=PathFitMode.SPLINE,
            filter_speckle=max(0, int(1 * area_scale)),
            color_precision=7,
            layer_difference=10,
            corner_threshold=45,
            length_threshold=3.6,
            max_iterations=12,
            splice_threshold=35,
            path_precision=4,
            preserve_transparency=m.has_alpha,
            remove_background=remove_bg,
            background_r=bg[0],
            background_g=bg[1],
            background_b=bg[2],
            background_tolerance=_bg_tolerance(m),
            target_colors=0,
            smooth_noise=False,
        ).validated()

    if kind == ContentKind.FLAT_LOGO:
        hierarchical = (
            HierarchyMode.CUTOUT
            if m.border_match_ratio > 0.55 and 0.15 <= m.opaque_ratio <= 0.9
            else HierarchyMode.STACKED
        )
        palette = m.palette_estimate
        unique = m.unique_colors or palette
        # Soft anti-aliased logos (many near-bg fringe colors): knocking out the
        # background tends to leave a halo of junk paths on the VTracer path.
        # The blend tracer handles paper via empty labels, so allow knock-out
        # when the effective solid palette is still small.
        logo_remove_bg = remove_bg and (unique <= 8 or (m.flat_mass >= 0.9 and palette <= 8))
        # Alpha cutout badges: keep corner low so letterforms and heraldic
        # points stay sharp; target_colors must stay 0 so hard_cel engages.
        alpha_cutout = bool(m.has_alpha and m.opaque_ratio < 0.95)
        target = 0
        if (not alpha_cutout) and (palette > 24 or m.noise_score > 0.3):
            target = min(32, max(8, palette))
        logo_corner = (
            32
            if alpha_cutout
            else (40 if m.corner_sharpness > 0.5 else 55)
        )
        logo_speckle = (
            0
            if alpha_cutout or (m.ink_outline_score is not None and m.ink_outline_score >= 0.12)
            else max(0, int(2 * area_scale))
        )
        return TraceSettings(
            workflow=WorkflowMode.AUTOMATIC,
            colormode=ColorMode.COLOR,
            hierarchical=hierarchical,
            mode=PathFitMode.SPLINE,
            # Speckle filter eats thin AA fringes and small accents; keep mild.
            filter_speckle=logo_speckle,
            color_precision=7 if palette <= 16 else 6,
            layer_difference=10 if palette <= 16 else 14,
            corner_threshold=logo_corner,
            length_threshold=3.7,
            max_iterations=12,
            splice_threshold=40,
            path_precision=4,
            preserve_transparency=m.has_alpha and m.opaque_ratio < 0.98,
            remove_background=logo_remove_bg,
            background_r=bg[0],
            background_g=bg[1],
            background_b=bg[2],
            background_tolerance=_bg_tolerance(m),
            target_colors=target,
            smooth_noise=False,
        ).validated()

    if kind == ContentKind.ILLUSTRATION:
        # Cel-shaded scenes often match wall/sky to the corner colour — never
        # auto-knock those out; the user can still enable removal manually.
        # Full-bleed borders (border_match≈1) are scene fills, not paper —
        # knocking them out doubled RMSE on algo_improve (10).
        illustration_remove = (
            remove_bg
            and m.background_confidence >= 0.88
            and 0.7 <= m.border_match_ratio < 0.95
            and m.foreground_coverage >= 0.5
        )
        # Keep thin ink outlines; the constrained palette already limits colours
        # so an extra target_colors pass would only blur and merge fills.
        ink_heavy = m.ink_outline_score >= 0.008
        # Prefer smooth, faithful fills over ultra-tight "keen" geometry that
        # turned cel couches muddy and edges crunchy at megapixel sizes.
        # Only low-flat scenes still use VTracer. Flat cel stays on blend, and
        # hard_cel requires corner_threshold <= 45 — 48 disabled it and the
        # outlines fell apart.
        # Match _edge_for_kind: only the VTracer route uses the loose corner
        # and the high speckle floor. Alpha cutouts stay on blend even when
        # flat_mass is low, and hard_cel needs corner_threshold <= 45.
        routed_photo = (
            ink_heavy
            and (m.width * m.height) >= 180_000
            and (m.flat_mass < 0.85 or m.palette_estimate >= 12)
            and not (m.has_alpha and m.opaque_ratio < 0.92)
        )
        # Hard snap for clean flat poster panels (algo_improve hard_celish).
        hard_flat = (
            m.flat_mass >= 0.72
            and m.corner_sharpness >= 0.42
            and not (m.has_alpha and m.opaque_ratio < 0.92)
            and (
                (m.unique_colors is not None and m.unique_colors <= 48)
                or (
                    m.unique_colors is None
                    and m.noise_score < 0.15
                    and m.palette_estimate <= 20
                )
                or (
                    m.flat_mass >= 0.88
                    and m.palette_estimate <= 8
                    and m.corner_sharpness >= 0.55
                )
            )
            and (
                m.ink_outline_score < 0.008
                or (m.palette_estimate <= 2 and m.flat_mass >= 0.88)
                or (
                    m.unique_colors is None
                    and m.flat_mass >= 0.85
                    and m.corner_sharpness >= 0.65
                    and m.ink_outline_score < 0.012
                    and m.palette_estimate <= 12
                    and m.noise_score < 0.20
                )
            )
        )
        hard_flat = hard_flat or _exact_flat(m)
        rich_flat = _rich_soft_flat(m) and not hard_flat
        # Dense pattern / texture boards: quantize + VTracer (not cel ink).
        pattern_heavy = _dense_ink_pattern(m)
        # Transparent badges/crests stay on BlendTracer soft iso
        # (preserve_transparency disables hard_cel). Corner stays low so
        # letterforms keep sharp apexes; crack-edge is what caused ghost rings.
        cutout_badge = m.has_alpha and m.opaque_ratio < 0.92
        if cutout_badge:
            corner = 32
        elif hard_flat:
            corner = 36
        elif pattern_heavy:
            corner = 55
        elif routed_photo:
            corner = 60
        elif ink_heavy:
            corner = 40
        else:
            # Slightly keener than 50: similar-hue panels and soft still shapes
            # keep cleaner abutting boundaries (algo_improve corner_30 wins).
            corner = 40
        pattern_target = (
            min(24, max(12, m.palette_estimate)) if pattern_heavy else 0
        )
        if rich_flat and not pattern_heavy:
            pattern_target = min(48, max(32, 2 * m.palette_estimate))
        return TraceSettings(
            workflow=WorkflowMode.AUTOMATIC,
            colormode=ColorMode.COLOR,
            hierarchical=HierarchyMode.STACKED,
            # Busy megapixel cels: polygon mode reconstructs stacked flats with
            # fewer wobbly splines than the default cubic fit (Simpsons RMSE↓).
            mode=(
                PathFitMode.POLYGON
                if (routed_photo and not pattern_heavy)
                else PathFitMode.SPLINE
            ),
            # Speckle is a component-area floor, not a stroke width. A continuous
            # outline stays; isolated 1 px JPEG/AA islands become micro-paths
            # and invalid arcs. Flat cel at megapixel size uses a small floor.
            # Busy photo-like cels on VTracer need a higher floor or freckles
            # become thousands of paths.
            filter_speckle=(
                2
                if pattern_heavy
                else (
                    # Noisy ink scenes: a high floor drops fine detail
                    # (algo_improve (9) speckle_0). Quiet cels keep ≥8.
                    (
                        0
                        if m.noise_score >= 0.30
                        else min(16, max(8, (m.width * m.height) // 200_000))
                    )
                    if routed_photo
                    else (
                        2
                        if hard_flat
                        else (
                            6
                            if ink_heavy and (m.width * m.height) >= 180_000
                            else (0 if ink_heavy else max(0, int(1 * area_scale)))
                        )
                    )
                )
            ),
            color_precision=6 if (routed_photo or pattern_heavy) else (8 if hard_flat else 7),
            layer_difference=(
                10
                if pattern_heavy
                else (12 if routed_photo else (8 if (ink_heavy or hard_flat) else 10))
            ),
            corner_threshold=corner,
            length_threshold=(
                4.0 if pattern_heavy else (4.5 if routed_photo else (3.5 if ink_heavy else 3.6))
            ),
            max_iterations=10 if (routed_photo or pattern_heavy) else (14 if ink_heavy else 12),
            splice_threshold=(
                45 if pattern_heavy else (48 if routed_photo else (28 if ink_heavy else 35))
            ),
            path_precision=4 if ink_heavy else 3,
            contour_smoothness=60 if pattern_heavy else (65 if routed_photo else 50),
            preserve_transparency=m.has_alpha,
            remove_background=illustration_remove,
            background_r=bg[0],
            background_g=bg[1],
            background_b=bg[2],
            background_tolerance=_bg_tolerance(m),
            # target_colors>0 skips cel_boundary and posterizes patterns.
            target_colors=pattern_target,
            smooth_noise=False,
        ).validated()

    # PHOTO / GRADIENT — posterize then spline for editable regions.
    if kind == ContentKind.GRADIENT:
        target = min(36, max(12, m.palette_estimate))
        layer_diff = 12
        # Soft still-life gradients: keep a modest floor. Speckle mostly
        # affects the VTracer fallback path when GradientTracer is skipped.
        filter_speckle = max(2, int(4 * area_scale))
        corner = 50
    else:
        # Graphic photos (sharp, low flat): tight posterize budget beats a
        # rich colour count (algo_improve photo_tc16_ld10_sp2).
        graphic_photo = (
            m.corner_sharpness >= 0.65
            and m.flat_mass < 0.35
            and m.noise_score < 0.30
        )
        # Noisy photos: a high floor erases fine texture (algo_improve
        # speckle_0 wins on grainy Perplexity samples). Quiet photos keep a
        # small floor so freckles do not explode into paths.
        if graphic_photo:
            # Match algo_improve photo_tc16: a tight posterize budget.
            target = 16 if m.palette_estimate >= 12 else max(8, m.palette_estimate)
            layer_diff = 10
            filter_speckle = max(2, int(2 * area_scale))
            corner = 55
        else:
            target = min(48, max(16, m.palette_estimate))
            layer_diff = 12 if m.noise_score >= 0.55 else 16
            if m.noise_score >= 0.75:
                filter_speckle = 0
            elif m.noise_score >= 0.55:
                filter_speckle = max(0, int(2 * area_scale))
            else:
                filter_speckle = max(4, int(6 * area_scale))
            # Tighter corners help when the photo is already somewhat graphic.
            corner = 55 if m.corner_sharpness >= 0.55 else 70

    return TraceSettings(
        workflow=WorkflowMode.AUTOMATIC,
        colormode=ColorMode.COLOR,
        hierarchical=HierarchyMode.STACKED,
        mode=PathFitMode.SPLINE,
        filter_speckle=min(64, filter_speckle),
        color_precision=5 if kind == ContentKind.PHOTO else 6,
        layer_difference=layer_diff,
        corner_threshold=corner,
        length_threshold=4.2,
        max_iterations=8,
        splice_threshold=50,
        path_precision=2,
        preserve_transparency=m.has_alpha,
        remove_background=False,
        background_r=bg[0],
        background_g=bg[1],
        background_b=bg[2],
        background_tolerance=32,
        target_colors=target,
        smooth_noise=smooth,
    ).validated()


def _speckle_scale(pixel_count: int) -> float:
    """Scale filter_speckle with resolution; VTracer's unit is roughly pixel area."""
    if pixel_count <= 40_000:
        return 1.0
    if pixel_count <= 250_000:
        return 1.35
    if pixel_count <= 1_000_000:
        return 1.8
    return 2.4


def _should_remove_background(kind: ContentKind, m: ImageMetrics) -> bool:
    if m.has_alpha and m.opaque_ratio < 0.98:
        # Already has real transparency; knocking out again is usually harmful.
        return False
    if kind in {ContentKind.PHOTO, ContentKind.GRADIENT}:
        return False
    if m.background_rgb is None:
        return False
    if m.background_confidence < 0.78:
        return False
    if m.border_match_ratio < 0.55:
        return False
    # Scene colours (walls, skies) dominate the interior while also matching the
    # corners. Knocking those out swallows half the illustration.
    if m.foreground_coverage < 0.42:
        return False
    # Black / near-black mattes are part of the logo (Brave, ChatGPT, app icons).
    # Knocking them out leaves the mark floating on white and destroys the mark.
    br, bg, bb = m.background_rgb
    if max(br, bg, bb) <= 40:
        return False
    # A full-bleed coloured logo often uses its border colour as part of the
    # mark itself; removing it can erase both the backdrop and interior shapes.
    if (
        kind == ContentKind.FLAT_LOGO
        and m.opaque_ratio > 0.995
        and m.border_match_ratio > 0.97
        and max(br, bg, bb) - min(br, bg, bb) >= 20
    ):
        return False
    # Background must cover a meaningful outer frame but not the whole image.
    if m.opaque_ratio > 0.995 and m.border_match_ratio > 0.97 and kind == ContentKind.FLAT_LOGO:
        # Full-bleed flat image with uniform border — still OK to knock out.
        return True
    return kind in {
        ContentKind.BINARY_MARK,
        ContentKind.FLAT_LOGO,
        ContentKind.LINE_ART,
        ContentKind.PIXEL_ART,
        ContentKind.ILLUSTRATION,
    }


def _bg_tolerance(m: ImageMetrics, *, binary: bool = False) -> int:
    if binary:
        return 28 if m.noise_score < 0.3 else 40
    base = 24
    if m.noise_score > 0.4:
        base += 12
    if m.corner_sharpness < 0.35:
        base += 8  # soft AA fringe around logos
    return max(12, min(64, base))


def _transparency_advice(image: Image.Image) -> TransparencyAdvice:
    """Detect a GIF-like hard mask and whether edges blend toward a matte.

    Flattening (composite onto a color) is separate from background knockout.
    This only recommends which of those the user should pick.
    """
    rgba = np.asarray(image.convert("RGBA"), dtype=np.int16)
    alpha = rgba[..., 3]
    height, width = alpha.shape
    if height < 2 or width < 2:
        return TransparencyAdvice()
    transparent = alpha <= 12
    opaque = alpha >= 243
    soft = ~transparent & ~opaque
    trans_count = int(transparent.sum())
    soft_count = int(soft.sum())
    if trans_count < 8 and soft_count < 8:
        return TransparencyAdvice()
    hard_mask = trans_count >= 8 and soft_count <= max(4, int(0.004 * alpha.size))

    padded = np.pad(~opaque, 1, mode="constant", constant_values=False)
    touch = np.zeros(alpha.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            touch |= padded[dy : dy + height, dx : dx + width]
    rim = opaque & touch
    interior = opaque & ~touch
    if int(interior.sum()) < 4:
        interior = opaque

    def _median(mask: np.ndarray) -> tuple[int, int, int] | None:
        if int(mask.sum()) < 4:
            return None
        med = np.median(rgba[..., :3][mask], axis=0)
        return int(med[0]), int(med[1]), int(med[2])

    def _dist(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])

    def _near_white(rgb: tuple[int, int, int]) -> bool:
        return rgb[0] >= 220 and rgb[1] >= 220 and rgb[2] >= 220

    white = (255, 255, 255)
    interior_rgb = _median(interior)
    recommendation = TransparencyRecommendation.LEAVE
    blend_rgb: tuple[int, int, int] | None = None

    if hard_mask:
        near_white_frac = 0.0
        far_frac = 0.0
        far_rgb: tuple[int, int, int] | None = None
        if int(rim.sum()) >= 4 and interior_rgb is not None:
            rim_cols = rgba[..., :3][rim]
            near_white_frac = float(
                (
                    (rim_cols[:, 0] >= 220)
                    & (rim_cols[:, 1] >= 220)
                    & (rim_cols[:, 2] >= 220)
                ).mean()
            )
            delta = np.abs(rim_cols - np.asarray(interior_rgb, dtype=np.int16)).sum(axis=1)
            far = delta >= 70
            far_frac = float(far.mean())
            if int(far.sum()) >= 4:
                med = np.median(rim_cols[far], axis=0)
                far_rgb = (int(med[0]), int(med[1]), int(med[2]))
        interior_is_white = interior_rgb is not None and _near_white(interior_rgb)
        if interior_rgb is not None and not interior_is_white and near_white_frac >= 0.12:
            recommendation = TransparencyRecommendation.FLATTEN_WHITE
            blend_rgb = white
        elif (
            far_rgb is not None
            and far_frac >= 0.15
            and interior_rgb is not None
            and not interior_is_white
        ):
            if _near_white(far_rgb):
                recommendation = TransparencyRecommendation.FLATTEN_WHITE
                blend_rgb = white
            else:
                recommendation = TransparencyRecommendation.FLATTEN_CUSTOM
                blend_rgb = far_rgb
        else:
            recommendation = TransparencyRecommendation.LEAVE
    else:
        soft_rgb = _median(soft)
        if soft_rgb is None or (
            interior_rgb is not None and _dist(soft_rgb, interior_rgb) <= 80
        ):
            recommendation = TransparencyRecommendation.LEAVE
        elif _near_white(soft_rgb) or (
            interior_rgb is not None
            and _dist(soft_rgb, white) + 30 < _dist(soft_rgb, interior_rgb)
        ):
            recommendation = TransparencyRecommendation.FLATTEN_WHITE
            blend_rgb = white
        else:
            recommendation = TransparencyRecommendation.FLATTEN_CUSTOM
            blend_rgb = soft_rgb

    return TransparencyAdvice(
        hard_mask=hard_mask,
        recommendation=recommendation,
        blend_rgb=blend_rgb,
        note=_transparency_note(hard_mask, recommendation, blend_rgb),
    )


def _transparency_note(
    hard_mask: bool,
    recommendation: TransparencyRecommendation,
    blend_rgb: tuple[int, int, int] | None,
) -> str:
    if recommendation == TransparencyRecommendation.NONE:
        return ""
    hex_color = ""
    if blend_rgb is not None:
        hex_color = f"#{blend_rgb[0]:02x}{blend_rgb[1]:02x}{blend_rgb[2]:02x}"
    if hard_mask and recommendation == TransparencyRecommendation.FLATTEN_WHITE:
        return (
            "Hard 1-bit alpha (GIF-style mask). Edges blend toward white — "
            "flatten onto white instead of keeping the mask."
        )
    if hard_mask and recommendation == TransparencyRecommendation.FLATTEN_CUSTOM:
        return (
            f"Hard 1-bit alpha (GIF-style mask). Edges blend toward {hex_color} — "
            "flatten onto that color."
        )
    if hard_mask:
        return (
            "Hard 1-bit alpha (GIF-style mask) with crisp edges. "
            "Leaving transparency is appropriate."
        )
    if recommendation == TransparencyRecommendation.FLATTEN_WHITE:
        return (
            "Soft edges blend toward white rather than transparency. Flatten onto white."
        )
    if recommendation == TransparencyRecommendation.FLATTEN_CUSTOM:
        return (
            f"Soft edges blend toward {hex_color} rather than transparency. "
            "Flatten onto that color."
        )
    return "Soft edges are true transparent anti-aliasing. Leave transparency on."


def _build_notes(
    kind: ContentKind,
    m: ImageMetrics,
    quality: AutomaticQuality,
    suggested: TraceSettings,
    transparency: TransparencyAdvice | None = None,
) -> list[str]:
    notes: list[str] = []
    labels = {
        ContentKind.BINARY_MARK: "Detected a binary mark / stencil.",
        ContentKind.FLAT_LOGO: "Detected a flat-color logo or icon.",
        ContentKind.PIXEL_ART: "Detected small pixel-art / limited palette art.",
        ContentKind.LINE_ART: "Detected line art; preserving thin strokes.",
        ContentKind.ILLUSTRATION: "Detected an illustration with a moderate palette.",
        ContentKind.PHOTO: (
            "This image looks photographic. Vectorization will produce stylized "
            "color regions, not a lossless stand-in for the photograph."
        ),
        ContentKind.GRADIENT: (
            "Smooth gradients detected. Colors will be posterized into editable regions."
        ),
    }
    if kind == ContentKind.ILLUSTRATION and m.ink_outline_score >= 0.008:
        notes.append(
            "Detected cel / cartoon art with ink outlines; preserving flat fills "
            "and dark line work."
        )
    else:
        notes.append(labels[kind])

    if m.unique_colors is not None:
        notes.append(f"About {m.unique_colors} unique colors sampled.")
    else:
        notes.append("Continuous color range; palette will be reduced before tracing.")

    if suggested.remove_background and suggested.background_rgb_tuple():
        r, g, b = suggested.background_rgb_tuple()
        notes.append(
            f"Auto background removal armed (#{r:02x}{g:02x}{b:02x}, "
            f"confidence {m.background_confidence:.0%})."
        )
    elif (
        not suggested.remove_background
        and m.background_rgb is not None
        and m.background_confidence >= 0.45
        and kind in {ContentKind.ILLUSTRATION, ContentKind.FLAT_LOGO}
    ):
        r, g, b = m.background_rgb
        notes.append(
            f"Scene background kept as fill (#{r:02x}{g:02x}{b:02x})."
        )
    elif m.has_alpha and not (transparency and transparency.note):
        notes.append("Source transparency will be preserved.")

    if transparency and transparency.note:
        notes.append(transparency.note)

    if suggested.hierarchical == HierarchyMode.CUTOUT:
        notes.append("Using cutout hierarchy so holes stay clean.")

    if suggested.palette:
        notes.append(
            f"Output colors constrained to a {len(suggested.palette)}-color palette."
        )
    if (
        kind == ContentKind.ILLUSTRATION
        and m.ink_outline_score >= 0.008
        and suggested.edge_treatment == EdgeTreatment.PHOTO
    ):
        notes.append(
            "Cel outlines solidified before tracing so ink stays continuous."
        )
    if suggested.edge_treatment == EdgeTreatment.BLENDED:
        notes.append("Edges follow anti-aliased blending inside each boundary pixel.")
    elif suggested.edge_treatment == EdgeTreatment.HARD:
        notes.append("Hard edges: shapes snap to flat colors before fitting.")
    elif suggested.edge_treatment == EdgeTreatment.PHOTO:
        if kind == ContentKind.ILLUSTRATION and m.ink_outline_score >= 0.008:
            notes.append(
                "Cel scene: palette-snapped regions with solidified ink outlines."
            )
        else:
            notes.append("Photograph: posterized to the palette, then traced as regions.")

    if suggested.target_colors:
        notes.append(f"Pre-quantizing to {suggested.target_colors} colors for cleaner regions.")

    if suggested.smooth_noise:
        notes.append("Light noise smoothing enabled before tracing.")

    quality = AutomaticQuality(quality)
    photo_budget = _photo_shape_budget(kind, suggested.edge_treatment)
    if photo_budget and quality == AutomaticQuality.FAST:
        notes.append("Automatic quality: Fast — fewer, larger shapes.")
    elif photo_budget and quality == AutomaticQuality.HIGH:
        notes.append("Automatic quality: High detail — more, smaller shapes.")
    elif photo_budget:
        notes.append("Automatic quality: Balanced — medium shape budget.")
    elif quality == AutomaticQuality.FAST:
        notes.append("Automatic quality: Fast — wider noise and blend absorption.")
    elif quality == AutomaticQuality.HIGH:
        notes.append("Automatic quality: High detail — about 1 px of edge blend.")
    else:
        notes.append("Automatic quality: Balanced — about 2 px of edge blend.")

    return notes

"""Fit closed contours with straight lines and cubic Béziers (NumPy).

Corners are found from the turning angle over a few pixels of arc length and
then rebuilt as the intersection of the straight runs on either side, so the
chamfer that anti-aliasing leaves on every corner does not reach the output.
Spans between corners become one line when straight, otherwise least-squares
cubics (Schneider) that share tangents where they are split.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Arc length (px) on each side of a vertex used to measure its turning angle.
_CORNER_WINDOW = 3.0
# Contour points this close to a corner are AA chamfer, not edge.
_CORNER_GAP = 0.9
_REPARAM_ROUNDS = 3
_MAX_DEPTH = 24


@dataclass(frozen=True)
class FittedRing:
    """A closed path: `start`, then segments ending back on `start`.

    Each segment is `(x, y)` for a line, `(x1, y1, x2, y2, x, y)` for a cubic,
    or `(r, r, 0, large_arc, sweep, x, y)` for a circular arc.
    """

    start: tuple[float, float]
    segments: tuple[tuple[float, ...], ...]

    @property
    def node_count(self) -> int:
        return len(self.segments)


def fit_ring(
    ring: np.ndarray,
    *,
    tolerance: float,
    corner_degrees: float = 42.0,
    noise: float | np.ndarray = 0.0,
    smooth_only: bool = False,
) -> FittedRing | None:
    """Fit one closed contour. Returns None for degenerate input.

    `noise` is how far contour points may sit from the true edge (px), one
    value or one per point: close to 0 where anti-aliasing placed the point,
    0.5 on pixel stairs. Noisy stretches are fitted more loosely and measure
    direction over a longer run, so stairs do not read as corners.
    """
    pts = np.asarray(ring, dtype=np.float64)
    wobble = np.broadcast_to(np.asarray(noise, dtype=np.float64), (len(pts),)).copy()
    np.clip(wobble, 0.0, 0.6, out=wobble)
    keep = _distinct(pts)
    pts, wobble = pts[keep], wobble[keep]
    if len(pts) < 3:
        return None
    tolerance = max(0.05, float(tolerance))
    if len(pts) <= 6:
        return _polygon(pts)
    # A stair run alternates with exact crossings; the whole run is noisy.
    for _ in range(2):
        wobble = np.maximum(wobble, np.maximum(np.roll(wobble, 1), np.roll(wobble, -1)))
    corners: list[int] = []
    if not smooth_only:
        pts, wobble, corners = _find_corners(pts, wobble, math.radians(corner_degrees))
    if float(wobble.max()) > 0.02:
        pts = _relax(pts, corners, wobble)
    limit = np.maximum(tolerance, 1.1 * wobble + 0.05)
    count = len(pts)
    segments: list[tuple[float, ...]] = []
    if not corners:
        start = _calmest_vertex(pts, wobble)
        pts = np.roll(pts, -start, axis=0)
        wobble = np.roll(wobble, -start)
        limit = np.roll(limit, -start)
        span = np.vstack([pts, pts[:1]])
        reach = 2.5 + 6.0 * float(wobble[0])
        tangent = _unit(_end_tangent(span, reach) - _end_tangent(span[::-1], reach))
        segments.extend(
            _fit_span(span, np.append(limit, limit[0]), np.append(wobble, wobble[0]), tangent, -tangent)
        )
        origin = pts[0]
    else:
        origin = pts[corners[0]]
        for k, begin in enumerate(corners):
            end = corners[(k + 1) % len(corners)]
            if end > begin:
                index = np.arange(begin, end + 1)
            else:
                index = np.concatenate([np.arange(begin, count), np.arange(0, end + 1)])
            if len(index) < 2:
                continue
            segments.extend(_fit_span(pts[index], limit[index], wobble[index], None, None))
    segments = _merge_lines(origin, segments, tolerance)
    if len(segments) < 2:
        return None
    return FittedRing(start=(float(origin[0]), float(origin[1])), segments=tuple(segments))


def fit_circle(ring: np.ndarray, *, tolerance: float) -> tuple[float, float, float] | None:
    """`(cx, cy, r)` when every contour point sits on one circle."""
    pts = np.asarray(ring, dtype=np.float64)
    if len(pts) < 12:
        return None
    centre = pts.mean(axis=0)
    rel = pts - centre
    sq = (rel * rel).sum(axis=1)
    design = np.column_stack([rel, np.ones(len(rel))])
    try:
        solution, *_ = np.linalg.lstsq(design, sq, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = solution[0] * 0.5, solution[1] * 0.5
    radius_sq = solution[2] + cx * cx + cy * cy
    if radius_sq <= 2.25:
        return None
    radius = math.sqrt(radius_sq)
    residual = np.abs(np.hypot(rel[:, 0] - cx, rel[:, 1] - cy) - radius)
    # Radius-relative slack keeps large round badges while ovals fail.
    if float(residual.max()) > min(tolerance, 0.02 * radius + 0.12):
        return None
    return float(centre[0] + cx), float(centre[1] + cy), float(radius)


def path_data(rings: list[FittedRing], *, decimals: int) -> str:
    """SVG path data for fitted rings (absolute commands, trimmed numbers)."""
    places = max(0, min(4, int(decimals)))

    def num(value: float) -> str:
        text = f"{value:.{places}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return "0" if text in {"-0", ""} else text

    parts: list[str] = []
    for ring in rings:
        parts.append(f"M {num(ring.start[0])} {num(ring.start[1])}")
        for seg in ring.segments:
            if len(seg) == 2:
                parts.append(f"L {num(seg[0])} {num(seg[1])}")
            elif len(seg) == 7:
                parts.append(
                    f"A {num(seg[0])} {num(seg[1])} 0 {int(seg[3])} {int(seg[4])} "
                    f"{num(seg[5])} {num(seg[6])}"
                )
            else:
                parts.append("C " + " ".join(num(value) for value in seg))
        parts.append("Z")
    return " ".join(parts)


def _relax(pts: np.ndarray, corners: list[int], wobble: np.ndarray) -> np.ndarray:
    """Low-pass noisy stretches of the contour without shrinking it (Taubin).

    Pixel stairs and coverage noise are high-frequency wobble; fitting them
    costs many short segments. Points move in proportion to their noise, so
    anti-aliased stretches and corner vertices stay where they are.
    """
    if len(pts) < 8:
        return pts
    gain = np.clip(wobble / 0.5, 0.0, 1.0)
    if corners:
        gain = gain.copy()
        gain[corners] = 0.0
    gain = gain[:, None]
    out = pts.copy()
    for _ in range(max(1, int(round(10.0 * float(wobble.max()))))):
        for factor in (0.5, -0.52):
            mean = 0.5 * (np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0))
            out += factor * gain * (mean - out)
    return out


def circle_ring(cx: float, cy: float, radius: float) -> FittedRing:
    """Use quarter arcs so rounded endpoints cannot destabilize a semicircle."""
    left = (cx - radius, cy)
    ends = ((cx, cy - radius), (cx + radius, cy), (cx, cy + radius), left)
    return FittedRing(
        start=left,
        segments=tuple((radius, radius, 0.0, 0.0, 1.0, *end) for end in ends),
    )


def _polygon(pts: np.ndarray) -> FittedRing:
    segments = [(float(x), float(y)) for x, y in pts[1:]]
    segments.append((float(pts[0, 0]), float(pts[0, 1])))
    return FittedRing(start=(float(pts[0, 0]), float(pts[0, 1])), segments=tuple(segments))


def _distinct(pts: np.ndarray) -> np.ndarray:
    """Mask of points that differ from their predecessor on the ring."""
    if len(pts) < 2:
        return np.ones(len(pts), dtype=bool)
    step = np.hypot(*(pts - np.roll(pts, 1, axis=0)).T)
    return step > 1e-4


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.hypot(vector[0], vector[1]))
    if length < 1e-12:
        return np.array([1.0, 0.0])
    return vector / length


def _arc_lengths(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Cumulative arc length at each vertex and the ring perimeter."""
    step = np.hypot(*(np.roll(pts, -1, axis=0) - pts).T)
    total = float(step.sum())
    return np.concatenate([[0.0], np.cumsum(step)[:-1]]), total


def _sample(pts: np.ndarray, s: np.ndarray, total: float, query: np.ndarray) -> np.ndarray:
    """Points at arc length `query` along the closed ring."""
    ext_s = np.concatenate([s - total, s, s + total, [2.0 * total]])
    ext = np.vstack([pts, pts, pts, pts[:1]])
    return np.column_stack(
        [np.interp(query, ext_s, ext[:, 0]), np.interp(query, ext_s, ext[:, 1])]
    )


def _turning(
    pts: np.ndarray, s: np.ndarray, total: float, window: float | np.ndarray
) -> np.ndarray:
    back = pts - _sample(pts, s, total, s - window)
    ahead = _sample(pts, s, total, s + window) - pts
    cross = back[:, 0] * ahead[:, 1] - back[:, 1] * ahead[:, 0]
    dot = (back * ahead).sum(axis=1)
    return np.abs(np.arctan2(cross, dot))


def _windows(wobble: np.ndarray, total: float) -> np.ndarray:
    return np.minimum(_CORNER_WINDOW + 4.0 * wobble, total / 8.0)


def _calmest_vertex(pts: np.ndarray, wobble: np.ndarray) -> int:
    s, total = _arc_lengths(pts)
    return int(np.argmin(_turning(pts, s, total, _windows(wobble, total))))


def _find_corners(
    pts: np.ndarray, wobble: np.ndarray, limit: float
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return the ring (and its noise) with rebuilt corner vertices and their indices.

    Only corners whose two sides run straight into one sharp point count.
    Tight bends stay smooth: splitting there would kink a rounded corner.
    """
    s, total = _arc_lengths(pts)
    if total < 6.0:
        return pts, wobble, []
    window = _windows(wobble, total)
    turn = _turning(pts, s, total, window)
    candidates = np.flatnonzero(turn >= limit)
    if candidates.size == 0:
        return pts, wobble, []
    # A corner turns far more than the contour does one-and-a-half windows
    # away; an arc of the same tightness turns equally everywhere.
    reach = 1.5 * window[candidates]
    ext_s = np.concatenate([s - total, s, s + total])
    ext_turn = np.tile(turn, 3)
    side_a = np.interp(s[candidates] - reach, ext_s, ext_turn)
    side_b = np.interp(s[candidates] + reach, ext_s, ext_turn)
    sharp = turn[candidates] >= 1.45 * np.maximum(side_a, side_b)
    candidates = candidates[sharp]
    if candidates.size == 0:
        return pts, wobble, []
    chosen: list[int] = []
    for index in candidates[np.argsort(-turn[candidates])]:
        gap = np.abs(s[index] - s[chosen]) if chosen else np.empty(0)
        gap = np.minimum(gap, total - gap)
        if chosen and float(gap.min()) < 0.9 * window[index]:
            continue
        chosen.append(int(index))
    chosen.sort()

    keep = np.ones(len(pts), dtype=bool)
    moved = pts.copy()
    corner_flag = np.zeros(len(pts), dtype=bool)
    for index in chosen:
        rebuilt = _rebuild_corner(pts, s, total, index, float(wobble[index]))
        if rebuilt is None:
            continue
        vertex, first, last = rebuilt
        # Drop the chamfer between the two straight runs; keep one vertex.
        span = np.arange(first, last + 1) % len(pts)
        keep[span] = False
        keep[index] = True
        moved[index] = vertex
        corner_flag[index] = True
    corner_flag &= keep
    return moved[keep], wobble[keep], np.flatnonzero(corner_flag[keep]).tolist()


def _rebuild_corner(
    pts: np.ndarray,
    s: np.ndarray,
    total: float,
    index: int,
    noise: float,
) -> tuple[np.ndarray, int, int] | None:
    """Intersect the straight runs before and after a corner vertex.

    Returns `(vertex, first, last)`: the corner and the (unwrapped) index range
    of contour points it replaces.
    """
    count = len(pts)
    limit = max(0.12, 1.1 * noise)
    lines = []
    long_run = True
    for direction in (-1, 1):
        fitted = None
        for attempt, reach in enumerate((6.0 + 8.0 * noise, 3.5 + 4.0 * noise)):
            reach = min(reach, total / 4.0)
            picked = []
            for step in range(1, count):
                j = (index + direction * step) % count
                d = (s[j] - s[index]) * direction % total
                if d > reach:
                    break
                if d >= _CORNER_GAP:
                    picked.append(j)
            if len(picked) < 2:
                continue
            run = pts[picked]
            centre = run.mean(axis=0)
            _u, _sv, vt = np.linalg.svd(run - centre, full_matrices=False)
            axis = vt[0]
            if float((centre - pts[index]) @ axis) < 0.0:
                axis = -axis
            normal = np.array([-axis[1], axis[0]])
            if float(np.abs((run - centre) @ normal).max()) <= limit:
                fitted = (centre, axis, normal)
                long_run &= attempt == 0
                break
        if fitted is None:
            return None
        lines.append(fitted)
    (c1, a1, n1), (c2, a2, n2) = lines
    denom = a1[0] * a2[1] - a1[1] * a2[0]
    if abs(denom) < 0.17:
        return None
    delta = c2 - c1
    along = (delta[0] * a2[1] - delta[1] * a2[0]) / denom
    vertex = c1 + along * a1
    # AA blunts a sharp corner by about 0.3 px across its bisector (more on
    # thin spikes). A corner rounded on purpose sits farther from the
    # intersection and must stay round. Wide corners blunt too little to
    # tell apart from a bend, so they also need long straight sides.
    interior = math.acos(max(-1.0, min(1.0, float(a1 @ a2))))
    wide = interior > math.radians(100.0)
    if wide and not long_run:
        return None
    reach = 0.5 / math.sin(max(0.05, interior * 0.5)) + 0.8 * noise + (0.15 if wide else 0.0)
    reach = min(7.0, reach)
    if float(np.hypot(*(vertex - pts[index]))) > reach:
        return None
    first = index
    for step in range(1, count):
        j = (index - step) % count
        if (s[index] - s[j]) % total > 3.5:
            break
        if abs(float((pts[j] - c1) @ n1)) <= limit and (s[index] - s[j]) % total >= 0.35:
            break
        first = index - step
    last = index
    for step in range(1, count):
        j = (index + step) % count
        if (s[j] - s[index]) % total > 3.5:
            break
        if abs(float((pts[j] - c2) @ n2)) <= limit and (s[j] - s[index]) % total >= 0.35:
            break
        last = index + step
    return vertex, first, last


def _fit_span(
    span: np.ndarray,
    limit: np.ndarray,
    wobble: np.ndarray,
    tangent_in: np.ndarray | None,
    tangent_out: np.ndarray | None,
) -> list[tuple[float, ...]]:
    """Segments from span[0] to span[-1]. Tangents point into the span.

    `limit` is the allowed distance of each point from the fitted curve.
    """
    if len(span) == 2 or _is_straight(span, limit):
        return [(float(span[-1, 0]), float(span[-1, 1]))]
    if tangent_in is None:
        tangent_in = _end_tangent(span, 2.5 + 6.0 * float(wobble[0]))
    if tangent_out is None:
        tangent_out = _end_tangent(span[::-1], 2.5 + 6.0 * float(wobble[-1]))
    out: list[tuple[float, ...]] = []
    _schneider(span, limit * limit, wobble, tangent_in, tangent_out, 0, out)
    return out


def _is_straight(span: np.ndarray, limit: np.ndarray) -> bool:
    chord = span[-1] - span[0]
    length = float(np.hypot(chord[0], chord[1]))
    if length < 1e-9:
        return False
    rel = span[1:-1] - span[0]
    if rel.size == 0:
        return True
    offset = np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]) / length
    return bool((offset <= limit[1:-1]).all())


def _end_tangent(span: np.ndarray, reach: float = 2.5) -> np.ndarray:
    """Unit direction leaving span[0], averaged over `reach` px of arc."""
    step = np.hypot(*(span[1:] - span[:-1]).T)
    along = np.cumsum(step)
    last = int(np.searchsorted(along, reach, side="right"))
    rel = span[1 : max(2, last + 1)] - span[0]
    return _unit(rel.sum(axis=0))


def _schneider(
    pts: np.ndarray,
    limit2: np.ndarray,
    wobble: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    depth: int,
    out: list[tuple[float, ...]],
) -> None:
    """Least-squares cubic through `pts`; `limit2` is the squared tolerance per point."""
    count = len(pts)
    p0, p3 = pts[0], pts[-1]
    if count == 2 or depth >= _MAX_DEPTH:
        out.append((float(p3[0]), float(p3[1])))
        return
    if count == 3 and _is_straight(pts, np.sqrt(limit2)):
        out.append((float(p3[0]), float(p3[1])))
        return
    step = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    if cum[-1] < 1e-9:
        return
    u = cum / cum[-1]
    worst = float("inf")
    split = count // 2
    control = None
    for round_index in range(_REPARAM_ROUNDS + 1):
        c1, c2 = _least_squares_handles(pts, u, t1, t2)
        q, d1, d2 = _evaluate(p0, c1, c2, p3, u)
        diff = q - pts
        excess = (diff * diff).sum(axis=1) / limit2
        index = int(np.argmax(excess))
        if float(excess[index]) < worst:
            worst = float(excess[index])
            split = index
            control = (c1, c2)
        if worst <= 1.0:
            break
        # Far-off fits will not be rescued by reparameterization.
        if worst > 6.0:
            break
        numer = (diff * d1).sum(axis=1)
        denom = (d1 * d1).sum(axis=1) + (diff * d2).sum(axis=1)
        safe = np.abs(denom) > 1e-12
        u = np.where(safe, u - numer / np.where(safe, denom, 1.0), u)
        u = np.clip(u, 0.0, 1.0)
        u[0], u[-1] = 0.0, 1.0
    if worst <= 1.0 and control is not None:
        c1, c2 = control
        out.append(
            (float(c1[0]), float(c1[1]), float(c2[0]), float(c2[1]), float(p3[0]), float(p3[1]))
        )
        return
    split = min(max(split, 1), count - 2)
    # Shared tangent from the chord across the split.
    reach = 0.6 * (2.5 + 6.0 * float(wobble[split]))
    lo = int(np.searchsorted(cum, cum[split] - reach, side="left"))
    hi = int(np.searchsorted(cum, cum[split] + reach, side="right")) - 1
    lo = min(lo, split - 1)
    hi = max(hi, split + 1)
    forward = _unit(pts[hi] - pts[lo])
    _schneider(pts[: split + 1], limit2[: split + 1], wobble[: split + 1], t1, -forward, depth + 1, out)
    _schneider(pts[split:], limit2[split:], wobble[split:], forward, t2, depth + 1, out)


def _least_squares_handles(
    pts: np.ndarray, u: np.ndarray, t1: np.ndarray, t2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p0, p3 = pts[0], pts[-1]
    v = 1.0 - u
    b1 = 3.0 * u * v * v
    b2 = 3.0 * u * u * v
    rest = pts - (v * v * v + b1)[:, None] * p0 - (b2 + u * u * u)[:, None] * p3
    c00 = float((b1 * b1).sum())
    c11 = float((b2 * b2).sum())
    c01 = float((b1 * b2).sum()) * float(t1 @ t2)
    x0 = float((b1 * (rest @ t1)).sum())
    x1 = float((b2 * (rest @ t2)).sum())
    det = c00 * c11 - c01 * c01
    chord = float(np.hypot(*(p3 - p0)))
    alpha1 = alpha2 = chord / 3.0
    if abs(det) > 1e-12:
        a1 = (x0 * c11 - x1 * c01) / det
        a2 = (c00 * x1 - c01 * x0) / det
        floor = 1e-6 * max(chord, 1e-9)
        # Handles longer than the span fold the curve back on itself.
        if a1 > floor and a2 > floor and a1 < 4.0 * chord + 2.0 and a2 < 4.0 * chord + 2.0:
            alpha1, alpha2 = a1, a2
    return p0 + alpha1 * t1, p3 + alpha2 * t2


def _evaluate(
    p0: np.ndarray, c1: np.ndarray, c2: np.ndarray, p3: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic points with first and second derivatives at parameters `u`."""
    u = u[:, None]
    v = 1.0 - u
    q = v * v * v * p0 + 3.0 * u * v * v * c1 + 3.0 * u * u * v * c2 + u * u * u * p3
    e0, e1, e2 = c1 - p0, c2 - c1, p3 - c2
    d1 = 3.0 * (v * v * e0 + 2.0 * u * v * e1 + u * u * e2)
    d2 = 6.0 * (v * (e1 - e0) + u * (e2 - e1))
    return q, d1, d2


def _merge_lines(
    origin: np.ndarray, segments: list[tuple[float, ...]], tolerance: float
) -> list[tuple[float, ...]]:
    """Join consecutive straight segments that continue each other."""
    out: list[tuple[float, ...]] = []
    starts: list[tuple[float, float]] = []
    cursor = (float(origin[0]), float(origin[1]))
    for seg in segments:
        end = (seg[-2], seg[-1])
        if math.hypot(end[0] - cursor[0], end[1] - cursor[1]) < 1e-6:
            continue
        if len(seg) == 2 and out and len(out[-1]) == 2:
            anchor = starts[-1]
            dx, dy = end[0] - anchor[0], end[1] - anchor[1]
            length = math.hypot(dx, dy)
            if length > 1e-9:
                mx, my = cursor[0] - anchor[0], cursor[1] - anchor[1]
                offset = abs(mx * dy - my * dx) / length
                forward = mx * dx + my * dy
                if offset <= 0.35 * tolerance and 0.0 < forward < length * length:
                    out[-1] = end
                    cursor = end
                    continue
        out.append(seg)
        starts.append(cursor)
        cursor = end
    return out

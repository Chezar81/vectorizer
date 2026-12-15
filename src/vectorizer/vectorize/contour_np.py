"""Sub-pixel contours of a coverage field (vectorized marching squares).

`inside` decides topology; `field` holds how much of each pixel the shape
covers and decides where each crossing sits between two pixel centres.

Linear interpolation of box-filtered coverage is biased by up to 0.09 px, and
blurring the field first rounds corners and starves thin strokes. Crossings
are instead placed by conserving coverage along the row or column: an edge
sits where the partial pixels' coverage adds up to, and a stroke or gap
thinner than three pixels is placed from its total coverage and centroid.
"""

from __future__ import annotations

import numpy as np

# (from, to) cell links per marching-squares case, walking with the shape on
# the right (clockwise outer rings on screen). Links: 0 top, 1 right,
# 2 bottom, 3 left. Corner bits: SW=1, SE=2, NE=4, NW=8.
_T, _R, _B, _L = 0, 1, 2, 3
_SEGMENTS: tuple[tuple[tuple[int, int], ...], ...] = (
    (),
    ((_L, _B),),
    ((_B, _R),),
    ((_L, _R),),
    ((_R, _T),),
    ((_L, _B), (_R, _T)),
    ((_B, _T),),
    ((_L, _T),),
    ((_T, _L),),
    ((_T, _B),),
    ((_T, _L), (_B, _R)),
    ((_T, _R),),
    ((_R, _L),),
    ((_R, _B),),
    ((_B, _L),),
    (),
)
# Saddles whose centre is covered join the two inside corners instead.
_JOINED = {5: ((_L, _T), (_R, _B)), 10: ((_T, _R), (_B, _L))}
_PAD = 3


def trace_rings(inside: np.ndarray, field: np.ndarray) -> list[np.ndarray]:
    """Closed contours of `inside` as (N, 2) float arrays of x, y.

    Rings are not repeated at the end. Outer rings run clockwise on screen
    (positive `ring_area`), holes counter-clockwise. Pixel (row, col) covers
    [col, col + 1] × [row, row + 1].
    """
    return [ring for ring, _hard in trace_rings_with_hardness(inside, field)]


def trace_rings_with_hardness(
    inside: np.ndarray, field: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`trace_rings` plus, per ring, a flag for vertices with no coverage cue.

    A crossing between a fully covered and a fully empty pixel only knows the
    pixel boundary: on a slanted edge those vertices form a staircase up to
    half a pixel off the true edge.
    """
    height, width = inside.shape
    if height == 0 or width == 0 or not inside.any():
        return []
    mask = np.zeros((height + 2 * _PAD, width + 2 * _PAD), dtype=bool)
    mask[_PAD:-_PAD, _PAD:-_PAD] = inside
    cover = np.zeros(mask.shape, dtype=np.float32)
    cover[_PAD:-_PAD, _PAD:-_PAD] = field

    # Cells sit between four padded samples; cell (i, j) has NW at
    # (i + o, j + o) with o = _PAD - 1 so one ring of padding closes shapes
    # that touch the border.
    o = _PAD - 1
    rows, cols = height + 1, width + 1
    nw = mask[o : o + rows, o : o + cols]
    ne = mask[o : o + rows, o + 1 : o + 1 + cols]
    sw = mask[o + 1 : o + 1 + rows, o : o + cols]
    se = mask[o + 1 : o + 1 + rows, o + 1 : o + 1 + cols]
    case = (
        sw.astype(np.uint8)
        | (se.astype(np.uint8) << 1)
        | (ne.astype(np.uint8) << 2)
        | (nw.astype(np.uint8) << 3)
    )
    ci, cj = np.nonzero((case > 0) & (case < 15))
    if ci.size == 0:
        return []
    code = case[ci, cj]
    saddle = (code == 5) | (code == 10)
    joined = np.zeros(code.shape, dtype=bool)
    if saddle.any():
        si, sj = ci[saddle] + o, cj[saddle] + o
        centre = (
            cover[si, sj] + cover[si, sj + 1] + cover[si + 1, sj] + cover[si + 1, sj + 1]
        ) * 0.25
        # Below one half on purpose: a diagonal hairline covers its two
        # pixels well but leaves the other two nearly empty.
        joined[saddle] = centre >= 0.42

    # Link ids: horizontal links (top/bottom of a cell) then vertical ones.
    h_count = (rows + 1) * cols

    def link_id(kind: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        if kind == _T:
            return i * cols + j
        if kind == _B:
            return (i + 1) * cols + j
        if kind == _L:
            return h_count + i * (cols + 1) + j
        return h_count + i * (cols + 1) + j + 1

    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    for value in range(1, 15):
        for use_joined in (False, True):
            if use_joined and value not in _JOINED:
                continue
            pick = (code == value) & (joined == use_joined)
            if not pick.any():
                continue
            pairs = _JOINED[value] if use_joined else _SEGMENTS[value]
            pi, pj = ci[pick], cj[pick]
            for a, b in pairs:
                src_parts.append(link_id(a, pi, pj))
                dst_parts.append(link_id(b, pi, pj))
    src = np.concatenate(src_parts)
    dst = np.concatenate(dst_parts)
    links, src_c = np.unique(src, return_inverse=True)
    dst_c = np.searchsorted(links, dst)
    nxt = np.empty(links.size, dtype=np.int64)
    nxt[src_c] = dst_c

    points = np.empty((links.size, 2), dtype=np.float64)
    stair = np.zeros(links.size, dtype=bool)
    horizontal = links < h_count
    if horizontal.any():
        ids = links[horizontal]
        # Link between padded (i + o, j + o) and (i + o, j + o + 1).
        i, j = ids // cols + o, ids % cols + o
        t, first_in, stair[horizontal] = _crossing(mask, cover, i, j, 0, 1)
        x = np.where(first_in, j + t, j + 1 - t) + 0.5 - _PAD
        points[horizontal, 0] = x
        points[horizontal, 1] = i + 0.5 - _PAD
    vertical = ~horizontal
    if vertical.any():
        ids = links[vertical] - h_count
        i, j = ids // (cols + 1) + o, ids % (cols + 1) + o
        t, first_in, stair[vertical] = _crossing(mask, cover, i, j, 1, 0)
        y = np.where(first_in, i + t, i + 1 - t) + 0.5 - _PAD
        points[vertical, 0] = j + 0.5 - _PAD
        points[vertical, 1] = y

    np.clip(points[:, 0], 0.0, float(width), out=points[:, 0])
    np.clip(points[:, 1], 0.0, float(height), out=points[:, 1])
    rings: list[tuple[np.ndarray, np.ndarray]] = []
    seen = np.zeros(links.size, dtype=bool)
    step = nxt.tolist()
    for start in range(links.size):
        if seen[start]:
            continue
        order = []
        cur = start
        while not seen[cur]:
            seen[cur] = True
            order.append(cur)
            cur = step[cur]
        if len(order) >= 3:
            rings.append((points[order], stair[order]))
    return rings


def _crossing(
    mask: np.ndarray,
    cover: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    di: int,
    dj: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offset of each crossing from its inside pixel centre toward the outside one.

    Links join padded pixel (i, j) to (i + di, j + dj). Returns
    `(t, first_in, stair)`: `first_in` tells whether (i, j) is the inside
    pixel, `stair` whether the crossing had no partial coverage to go by.
    """
    first_in = mask[i, j]
    sign = np.where(first_in, 1, -1)
    ai = np.where(first_in, i, i + di)
    aj = np.where(first_in, j, j + dj)
    si, sj = sign * di, sign * dj

    def at(k: int) -> tuple[np.ndarray, np.ndarray]:
        return ai + k * si, aj + k * sj

    a0 = cover[at(0)].astype(np.float64)
    b1 = cover[at(1)].astype(np.float64)
    b2 = cover[at(2)].astype(np.float64)
    b3 = cover[at(3)].astype(np.float64)
    r1 = cover[at(-1)].astype(np.float64)
    r2 = cover[at(-2)].astype(np.float64)
    r3 = cover[at(-3)].astype(np.float64)
    in_r1 = mask[at(-1)]
    in_r2 = mask[at(-2)]
    in_b2 = mask[at(2)]
    in_b3 = mask[at(3)]

    # Wide run on both sides. A second edge running along this row or column
    # leaves the whole run partly covered; coverage then counts relative to
    # that flat plateau.
    flat = (np.abs(r1 - a0) <= 0.05) & (np.abs(r2 - a0) <= 0.05) & (a0 >= 0.3)
    plateau = np.where(flat, a0, 1.0)
    na = np.minimum(a0 / plateau, 1.0)
    nb1 = np.minimum(b1 / plateau, 1.0)
    nb2 = np.minimum(b2 / plateau, 1.0)
    nb3 = np.minimum(b3 / plateau, 1.0)
    nr1 = np.minimum(r1 / plateau, 1.0)
    nr2 = np.minimum(r2 / plateau, 1.0)
    nr3 = np.minimum(r3 / plateau, 1.0)
    # Edge crossing this row or column squarely: it sits where the
    # transition's coverage adds up to. Exact for box filtering (where plain
    # interpolation is off by up to 0.09 px) and, summed over the whole ramp,
    # for blurred sources, where it also averages out pixel noise.
    fall2 = ~in_b2 & (nb2 <= nb1)
    fall3 = fall2 & ~in_b3 & (nb3 <= nb2)
    ahead = nb1 + np.where(fall2, nb2, 0.0) + np.where(fall3, nb3, 0.0)
    rise1 = nr1 >= na
    rise2 = rise1 & (nr2 >= nr1)
    rise3 = rise2 & in_r2 & (nr3 >= nr2)
    lack = (
        np.where(rise1, 1.0 - nr1, 0.0)
        + np.where(rise2, 1.0 - nr2, 0.0)
        + np.where(rise3, 1.0 - nr3, 0.0)
    )
    square = (na - 0.5) + ahead - lack
    # Edge running nearly along this row or column: coverage ramps linearly
    # through one half where the edge crosses the pixel-centre line.
    drop = na - nb1
    ramp = np.clip((na - 0.5) / np.maximum(drop, 1e-3), -0.5, 1.0)
    # Which case applies shows in the direction coverage changes fastest.
    pi, pj = abs(dj), abs(di)
    ia, ja = at(0)
    ib, jb = at(1)
    across = 0.25 * np.abs(
        cover[ia + pi, ja + pj]
        - cover[ia - pi, ja - pj]
        + cover[ib + pi, jb + pj]
        - cover[ib - pi, jb - pj]
    )
    t = np.where((drop >= 0.5) | (drop >= across), square, ramp)

    # Stroke one or two pixels wide: edges from total coverage and centroid.
    thin1 = ~in_r1
    thin2 = in_r1 & ~in_r2
    tail = np.where(~in_b2 & (b2 <= b1), b2, 0.0)
    mass1 = a0 + b1 + tail + r1
    cen1 = (b1 + 2.0 * tail - r1) / np.maximum(mass1, 1e-6)
    mass2 = a0 + r1 + b1 + tail + r2
    cen2 = (b1 + 2.0 * tail - r1 - 2.0 * r2) / np.maximum(mass2, 1e-6)
    t = np.where(thin1, cen1 + 0.5 * mass1, t)
    t = np.where(thin2, cen2 + 0.5 * mass2, t)

    # Gap one or two pixels wide inside a wide run: the same on emptiness.
    wide_in = in_r1 & in_r2
    gap1 = wide_in & in_b2
    gap2 = wide_in & ~in_b2 & in_b3
    e0, e1, e2, e3 = 1.0 - a0, 1.0 - b1, 1.0 - b2, 1.0 - b3
    lead = np.where(r1 >= a0, 1.0 - r1, 0.0)
    emass1 = e0 + e1 + e2 + lead
    ecen1 = (e1 + 2.0 * e2 - lead) / np.maximum(emass1, 1e-6)
    emass2 = e0 + e1 + e2 + e3 + lead
    ecen2 = (e1 + 2.0 * e2 + 3.0 * e3 - lead) / np.maximum(emass2, 1e-6)
    t = np.where(gap1, ecen1 - 0.5 * emass1, t)
    t = np.where(gap2, ecen2 - 0.5 * emass2, t)
    stair = (a0 >= 0.97) & (b1 <= 0.03)
    # Padding closes clipped artwork; it is not evidence of an edge inside the image.
    coord, limit = (j, mask.shape[1]) if dj else (i, mask.shape[0])
    border = (coord == _PAD - 1) | (coord == limit - _PAD - 1)
    t[border] = 0.5
    stair[border] = False
    return np.clip(t, -0.45, 1.45), first_in, stair


def ring_area(ring: np.ndarray) -> float:
    """Signed area; positive for clockwise rings on screen (y down)."""
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))

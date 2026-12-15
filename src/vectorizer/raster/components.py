"""Connected components and small morphology helpers on label rasters (NumPy only)."""

from __future__ import annotations

import numpy as np


def label_components(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components of equal-valued pixels.

    Returns `(ids, count)`; `ids` is int32 with the shape of `labels`. Rows are
    split into runs, vertically touching runs are linked, and the links are
    resolved with a vectorized union-find, so cost follows the run count.
    """
    height, width = labels.shape
    if height == 0 or width == 0:
        return np.zeros(labels.shape, dtype=np.int32), 0
    start = np.ones((height, width), dtype=bool)
    start[:, 1:] = labels[:, 1:] != labels[:, :-1]
    run_id = (np.cumsum(start.ravel(), dtype=np.int64) - 1).astype(np.int32).reshape(height, width)
    count = int(run_id[-1, -1]) + 1
    parent = np.arange(count, dtype=np.int32)
    if height > 1:
        # Every pair of touching runs shares a column where one of them starts.
        link = (labels[1:] == labels[:-1]) & (start[1:] | start[:-1])
        upper = run_id[:-1][link]
        lower = run_id[1:][link]
        while upper.size:
            root_u = parent[upper]
            root_l = parent[lower]
            differ = root_u != root_l
            if not differ.any():
                break
            upper, lower = upper[differ], lower[differ]
            root_u, root_l = root_u[differ], root_l[differ]
            low = np.minimum(root_u, root_l)
            np.minimum.at(parent, root_u, low)
            np.minimum.at(parent, root_l, low)
            while True:
                grand = parent[parent]
                if np.array_equal(grand, parent):
                    break
                parent = grand
    roots, compact = np.unique(parent, return_inverse=True)
    return compact.astype(np.int32)[run_id], int(roots.size)


def component_stats(ids: np.ndarray, count: int, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-component `(area, label)` arrays for ids from `label_components`."""
    flat = ids.ravel()
    area = np.bincount(flat, minlength=count)
    value = np.zeros(count, dtype=labels.dtype)
    value[flat] = labels.ravel()
    return area, value


def shift(array: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    """`out[y, x] = array[y + dy, x + dx]`, with `fill` outside the raster."""
    out = np.full_like(array, fill)
    height, width = array.shape[:2]
    y0, y1 = max(0, -dy), min(height, height - dy)
    x0, x1 = max(0, -dx), min(width, width - dx)
    if y0 < y1 and x0 < x1:
        out[y0:y1, x0:x1] = array[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
    return out


NEIGHBORS4: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (0, -1), (-1, 0))
NEIGHBORS8: tuple[tuple[int, int], ...] = NEIGHBORS4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def dilate(mask: np.ndarray, radius: int = 1, *, square: bool = True) -> np.ndarray:
    """Grow a boolean mask by `radius` pixels (square or diamond footprint)."""
    out = mask
    for _ in range(max(0, int(radius))):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        if square:
            wide = grown.copy()
            wide[:, 1:] |= grown[:, :-1]
            wide[:, :-1] |= grown[:, 1:]
            grown = wide
        else:
            grown[:, 1:] |= out[:, :-1]
            grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def erode(mask: np.ndarray, radius: int = 1, *, square: bool = True) -> np.ndarray:
    """Shrink a boolean mask; pixels outside the raster count as set."""
    return ~dilate(~mask, radius, square=square)

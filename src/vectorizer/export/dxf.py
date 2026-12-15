"""DXF export from SVG path data.

Limitations (documented, not hidden):
- By default, document pixels are treated as DXF drawing units (1 unit = 1 px).
- Lines mode linearizes curves to LWPOLYLINE (default 8 segments per span).
- Spline mode writes cubic Bezier spans as SPLINE entities (degree 3) and
  straight spans as LINE. Fills and holes are still not represented.
- Transforms other than simple translate are approximated.
- Precision is controlled by `decimals` (default 3).

This is a native ASCII DXF writer — Inkscape is not required for DXF.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from pathlib import Path

from vectorizer.domain.document import VectorDocument, VectorPath
from vectorizer.domain.settings import DxfCurveMode, DxfLineDensity
from vectorizer.errors import ExportError
from vectorizer.export.size import physical_size

_COMMANDS = set("MmLlHhVvCcSsQqTtAaZz")


def dxf_line_samples(density: DxfLineDensity | str) -> int:
    """Polyline samples per curve span for LINES mode.

    Few is about 4, normal keeps the historic default of 8, many is about 16.
    Lines-and-arcs and splines do not use this count.
    """
    density = DxfLineDensity(density)
    if density == DxfLineDensity.FEW:
        return 4
    if density == DxfLineDensity.MANY:
        return 16
    return 8


def export_dxf(
    document: VectorDocument,
    destination: str | Path,
    *,
    curve_segments: int = 8,
    decimals: int = 3,
    flip_y: bool = True,
    curve_mode: DxfCurveMode | str = DxfCurveMode.LINES,
    line_density: DxfLineDensity | str | None = None,
    width_mm: float | None = None,
) -> Path:
    path = Path(destination)
    if path.exists() and path.is_dir():
        raise ExportError(f"Refusing to overwrite a directory: {path}")
    if not document.groups:
        raise ExportError("There is no vector geometry to export as DXF.")
    mode = DxfCurveMode(curve_mode)
    # Density overrides the sample count only for LINES. Arcs and splines keep
    # `curve_segments` (default 8) so those modes stay unchanged.
    if line_density is not None and mode == DxfCurveMode.LINES:
        curve_segments = dxf_line_samples(line_density)
    curve_segments = max(2, min(64, int(curve_segments)))
    decimals = 8 if width_mm is not None else max(0, min(8, int(decimals)))
    height = float(document.height) or 0.0

    entities: list[str] = []
    handle = 100
    for group in document.groups:
        for vp in group.paths:
            tx, ty = _parse_translate(vp.transform)
            if mode == DxfCurveMode.SPLINES:
                chunk, handle = _spline_entities(
                    vp,
                    handle=handle,
                    decimals=decimals,
                    flip_y=flip_y,
                    height=height,
                    translate=(tx, ty),
                    curve_segments=curve_segments,
                )
                entities.extend(chunk)
            elif mode == DxfCurveMode.LINES_AND_ARCS:
                chunk, handle = _line_arc_entities(
                    vp,
                    handle=handle,
                    decimals=decimals,
                    flip_y=flip_y,
                    height=height,
                    translate=(tx, ty),
                    curve_segments=curve_segments,
                )
                entities.extend(chunk)
            else:
                # One LWPOLYLINE per subpath. Flattening every M..Z into a single
                # ring used to bridge disconnected shapes with a spurious segment.
                for points, closed in _path_subpaths(vp.d, curve_segments=curve_segments):
                    if len(points) < 2:
                        continue
                    mapped = points
                    if flip_y:
                        mapped = [(x, height - y) for x, y in mapped]
                    if tx or ty:
                        mapped = [(x + tx, y + (-ty if flip_y else ty)) for x, y in mapped]
                    entities.append(
                        _lwpolyline(mapped, handle=handle, decimals=decimals, closed=closed)
                    )
                    handle += 1

    if not entities:
        raise ExportError("No convertible path geometry was found for DXF.")

    version = "AC1009"
    if mode == DxfCurveMode.SPLINES:
        version = "AC1015"
    elif mode == DxfCurveMode.LINES_AND_ARCS:
        version = "AC1015"
    if width_mm is not None:
        version = "AC1015"
        physical_size(document, width_mm)
        vx, vy, vw, vh = document.view_box or (0.0, 0.0, document.width, document.height)
        scale = width_mm / vw
        y_offset = vy + vh - height if flip_y else -vy
        entities = [
            _scale_entity(entity, scale, -vx, y_offset, max(decimals, 6))
            for entity in entities
        ]
    payload = _wrap_dxf(entities, version=version, millimeters=width_mm is not None)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".vectorizer-", suffix=".dxf", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle_f:
            handle_f.write(payload)
            handle_f.flush()
            os.fsync(handle_f.fileno())
        os.replace(tmp_name, path)
    except Exception as exc:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise ExportError(f"Could not write DXF: {exc}") from exc
    return path


def _parse_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return 0.0, 0.0
    match = re.search(r"translate\(\s*([-\d.]+)(?:[,\s]+([-\d.]+))?\s*\)", transform)
    if not match:
        return 0.0, 0.0
    x = float(match.group(1))
    y = float(match.group(2) or 0.0)
    return x, y


def _is_closed(d: str) -> bool:
    return bool(re.search(r"[Zz]\s*$", d.strip()))


def _spline_entities(
    path: VectorPath,
    *,
    handle: int,
    decimals: int,
    flip_y: bool,
    height: float,
    translate: tuple[float, float],
    curve_segments: int,
) -> tuple[list[str], int]:
    """Cubic spans become SPLINE entities. Lines become LINE. Fills are omitted."""
    entities: list[str] = []
    tx, ty = translate

    def place(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        if flip_y:
            y = height - y
        x += tx
        y += -ty if flip_y else ty
        return x, y

    for kind, pts in _path_primitives(path.d, curve_segments=curve_segments):
        mapped = [place(point) for point in pts]
        if kind == "line" and len(mapped) >= 2:
            entities.append(_line_entity(mapped[0], mapped[1], handle=handle, decimals=decimals))
            handle += 1
        elif kind == "cubic" and len(mapped) == 4:
            entities.append(_spline_entity(mapped, handle=handle, decimals=decimals))
            handle += 1
    return entities, handle


def _line_arc_entities(
    path: VectorPath,
    *,
    handle: int,
    decimals: int,
    flip_y: bool,
    height: float,
    translate: tuple[float, float],
    curve_segments: int,
) -> tuple[list[str], int]:
    """Emit LINE + circular ARC. Ellipses/cubics fall back to sampled lines."""
    entities: list[str] = []
    tx, ty = translate

    def place(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        if flip_y:
            y = height - y
        x += tx
        y += -ty if flip_y else ty
        return x, y

    for kind, payload in _path_primitives(
        path.d, curve_segments=curve_segments, keep_circular_arcs=True
    ):
        if kind == "arc":
            # payload: (cx, cy, radius, start_deg_svg, end_deg_svg, sweep_ccw_svg)
            cx, cy, radius, start_deg, end_deg, sweep_ccw = payload
            centre = place((cx, cy))
            # Y-flip reverses the arc direction: SVG CCW becomes CAD CW.
            if flip_y:
                start_deg = -start_deg
                end_deg = -end_deg
                sweep_ccw = not sweep_ccw
            start_deg = _norm_deg(start_deg)
            end_deg = _norm_deg(end_deg)
            # DXF ARC always goes CCW from start to end.
            if not sweep_ccw:
                start_deg, end_deg = end_deg, start_deg
            entities.append(
                _arc_entity(
                    centre,
                    float(radius),
                    start_deg,
                    end_deg,
                    handle=handle,
                    decimals=decimals,
                )
            )
            handle += 1
            continue
        mapped = [place(point) for point in payload]
        if kind == "line" and len(mapped) >= 2:
            entities.append(_line_entity(mapped[0], mapped[1], handle=handle, decimals=decimals))
            handle += 1
        elif kind == "cubic" and len(mapped) == 4:
            # Approximate cubic with short line segments.
            samples = _sample_curve(mapped[0], [mapped[1], mapped[2]], mapped[3], curve_segments)
            prev = mapped[0]
            for point in samples:
                entities.append(_line_entity(prev, point, handle=handle, decimals=decimals))
                handle += 1
                prev = point
    return entities, handle


def _norm_deg(angle: float) -> float:
    value = float(angle) % 360.0
    if value < 0:
        value += 360.0
    return value


def _arc_entity(
    centre: tuple[float, float],
    radius: float,
    start_deg: float,
    end_deg: float,
    *,
    handle: int,
    decimals: int,
) -> str:
    return "\n".join(
        [
            "0",
            "ARC",
            "5",
            f"{handle:X}",
            "8",
            "0",
            "10",
            _fmt(centre[0], decimals),
            "20",
            _fmt(centre[1], decimals),
            "30",
            "0.0",
            "40",
            _fmt(radius, decimals),
            "50",
            _fmt(start_deg, decimals),
            "51",
            _fmt(end_deg, decimals),
        ]
    )


def _path_primitives(
    d: str,
    *,
    curve_segments: int,
    keep_circular_arcs: bool = False,
) -> list[tuple[str, list]]:
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    if not tokens:
        return []
    out: list[tuple[str, list]] = []
    cx = cy = 0.0
    start = (0.0, 0.0)
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    i = 0

    def take_float() -> float:
        nonlocal i
        value = float(tokens[i])
        i += 1
        return value

    while i < len(tokens):
        tok = tokens[i]
        if tok in _COMMANDS:
            cmd = tok
            i += 1
        else:
            cmd = last_cmd
            if not cmd:
                break
        absolute = cmd.isupper()
        op = cmd.upper()
        if op == "M":
            x, y = take_float(), take_float()
            if not absolute:
                x += cx
                y += cy
            cx, cy = x, y
            start = (cx, cy)
            last_cmd = "L" if absolute else "l"
            last_ctrl = None
            continue
        if op == "Z":
            if abs(cx - start[0]) > 1e-6 or abs(cy - start[1]) > 1e-6:
                out.append(("line", [(cx, cy), start]))
            cx, cy = start
            last_ctrl = None
            last_cmd = cmd
            continue
        if op in {"L", "H", "V"}:
            if op == "L":
                x, y = take_float(), take_float()
                if not absolute:
                    x += cx
                    y += cy
            elif op == "H":
                x = take_float()
                if not absolute:
                    x += cx
                y = cy
            else:
                y = take_float()
                if not absolute:
                    y += cy
                x = cx
            out.append(("line", [(cx, cy), (x, y)]))
            cx, cy = x, y
            last_ctrl = None
        elif op == "C":
            x1, y1 = take_float(), take_float()
            x2, y2 = take_float(), take_float()
            x, y = take_float(), take_float()
            if not absolute:
                x1, y1, x2, y2, x, y = x1 + cx, y1 + cy, x2 + cx, y2 + cy, x + cx, y + cy
            out.append(("cubic", [(cx, cy), (x1, y1), (x2, y2), (x, y)]))
            last_ctrl = (x2, y2)
            cx, cy = x, y
        elif op == "S":
            x2, y2 = take_float(), take_float()
            x, y = take_float(), take_float()
            if not absolute:
                x2, y2, x, y = x2 + cx, y2 + cy, x + cx, y + cy
            if last_ctrl and last_cmd.upper() in {"C", "S"}:
                x1 = 2 * cx - last_ctrl[0]
                y1 = 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            out.append(("cubic", [(cx, cy), (x1, y1), (x2, y2), (x, y)]))
            last_ctrl = (x2, y2)
            cx, cy = x, y
        elif op in {"Q", "T"}:
            if op == "Q":
                qx, qy = take_float(), take_float()
                x, y = take_float(), take_float()
                if not absolute:
                    qx, qy, x, y = qx + cx, qy + cy, x + cx, y + cy
            else:
                x, y = take_float(), take_float()
                if not absolute:
                    x, y = x + cx, y + cy
                if last_ctrl and last_cmd.upper() in {"Q", "T"}:
                    qx = 2 * cx - last_ctrl[0]
                    qy = 2 * cy - last_ctrl[1]
                else:
                    qx, qy = cx, cy
            c1 = (cx + 2.0 / 3.0 * (qx - cx), cy + 2.0 / 3.0 * (qy - cy))
            c2 = (x + 2.0 / 3.0 * (qx - x), y + 2.0 / 3.0 * (qy - y))
            out.append(("cubic", [(cx, cy), c1, c2, (x, y)]))
            last_ctrl = (qx, qy)
            cx, cy = x, y
        elif op == "A":
            rx, ry = take_float(), take_float()
            x_axis = take_float()
            large = bool(take_float())
            sweep = bool(take_float())
            x, y = take_float(), take_float()
            if not absolute:
                x, y = x + cx, y + cy
            circular = keep_circular_arcs and abs(abs(rx) - abs(ry)) <= 1e-6 * max(1.0, abs(rx), abs(ry))
            if circular:
                arc = _circular_arc_params((cx, cy), abs(rx), x_axis, large, sweep, (x, y))
                if arc is not None:
                    out.append(("arc", list(arc)))
                    cx, cy = x, y
                    last_ctrl = None
                    last_cmd = cmd
                    continue
            samples = _sample_arc((cx, cy), rx, ry, x_axis, large, sweep, (x, y), curve_segments)
            prev = (cx, cy)
            for point in samples:
                out.append(("line", [prev, point]))
                prev = point
            cx, cy = x, y
            last_ctrl = None
        else:
            break
        last_cmd = cmd
    return out


def _circular_arc_params(
    p0: tuple[float, float],
    radius: float,
    x_axis: float,
    large: bool,
    sweep: bool,
    p1: tuple[float, float],
) -> tuple[float, float, float, float, float, bool] | None:
    """Return (cx, cy, r, start_deg, end_deg, sweep_ccw) for a circular SVG arc."""
    if radius < 1e-9:
        return None
    # Reuse elliptical centre math with rx=ry.
    samples_meta = _arc_center(p0, radius, radius, x_axis, large, sweep, p1)
    if samples_meta is None:
        return None
    cx, cy, start_ang, delta = samples_meta
    start_deg = math.degrees(start_ang)
    end_deg = math.degrees(start_ang + delta)
    # SVG sweep=1 is positive angle in y-down space (clockwise on screen).
    # For DXF we track mathematical CCW in the same SVG coordinate system first.
    sweep_ccw = delta > 0
    return (cx, cy, radius, start_deg, end_deg, sweep_ccw)


def _arc_center(
    p0: tuple[float, float],
    rx: float,
    ry: float,
    x_axis: float,
    large: bool,
    sweep: bool,
    p1: tuple[float, float],
) -> tuple[float, float, float, float] | None:
    """SVG arc centre parameterization → (cx, cy, start_ang, delta_ang)."""
    x1, y1 = p0
    x2, y2 = p1
    if abs(rx) < 1e-9 or abs(ry) < 1e-9 or (abs(x1 - x2) < 1e-12 and abs(y1 - y2) < 1e-12):
        return None
    rx = abs(float(rx))
    ry = abs(float(ry))
    phi = math.radians(float(x_axis) % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)
    dx = (x1 - x2) / 2.0
    dy = (y1 - y2) / 2.0
    x1p = cos_phi * dx + sin_phi * dy
    y1p = -sin_phi * dx + cos_phi * dy
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale
    rx_sq = rx * rx
    ry_sq = ry * ry
    x1p_sq = x1p * x1p
    y1p_sq = y1p * y1p
    denom = rx_sq * y1p_sq + ry_sq * x1p_sq
    if denom == 0.0:
        return None
    num = rx_sq * ry_sq - denom
    coeff = math.sqrt(max(0.0, num / denom))
    if large == sweep:
        coeff = -coeff
    cxp = coeff * (rx * y1p) / ry
    cyp = coeff * (-(ry * x1p) / rx)
    cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) / 2.0
    cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) / 2.0

    def _angle(ux: float, uy: float, vx: float, vy: float) -> float:
        n = math.hypot(ux, uy) * math.hypot(vx, vy)
        if n == 0.0:
            return 0.0
        cos_a = max(-1.0, min(1.0, (ux * vx + uy * vy) / n))
        ang = math.acos(cos_a)
        if ux * vy - uy * vx < 0.0:
            ang = -ang
        return ang

    start_ang = _angle(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    delta = _angle(
        (x1p - cxp) / rx,
        (y1p - cyp) / ry,
        (-x1p - cxp) / rx,
        (-y1p - cyp) / ry,
    )
    if not sweep and delta > 0.0:
        delta -= 2.0 * math.pi
    elif sweep and delta < 0.0:
        delta += 2.0 * math.pi
    return cx, cy, start_ang, delta


def _line_entity(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    handle: int,
    decimals: int,
) -> str:
    return "\n".join(
        [
            "0",
            "LINE",
            "5",
            f"{handle:X}",
            "8",
            "0",
            "10",
            _fmt(start[0], decimals),
            "20",
            _fmt(start[1], decimals),
            "30",
            "0.0",
            "11",
            _fmt(end[0], decimals),
            "21",
            _fmt(end[1], decimals),
            "31",
            "0.0",
        ]
    )


def _spline_entity(
    controls: list[tuple[float, float]],
    *,
    handle: int,
    decimals: int,
) -> str:
    """One clamped cubic Bezier as an AutoCAD SPLINE (degree 3, 4 controls)."""
    knots = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
    lines = [
        "0",
        "SPLINE",
        "5",
        f"{handle:X}",
        "8",
        "0",
        "100",
        "AcDbEntity",
        "100",
        "AcDbSpline",
        "70",
        "8",
        "71",
        "3",
        "72",
        str(len(knots)),
        "73",
        str(len(controls)),
        "74",
        "0",
        "42",
        "0.0000001",
        "43",
        "0.0000001",
        "44",
        "0.0000001",
    ]
    for knot in knots:
        lines.extend(["40", _fmt(knot, 1)])
    for x, y in controls:
        lines.extend(["10", _fmt(x, decimals), "20", _fmt(y, decimals), "30", "0.0"])
    return "\n".join(lines)


def _sample_curve(
    p0: tuple[float, float],
    controls: list[tuple[float, float]],
    p1: tuple[float, float],
    segments: int,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, segments + 1):
        t = i / segments
        if len(controls) == 2:
            c1, c2 = controls
            x = (
                (1 - t) ** 3 * p0[0]
                + 3 * (1 - t) ** 2 * t * c1[0]
                + 3 * (1 - t) * t**2 * c2[0]
                + t**3 * p1[0]
            )
            y = (
                (1 - t) ** 3 * p0[1]
                + 3 * (1 - t) ** 2 * t * c1[1]
                + 3 * (1 - t) * t**2 * c2[1]
                + t**3 * p1[1]
            )
        elif len(controls) == 1:
            c1 = controls[0]
            x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c1[0] + t**2 * p1[0]
            y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c1[1] + t**2 * p1[1]
        else:
            x = p0[0] + (p1[0] - p0[0]) * t
            y = p0[1] + (p1[1] - p0[1]) * t
        pts.append((x, y))
    return pts


def _sample_arc(
    p0: tuple[float, float],
    rx: float,
    ry: float,
    x_axis: float,
    large: bool,
    sweep: bool,
    p1: tuple[float, float],
    segments: int,
) -> list[tuple[float, float]]:
    """Sample an SVG elliptical arc (endpoint parameterization → polyline).

    Implements the W3C SVG center parameterization (implnote F.6). Degenerate
    radii fall back to a straight segment to the endpoint.
    """
    x1, y1 = p0
    x2, y2 = p1
    if abs(rx) < 1e-9 or abs(ry) < 1e-9 or (abs(x1 - x2) < 1e-12 and abs(y1 - y2) < 1e-12):
        return [p1]

    rx = abs(float(rx))
    ry = abs(float(ry))
    phi = math.radians(float(x_axis) % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)

    # Step 1: compute (x1', y1')
    dx = (x1 - x2) / 2.0
    dy = (y1 - y2) / 2.0
    x1p = cos_phi * dx + sin_phi * dy
    y1p = -sin_phi * dx + cos_phi * dy

    # Step 2: ensure radii are large enough
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale

    rx_sq = rx * rx
    ry_sq = ry * ry
    x1p_sq = x1p * x1p
    y1p_sq = y1p * y1p
    denom = rx_sq * y1p_sq + ry_sq * x1p_sq
    if denom == 0.0:
        return [p1]
    num = rx_sq * ry_sq - denom
    coeff = math.sqrt(max(0.0, num / denom))
    if large == sweep:
        coeff = -coeff
    cxp = coeff * (rx * y1p) / ry
    cyp = coeff * (-(ry * x1p) / rx)

    # Step 3: center in original coords
    cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) / 2.0
    cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) / 2.0

    def _angle(ux: float, uy: float, vx: float, vy: float) -> float:
        n = math.hypot(ux, uy) * math.hypot(vx, vy)
        if n == 0.0:
            return 0.0
        cos_a = max(-1.0, min(1.0, (ux * vx + uy * vy) / n))
        ang = math.acos(cos_a)
        if ux * vy - uy * vx < 0.0:
            ang = -ang
        return ang

    start_ang = _angle(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    delta = _angle(
        (x1p - cxp) / rx,
        (y1p - cyp) / ry,
        (-x1p - cxp) / rx,
        (-y1p - cyp) / ry,
    )
    if not sweep and delta > 0.0:
        delta -= 2.0 * math.pi
    elif sweep and delta < 0.0:
        delta += 2.0 * math.pi

    pts: list[tuple[float, float]] = []
    for i in range(1, segments + 1):
        t = i / segments
        ang = start_ang + t * delta
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        x = cos_phi * rx * cos_a - sin_phi * ry * sin_a + cx
        y = sin_phi * rx * cos_a + cos_phi * ry * sin_a + cy
        pts.append((x, y))
    # Ensure the final sample lands exactly on the SVG endpoint.
    pts[-1] = p1
    return pts


def sample_path_points(d: str, *, curve_segments: int = 8) -> list[tuple[float, float]]:
    """Flatten an SVG path to points. Prefer `sample_path_subpaths` for holes."""
    points: list[tuple[float, float]] = []
    for ring, _closed in _path_subpaths(d, curve_segments=curve_segments):
        points.extend(ring)
    return points


def sample_path_subpaths(
    d: str, *, curve_segments: int = 8
) -> list[tuple[list[tuple[float, float]], bool]]:
    """Return (ring, closed) pairs for each M..Z subpath."""
    return _path_subpaths(d, curve_segments=curve_segments)


def _path_subpaths(
    d: str, *, curve_segments: int
) -> list[tuple[list[tuple[float, float]], bool]]:
    """Split path data on every moveto so disconnected shapes stay separate."""
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    if not tokens:
        return []
    rings: list[tuple[list[tuple[float, float]], bool]] = []
    points: list[tuple[float, float]] = []
    cx = cy = 0.0
    start = (0.0, 0.0)
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    closed = False
    i = 0

    def take_float() -> float:
        nonlocal i
        value = float(tokens[i])
        i += 1
        return value

    def flush() -> None:
        nonlocal points, closed
        if len(points) >= 2:
            rings.append((points, closed or _same_point(points[0], points[-1])))
        points = []
        closed = False

    while i < len(tokens):
        tok = tokens[i]
        if tok in _COMMANDS:
            cmd = tok
            i += 1
        else:
            cmd = last_cmd
            if not cmd:
                break
        absolute = cmd.isupper()
        op = cmd.upper()
        if op == "M":
            flush()
            x, y = take_float(), take_float()
            if not absolute:
                x += cx
                y += cy
            cx, cy = x, y
            start = (cx, cy)
            points.append((cx, cy))
            last_cmd = "L" if absolute else "l"
            last_ctrl = None
            # Implicit lineto pairs after a moveto belong to this subpath.
            while i < len(tokens) and tokens[i] not in _COMMANDS:
                x, y = take_float(), take_float()
                if not absolute:
                    x += cx
                    y += cy
                cx, cy = x, y
                points.append((cx, cy))
            continue
        if op == "L":
            x, y = take_float(), take_float()
            if not absolute:
                x += cx
                y += cy
            cx, cy = x, y
            points.append((cx, cy))
            last_ctrl = None
        elif op == "H":
            x = take_float()
            if not absolute:
                x += cx
            cx = x
            points.append((cx, cy))
            last_ctrl = None
        elif op == "V":
            y = take_float()
            if not absolute:
                y += cy
            cy = y
            points.append((cx, cy))
            last_ctrl = None
        elif op == "C":
            x1, y1 = take_float(), take_float()
            x2, y2 = take_float(), take_float()
            x, y = take_float(), take_float()
            if not absolute:
                x1, y1, x2, y2, x, y = x1 + cx, y1 + cy, x2 + cx, y2 + cy, x + cx, y + cy
            points.extend(
                _sample_curve((cx, cy), [(x1, y1), (x2, y2)], (x, y), curve_segments)
            )
            last_ctrl = (x2, y2)
            cx, cy = x, y
        elif op == "S":
            x2, y2 = take_float(), take_float()
            x, y = take_float(), take_float()
            if not absolute:
                x2, y2, x, y = x2 + cx, y2 + cy, x + cx, y + cy
            if last_ctrl and last_cmd.upper() in {"C", "S"}:
                x1 = 2 * cx - last_ctrl[0]
                y1 = 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            points.extend(
                _sample_curve((cx, cy), [(x1, y1), (x2, y2)], (x, y), curve_segments)
            )
            last_ctrl = (x2, y2)
            cx, cy = x, y
        elif op == "Q":
            x1, y1 = take_float(), take_float()
            x, y = take_float(), take_float()
            if not absolute:
                x1, y1, x, y = x1 + cx, y1 + cy, x + cx, y + cy
            points.extend(_sample_curve((cx, cy), [(x1, y1)], (x, y), curve_segments))
            last_ctrl = (x1, y1)
            cx, cy = x, y
        elif op == "T":
            x, y = take_float(), take_float()
            if not absolute:
                x, y = x + cx, y + cy
            if last_ctrl and last_cmd.upper() in {"Q", "T"}:
                x1 = 2 * cx - last_ctrl[0]
                y1 = 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            points.extend(_sample_curve((cx, cy), [(x1, y1)], (x, y), curve_segments))
            last_ctrl = (x1, y1)
            cx, cy = x, y
        elif op == "A":
            rx, ry = take_float(), take_float()
            x_axis = take_float()
            large = bool(take_float())
            sweep = bool(take_float())
            x, y = take_float(), take_float()
            if not absolute:
                x, y = x + cx, y + cy
            points.extend(
                _sample_arc((cx, cy), rx, ry, x_axis, large, sweep, (x, y), curve_segments)
            )
            cx, cy = x, y
            last_ctrl = None
        elif op == "Z":
            points.append(start)
            cx, cy = start
            closed = True
            last_ctrl = None
            flush()
        else:
            break
        last_cmd = cmd
    flush()
    return rings


def _same_point(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6


def _path_to_points(path: VectorPath, *, curve_segments: int) -> list[tuple[float, float]]:
    return sample_path_points(path.d, curve_segments=curve_segments)


def _fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _lwpolyline(
    points: list[tuple[float, float]],
    *,
    handle: int,
    decimals: int,
    closed: bool,
) -> str:
    lines = [
        "0",
        "LWPOLYLINE",
        "5",
        f"{handle:X}",
        "8",
        "0",
        "90",
        str(len(points)),
        "70",
        "1" if closed else "0",
    ]
    for x, y in points:
        lines.extend(["10", _fmt(x, decimals), "20", _fmt(y, decimals)])
    return "\n".join(lines)


def _scale_entity(
    entity: str, scale: float, x_offset: float, y_offset: float, decimals: int
) -> str:
    lines = entity.split("\n")
    kind = lines[1]
    for i in range(0, len(lines), 2):
        code = lines[i]
        if code in {"10", "11"}:
            lines[i + 1] = _fmt((float(lines[i + 1]) + x_offset) * scale, decimals)
        elif code in {"20", "21"}:
            lines[i + 1] = _fmt((float(lines[i + 1]) + y_offset) * scale, decimals)
        elif code == "40" and kind == "ARC":
            lines[i + 1] = _fmt(float(lines[i + 1]) * scale, decimals)
    return "\n".join(lines)


def _wrap_dxf(
    entities: list[str], *, version: str = "AC1009", millimeters: bool = False
) -> str:
    header = f"""0
SECTION
2
HEADER
9
$ACADVER
1
{version}
9
$INSUNITS
70
{4 if millimeters else 0}
0
ENDSEC
0
SECTION
2
TABLES
0
ENDSEC
0
SECTION
2
BLOCKS
0
ENDSEC
0
SECTION
2
ENTITIES
"""
    footer = """0
ENDSEC
0
EOF
"""
    return header + "\n".join(entities) + "\n" + footer

#!/usr/bin/env python3
"""Ground-truth geometry benchmark for Automatic tracing.

Vector scenes are rasterized with anti-aliasing (plus JPEG and soft/noisy
variants), traced, and compared with the original geometry at 4x
supersampling. `disp` is the mismatched area divided by the scene's edge
length (mean edge displacement in source pixels); `gross` is the share of the
image (per mille) wrong by more than a pixel (lost or merged shapes).
"""
from __future__ import annotations
import argparse
import io
import json
import math
import os
import re
import sys
import time
import traceback
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtWidgets import QApplication
app = QApplication.instance() or QApplication([])
from vectorizer.raster.color import srgb_u8_to_lab
from vectorizer.svg.render import render_svg_rgba
from vectorizer.raster.analyzer import analyze_image
from vectorizer.vectorize.dispatch import trace_prepared

S = 4


def svg(w, h, body, bg="#ffffff"):
    rect = f'<rect width="{w}" height="{h}" fill="{bg}"/>' if bg else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{rect}{body}</svg>'


def star(cx, cy, r, k=0.42, n=5, rot=-90):
    pts = []
    for i in range(2 * n):
        a = math.radians(rot + i * 180 / n)
        rr = r if i % 2 == 0 else r * k
        pts.append(f"{cx + rr * math.cos(a):.2f},{cy + rr * math.sin(a):.2f}")
    return " ".join(pts)


def scenes():
    out = {}
    # 1 flat logo: shared boundaries, ring, circle, triangle (Vector Magic style)
    out["logo"] = svg(512, 512, """
<rect x="0" y="0" width="512" height="512" fill="#6f91a8"/>
<rect x="48" y="48" width="416" height="416" fill="#ebb81a"/>
<circle cx="255" cy="255" r="167" fill="#ffffff"/>
<circle cx="255" cy="255" r="120" fill="#ebb81a"/>
<circle cx="255" cy="255" r="72" fill="#ffffff"/>
<rect x="232" y="232" width="232" height="232" fill="#6f91a8"/>
<path d="M280 280 L430 280 L280 430 Z" fill="#ffffff"/>
<path d="M464 314 L464 464 L314 464 Z" fill="#ffffff"/>""")
    # 2 transparent badge icon
    out["badge_alpha"] = svg(512, 512, """
<circle cx="256" cy="256" r="250" fill="#1a8fee"/>
<path d="M95 268 L256 107 L417 268" fill="none" stroke="#ffffff" stroke-width="26" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M135 290 L256 170 L377 290 L377 400 Q377 412 365 412 L288 412 L288 345 Q288 335 278 335 L234 335 Q224 335 224 345 L224 412 L147 412 Q135 412 135 400 Z" fill="#ffffff"/>""", bg=None)
    # 3 text
    out["text"] = svg(512, 512, """
<rect x="0" y="0" width="512" height="170" fill="#ffffff"/>
<rect x="0" y="170" width="512" height="170" fill="#0c3b6e"/>
<rect x="0" y="340" width="512" height="172" fill="#f7e98a"/>
<text x="20" y="70" font-family="DejaVu Sans" font-weight="bold" font-size="56" fill="#111111">Vector&amp;89</text>
<text x="20" y="110" font-family="DejaVu Serif" font-size="28" fill="#b3261e">Hamburgefonts ÄÖÜ ß</text>
<text x="20" y="150" font-family="DejaVu Sans" font-size="16" fill="#111111">abc xyz Il1 O0 rn m — small text 0123456789</text>
<text x="20" y="245" font-family="DejaVu Serif" font-weight="bold" font-size="60" fill="#ffe01b">Glyph@%</text>
<text x="20" y="300" font-family="DejaVu Sans" font-size="22" fill="#7fe3ff">QqPp AaBb µm² Stroke Fill</text>
<text x="20" y="420" font-family="DejaVu Sans" font-size="72" fill="#8a1c1c">RS&amp;g</text>
<text x="20" y="480" font-family="DejaVu Sans" font-weight="bold" font-size="13" fill="#1b5e20">tiny bold text iIl1 O0 abc xyz 2468</text>""")
    # 4 thin lines
    lines = ""
    for i, wd in enumerate([0.75, 1, 1.5, 2, 3, 5, 8]):
        y = 30 + i * 22
        lines += f'<line x1="30" y1="{y}" x2="240" y2="{y + 7}" stroke="#000" stroke-width="{wd}"/>'
        lines += f'<line x1="{270 + i * 32}" y1="24" x2="{300 + i * 32}" y2="180" stroke="#000" stroke-width="{wd}"/>'
        lines += f'<circle cx="130" cy="330" r="{18 + i * 14}" fill="none" stroke="#000" stroke-width="{wd}"/>'
        lines += f'<path d="M270 {230 + i * 36} C330 {180 + i * 36} 390 {290 + i * 36} 490 {225 + i * 36}" fill="none" stroke="#000" stroke-width="{wd}" stroke-linecap="round"/>'
    out["lines"] = svg(512, 512, lines)
    # 5 organic blobs, similar hues, shared edges
    out["organic"] = svg(512, 512, """
<rect width="512" height="512" fill="#8ecae6"/>
<path d="M0 300 C80 240 150 330 240 280 C330 230 400 300 512 250 L512 512 L0 512 Z" fill="#5fb760"/>
<path d="M0 380 C100 330 200 420 300 370 C380 330 450 400 512 360 L512 512 L0 512 Z" fill="#43a047"/>
<path d="M0 250 L90 150 L160 220 L250 110 L340 230 L420 160 L512 260 L512 300 C400 300 330 230 240 280 C150 330 80 240 0 300 Z" fill="#5c6bc0"/>
<ellipse cx="250" cy="430" rx="130" ry="48" fill="#29b6f6"/>
<ellipse cx="250" cy="430" rx="95" ry="30" fill="#4fc3f7"/>
<circle cx="400" cy="90" r="46" fill="#ffe082"/>
<circle cx="400" cy="90" r="34" fill="#fff59d"/>
<path d="M60 90 C60 60 110 60 110 80 C140 70 160 100 130 112 L70 112 C40 112 40 90 60 90 Z" fill="#ffffff"/>
<path d="M100 400 C80 360 130 330 150 365 C185 350 200 400 170 420 C150 450 100 440 100 400 Z" fill="#2e7d32"/>""")
    # 6 cel: fills with dark outlines
    cel = """
<circle cx="170" cy="180" r="110" fill="#e53935" stroke="#1a1a1a" stroke-width="6"/>
<path d="M250 330 C300 250 420 260 450 340 C480 420 380 480 300 450 C240 430 220 380 250 330 Z" fill="#00695c" stroke="#1a1a1a" stroke-width="5"/>
<path d="M300 60 L470 90 L440 210 L330 200 Z" fill="#fbc02d" stroke="#1a1a1a" stroke-width="4" stroke-linejoin="round"/>
<path d="M60 360 Q120 300 180 360 T300 360" fill="none" stroke="#1a1a1a" stroke-width="3" stroke-linecap="round"/>
<path d="M60 400 Q140 470 220 420" fill="none" stroke="#1a1a1a" stroke-width="2" stroke-linecap="round"/>
<circle cx="140" cy="160" r="26" fill="#ffffff" stroke="#1a1a1a" stroke-width="4"/>
<circle cx="146" cy="164" r="10" fill="#1a1a1a"/>
<circle cx="150" cy="160" r="3" fill="#ffffff"/>
<path d="M190 220 L250 205 L205 250 Z" fill="#f9a825" stroke="#1a1a1a" stroke-width="4" stroke-linejoin="round"/>
<path d="M330 330 C350 310 380 315 395 335" fill="none" stroke="#1a1a1a" stroke-width="2.5" stroke-linecap="round"/>
<path d="M345 380 C365 400 395 395 410 375" fill="none" stroke="#1a1a1a" stroke-width="1.5" stroke-linecap="round"/>"""
    out["cel"] = svg(512, 512, cel)
    # 7 sharp corners
    out["sharp"] = svg(512, 512, f"""
<polygon points="{star(130, 130, 110)}" fill="#fb8c00"/>
<polygon points="{star(380, 130, 110, k=0.2, n=8)}" fill="#111111"/>
<polygon points="256,270 490,490 22,490" fill="#0052cc"/>
<polygon points="256,330 400,470 112,470" fill="#ffffff"/>
<polygon points="256,385 300,455 212,455" fill="#d81b60"/>
<polygon points="20,270 120,275 24,300" fill="#00a86b"/>
<polygon points="492,270 392,275 488,300" fill="#00a86b"/>
<rect x="236" y="20" width="40" height="40" fill="#7b1fa2"/>
<rect x="231" y="80" width="50" height="50" rx="10" fill="#7b1fa2"/>""")
    # 8 small icon (logo at 96 px)
    out["small"] = out["logo"].replace('width="512" height="512" viewBox', 'width="96" height="96" viewBox', 1)
    # 9 cutout cel on transparent bg
    out["cel_alpha"] = svg(512, 512, cel, bg=None)
    return out


def comp(a, bg):
    al = a[..., 3:4].astype(np.float32) / 255
    return a[..., :3].astype(np.float32) * al + bg * (1 - al)


def dE(a, b):
    ds = []
    for bg in (255.0, 128.0):
        d = srgb_u8_to_lab(comp(a, bg)) - srgb_u8_to_lab(comp(b, bg))
        ds.append(np.sqrt((d * d).sum(-1)))
    return np.maximum(*ds)


def make_input(gt_hi, w, h, variant):
    img = Image.fromarray(gt_hi, "RGBA").resize((w, h), Image.Resampling.BOX)
    if variant == "png":
        return img
    if variant == "jpg":
        flat = Image.new("RGB", img.size, "white"); flat.paste(img, mask=img.getchannel("A"))
        buf = io.BytesIO(); flat.save(buf, "JPEG", quality=82); buf.seek(0)
        out = Image.open(buf); out.load(); return out.convert("RGBA")
    if variant == "ai":  # soft + noisy like generated art
        flat = Image.new("RGB", img.size, "white"); flat.paste(img, mask=img.getchannel("A"))
        flat = flat.filter(ImageFilter.GaussianBlur(0.7))
        arr = np.asarray(flat, np.float32)
        rng = np.random.default_rng(7)
        arr = arr + rng.normal(0, 2.5, arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    raise ValueError(variant)


def evaluate(gt_svg, w, h, traced_svg, flat_bg):
    gt = render_svg_rgba(gt_svg, w * S, h * S)
    tr = render_svg_rgba(traced_svg, w * S, h * S)
    if flat_bg:  # jpg/ai variants were flattened on white; compare flattened
        for arr in (gt, tr):
            c = comp(arr, 255.0); arr[..., :3] = np.clip(c + 0.5, 0, 255).astype(np.uint8); arr[..., 3] = 255
    d = dE(gt, tr)
    mis = d > 0.05
    g = srgb_u8_to_lab(comp(gt, 128.0)); ga = gt[..., 3].astype(np.float32) / 255
    ex = (np.sqrt(((g[:, 1:] - g[:, :-1]) ** 2).sum(-1)) > 0.05) | (np.abs(ga[:, 1:] - ga[:, :-1]) > 0.2)
    ey = (np.sqrt(((g[1:] - g[:-1]) ** 2).sum(-1)) > 0.05) | (np.abs(ga[1:] - ga[:-1]) > 0.2)
    L = (ex.sum() + ey.sum()) / S * 0.79  # manhattan->euclid approx
    area = mis.sum() / (S * S)
    thick = np.asarray(Image.fromarray((mis * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(2 * S + 1))) > 0
    grown = np.asarray(Image.fromarray((thick * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * S + 1))) > 0
    gross = (grown & mis).sum() / (S * S)
    return dict(disp=area / max(L, 1.0), gross=gross / (w * h) * 1000, de=float(d.mean()) * 100)


def nodes_of(svg_text):
    return len(re.findall(r"[MLCQAHVZmlcqahvz]", " ".join(re.findall(r' d="([^"]*)"', svg_text))))


def auto_trace(img):
    an = analyze_image(img)
    res = trace_prepared(img, an.suggested, content_kind=an.content_kind.value)
    return res.document.raw_svg, f"{an.content_kind.value[:6]}/{res.backend_name[:6]}/p{len(an.suggested.palette)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="latest", help="output folder under benchmark_results/geometry")
    ap.add_argument("--variants", default="png,jpg,ai")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    tracer = auto_trace
    base = ROOT / "benchmark_results" / "geometry" / args.tag
    base.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, gt_svg in scenes().items():
        if args.only and not re.search(args.only, name):
            continue
        w = int(re.search(r'width="(\d+)"', gt_svg).group(1)); h = int(re.search(r'height="(\d+)"', gt_svg).group(1))
        gt_hi = render_svg_rgba(gt_svg, w * S, h * S)
        (base / f"{name}.gt.svg").write_text(gt_svg)
        for variant in args.variants.split(","):
            if variant != "png" and name in ("badge_alpha", "cel_alpha"):
                continue
            img = make_input(gt_hi, w, h, variant)
            img.save(base / f"{name}.{variant}.in.png")
            t0 = time.perf_counter()
            try:
                out, info = tracer(img)
            except Exception as exc:
                print(f"FAIL {name}.{variant}: {exc}"); traceback.print_exc(); continue
            dt = time.perf_counter() - t0
            (base / f"{name}.{variant}.svg").write_text(out)
            m = evaluate(gt_svg, w, h, out, flat_bg=variant != "png")
            row = dict(scene=name, variant=variant, info=info, paths=out.count("<path") + out.count("<circle") + out.count("<rect") - (1 if "<rect" in out and False else 0),
                       nodes=nodes_of(out), kb=round(len(out) / 1024, 1), t=round(dt, 2), **{k: round(v, 3) for k, v in m.items()})
            rows.append(row)
            print(f"{name:12} {variant:3} {info:22} disp={row['disp']:.3f}px gross={row['gross']:7.2f}‰ dE={row['de']:.2f} paths={row['paths']:5} nodes={row['nodes']:6} kb={row['kb']:7} t={row['t']:5.1f}s", flush=True)
    if rows:
        print(f"MEAN disp={np.mean([r['disp'] for r in rows]):.3f} gross={np.mean([r['gross'] for r in rows]):.2f} dE={np.mean([r['de'] for r in rows]):.3f} paths={sum(r['paths'] for r in rows)} nodes={sum(r['nodes'] for r in rows)} t={sum(r['t'] for r in rows):.1f}s")
        (base / "gt.json").write_text(json.dumps(rows, indent=1))

if __name__ == "__main__":
    main()

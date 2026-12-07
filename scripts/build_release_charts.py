#!/usr/bin/env python3
"""Deterministic Publication-Grade SVG + 300 DPI PNG Release Chart Builder for ``gt-mlx-inkling2``.

Reads locked Wave 15 telemetry from ``data/wave15_audit_summary.json`` and
``data/calibration_loop_torque.json`` (plus ``data/waterfill_16k_kl_check.json`` when present)
and generates four light/dark-legible vector SVGs + 300 DPI anti-aliased PNGs in ``assets/``,
programmatically asserting ``xml_valid=True`` and ``0`` text bounding-box collisions on every SVG.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUT_DIR = ROOT / "assets"

# 300 DPI relative to 96 CSS px/inch SVG coordinates = 3.125x; 2x supersampling = 6.25x
PNG_DPI = 300
BASE_SCALE = PNG_DPI / 96.0  # 3.125
SUPERSAMPLE = 2
RENDER_SCALE = BASE_SCALE * SUPERSAMPLE  # 6.25

FONT_CANDIDATES_REGULAR = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)
FONT_CANDIDATES_BOLD = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def _load_font(px_size: float, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    target = max(8, int(round(px_size)))
    if bold:
        for fp in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
            p = Path(fp)
            if p.is_file():
                try:
                    idx = 1 if fp.endswith("Helvetica.ttc") else 0
                    return ImageFont.truetype(str(p), target, index=idx)
                except Exception:
                    return ImageFont.truetype(str(p), target)
    for fp in FONT_CANDIDATES_REGULAR:
        p = Path(fp)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), target, index=0)
            except Exception:
                continue
    return ImageFont.load_default()


def _hex_rgba(col: str, alpha: float = 1.0) -> tuple[int, int, int, int]:
    c = col.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (r, g, b, int(round(max(0.0, min(1.0, alpha)) * 255)))


def audit_svg_zero_text_overlap(svg_text: str) -> list[tuple[str, str]]:
    """Parse SVG XML and verify zero bounding-box collisions among horizontal <text> nodes."""
    root = ET.fromstring(svg_text)
    boxes: list[tuple[float, float, float, float, str]] = []
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = "".join(el.itertext()).strip()
        if not txt:
            continue
        if "rotate" in el.attrib.get("transform", ""):
            continue
        x = float(el.attrib.get("x", "0"))
        y = float(el.attrib.get("y", "0"))
        fs = float(el.attrib.get("font-size", "11").replace("px", ""))
        anchor = el.attrib.get("text-anchor", "start")
        w = max(4.0, len(txt) * fs * 0.54)
        h = fs * 0.85
        if anchor == "middle":
            x0, x1 = x - w / 2.0, x + w / 2.0
        elif anchor == "end":
            x0, x1 = x - w, x
        else:
            x0, x1 = x, x + w
        y0, y1 = y - h, y + 0.1 * fs
        boxes.append((x0, y0, x1, y1, txt))

    overlaps: list[tuple[str, str]] = []
    for i in range(len(boxes)):
        ax0, ay0, ax1, ay1, at = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1, bt = boxes[j]
            if (ax0 < bx1 - 1.0) and (ax1 > bx0 + 1.0) and (ay0 < by1 - 1.0) and (ay1 > by0 + 1.0):
                overlaps.append((at, bt))
    return overlaps


class DualCanvas:
    """Simultaneous deterministic vector SVG + 2x-supersampled 300 DPI PNG canvas."""

    def __init__(self, width: int, height: int, bg: str = "#f8fafc") -> None:
        self.w = int(width)
        self.h = int(height)
        self.s = RENDER_SCALE
        self.svg: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">',
            "<style>",
            "text { font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif; }",
            "</style>",
        ]
        self.img = Image.new("RGBA", (int(round(self.w * self.s)), int(round(self.h * self.s))), _hex_rgba(bg))
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        # Outer opaque rounded frame so charts read crisply on both light and dark GitHub/HF themes
        self.rect(2, 2, self.w - 4, self.h - 4, fill=bg, stroke="#cbd5e1", stroke_width=2.0, rx=14)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str | None = "#ffffff",
        stroke: str | None = None,
        stroke_width: float = 1.0,
        rx: float = 0.0,
        fill_opacity: float = 1.0,
    ) -> None:
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'width="{w:.1f}"', f'height="{h:.1f}"']
        if rx > 0:
            attrs.append(f'rx="{rx:.1f}"')
        attrs.append(f'fill="{fill if fill else "none"}"')
        if fill and fill_opacity < 1.0:
            attrs.append(f'fill-opacity="{fill_opacity:.2f}"')
        if stroke:
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{stroke_width:.2f}"')
        self.svg.append(f"<rect {' '.join(attrs)}/>")

        box = [x * self.s, y * self.s, (x + w) * self.s, (y + h) * self.s]
        f_col = _hex_rgba(fill, fill_opacity) if fill else None
        s_col = _hex_rgba(stroke) if stroke else None
        sw = max(1, int(round(stroke_width * self.s))) if stroke else 0
        if rx > 0:
            self.draw.rounded_rectangle(box, radius=rx * self.s, fill=f_col, outline=s_col, width=sw)
        else:
            self.draw.rectangle(box, fill=f_col, outline=s_col, width=sw)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = "#cbd5e1",
        stroke_width: float = 1.0,
        dash: tuple[int, int] | None = None,
    ) -> None:
        da = f' stroke-dasharray="{dash[0]},{dash[1]}"' if dash else ""
        self.svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{da}/>'
        )
        sw = max(1, int(round(stroke_width * self.s)))
        col = _hex_rgba(stroke)
        if not dash:
            self.draw.line([(x1 * self.s, y1 * self.s), (x2 * self.s, y2 * self.s)], fill=col, width=sw)
        else:
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                return
            ux, uy = dx / dist, dy / dist
            on, off = float(dash[0]), float(dash[1])
            pos = 0.0
            while pos < dist:
                end = min(dist, pos + on)
                sx, sy = x1 + ux * pos, y1 + uy * pos
                ex, ey = x1 + ux * end, y1 + uy * end
                self.draw.line([(sx * self.s, sy * self.s), (ex * self.s, ey * self.s)], fill=col, width=sw)
                pos += on + off

    def polyline(self, pts: Sequence[tuple[float, float]], *, stroke: str, stroke_width: float = 2.4) -> None:
        p_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        self.svg.append(f'<polyline fill="none" stroke="{stroke}" stroke-width="{stroke_width:.2f}" stroke-linejoin="round" stroke-linecap="round" points="{p_str}"/>')
        if len(pts) >= 2:
            sw = max(1, int(round(stroke_width * self.s)))
            scaled = [(px * self.s, py * self.s) for px, py in pts]
            self.draw.line(scaled, fill=_hex_rgba(stroke), width=sw, joint="curve")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str,
        stroke: str | None = "#ffffff",
        stroke_width: float = 1.4,
    ) -> None:
        st = f' stroke="{stroke}" stroke-width="{stroke_width:.2f}"' if stroke else ""
        self.svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"{st}/>')
        box = [(cx - r) * self.s, (cy - r) * self.s, (cx + r) * self.s, (cy + r) * self.s]
        sw = max(1, int(round(stroke_width * self.s))) if stroke else 0
        self.draw.ellipse(box, fill=_hex_rgba(fill), outline=_hex_rgba(stroke) if stroke else None, width=sw)

    def diamond(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str,
        stroke: str = "#ffffff",
        stroke_width: float = 1.4,
    ) -> None:
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        p_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        self.svg.append(f'<polygon points="{p_str}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"/>')
        scaled = [(px * self.s, py * self.s) for px, py in pts]
        self.draw.polygon(scaled, fill=_hex_rgba(fill), outline=_hex_rgba(stroke), width=max(1, int(round(stroke_width * self.s))))

    def text(
        self,
        x: float,
        y: float,
        txt: str,
        *,
        size: float = 12.0,
        bold: bool = False,
        fill: str = "#0f172a",
        anchor: str = "start",
        rotate: float = 0.0,
    ) -> None:
        esc = html.escape(txt)
        fw = "700" if bold else "400"
        rot_attr = f' transform="rotate({rotate:.0f} {x:.1f} {y:.1f})"' if abs(rotate) > 0.1 else ""
        self.svg.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:.1f}" font-weight="{fw}" '
            f'fill="{fill}" text-anchor="{anchor}"{rot_attr}>{esc}</text>'
        )

        font = _load_font(size * self.s, bold=bold)
        bbox = font.getbbox(txt)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if abs(rotate) < 0.1:
            px = x * self.s
            py = y * self.s - bbox[3] + (th * 0.12)
            if anchor == "middle":
                px -= tw / 2.0
            elif anchor == "end":
                px -= tw
            self.draw.text((px - bbox[0], py), txt, font=font, fill=_hex_rgba(fill))
        else:
            pad = 16
            tmp = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
            td = ImageDraw.Draw(tmp)
            td.text((pad - bbox[0], pad - bbox[1]), txt, font=font, fill=_hex_rgba(fill))
            # SVG rotate(-90) is counter-clockwise; PIL rotate(+90) is counter-clockwise
            rot_im = tmp.rotate(-rotate, resample=Image.Resampling.BICUBIC, expand=True)
            rx_p = int(round(x * self.s - rot_im.width / 2.0))
            ry_p = int(round(y * self.s - rot_im.height / 2.0))
            self.img.alpha_composite(rot_im, (rx_p, ry_p))

    def save(self, svg_path: Path, png_path: Path) -> dict[str, Any]:
        self.svg.append("</svg>\n")
        svg_str = "\n".join(self.svg)
        ET.fromstring(svg_str)
        overlaps = audit_svg_zero_text_overlap(svg_str)
        if overlaps:
            raise AssertionError(f"SVG text collision detected in {svg_path.name}: {overlaps}")
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg_str, encoding="utf-8")

        target_w = int(round(self.w * BASE_SCALE))
        target_h = int(round(self.h * BASE_SCALE))
        final_rgb = self.img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS).convert("RGB")
        final_rgb.save(png_path, format="PNG", dpi=(PNG_DPI, PNG_DPI), optimize=True)
        return {
            "name": svg_path.stem,
            "svg_bytes": svg_path.stat().st_size,
            "png_bytes": png_path.stat().st_size,
            "png_size": [target_w, target_h],
            "dpi": PNG_DPI,
            "xml_valid": True,
            "text_overlaps": 0,
        }


# ---------------------------------------------------------------------------
# Chart 1: Accuracy vs. Unified Memory Pareto (16 GB & 24 GB Mac Tiers)
# ---------------------------------------------------------------------------


def build_chart1_pareto(audit: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    W, H = 1360, 820
    c = DualCanvas(W, H)
    mods = audit["campaign_a"]["models"]

    c.text(36, 40, "Inkling-2-Mini (26.4B / 5.4B Active Looped MoE): Accuracy vs. Checkpoint Footprint Pareto", size=20, bold=True, fill="#0f172a")
    c.text(36, 63, "Native Apple Silicon MLX Drop-In Checkpoints on 24 GB M4 Pro | Strict Byte Parity vs. VisualInference Calibrated GPTQ", size=12.5, fill="#475569")

    # Cross-tier inversion callout banner
    c.rect(36, 78, W - 72, 54, fill="#ecfdf5", stroke="#10b981", stroke_width=1.5, rx=10)
    c.text(
        54, 101,
        "Cross-Tier Pareto Inversion: GT-MLX 2-bit Drop-In (9.061 GiB disk, 11.52 GiB Peak Metal — 16 GB Mac tier)",
        size=13, bold=True, fill="#065f46",
    )
    c.text(
        54, 121,
        "outperforms VisualInference Uniform 3-bit (11.911 GiB disk, 14.37 GiB Peak Metal) by +6.00 pp on Pooled-400 (80.50% vs 74.50%) and +25.83 pp on GSM8K (91.67% vs 65.83%), saving 2.85 GiB disk / 2.84 GiB Metal.",
        size=11.0, fill="#047857",
    )

    panels = [
        ("Panel A: Pooled-400 Overall Accuracy (N = 400 Tasks)", "pooled_400_acc", 55.0, 102.0, 36),
        ("Panel B: GSM8K Multi-Step Math Accuracy (N = 120)", "gsm8k_acc", 30.0, 110.0, 700),
    ]

    pts_cfg = [
        ("VI_Uniform_2bit", "VI Uniform 2-bit", "#64748b", "circle", (-14, 20, "start"), (-14, 20, "start")),
        ("GT_MLX_2bit_DropIn", "GT-MLX 2-bit Drop-In", "#0d9488", "diamond", (-18, -26, "start"), (-18, -26, "start")),
        ("VI_Uniform_3bit", "VI Uniform 3-bit", "#ea580c", "circle", (18, 22, "end"), (18, 22, "end")),
        ("GT_MLX_3bit_DropIn", "GT-MLX 3-bit Drop-In", "#2563eb", "diamond", (18, -26, "end"), (18, -26, "end")),
    ]

    for p_idx, (ptitle, metric_key, y_min, y_max, px) in enumerate(panels):
        pw, ph, py = 624, 576, 150
        c.rect(px, py, pw, ph, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
        c.text(px + 20, py + 28, ptitle, size=14.5, bold=True, fill="#0f172a")
        sub = "GSM8K (120) + MBPP (80) + ARC-C/MMLU-STEM (160) + Tool-JSON (40)" if p_idx == 0 else "Exact step-by-step solve rate (0 Calib/KL overlap; disjoint eval domains)"
        c.text(px + 20, py + 47, sub, size=11, fill="#64748b")

        gx, gy, gw, gh = px + 66, py + 76, pw - 96, 424
        x_min, x_max = 8.4, 12.6

        def _sx(gib: float) -> float:
            return gx + ((gib - x_min) / (x_max - x_min)) * gw

        def _sy(pct: float) -> float:
            return gy + gh - ((pct - y_min) / (y_max - y_min)) * gh

        # Tier shaded bands
        t1_x0, t1_x1 = _sx(8.60), _sx(9.65)
        t2_x0, t2_x1 = _sx(11.35), _sx(12.45)
        c.rect(t1_x0, gy, t1_x1 - t1_x0, gh, fill="#f0fdfa", fill_opacity=0.9)
        c.rect(t2_x0, gy, t2_x1 - t2_x0, gh, fill="#eff6ff", fill_opacity=0.9)
        c.text((t1_x0 + t1_x1) / 2, gy + 18, "16 GB / 18 GB Mac Tier", size=10.5, bold=True, fill="#0f766e", anchor="middle")
        c.text((t1_x0 + t1_x1) / 2, gy + 33, "(<= 9.06 GiB | ~11.5 GiB Metal)", size=9.5, fill="#0f766e", anchor="middle")
        c.text((t2_x0 + t2_x1) / 2, gy + 18, "24 GB+ Mac Flagship Tier", size=10.5, bold=True, fill="#1d4ed8", anchor="middle")
        c.text((t2_x0 + t2_x1) / 2, gy + 33, "(<= 11.91 GiB | ~14.4 GiB Metal)", size=9.5, fill="#1d4ed8", anchor="middle")

        # Y gridlines
        y_ticks = [55, 65, 75, 85, 95] if p_idx == 0 else [30, 45, 60, 75, 90, 100]
        for yv in y_ticks:
            yy = _sy(float(yv))
            c.line(gx, yy, gx + gw, yy, stroke="#e2e8f0", stroke_width=1.0)
            c.text(gx - 10, yy + 4, f"{yv:.0f}%", size=10.5, fill="#334155", anchor="end")

        # X gridlines
        for xv in (8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5):
            xx = _sx(xv)
            c.line(xx, gy + gh, xx, gy + gh + 5, stroke="#64748b", stroke_width=1.0)
            c.text(xx, gy + gh + 19, f"{xv:.1f}", size=10.0, fill="#334155", anchor="middle")

        c.line(gx, gy, gx, gy + gh, stroke="#94a3b8", stroke_width=1.2)
        c.line(gx, gy + gh, gx + gw, gy + gh, stroke="#94a3b8", stroke_width=1.2)
        c.text(gx + gw / 2, gy + gh + 40, "Indexed Model Checkpoint Size (.safetensors GiB)", size=11.5, bold=True, fill="#1e293b", anchor="middle")
        c.text(px + 18, gy + gh / 2, "Accuracy (%)", size=11.5, bold=True, fill="#1e293b", anchor="middle", rotate=-90)

        # Frontier lines connecting 2-bit -> 3-bit for VI vs GT-MLX
        vi2_x, vi2_y = _sx(mods["VI_Uniform_2bit"]["disk_safetensors_gib"]), _sy(mods["VI_Uniform_2bit"][metric_key] * 100.0)
        vi3_x, vi3_y = _sx(mods["VI_Uniform_3bit"]["disk_safetensors_gib"]), _sy(mods["VI_Uniform_3bit"][metric_key] * 100.0)
        gt2_x, gt2_y = _sx(mods["GT_MLX_2bit_DropIn"]["disk_safetensors_gib"]), _sy(mods["GT_MLX_2bit_DropIn"][metric_key] * 100.0)
        gt3_x, gt3_y = _sx(mods["GT_MLX_3bit_DropIn"]["disk_safetensors_gib"]), _sy(mods["GT_MLX_3bit_DropIn"][metric_key] * 100.0)

        c.line(vi2_x, vi2_y, vi3_x, vi3_y, stroke="#94a3b8", stroke_width=2.0, dash=(6, 4))
        c.line(gt2_x, gt2_y, gt3_x, gt3_y, stroke="#0d9488", stroke_width=2.4)
        # Cross-tier inversion dashed arrow line (GT 2-bit vs VI 3-bit)
        c.line(gt2_x, gt2_y, vi3_x, vi3_y, stroke="#10b981", stroke_width=1.8, dash=(4, 4))
        mid_x, mid_y = (gt2_x + vi3_x) / 2.0, (gt2_y + vi3_y) / 2.0
        inv_lbl = "+6.00 pp & -2.85 GiB disk" if p_idx == 0 else "+25.83 pp & -2.85 GiB disk"
        box_dy = 26 if p_idx == 0 else -26
        c.rect(mid_x - 80, mid_y + box_dy - 14, 160, 20, fill="#ecfdf5", stroke="#10b981", stroke_width=1.0, rx=5)
        c.text(mid_x, mid_y + box_dy, inv_lbl, size=9.8, bold=True, fill="#065f46", anchor="middle")

        # Plot markers & non-overlapping labels
        for mid, label, col, shape, off0, off1 in pts_cfg:
            dx, dy, anch = off0 if p_idx == 0 else off1
            m = mods[mid]
            xx = _sx(m["disk_safetensors_gib"])
            pct = m[metric_key] * 100.0
            yy = _sy(pct)
            if shape == "diamond":
                c.diamond(xx, yy, 7.5, fill=col)
            else:
                c.circle(xx, yy, 6.8, fill=col)

            l1 = f"{label}: {pct:.2f}%"
            l2 = f"{m['disk_safetensors_gib']:.3f} GiB | {m['peak_metal_gib']:.2f} GiB Metal"
            pill_w = 192.0
            pill_x = (xx + dx - 4) if anch == "start" else (xx + dx - pill_w + 4)
            c.rect(pill_x, yy + dy - 13, pill_w, 31, fill="#ffffff", fill_opacity=0.90, rx=4)
            c.text(xx + dx, yy + dy, l1, size=11.0, bold=True, fill=col, anchor=anch)
            c.text(
                xx + dx,
                yy + dy + 14,
                l2,
                size=9.5,
                fill="#475569",
                anchor=anch,
            )

    # Bottom legend strip
    c.rect(36, 744, W - 72, 50, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.1, rx=10)
    leg_items = [
        ("GT-MLX 2-bit Drop-In (9.061 GiB, 29.6 tok/s)", "#0d9488", "diamond"),
        ("VI Uniform 2-bit (9.063 GiB, 28.5 tok/s)", "#64748b", "circle"),
        ("GT-MLX 3-bit Drop-In (11.909 GiB, 29.9 tok/s)", "#2563eb", "diamond"),
        ("VI Uniform 3-bit (11.911 GiB, 28.8 tok/s)", "#ea580c", "circle"),
    ]
    for idx, (txt, col, shp) in enumerate(leg_items):
        lx = 62 + idx * 322
        if shp == "diamond":
            c.diamond(lx, 769, 6.5, fill=col)
        else:
            c.circle(lx, 769, 6.0, fill=col)
        c.text(lx + 14, 773, txt, size=10.8, bold=True, fill="#1e293b")

    return c.save(
        out_dir / "chart1_pareto_memory_vs_accuracy.svg",
        out_dir / "chart1_pareto_memory_vs_accuracy.png",
    )


# ---------------------------------------------------------------------------
# Chart 2: Head-to-Head Task & Teacher KL Breakdown
# ---------------------------------------------------------------------------


def build_chart2_benchmarks_and_kl(audit: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    W, H = 1420, 860
    c = DualCanvas(W, H)
    mods = audit["campaign_a"]["models"]
    d1 = audit["campaign_a"]["duels"]["tier1_dropin_vs_vi2bit"]
    d2 = audit["campaign_a"]["duels"]["tier2_dropin_vs_vi3bit"]

    c.text(36, 40, "Head-to-Head Paired Benchmarks (N = 400), Upstream Teacher KL & M4 Pro Decode Throughput", size=20, bold=True, fill="#0f172a")
    c.text(
        36, 63,
        "Exact Byte-Parity Showdown on Apple M4 Pro (24 GB) | Two-Sided Exact McNemar & Paired Wilcoxon Signed-Rank Tests | 0 Calib/KL Overlap & Disjoint Eval Domains",
        size=12.2, fill="#475569",
    )

    # Left panel: Grouped Accuracy across 5 suites
    lx, ly, lw, lh = 36, 86, 876, 690
    c.rect(lx, ly, lw, lh, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(lx + 20, ly + 28, "Panel A: Paired Task Accuracy Breakdown (Temperature = 0.0)", size=14.5, bold=True, fill="#0f172a")
    c.text(lx + 20, ly + 47, "16 GB Tier: GSM8K +52.50 pp (63 vs 0 discordant, p = 2.17e-19), Pooled-400 +16.50 pp (p = 2.40e-13)", size=11.0, fill="#0f766e")
    c.text(lx + 20, ly + 64, "Candid Disclosure: Tool-JSON 36/40 (2-bit) & 37/40 (3-bit) vs 40/40 VI (McNemar p = 0.125 / 0.25, non-significant)", size=10.8, fill="#b45309")

    gx, gy, gw, gh = lx + 58, ly + 98, lw - 84, 480
    for pct in range(0, 101, 20):
        yy = gy + gh - (pct / 100.0) * gh
        c.line(gx, yy, gx + gw, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(gx - 10, yy + 4, f"{pct}%", size=10.5, fill="#334155", anchor="end")
    c.line(gx, gy + gh, gx + gw, gy + gh, stroke="#94a3b8", stroke_width=1.2)

    tasks = [
        ("GSM8K", "N=120", "gsm8k_acc", f"2b: +52.5pp (p={d1['gsm8k']['mcnemar_p']:.2e})", f"3b: +20.8pp (p={d2['gsm8k']['mcnemar_p']:.2e})"),
        ("MBPP-Ver.", "N=80", "mbpp_acc", "2b: -1.25pp (p=1.00 n.s.)", "3b: +2.50pp (p=0.73 n.s.)"),
        ("ARC+STEM", "N=160", "stem_acc", "2b: +5.00pp (p=0.057)", "3b: -0.62pp (p=1.00 n.s.)"),
        ("Tool-JSON", "N=40", "tool_acc", "2b: 36 vs 40 (p=0.125 n.s.)", "3b: 37 vs 40 (p=0.25 n.s.)"),
        ("Pooled-400", "N=400", "pooled_400_acc", f"2b: +16.5pp (p={d1['pooled_400']['mcnemar_p']:.2e})", f"3b: +5.75pp (p={d2['pooled_400']['mcnemar_p']:.2e})"),
    ]
    series = [
        ("VI_Uniform_2bit", "#94a3b8"),
        ("GT_MLX_2bit_DropIn", "#0d9488"),
        ("VI_Uniform_3bit", "#fdba74"),
        ("GT_MLX_3bit_DropIn", "#2563eb"),
    ]

    grp_w = gw / len(tasks)
    bar_w = 30.0
    offsets = [-64.0, -31.0, 4.0, 37.0]

    for ti, (tname, tn, mkey, p_note1, p_note2) in enumerate(tasks):
        cx = gx + (ti + 0.5) * grp_w
        for si, (mid, col) in enumerate(series):
            val = float(mods[mid][mkey]) * 100.0
            bh = (val / 100.0) * gh
            bx = cx + offsets[si]
            by = gy + gh - bh
            c.rect(bx, by, bar_w, bh, fill=col, rx=3)
            # Stagger bar value labels slightly on adjacent bars to guarantee zero text collisions
            ly_off = -6 if si % 2 == 0 else -18
            lbl_val = f"{val:.2f}" if mkey == "pooled_400_acc" else f"{val:.1f}"
            c.text(bx + bar_w / 2, by + ly_off, lbl_val, size=8.8 if mkey == "pooled_400_acc" else 9.2, bold=(si in (1, 3)), fill="#0f172a", anchor="middle")

        c.text(cx, gy + gh + 20, tname, size=11.5, bold=True, fill="#0f172a", anchor="middle")
        c.text(cx, gy + gh + 35, f"({tn})", size=10.0, fill="#64748b", anchor="middle")
        p1_col = "#b45309" if tname == "Tool-JSON" else ("#0f766e" if "+52.5" in p_note1 or "+16.5" in p_note1 else "#475569")
        p2_col = "#b45309" if tname == "Tool-JSON" else ("#1d4ed8" if "+20.8" in p_note2 or "+5.75" in p_note2 else "#475569")
        c.text(cx, gy + gh + 54, p_note1, size=8.8, bold=("p=" in p_note1 and "n.s." not in p_note1), fill=p1_col, anchor="middle")
        c.text(cx, gy + gh + 68, p_note2, size=8.8, bold=("p=" in p_note2 and "n.s." not in p_note2), fill=p2_col, anchor="middle")

    # Right Top Panel: Teacher KL Divergence (32 x 512 held-out sequences)
    rx, ry1, rw, rh1 = 932, 86, 452, 344
    c.rect(rx, ry1, rw, rh1, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(rx + 20, ry1 + 28, "Panel B: Upstream Teacher KL (Lower = Better)", size=14.0, bold=True, fill="#0f172a")
    c.text(rx + 20, ry1 + 46, "Held-out 32 x 512 tokens vs NVFP4/MXFP8 Teacher", size=10.8, fill="#64748b")

    kgx, kgy, kgw, kgh = rx + 58, ry1 + 78, rw - 88, 198
    kl_max = 0.125
    for kv in (0.0, 0.03, 0.06, 0.09, 0.12):
        yy = kgy + kgh - (kv / kl_max) * kgh
        c.line(kgx, yy, kgx + kgw, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(kgx - 8, yy + 4, f"{kv:.2f}", size=9.8, fill="#334155", anchor="end")
    c.line(kgx, kgy + kgh, kgx + kgw, kgy + kgh, stroke="#94a3b8", stroke_width=1.2)

    kl_bars = [
        ("VI 2-bit", mods["VI_Uniform_2bit"]["mean_kl_nats"], "#94a3b8"),
        ("GT 2-bit", mods["GT_MLX_2bit_DropIn"]["mean_kl_nats"], "#0d9488"),
        ("VI 3-bit", mods["VI_Uniform_3bit"]["mean_kl_nats"], "#fdba74"),
        ("GT 3-bit", mods["GT_MLX_3bit_DropIn"]["mean_kl_nats"], "#2563eb"),
    ]
    k_step = kgw / 4.0
    for ki, (klbl, kval, kcol) in enumerate(kl_bars):
        bh = (kval / kl_max) * kgh
        bx = kgx + ki * k_step + 18
        by = kgy + kgh - bh
        c.rect(bx, by, 50, bh, fill=kcol, rx=4)
        c.text(bx + 25, by - 7, f"{kval:.4f}", size=10.0, bold=True, fill="#0f172a", anchor="middle")
        c.text(bx + 25, kgy + kgh + 18, klbl, size=10.5, bold=True, fill="#1e293b", anchor="middle")

    c.text(rx + 20, ry1 + rh1 - 30, "2-bit: -31.3% KL (32/32 seqs won, Wilcoxon p = 4.66e-10)", size=10.2, bold=True, fill="#0f766e")
    c.text(rx + 20, ry1 + rh1 - 13, "3-bit: -7.1% KL (-0.00163 nats, Wilcoxon p = 4.54e-02)", size=10.2, bold=True, fill="#1d4ed8")

    # Right Bottom Panel: Decode Speed (tok/s) & Prefill Parity
    ry2, rh2 = 448, 328
    c.rect(rx, ry2, rw, rh2, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(rx + 20, ry2 + 28, "Panel C: M4 Pro Decode Speed (Higher = Faster)", size=14.0, bold=True, fill="#0f172a")
    c.text(rx + 20, ry2 + 46, "256-token greedy decode @ 2,048-token prefix (1 fused gather_qmm)", size=10.5, fill="#64748b")

    sgx, sgy, sgw, sgh = rx + 58, ry2 + 78, rw - 88, 184
    s_max = 35.0
    for sv in (0, 10, 20, 30):
        yy = sgy + sgh - (sv / s_max) * sgh
        c.line(sgx, yy, sgx + sgw, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(sgx - 8, yy + 4, f"{sv}", size=9.8, fill="#334155", anchor="end")
    c.line(sgx, sgy + sgh, sgx + sgw, sgy + sgh, stroke="#94a3b8", stroke_width=1.2)

    spd_bars = [
        ("VI 2-bit", mods["VI_Uniform_2bit"]["decode_256_tok_s"], "#94a3b8"),
        ("GT 2-bit", mods["GT_MLX_2bit_DropIn"]["decode_256_tok_s"], "#0d9488"),
        ("VI 3-bit", mods["VI_Uniform_3bit"]["decode_256_tok_s"], "#fdba74"),
        ("GT 3-bit", mods["GT_MLX_3bit_DropIn"]["decode_256_tok_s"], "#2563eb"),
    ]
    for si, (slbl, sval, scol) in enumerate(spd_bars):
        bh = (sval / s_max) * sgh
        bx = sgx + si * k_step + 18
        by = sgy + sgh - bh
        c.rect(bx, by, 50, bh, fill=scol, rx=4)
        c.text(bx + 25, by - 7, f"{sval:.1f}", size=10.2, bold=True, fill="#0f172a", anchor="middle")
        c.text(bx + 25, sgy + sgh + 18, slbl, size=10.5, bold=True, fill="#1e293b", anchor="middle")

    c.text(rx + 20, ry2 + rh2 - 28, "Decode: 29.6 vs 28.5 tok/s (+4.0% @ 2b) | 29.9 vs 28.8 tok/s (+3.9% @ 3b)", size=10.0, bold=True, fill="#0f172a")
    c.text(rx + 20, ry2 + rh2 - 12, "2K Prefill: 367.1 tok/s (GT 2b) & 370.3 tok/s (GT 3b) — native mlx_vlm.load", size=9.8, fill="#475569")

    # Legend bar at bottom
    c.rect(36, 792, W - 72, 46, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.1, rx=10)
    legs = [
        ("VI Uniform 2-bit (9.063 GiB)", "#94a3b8"),
        ("GT-MLX 2-bit Drop-In (9.061 GiB, -2.06 MB)", "#0d9488"),
        ("VI Uniform 3-bit (11.911 GiB)", "#fdba74"),
        ("GT-MLX 3-bit Drop-In (11.909 GiB, -1.99 MB)", "#2563eb"),
    ]
    for i, (lt, lc) in enumerate(legs):
        lx_i = 58 + i * 338
        c.rect(lx_i, 808, 16, 14, fill=lc, rx=3)
        c.text(lx_i + 24, 819, lt, size=10.8, bold=True, fill="#1e293b")

    return c.save(
        out_dir / "chart2_paired_benchmarks_and_kl.svg",
        out_dir / "chart2_paired_benchmarks_and_kl.png",
    )


# ---------------------------------------------------------------------------
# Chart 3: Why Uniform MoE Recipes Break on Looped Transformers (24 -> 48 Passes)
# ---------------------------------------------------------------------------


def build_chart3_loop_torque_heatmap(audit: dict[str, Any], calib: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    W, H = 1440, 880
    c = DualCanvas(W, H)
    g_loop = calib["gamma_loop"]
    layers_cal = calib["layers"]
    a2 = audit["campaign_a"]["models"]["GT_MLX_2bit_DropIn"]["allocation_summary"]
    a3 = audit["campaign_a"]["models"]["GT_MLX_3bit_DropIn"]["allocation_summary"]

    c.text(36, 40, "Why Uniform MoE Quantization Breaks on Looped Transformers: Loop-Torque Bit Allocation (24 -> 48 Passes)", size=19.5, bold=True, fill="#0f172a")
    c.text(
        36, 63,
        f"Empirical 3-Pass Jacobian Amplification gamma_loop = [{g_loop[0]:.4f}, {g_loop[1]:.4f}, {g_loop[2]:.1f}] | Strict Upstream Precision Ceilings: NVFP4 (L0..19) <= 4-bit, MXFP8 (L20..23) <= 6-bit",
        size=12.0, fill="#475569",
    )

    # Top Panel: Calibrated Loop Coordinate-Depth Combined Prior across L0..L23
    tx, ty, tw, th = 36, 84, W - 72, 260
    c.rect(tx, ty, tw, th, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(tx + 20, ty + 26, "Panel A: Calibrated 48-Pass Loop Coordinate-Depth Combined Prior across 24 Physical Layers", size=14.0, bold=True, fill="#0f172a")
    c.text(tx + 20, ty + 44, "L0..L5: 1x Prelude (NVFP4) | L6..L17: 3x Weight-Shared Looped Core (36 logical passes, NVFP4) | L18..L23: 1x Coda (L20..L23 MXFP8 High-Precision Readout)", size=10.8, fill="#64748b")

    gx, gy, gw, gh = tx + 150, ty + 66, tw - 210, 154
    col_w = gw / 24.0
    c.rect(gx + 6 * col_w, gy, 12 * col_w, gh, fill="#eff6ff")
    c.rect(gx + 20 * col_w, gy, 4 * col_w, gh, fill="#fef3c7")
    c.text(gx + 3 * col_w, gy + 15, "1x Prelude (L0-L5)", size=10.0, bold=True, fill="#475569", anchor="middle")
    c.text(gx + 12 * col_w, gy + 15, "3x Weight-Sharing Looped Core (L6-L17 -> 36 Passes)", size=10.5, bold=True, fill="#1d4ed8", anchor="middle")
    c.text(gx + 22 * col_w, gy + 15, "MXFP8 Readout", size=9.8, bold=True, fill="#b45309", anchor="middle")

    # Use one unified vertical coordinate system (gy_plot, gh_plot) for BOTH ticks/gridlines AND bars!
    gy_plot, gh_plot = gy + 24, gh - 24
    priors = [float(layers_cal[str(li)]["combined_prior"]) for li in range(24)]
    p_max = 5.5
    for kv in (0.0, 2.0, 4.0, 5.0):
        yy = gy_plot + gh_plot - (kv / p_max) * gh_plot
        c.line(gx, yy, gx + gw, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(gx - 8, yy + 4, f"{kv:.1f}", size=9.8, fill="#334155", anchor="end")
    c.line(gx, gy_plot + gh_plot, gx + gw, gy_plot + gh_plot, stroke="#94a3b8", stroke_width=1.2)

    for li in range(24):
        bh = (priors[li] / p_max) * gh_plot
        bx = gx + li * col_w + 6
        bcol = "#3b82f6" if 6 <= li < 18 else ("#f59e0b" if li >= 20 else "#94a3b8")
        c.rect(bx, gy_plot + gh_plot - bh, col_w - 12, bh, fill=bcol, rx=3)
        c.text(gx + (li + 0.5) * col_w, gy_plot + gh_plot - bh - 5, f"{priors[li]:.2f}", size=8.8, bold=(6 <= li < 18), fill="#0f172a", anchor="middle")
        c.text(gx + (li + 0.5) * col_w, gy_plot + gh_plot + 16, f"L{li}", size=10.0, bold=(li in (5, 11, 17, 23)), fill="#1e293b", anchor="middle")

    c.text(tx + 58, gy_plot + gh_plot / 2, "Combined", size=10.5, bold=True, fill="#334155", anchor="middle")
    c.text(tx + 58, gy_plot + gh_plot / 2 + 14, "Loop Prior", size=10.5, bold=True, fill="#334155", anchor="middle")

    # Bottom Panel: Layerwise Bit-Allocation Heatmap (VI vs GT-MLX 2-bit vs GT-MLX 3-bit)
    bx0, by0, bw0, bh0 = 36, 360, W - 72, 496
    c.rect(bx0, by0, bw0, bh0, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(bx0 + 20, by0 + 28, "Panel B: Layerwise MoE Bit-Allocation Heatmap & Non-MoE Byte Reinvestment (771 MiB @ 2b / 690 MiB @ 3b)", size=14.0, bold=True, fill="#0f172a")
    c.text(
        bx0 + 20, by0 + 47,
        "VisualInference locks 1,911 MiB (1.87 GiB) of dense embed/vision/attn/lm_head at 8-bit while crushing all 3x-looped experts flat to 2-bit or 3-bit.",
        size=10.8, fill="#64748b",
    )
    c.text(
        bx0 + 20, by0 + 63,
        "GT-MLX compresses embed/vision to 4-bit, attn to 4.23b/5.28b & lm_head to 6-bit, reinvesting 771 MiB (2b) / 690 MiB (3b) into 3b/4b looped core & down_proj experts.",
        size=10.5, bold=True, fill="#0f766e",
    )

    bit_colors = {
        2: ("#fee2e2", "#991b1b"),
        3: ("#ccfbf1", "#115e59"),
        4: ("#dbeafe", "#1e40af"),
        6: ("#ede9fe", "#5b21b6"),
        8: ("#fef3c7", "#92400e"),
    }

    hx, hy = tx + 150, by0 + 92
    cell_h = 28.0
    row_gap = 4.0

    rows_spec: list[tuple[str, list[int], str]] = [
        ("VI 2-bit (all projs)", [2] * 24, "9.063 GiB | Dense: 8b embed/vision/head"),
        ("GT 2-bit gate_proj", [int(round(a2["moe_by_layer"][str(i)]["gate_proj"])) for i in range(24)], "9.061 GiB | L14..17 upgraded to 3b"),
        ("GT 2-bit up_proj", [int(round(a2["moe_by_layer"][str(i)]["up_proj"])) for i in range(24)], "9.061 GiB | L14..17 upgraded to 3b"),
        ("GT 2-bit down_proj", [int(round(a2["moe_by_layer"][str(i)]["down_proj"])) for i in range(24)], "9.061 GiB | L8..17 & L23 upgraded to 3b!"),
        ("VI 3-bit (all projs)", [3] * 24, "11.911 GiB | Dense: 8b embed/vision/head"),
        ("GT 3-bit gate_proj", [int(round(a3["moe_by_layer"][str(i)]["gate_proj"])) for i in range(24)], "11.909 GiB | L9, L12..17 @ 4b (NVFP4 cap)"),
        ("GT 3-bit up_proj", [int(round(a3["moe_by_layer"][str(i)]["up_proj"])) for i in range(24)], "11.909 GiB | L12..17 @ 4b; L0..5 @ 2b"),
        ("GT 3-bit down_proj", [int(round(a3["moe_by_layer"][str(i)]["down_proj"])) for i in range(24)], "11.909 GiB | L6..17 & MXFP8 L20..23 @ 4b!"),
    ]

    hm_w = gw - 210
    hm_col_w = hm_w / 24.0

    # Column headers L0..L23
    for li in range(24):
        hdr_col = "#1d4ed8" if 6 <= li < 18 else ("#b45309" if li >= 20 else "#475569")
        c.text(hx + (li + 0.5) * hm_col_w, hy - 8, f"L{li}", size=9.5, bold=(6 <= li < 18 or li >= 20), fill=hdr_col, anchor="middle")

    for ri, (rlabel, bits_list, rnote) in enumerate(rows_spec):
        extra_gap = 12.0 if ri >= 4 else 0.0
        ry = hy + ri * (cell_h + row_gap) + extra_gap
        is_gt = rlabel.startswith("GT")
        c.text(hx - 10, ry + 18, rlabel, size=10.5, bold=is_gt, fill="#0f172a" if is_gt else "#64748b", anchor="end")
        for li, bval in enumerate(bits_list):
            bg_c, fg_c = bit_colors.get(bval, ("#f1f5f9", "#0f172a"))
            cx_cell = hx + li * hm_col_w + 1.5
            c.rect(cx_cell, ry, hm_col_w - 3.0, cell_h, fill=bg_c, stroke="#cbd5e1", stroke_width=0.8, rx=4)
            c.text(cx_cell + (hm_col_w - 3.0) / 2, ry + 18.5, f"{bval}b", size=9.5, bold=True, fill=fg_c, anchor="middle")
        c.text(hx + hm_w + 12, ry + 18, rnote, size=9.8, bold=("down_proj" in rlabel), fill="#0f766e" if "GT 2-bit" in rlabel else ("#1d4ed8" if "GT 3-bit" in rlabel else "#64748b"))

    # Dense / Non-MoE Reinvestment Comparison Card at bottom of Panel B
    dy = by0 + 382
    c.rect(bx0 + 20, dy, bw0 - 40, 96, fill="#f8fafc", stroke="#cbd5e1", stroke_width=1.1, rx=10)
    c.text(bx0 + 36, dy + 22, "Exact Non-MoE Quantized Budget Accounting (8-bit g=64 = 1,911.1 MiB -> GT 2b saves 771.5 MiB / 0.75 GiB; GT 3b saves 690.4 MiB / 0.67 GiB):", size=11.0, bold=True, fill="#0f172a")

    dense_cols = [
        ("embed_tokens (463.2M)", "VI 8-bit: 469.3 MiB", "GT 4-bit: 248.5 MiB (saves 220.9 MiB)"),
        ("vision_tower (315.6M)", "VI 8-bit: 319.8 MiB", "GT 4-bit: 169.3 MiB (saves 150.5 MiB)"),
        ("self_attn (644.1M, 144x)", "VI 8-bit: 652.6 MiB", "GT 2b: 363.0M (-289.7) | 3b: 444.0M (-208.6)"),
        ("lm_head (463.2M readout)", "VI 8-bit: 469.3 MiB", "GT 6-bit: 358.9 MiB (saves 110.4 MiB)"),
    ]
    for di, (dtitle, d_vi, d_gt) in enumerate(dense_cols):
        dx_col = bx0 + 36 + di * 332
        c.text(dx_col, dy + 44, dtitle, size=10.5, bold=True, fill="#1e293b")
        c.text(dx_col, dy + 62, d_vi, size=9.8, fill="#64748b")
        c.text(dx_col, dy + 79, d_gt, size=9.8, bold=True, fill="#0f766e")

    return c.save(
        out_dir / "chart3_loop_torque_bit_allocation.svg",
        out_dir / "chart3_loop_torque_bit_allocation.png",
    )


# ---------------------------------------------------------------------------
# Chart 4: 16K -> 128K Long-Context Scaling (GT-KV 8-Global-Pass SO(4) 4-Bit)
# ---------------------------------------------------------------------------


def build_chart4_gtkv_128k(
    audit: dict[str, Any],
    waterfill_check: dict[str, Any] | None,
    out_dir: Path,
) -> dict[str, Any]:
    W, H = 1440, 860
    c = DualCanvas(W, H)
    cb = audit["campaign_b"]
    pols = cb["policies"]
    p3b = cb["gt_mlx_3bit_64k_128k_pareto"]
    sm = cb["global_8pass_so4_smoothing_summary"]

    c.text(36, 40, "GT-KV 8-Global-Pass SO(4) 4-Bit Cache: 16K -> 128K Scaling on 24 GB Apple M4 Pro", size=20, bold=True, fill="#0f172a")
    c.text(
        36, 63,
        "40 Local 1024-Window Caches + 48 Short-Conv States + Learned Attention Sinks 100% Preserved | 32.1x Global KV Compression (4,112 -> 127.97 MiB @ 128K)",
        size=12.0, fill="#475569",
    )

    lengths = ["16384", "32768", "65536", "131072"]
    x_labels = ["16K", "32K", "64K", "128K"]

    # ---------------- Panel (a): Multi-Needle Retrieval ----------------
    px1, py, pw, ph = 36, 88, 436, 686
    c.rect(px1, py, pw, ph, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(px1 + 18, py + 28, "(a) Codebase + CI-Log Retrieval", size=14.5, bold=True, fill="#0f172a")
    c.text(px1 + 18, py + 47, "Multi-needle exact match across 5 depths (30 needles)", size=10.5, fill="#64748b")
    c.text(px1 + 18, py + 63, "GT-KV: 30/30 (100%) vs Full BF16: 20/30 (66.7%)", size=10.8, bold=True, fill="#0f766e")

    gx1, gy1, gw1, gh1 = px1 + 54, py + 94, pw - 82, 410
    for pct in (0, 20, 40, 60, 80, 100):
        yy = gy1 + gh1 - (pct / 100.0) * gh1
        c.line(gx1, yy, gx1 + gw1, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(gx1 - 8, yy + 4, f"{pct}%", size=10.0, fill="#334155", anchor="end")
    c.line(gx1, gy1 + gh1, gx1 + gw1, gy1 + gh1, stroke="#94a3b8", stroke_width=1.2)

    xs1 = [gx1 + 24 + i * ((gw1 - 48) / 3.0) for i in range(4)]
    for i, xl in enumerate(x_labels):
        c.text(xs1[i], gy1 + gh1 + 20, xl, size=11.0, bold=True, fill="#1e293b", anchor="middle")
    c.text(gx1 + gw1 / 2, gy1 + gh1 + 42, "Context Length (Tokens)", size=11.0, bold=True, fill="#334155", anchor="middle")

    ret_series = [
        ("Sliding_Global_Truncate", "Sliding Truncate (6/30 = 20.0%)", "#dc2626", "circle", 16),
        ("Uncompressed_Global_BF16_KV", "Uncompressed BF16 (20/30 = 66.7%)", "#64748b", "circle", -12),
        ("GTKV_4Bit_SO4_LoopWorkbench", "GT-KV 4-Bit SO(4) (30/30 = 100.0%)", "#0d9488", "diamond", -12),
    ]
    for pol_k, _, col, shp, dy_lbl in ret_series:
        pts = []
        for i, lk in enumerate(lengths):
            acc = float(pols[pol_k]["lengths"][lk]["retrieval_acc"]) * 100.0
            pts.append((xs1[i], gy1 + gh1 - (acc / 100.0) * gh1))
        c.polyline(pts, stroke=col, stroke_width=2.6)
        for i, (px_i, py_i) in enumerate(pts):
            acc = float(pols[pol_k]["lengths"][lk := lengths[i]]["retrieval_acc"]) * 100.0
            if shp == "diamond":
                c.diamond(px_i, py_i, 6.5, fill=col)
            else:
                c.circle(px_i, py_i, 5.8, fill=col)
            eff_dy = -10 if acc < 15.0 else dy_lbl
            c.text(px_i, py_i + eff_dy, f"{acc:.0f}%", size=9.8, bold=True, fill=col, anchor="middle")

    c.rect(px1 + 18, py + 566, pw - 36, 104, fill="#f0fdfa", stroke="#99f6e4", stroke_width=1.0, rx=8)
    c.text(px1 + 28, py + 586, "Why GT-KV Beats Uncompressed BF16 (+33.3 pp):", size=10.5, bold=True, fill="#065f46")
    c.text(px1 + 28, py + 604, "Rank-2 Schur value leverage scores orthogonal semantic", size=9.8, fill="#047857")
    c.text(px1 + 28, py + 620, "leverage, automatically evicting repetitive CI heartbeat", size=9.8, fill="#047481")
    c.text(px1 + 28, py + 636, "clutter that dilutes uncompressed global softmax at 128K,", size=9.8, fill="#047857")
    c.text(px1 + 28, py + 652, "while Sliding Truncate hits 0% once needles pass 6,144.", size=9.8, fill="#047857")

    # ---------------- Panel (b): Global KV RAM & 128K Peak Metal ----------------
    px2 = 492
    c.rect(px2, py, pw, ph, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(px2 + 18, py + 28, "(b) Global KV Footprint & 128K Peak Metal", size=14.5, bold=True, fill="#0f172a")
    c.text(px2 + 18, py + 47, "32.1x Global KV Compression: 4,112 -> 127.97 MiB @ 128K", size=10.5, fill="#64748b")
    c.text(px2 + 18, py + 63, "Dynamic 16K Water-Fill: 0 Stranded Slots (L23: 11,288->11,799)", size=10.5, bold=True, fill="#1d4ed8")

    gx2, gy2, gw2, gh2 = px2 + 60, py + 94, pw - 88, 392
    max_mib = 4500.0
    for mv in (0, 1000, 2000, 3000, 4000):
        yy = gy2 + gh2 - (mv / max_mib) * gh2
        c.line(gx2, yy, gx2 + gw2, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(gx2 - 8, yy + 4, f"{mv}", size=9.8, fill="#334155", anchor="end")
    c.line(gx2, gy2 + gh2, gx2 + gw2, gy2 + gh2, stroke="#94a3b8", stroke_width=1.2)
    c.text(px2 + 15, gy2 + gh2 / 2, "Global KV RAM (MiB)", size=10.5, bold=True, fill="#334155", anchor="middle", rotate=-90)

    xs2 = [gx2 + 24 + i * ((gw2 - 48) / 3.0) for i in range(4)]
    for i, xl in enumerate(x_labels):
        c.text(xs2[i], gy2 + gh2 + 20, xl, size=11.0, bold=True, fill="#1e293b", anchor="middle")

    # Uncompressed BF16 Global KV line
    bf_pts = []
    for i, lk in enumerate(lengths):
        mv = float(pols["Uncompressed_Global_BF16_KV"]["lengths"][lk]["global_kv_mib"])
        bf_pts.append((xs2[i], gy2 + gh2 - (mv / max_mib) * gh2))
    c.polyline(bf_pts, stroke="#64748b", stroke_width=2.5)
    for i, (px_i, py_i) in enumerate(bf_pts):
        mv = float(pols["Uncompressed_Global_BF16_KV"]["lengths"][lengths[i]]["global_kv_mib"])
        c.circle(px_i, py_i, 5.8, fill="#64748b")
        dx_m = -16 if i in (1, 2) else 0
        c.text(px_i + dx_m, py_i - 11, f"{mv:.0f}M", size=9.5, bold=True, fill="#475569", anchor="middle")

    # GT-KV 4-Bit measured Campaign B retrieval line (124.765 MiB @ 16K pre-waterfill; 127.969 MiB @ 32K..128K)
    gt_pts = []
    for i, lk in enumerate(lengths):
        mv = float(pols["GTKV_4Bit_SO4_LoopWorkbench"]["lengths"][lk]["global_kv_mib"])
        gt_pts.append((xs2[i], gy2 + gh2 - (mv / max_mib) * gh2))
    c.polyline(gt_pts, stroke="#0d9488", stroke_width=2.8)
    for i, (px_i, py_i) in enumerate(gt_pts):
        c.diamond(px_i, py_i, 6.2, fill="#0d9488")
    # Distinct v1.1 dynamic water-fill marker at 16K (127.969 MiB from waterfill_16k_kl_check.json)
    wf16_y = gy2 + gh2 - (127.969 / max_mib) * gh2
    c.circle(xs2[0], wf16_y, 4.2, fill="#2563eb")
    c.text((xs2[1] + xs2[2]) / 2, gt_pts[1][1] - 14, "GT-KV 4-Bit: 124.8M (16K W15) -> 128.0M (32K-128K & v1.1 16K)", size=9.2, bold=True, fill="#0f766e", anchor="middle")

    # 128K Peak Metal + 16K Waterfill KL Summary Box
    c.rect(px2 + 18, py + 530, pw - 36, 140, fill="#eff6ff", stroke="#93c5fd", stroke_width=1.0, rx=8)
    c.text(px2 + 28, py + 550, "128K Total M4 Pro Peak Metal Working Set:", size=10.8, bold=True, fill="#1e3a8a")
    c.text(px2 + 28, py + 569, "- Uncompressed BF16 (2-bit): 16.02 GiB (4.016 GiB / 4,112 MiB KV)", size=9.5, fill="#334155")
    c.text(px2 + 28, py + 586, "- GT-MLX 2-bit + GT-KV: 11.38 GiB (-4.64 GiB saved!)", size=9.8, bold=True, fill="#0f766e")
    c.text(px2 + 28, py + 603, f"- GT-MLX 3-bit + GT-KV: {p3b['131072']['peak_metal_gib']:.2f} GiB ({p3b['131072']['decode_tok_s']:.1f} tok/s, 100% acc)", size=9.8, bold=True, fill="#1d4ed8")

    if waterfill_check and "policies" in waterfill_check:
        wf_p = waterfill_check["policies"]
        kl_wb = wf_p["GTKV_4Bit_SO4_LoopWorkbench"]["mean_kl_nats"]
        kl_un = wf_p["GTKV_4Bit_SO4_Uniform"]["mean_kl_nats"]
        kl_nr = wf_p["GTKV_4Bit_NoRotor"]["mean_kl_nats"]
        c.text(px2 + 28, py + 626, "v1.1 Dynamic Water-Fill 16K Dense Codebase KL:", size=10.0, bold=True, fill="#1e3a8a")
        c.text(px2 + 28, py + 643, f"SO(4) Uniform: {kl_un:.4f} | NoRotor: {kl_nr:.4f} nats", size=9.5, fill="#1e40af")
        c.text(px2 + 28, py + 659, f"SO(4) LoopWB (water-filled, L23=11,799): {kl_wb:.4f} nats", size=9.5, bold=True, fill="#0f766e")
    else:
        c.text(px2 + 28, py + 626, "v1.1 Dynamic Water-Fill (Commit 57df5a0):", size=10.0, bold=True, fill="#1e3a8a")
        c.text(px2 + 28, py + 643, "Reclaims 3.20 MiB at 16K -> full 127.97 MiB active,", size=9.5, fill="#1e40af")
        c.text(px2 + 28, py + 659, "lifting L23 readout from 11,288 -> 11,799 slots.", size=9.5, bold=True, fill="#0f766e")

    # ---------------- Panel (c): 128K Decode Speed & SO(4) Kurtosis Collapse ----------------
    px3 = 948
    pw3 = 456
    c.rect(px3, py, pw3, ph, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.3, rx=12)
    c.text(px3 + 18, py + 28, "(c) 128K Decode Speed & SO(4) Smoothing", size=14.5, bold=True, fill="#0f172a")
    c.text(px3 + 18, py + 47, "2.1x Faster 128K Decode (29.4 vs 14.0 tok/s) on M4 Pro", size=10.5, bold=True, fill="#0f766e")

    # Subchart c1: 16K -> 128K Decode Speed
    gx3, gy3, gw3, gh3 = px3 + 52, py + 76, pw3 - 78, 224
    s_max = 35.0
    for sv in (0, 10, 20, 30):
        yy = gy3 + gh3 - (sv / s_max) * gh3
        c.line(gx3, yy, gx3 + gw3, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(gx3 - 8, yy + 4, f"{sv}", size=9.5, fill="#334155", anchor="end")
    c.line(gx3, gy3 + gh3, gx3 + gw3, gy3 + gh3, stroke="#94a3b8", stroke_width=1.2)
    c.text(px3 + 15, gy3 + gh3 / 2, "Decode (tok/s)", size=10.0, bold=True, fill="#334155", anchor="middle", rotate=-90)

    xs3 = [gx3 + 22 + i * ((gw3 - 44) / 3.0) for i in range(4)]
    for i, xl in enumerate(x_labels):
        c.text(xs3[i], gy3 + gh3 + 18, xl, size=10.2, bold=True, fill="#1e293b", anchor="middle")

    bf_spd = [(xs3[i], gy3 + gh3 - (float(pols["Uncompressed_Global_BF16_KV"]["lengths"][lk]["decode_tok_s"]) / s_max) * gh3) for i, lk in enumerate(lengths)]
    gt_spd = [(xs3[i], gy3 + gh3 - (float(pols["GTKV_4Bit_SO4_LoopWorkbench"]["lengths"][lk]["decode_tok_s"]) / s_max) * gh3) for i, lk in enumerate(lengths)]
    c.polyline(bf_spd, stroke="#64748b", stroke_width=2.4)
    c.polyline(gt_spd, stroke="#0d9488", stroke_width=2.6)
    for i, lk in enumerate(lengths):
        bv = float(pols["Uncompressed_Global_BF16_KV"]["lengths"][lk]["decode_tok_s"])
        gv = float(pols["GTKV_4Bit_SO4_LoopWorkbench"]["lengths"][lk]["decode_tok_s"])
        c.circle(bf_spd[i][0], bf_spd[i][1], 5.2, fill="#64748b")
        c.diamond(gt_spd[i][0], gt_spd[i][1], 5.8, fill="#0d9488")
        c.text(bf_spd[i][0], bf_spd[i][1] + 16, f"{bv:.1f}", size=9.2, bold=True, fill="#475569", anchor="middle")
        c.text(gt_spd[i][0], gt_spd[i][1] - 10, f"{gv:.1f}", size=9.5, bold=True, fill="#0f766e", anchor="middle")

    # Subchart c2: SO(4) R_128 Kurtosis Collapse across 8 Real Global Visits
    c.text(px3 + 18, py + 344, "SO(4) R_128 Value p95 Kurtosis Collapse (8 Global Visits)", size=12.5, bold=True, fill="#0f172a")
    c.text(
        px3 + 18, py + 361,
        f"4-Bit Key MSE -{sm['mean_key_4bit_mse_reduction_pct']:.2f}% | Value MSE -{sm['mean_val_4bit_mse_reduction_pct']:.2f}% (L23: 48.21 -> 0.84)",
        size=10.0, bold=True, fill="#7c3aed",
    )

    kx, ky, kw, kh = px3 + 52, py + 382, pw3 - 78, 224
    k_max = 54.0
    for kv in (0, 15, 30, 45):
        yy = ky + kh - (kv / k_max) * kh
        c.line(kx, yy, kx + kw, yy, stroke="#e2e8f0", stroke_width=1.0)
        c.text(kx - 8, yy + 4, f"{kv}", size=9.5, fill="#334155", anchor="end")
    c.line(kx, ky + kh, kx + kw, ky + kh, stroke="#94a3b8", stroke_width=1.2)
    c.text(px3 + 15, ky + kh / 2, "Value p95 Kurtosis", size=10.0, bold=True, fill="#334155", anchor="middle", rotate=-90)

    per_pass = sm["per_pass"]
    p_step = kw / 8.0
    visit_labels = ["L5", "L11.0", "L17.0", "L11.1", "L17.1", "L11.2", "L17.2", "L23"]
    for pi, prow in enumerate(per_pass):
        raw_k = float(prow["v_stats"]["kurtosis_raw_p95"])
        so4_k = max(0.2, float(prow["v_stats"]["kurtosis_so4_p95"]))
        bx = kx + pi * p_step + 6
        bw_bar = (p_step - 14) / 2.0
        h_raw = (raw_k / k_max) * kh
        h_so4 = (so4_k / k_max) * kh
        c.rect(bx, ky + kh - h_raw, bw_bar, h_raw, fill="#cbd5e1", rx=2)
        c.rect(bx + bw_bar + 2, ky + kh - h_so4, bw_bar, max(3.0, h_so4), fill="#7c3aed", rx=2)
        c.text(bx + bw_bar / 2, ky + kh - h_raw - 5, f"{raw_k:.1f}", size=8.3, bold=(pi in (0, 7)), fill="#475569", anchor="middle")
        c.text(kx + (pi + 0.5) * p_step, ky + kh + 16, visit_labels[pi], size=9.0, bold=(pi == 7), fill="#1e293b", anchor="middle")

    c.rect(kx + 8, py + 634, 12, 10, fill="#cbd5e1", rx=2)
    c.text(kx + 25, py + 643, "Raw Unrotated Value p95 Kurtosis", size=9.8, fill="#475569")
    c.rect(kx + 215, py + 634, 12, 10, fill="#7c3aed", rx=2)
    c.text(kx + 232, py + 643, "Post-SO(4) R_128 (~0.72-0.84)", size=9.8, bold=True, fill="#5b21b6")

    # Bottom shared legend
    c.rect(36, 790, W - 72, 46, fill="#ffffff", stroke="#cbd5e1", stroke_width=1.1, rx=10)
    blegs = [
        ("GT-KV 4-Bit SO(4) (127.97 MiB, 30/30 Needles, 29.4 tok/s @ 128K)", "#0d9488", "diamond"),
        ("Uncompressed BF16 Global KV (4,112 MiB, 20/30 Needles, 14.0 tok/s @ 128K)", "#64748b", "circle"),
        ("Sliding Global Truncate (192 MiB, 6/30 Needles, 0% @ 64K/128K)", "#dc2626", "circle"),
    ]
    b_offs = [58, 560, 1055]
    for (lt, lc, ls), lx_i in zip(blegs, b_offs):
        if ls == "diamond":
            c.diamond(lx_i, 813, 6.2, fill=lc)
        else:
            c.circle(lx_i, 813, 5.8, fill=lc)
        c.text(lx_i + 14, 817, lt, size=10.3, bold=True, fill="#1e293b")

    return c.save(
        out_dir / "chart4_gtkv_128k_long_context.svg",
        out_dir / "chart4_gtkv_128k_long_context.png",
    )


def build_all_charts(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> list[dict[str, Any]]:
    audit = json.loads((data_dir / "wave15_audit_summary.json").read_text(encoding="utf-8"))
    calib = json.loads((data_dir / "calibration_loop_torque.json").read_text(encoding="utf-8"))
    wf_path = data_dir / "waterfill_16k_kl_check.json"
    wf = json.loads(wf_path.read_text(encoding="utf-8")) if wf_path.is_file() else None

    results = [
        build_chart1_pareto(audit, out_dir),
        build_chart2_benchmarks_and_kl(audit, out_dir),
        build_chart3_loop_torque_heatmap(audit, calib, out_dir),
        build_chart4_gtkv_128k(audit, wf, out_dir),
    ]
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build 4 zero-overlap SVG + 300 DPI PNG release charts")
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = p.parse_args(argv)

    res = build_all_charts(Path(args.data_dir).resolve(), Path(args.out_dir).resolve())
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

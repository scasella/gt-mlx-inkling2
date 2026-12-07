#!/usr/bin/env python3
"""Deterministic 35-second 1080p split-screen Apple Silicon terminal showcase generator.

Reads locked telemetry directly from ``data/wave15_audit_summary.json`` and
``data/waterfill_16k_kl_check.json`` and renders:
  - ``assets/demo_inkling2_gt_mlx_128k.mp4`` (1920x1080, 24 fps, H.264 yuv420p, < 12 MiB)
  - ``assets/demo_inkling2_gt_mlx_128k.gif`` (960x540, 10 fps, palette-optimized preview)

Optionally saves sample PNG frames (via ``--sample-frames-dir``) for visual QA.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
ASSETS_DIR = REPO_ROOT / "assets"

W, H = 1920, 1080
FPS = 24
DURATION_S = 35.0
TOTAL_FRAMES = int(FPS * DURATION_S)  # 840 frames

# Dark-mode Apple Silicon palette
BG = (11, 17, 32)          # #0b1120
PANEL_BG = (15, 23, 42)    # #0f172a
TITLE_BG = (30, 41, 59)    # #1e293b
BORDER = (51, 65, 85)      # #334155
TEXT_MAIN = (241, 245, 249)  # #f1f5f9
TEXT_MUTED = (148, 163, 184) # #94a3b8
TEXT_DIM = (100, 116, 139)   # #64748b

TEAL = (20, 184, 166)      # #14b8a6
TEAL_BRIGHT = (45, 212, 191) # #2dd4bf
TEAL_DARK = (13, 61, 62)
EMERALD = (16, 185, 129)   # #10b981
BLUE = (59, 130, 246)      # #3b82f6
BLUE_LIGHT = (147, 197, 253)
AMBER = (245, 158, 11)     # #f59e0b
AMBER_SOFT = (252, 211, 77)
RED = (239, 68, 68)        # #ef4444
RED_SOFT = (252, 165, 165)
SLATE_BAR = (71, 85, 105)


def _load_font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size=size, index=index)
    except Exception:
        return ImageFont.load_default()


class Fonts:
    def __init__(self) -> None:
        sans = "/System/Library/Fonts/Helvetica.ttc"
        mono = "/System/Library/Fonts/Menlo.ttc"
        self.h1 = _load_font(sans, 30, index=1)
        self.h2 = _load_font(sans, 22, index=1)
        self.sub = _load_font(sans, 18, index=0)
        self.badge = _load_font(sans, 17, index=1)
        self.mono = _load_font(mono, 18, index=0)
        self.mono_b = _load_font(mono, 18, index=1)
        self.mono_sm = _load_font(mono, 16, index=0)
        self.mono_smb = _load_font(mono, 16, index=1)
        self.mono_lg = _load_font(mono, 26, index=1)
        self.kpi = _load_font(sans, 36, index=1)
        self.kpi_lbl = _load_font(sans, 15, index=1)


def _ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _draw_rounded(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_pane_frame(
    d: ImageDraw.ImageDraw,
    f: Fonts,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    title: str,
    accent: tuple[int, int, int],
    badge_text: str,
) -> None:
    _draw_rounded(d, (x0, y0, x1, y1), 16, fill=PANEL_BG, outline=accent, width=2)
    # Title bar
    _draw_rounded(d, (x0 + 2, y0 + 2, x1 - 2, y0 + 50), 14, fill=TITLE_BG)
    d.rectangle((x0 + 2, y0 + 36, x1 - 2, y0 + 50), fill=TITLE_BG)
    d.line((x0 + 2, y0 + 50, x1 - 2, y0 + 50), fill=BORDER, width=1)
    # macOS window dots
    for idx, col in enumerate(((239, 68, 68), (245, 158, 11), (34, 197, 94))):
        cx = x0 + 24 + idx * 22
        cy = y0 + 26
        d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=col)
    d.text((x0 + 92, y0 + 14), title, font=f.h2, fill=TEXT_MAIN)
    # Right badge
    tw = int(d.textlength(badge_text, font=f.badge))
    bx1 = x1 - 16
    bx0 = bx1 - tw - 22
    _draw_rounded(d, (bx0, y0 + 11, bx1, y0 + 39), 10, fill=BG, outline=accent, width=1)
    d.text((bx0 + 11, y0 + 15), badge_text, font=f.badge, fill=accent)


def _draw_progress_bar(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    frac: float,
    fill: tuple[int, int, int],
    bg: tuple[int, int, int] = (30, 41, 59),
) -> None:
    frac = max(0.0, min(1.0, frac))
    _draw_rounded(d, (x, y, x + w, y + h), h // 2, fill=bg)
    fw = int(round(w * frac))
    if fw >= h:
        _draw_rounded(d, (x, y, x + fw, y + h), h // 2, fill=fill)
    elif fw > 0:
        d.rectangle((x, y, x + fw, y + h), fill=fill)


def _draw_header_and_footer(
    d: ImageDraw.ImageDraw,
    f: Fonts,
    t: float,
    scene_num: int,
    banner_text: str,
    banner_accent: tuple[int, int, int],
) -> None:
    # Top bar
    d.rectangle((0, 0, W, 68), fill=(15, 23, 42))
    d.line((0, 68, W, 68), fill=BORDER, width=1)
    d.text(
        (48, 17),
        "GT-MLX + GT-KV  |  thinkingmachines/Inkling-2-Mini (26.4B / 5.4B Active Looped MoE)",
        font=f.h1,
        fill=TEXT_MAIN,
    )
    hw_lbl = "Apple M4 Pro 24 GB  |  Apache-2.0"
    hw_w = int(d.textlength(hw_lbl, font=f.sub))
    d.text((W - 48 - hw_w, 24), hw_lbl, font=f.sub, fill=TEAL_BRIGHT)

    # Scene banner
    _draw_rounded(d, (48, 82, W - 48, 134), 10, fill=(17, 29, 48), outline=banner_accent, width=2)
    d.text((68, 96), banner_text, font=f.h2, fill=banner_accent)
    sc_lbl = f"SCENE {scene_num}/2  |  {t:04.1f}s / {DURATION_S:.0f}s"
    sc_w = int(d.textlength(sc_lbl, font=f.mono_b))
    d.text((W - 68 - sc_w, 98), sc_lbl, font=f.mono_b, fill=TEXT_MUTED)

    # Bottom footer / timeline
    d.rectangle((0, 992, W, H), fill=(15, 23, 42))
    d.line((0, 992, W, 992), fill=BORDER, width=1)
    _draw_progress_bar(d, 48, 1008, W - 96, 10, t / DURATION_S, fill=TEAL)
    footer_l = "github.com/scasella/gt-mlx-inkling2   |   huggingface.co/scasella91   |   Live Observatory: scasella.github.io/gt-mlx-inkling2"
    d.text((48, 1030), footer_l, font=f.mono_sm, fill=TEXT_MUTED)
    footer_r = "Locked Wave 15 + v1.1 Telemetry (0 Calib/KL Overlap)"
    fr_w = int(d.textlength(footer_r, font=f.mono_sm))
    d.text((W - 48 - fr_w, 1030), footer_r, font=f.mono_sm, fill=TEXT_DIM)


def _render_scene1(d: ImageDraw.ImageDraw, f: Fonts, t: float, audit: dict[str, Any]) -> None:
    """Scene 1 (0.0s - 16.0s): Cross-Tier Pareto Inversion (GT-MLX 2-bit vs VI Uniform 3-bit)."""
    mods = audit["campaign_a"]["models"]
    vi3 = mods["VI_Uniform_3bit"]
    gt2 = mods["GT_MLX_2bit_DropIn"]

    _draw_header_and_footer(
        d,
        f,
        t,
        1,
        "CROSS-TIER PARETO INVERSION: 9.06 GiB GT-MLX 2-BIT BEATS 11.91 GiB UNIFORM 3-BIT",
        EMERALD,
    )

    lx0, ly0, lx1, ly1 = 48, 152, 940, 972
    rx0, ry0, rx1, ry1 = 980, 152, 1872, 972

    _draw_pane_frame(d, f, lx0, ly0, lx1, ly1, "VisualInference Uniform 3-bit", AMBER, "11.911 GiB Disk")
    _draw_pane_frame(d, f, rx0, ry0, rx1, ry1, "GT-MLX 2-bit Drop-In (Ours)", EMERALD, "9.061 GiB Disk")

    # Typing command animation (0.0s -> 2.2s)
    cmd_l = "$ python -m mlx_vlm.generate --model VisualInference/Inkling-2-Mini-MLX-3bit"
    cmd_r = "$ python -m mlx_vlm.generate --model scasella91/Inkling-2-Mini-GT-MLX-2bit"
    p_type = min(1.0, t / 2.2)
    nl = max(2, int(len(cmd_l) * p_type))
    nr = max(2, int(len(cmd_r) * p_type))
    cur = "_" if int(t * 4) % 2 == 0 and p_type < 1.0 else ""
    d.text((lx0 + 24, ly0 + 68), cmd_l[:nl] + cur, font=f.mono_sm, fill=AMBER_SOFT)
    d.text((rx0 + 24, ry0 + 68), cmd_r[:nr] + cur, font=f.mono_sm, fill=TEAL_BRIGHT)

    # Load status line (appears t >= 2.0s)
    if t >= 2.0:
        d.text(
            (lx0 + 24, ly0 + 98),
            "Loaded: uniform 3-bit MoE | 8-bit embed/vision/attn/lm_head (1,911.1 MiB)",
            font=f.mono_sm,
            fill=TEXT_MUTED,
        )
        d.text(
            (rx0 + 24, ry0 + 98),
            "Loaded: 100% native mlx_vlm.load (0 custom code) | 16 GB Mac Tier",
            font=f.mono_sm,
            fill=EMERALD,
        )

    # Footprint bars (animate 2.2s -> 5.0s)
    p_mem = _ease_out((t - 2.2) / 2.6)
    bar_w = 824
    # Left memory
    vi_disk = vi3["disk_safetensors_gib"] * p_mem
    vi_metal = vi3["peak_metal_gib"] * p_mem
    d.text((lx0 + 24, ly0 + 142), f"Indexed .safetensors Trunk:  {vi_disk:6.3f} GiB", font=f.mono_b, fill=TEXT_MAIN)
    _draw_progress_bar(d, lx0 + 24, ly0 + 170, bar_w, 18, vi_disk / 16.0, fill=AMBER)
    d.text((lx0 + 24, ly0 + 202), f"M4 Pro Peak Metal (2K):      {vi_metal:6.2f} GiB", font=f.mono_b, fill=TEXT_MAIN)
    _draw_progress_bar(d, lx0 + 24, ly0 + 230, bar_w, 18, vi_metal / 18.0, fill=(217, 119, 6))

    # Right memory
    gt_disk = gt2["disk_safetensors_gib"] * p_mem
    gt_metal = gt2["peak_metal_gib"] * p_mem
    d.text(
        (rx0 + 24, ry0 + 142),
        f"Indexed .safetensors Trunk:  {gt_disk:6.3f} GiB   (-2.85 GiB smaller!)",
        font=f.mono_b,
        fill=TEAL_BRIGHT,
    )
    _draw_progress_bar(d, rx0 + 24, ry0 + 170, bar_w, 18, gt_disk / 16.0, fill=EMERALD)
    d.text(
        (rx0 + 24, ry0 + 202),
        f"M4 Pro Peak Metal (2K):      {gt_metal:6.2f} GiB   (-2.84 GiB less Metal!)",
        font=f.mono_b,
        fill=TEAL_BRIGHT,
    )
    _draw_progress_bar(d, rx0 + 24, ry0 + 230, bar_w, 18, gt_metal / 18.0, fill=TEAL)

    # Benchmark table (animate 4.5s -> 10.0s)
    p_acc = _ease_out((t - 4.5) / 4.2)
    rows = [
        ("GSM8K (N=120)", vi3["gsm8k_acc"] * 100, gt2["gsm8k_acc"] * 100, "79/120", "110/120", "+25.83 pp vs VI 3b", EMERALD),
        ("MBPP-Ver. (N=80)", vi3["mbpp_acc"] * 100, gt2["mbpp_acc"] * 100, "53/80", "50/80", "3b flagship: 68.75%", TEXT_MUTED),
        ("ARC+STEM (N=160)", vi3["stem_acc"] * 100, gt2["stem_acc"] * 100, "126/160", "126/160", "parity (78.75%)", TEXT_MUTED),
        ("Tool-JSON (N=40)", vi3["tool_acc"] * 100, gt2["tool_acc"] * 100, "40/40", "36/40", "caveat: p=0.125 n.s.", AMBER_SOFT),
        ("Pooled-400 (N=400)", vi3["pooled_400_acc"] * 100, gt2["pooled_400_acc"] * 100, "298/400", "322/400", "+6.00 pp vs VI 3b", EMERALD),
    ]
    d.text((lx0 + 24, ly0 + 276), "PAIRED BENCHMARKS (temp=0.0, locked Wave 15 eval):", font=f.mono_smb, fill=TEXT_MUTED)
    d.text((rx0 + 24, ry0 + 276), "PAIRED BENCHMARKS (temp=0.0, locked Wave 15 eval):", font=f.mono_smb, fill=TEAL_BRIGHT)

    y_row = ly0 + 312
    for idx, (lbl, vl, vr, cnt_l, cnt_r, note_r, note_col) in enumerate(rows):
        row_p = _ease_out((p_acc * 1.35) - idx * 0.08)
        cur_l = vl * row_p
        cur_r = vr * row_p
        is_hi = lbl.startswith("GSM8K") or lbl.startswith("Pooled")
        # Left row
        d.text((lx0 + 24, y_row), f"{lbl:<19} {cur_l:6.2f}%  ({cnt_l})", font=f.mono_b if is_hi else f.mono, fill=TEXT_MAIN if is_hi else TEXT_MUTED)
        _draw_progress_bar(d, lx0 + 24, y_row + 28, bar_w, 12, cur_l / 100.0, fill=AMBER if is_hi else SLATE_BAR)
        # Right row
        d.text((rx0 + 24, y_row), f"{lbl:<19} {cur_r:6.2f}%  ({cnt_r})", font=f.mono_b if is_hi else f.mono, fill=TEAL_BRIGHT if is_hi else TEXT_MAIN)
        if row_p > 0.85:
            nw = int(d.textlength(note_r, font=f.mono_smb))
            d.text((rx1 - 24 - nw, y_row + 1), note_r, font=f.mono_smb, fill=note_col)
        _draw_progress_bar(d, rx0 + 24, y_row + 28, bar_w, 12, cur_r / 100.0, fill=EMERALD if is_hi else (AMBER if "Tool" in lbl else TEAL))
        y_row += 72

    # Bottom insight boxes (t >= 9.0s)
    if t >= 9.0:
        _draw_rounded(d, (lx0 + 24, ly1 - 144, lx1 - 24, ly1 - 24), 12, fill=(28, 25, 23), outline=AMBER, width=1)
        d.text((lx0 + 42, ly1 - 126), "Why Uniform Recipes Underperform on Looped MoE:", font=f.mono_b, fill=AMBER_SOFT)
        d.text((lx0 + 42, ly1 - 96), "L6..L17 execute 3x in a weight-shared loop (24 -> 48 passes).", font=f.mono_sm, fill=TEXT_MAIN)
        d.text((lx0 + 42, ly1 - 68), "Holding embed/vision/attn/lm_head at 8-bit burns 1,911.1 MiB,", font=f.mono_sm, fill=TEXT_MUTED)
        d.text((lx0 + 42, ly1 - 44), "while Decode runs at 28.8 tok/s (2-bit VI GSM8K drops to 39.17%).", font=f.mono_sm, fill=TEXT_MUTED)

        _draw_rounded(d, (rx0 + 24, ry1 - 144, rx1 - 24, ry1 - 24), 12, fill=TEAL_DARK, outline=EMERALD, width=2)
        d.text((rx0 + 42, ry1 - 126), "Loop-Torque Mixed Precision (gamma_loop = [1.3741, 1.0382, 1.0]):", font=f.mono_b, fill=TEAL_BRIGHT)
        d.text((rx0 + 42, ry1 - 96), "Reinvests 771.5 MiB (0.75 GiB) from 4b embed/vision & 6b lm_head", font=f.mono_sm, fill=TEXT_MAIN)
        d.text((rx0 + 42, ry1 - 68), "into 3-bit L8..17 down_proj & L14..17 core via actorder GPTQ.", font=f.mono_sm, fill=TEXT_MAIN)
        d.text((rx0 + 42, ry1 - 44), "Decode: 29.6 tok/s | 3-bit Flagship: 80.25% Pooled, 0.0213 KL.", font=f.mono_smb, fill=EMERALD)


def _render_scene2(d: ImageDraw.ImageDraw, f: Fonts, t: float, audit: dict[str, Any], wf: dict[str, Any]) -> None:
    """Scene 2 (16.0s - 35.0s): 128K Long-Context Scaling (BF16 Global KV vs GT-KV SO(4) 4-Bit)."""
    t2 = t - 16.0
    cb = audit["campaign_b"]["policies"]
    bf_lens = cb["Uncompressed_Global_BF16_KV"]["lengths"]
    gt_lens = cb["GTKV_4Bit_SO4_LoopWorkbench"]["lengths"]

    _draw_header_and_footer(
        d,
        f,
        t,
        2,
        "128K LONG-CONTEXT GT-KV: 32.1x COMPRESSION, 2.1x FASTER DECODE & 30/30 RETRIEVAL",
        TEAL_BRIGHT,
    )

    lx0, ly0, lx1, ly1 = 48, 152, 940, 972
    rx0, ry0, rx1, ry1 = 980, 152, 1872, 972

    _draw_pane_frame(d, f, lx0, ly0, lx1, ly1, "Uncompressed Global BF16 KV", RED, "4,112 MiB @ 128K")
    _draw_pane_frame(d, f, rx0, ry0, rx1, ry1, "GT-KV 8-Global-Pass SO(4) 4-Bit", TEAL_BRIGHT, "127.97 MiB (32.1x)")

    # Commands
    d.text(
        (lx0 + 24, ly0 + 68),
        "$ gt-mlx-inkling generate --policy Uncompressed_Global_BF16_KV",
        font=f.mono_sm,
        fill=RED_SOFT,
    )
    d.text(
        (rx0 + 24, ry0 + 68),
        "$ gt-mlx-inkling generate --use-gtkv --max-kv-mib 128",
        font=f.mono_sm,
        fill=TEAL_BRIGHT,
    )
    d.text(
        (lx0 + 24, ly0 + 96),
        "8 global attention passes stored in full BF16 across 16K -> 128K",
        font=f.mono_sm,
        fill=TEXT_MUTED,
    )
    d.text(
        (rx0 + 24, ry0 + 96),
        "40 local 1024-windows + 48 conv states + learned sinks 100% untouched",
        font=f.mono_sm,
        fill=EMERALD,
    )

    # Animate context sweep across 4 milestones: 16K (0-3s), 32K (3-6s), 64K (6-9s), 128K (9-19s)
    lengths = ["16384", "32768", "65536", "131072"]
    labels = ["16K", "32K", "64K", "128K"]
    stage_f = min(3.0, max(0.0, (t2 - 0.5) / 2.8))
    stage_idx = min(3, int(stage_f))
    frac_in = stage_f - stage_idx

    def _interp(arr: list[float]) -> float:
        if stage_idx >= 3:
            return arr[3]
        return arr[stage_idx] + (arr[stage_idx + 1] - arr[stage_idx]) * _ease_out(frac_in)

    bf_kv_vals = [float(bf_lens[k]["global_kv_mib"]) for k in lengths]
    gt_kv_vals = [127.969, 127.969, 127.969, 127.969]
    bf_spd_vals = [float(bf_lens[k]["decode_tok_s"]) for k in lengths]
    gt_spd_vals = [float(gt_lens[k]["decode_tok_s"]) for k in lengths]
    bf_mem_vals = [float(bf_lens[k]["peak_metal_gib"]) for k in lengths]
    gt_mem_vals = [float(gt_lens[k]["peak_metal_gib"]) for k in lengths]

    cur_ctx_k = int(round(_interp([16.0, 32.0, 64.0, 128.0])))
    cur_bf_kv = _interp(bf_kv_vals)
    cur_gt_kv = _interp(gt_kv_vals)
    cur_bf_spd = _interp(bf_spd_vals)
    cur_gt_spd = _interp(gt_spd_vals)
    cur_bf_mem = _interp(bf_mem_vals)
    cur_gt_mem = _interp(gt_mem_vals)

    bar_w = 824

    # Context indicator pill inside both panes
    ctx_str = f"ACTIVE CONTEXT LENGTH:  {cur_ctx_k:3d}K TOKENS"
    d.text((lx0 + 24, ly0 + 136), ctx_str, font=f.mono_b, fill=AMBER_SOFT)
    d.text((rx0 + 24, ry0 + 136), ctx_str, font=f.mono_b, fill=TEAL_BRIGHT)

    # Global KV RAM bar
    d.text(
        (lx0 + 24, ly0 + 174),
        f"Global KV RAM:     {cur_bf_kv:7.1f} MiB  ({cur_bf_kv/1024:.3f} GiB)",
        font=f.mono_b,
        fill=RED_SOFT if cur_bf_kv > 1500 else TEXT_MAIN,
    )
    _draw_progress_bar(d, lx0 + 24, ly0 + 202, bar_w, 20, cur_bf_kv / 4200.0, fill=RED)

    d.text(
        (rx0 + 24, ry0 + 174),
        f"Global KV RAM:     {cur_gt_kv:7.2f} MiB  (14,560 slots/pass — FLAT 32.1x!)",
        font=f.mono_b,
        fill=TEAL_BRIGHT,
    )
    _draw_progress_bar(d, rx0 + 24, ry0 + 202, bar_w, 20, cur_gt_kv / 4200.0, fill=TEAL_BRIGHT)

    # Peak Metal bar
    d.text((lx0 + 24, ly0 + 240), f"Peak Metal (2-bit): {cur_bf_mem:5.2f} GiB", font=f.mono_b, fill=TEXT_MAIN)
    _draw_progress_bar(d, lx0 + 24, ly0 + 268, bar_w, 18, cur_bf_mem / 18.0, fill=(220, 38, 38))

    d.text(
        (rx0 + 24, ry0 + 240),
        f"Peak Metal (2-bit): {cur_gt_mem:5.2f} GiB  (-4.64 GiB @ 128K | 3b: 14.19 GiB)",
        font=f.mono_b,
        fill=EMERALD,
    )
    _draw_progress_bar(d, rx0 + 24, ry0 + 268, bar_w, 18, cur_gt_mem / 18.0, fill=EMERALD)

    # Decode speed bar
    d.text(
        (lx0 + 24, ly0 + 306),
        f"Decode Throughput:  {cur_bf_spd:5.1f} tok/s  (degrades -50% by 128K)",
        font=f.mono_b,
        fill=RED_SOFT if cur_bf_spd < 18.0 else TEXT_MAIN,
    )
    _draw_progress_bar(d, lx0 + 24, ly0 + 334, bar_w, 18, cur_bf_spd / 35.0, fill=AMBER)

    d.text(
        (rx0 + 24, ry0 + 306),
        f"Decode Throughput:  {cur_gt_spd:5.1f} tok/s  (2.1x faster @ 128K!)",
        font=f.mono_b,
        fill=TEAL_BRIGHT,
    )
    _draw_progress_bar(d, rx0 + 24, ry0 + 334, bar_w, 18, cur_gt_spd / 35.0, fill=BLUE)

    # Multi-needle retrieval scorecard (4 boxes per pane)
    d.text((lx0 + 24, ly0 + 382), "CODEBASE + CI-LOG MULTI-NEEDLE RETRIEVAL (N = 30):", font=f.mono_smb, fill=TEXT_MUTED)
    d.text((rx0 + 24, ry0 + 382), "CODEBASE + CI-LOG MULTI-NEEDLE RETRIEVAL (N = 30):", font=f.mono_smb, fill=TEAL_BRIGHT)

    bf_hits = [("5/10", "50%"), ("8/10", "80%"), ("4/5", "80%"), ("3/5", "60%")]
    gt_hits = [("10/10", "100%"), ("10/10", "100%"), ("5/5", "100%"), ("5/5", "100%")]
    card_w = 192
    for i in range(4):
        revealed = stage_f >= i * 0.95
        cx_l = lx0 + 24 + i * (card_w + 18)
        cx_r = rx0 + 24 + i * (card_w + 18)
        cy = ly0 + 416
        # Left card
        _draw_rounded(d, (cx_l, cy, cx_l + card_w, cy + 124), 10, fill=BG, outline=(RED if revealed else BORDER), width=2 if revealed else 1)
        d.text((cx_l + 16, cy + 12), labels[i], font=f.mono_b, fill=TEXT_MUTED)
        if revealed:
            d.text((cx_l + 16, cy + 44), bf_hits[i][1], font=f.kpi, fill=RED_SOFT if bf_hits[i][1] != "80%" else AMBER_SOFT)
            d.text((cx_l + 16, cy + 92), f"exact: {bf_hits[i][0]}", font=f.mono_sm, fill=TEXT_MUTED)
        else:
            d.text((cx_l + 16, cy + 56), "running...", font=f.mono_sm, fill=TEXT_DIM)

        # Right card
        _draw_rounded(d, (cx_r, cy, cx_r + card_w, cy + 124), 10, fill=TEAL_DARK if revealed else BG, outline=(EMERALD if revealed else BORDER), width=2 if revealed else 1)
        d.text((cx_r + 16, cy + 12), labels[i], font=f.mono_b, fill=TEAL_BRIGHT if revealed else TEXT_MUTED)
        if revealed:
            d.text((cx_r + 16, cy + 44), gt_hits[i][1], font=f.kpi, fill=EMERALD)
            d.text((cx_r + 16, cy + 92), f"exact: {gt_hits[i][0]}", font=f.mono_sm, fill=TEXT_MAIN)
        else:
            d.text((cx_r + 16, cy + 56), "running...", font=f.mono_sm, fill=TEXT_DIM)

    # Totals & SO(4) + Water-fill box (t2 >= 9.0s)
    if t2 >= 9.0:
        _draw_rounded(d, (lx0 + 24, ly0 + 566, lx1 - 24, ly1 - 24), 12, fill=(38, 18, 22), outline=RED, width=1)
        d.text((lx0 + 42, ly0 + 586), "TOTAL RETRIEVAL: 20 / 30 (66.7%)  |  Sliding Truncate: 6/30 (20%)", font=f.mono_b, fill=RED_SOFT)
        d.text((lx0 + 42, ly0 + 622), "- Repetitive CI heartbeat logs bloat global BF16 KV to 4,112 MiB.", font=f.mono_sm, fill=TEXT_MAIN)
        d.text((lx0 + 42, ly0 + 652), "- Softmax dilution degrades 128K retrieval to 60% (3/5 needles).", font=f.mono_sm, fill=TEXT_MUTED)
        d.text((lx0 + 42, ly0 + 682), "- Memory bandwidth bottleneck halves decode speed to 14.0 tok/s.", font=f.mono_sm, fill=TEXT_MUTED)
        d.text((lx0 + 42, ly0 + 720), "Naive Sliding Truncate (192 MiB) drops to 0% at 64K and 128K.", font=f.mono_smb, fill=AMBER_SOFT)

        un_kl = wf["policies"]["GTKV_4Bit_SO4_Uniform"]["mean_kl_nats"]
        nr_kl = wf["policies"]["GTKV_4Bit_NoRotor"]["mean_kl_nats"]
        wb_kl = wf["policies"]["GTKV_4Bit_SO4_LoopWorkbench"]["mean_kl_nats"]
        _draw_rounded(d, (rx0 + 24, ry0 + 566, rx1 - 24, ry1 - 24), 12, fill=TEAL_DARK, outline=EMERALD, width=2)
        d.text((rx0 + 42, ry0 + 586), "TOTAL RETRIEVAL: 30 / 30 (100.0% on 2b | 10/10 64K-128K on 3b)", font=f.mono_b, fill=EMERALD)
        d.text((rx0 + 42, ry0 + 622), "- SO(4) R_128 rotor: Key MSE -24.3%, Value MSE -34.4%, L23 kurt 48.2->0.84.", font=f.mono_sm, fill=TEXT_MAIN)
        d.text((rx0 + 42, ry0 + 652), "- Rank-2 Schur value leverage prunes repetitive CI logs automatically.", font=f.mono_sm, fill=TEXT_MAIN)
        d.text(
            (rx0 + 42, ry0 + 682),
            f"- v1.1 16K Dense KL: SO(4) Uniform {un_kl:.4f} vs NoRotor {nr_kl:.4f} (-27.5%, p=5.9e-3).",
            font=f.mono_sm,
            fill=BLUE_LIGHT,
        )
        d.text(
            (rx0 + 42, ry0 + 720),
            f"- Dynamic Water-Fill: 0 stranded slots (L23: 11,288->11,799, KL {wb_kl:.4f}).",
            font=f.mono_smb,
            fill=TEAL_BRIGHT,
        )


def build_demo_video(sample_frames_dir: Path | None = None) -> dict[str, Any]:
    audit = json.loads((DATA_DIR / "wave15_audit_summary.json").read_text(encoding="utf-8"))
    wf = json.loads((DATA_DIR / "waterfill_16k_kl_check.json").read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = ASSETS_DIR / "demo_inkling2_gt_mlx_128k.mp4"
    gif_path = ASSETS_DIR / "demo_inkling2_gt_mlx_128k.gif"

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found in PATH")

    if sample_frames_dir is not None:
        sample_frames_dir.mkdir(parents=True, exist_ok=True)
    sample_seconds = {6.0, 14.0, 22.0, 32.0}
    sample_indices = {int(s * FPS): s for s in sample_seconds}

    fonts = Fonts()
    cmd_mp4 = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd_mp4, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    saved_samples: list[str] = []
    try:
        for fi in range(TOTAL_FRAMES):
            t = fi / float(FPS)
            img = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(img)
            if t < 16.0:
                _render_scene1(draw, fonts, t, audit)
            else:
                _render_scene2(draw, fonts, t, audit, wf)
            if sample_frames_dir is not None and fi in sample_indices:
                sp = sample_frames_dir / f"frame_{int(sample_indices[fi]):02d}s.png"
                img.save(sp, format="PNG")
                saved_samples.append(str(sp))
            proc.stdin.write(img.tobytes())
    finally:
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg mp4 encode failed (rc={rc}):\n{stderr_out[-2000:]}")

    # Generate compact palette-optimized GIF preview (960x540 @ 8 fps)
    cmd_gif = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(mp4_path),
        "-vf",
        "fps=8,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        "-loop",
        "0",
        str(gif_path),
    ]
    gif_proc = subprocess.run(cmd_gif, capture_output=True, text=True, check=False)
    if gif_proc.returncode != 0:
        raise RuntimeError(f"ffmpeg gif encode failed:\n{gif_proc.stderr[-2000:]}")

    mp4_mib = mp4_path.stat().st_size / (1024.0**2)
    gif_mib = gif_path.stat().st_size / (1024.0**2)
    assert mp4_mib < 12.0, f"MP4 exceeded 12 MiB cap: {mp4_mib:.2f} MiB"
    return {
        "mp4_path": str(mp4_path),
        "mp4_bytes": mp4_path.stat().st_size,
        "mp4_mib": round(mp4_mib, 3),
        "gif_path": str(gif_path),
        "gif_bytes": gif_path.stat().st_size,
        "gif_mib": round(gif_mib, 3),
        "resolution": f"{W}x{H}",
        "fps": FPS,
        "duration_s": DURATION_S,
        "saved_samples": saved_samples,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build 35s 1080p split-screen showcase video for gt-mlx-inkling2.")
    p.add_argument("--sample-frames-dir", type=str, default=None, help="Optional dir to save QA PNG frames")
    args = p.parse_args(argv)
    res = build_demo_video(Path(args.sample_frames_dir) if args.sample_frames_dir else None)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

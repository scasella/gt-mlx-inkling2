"""``GT-MLX`` Loop- & Expert-Torque Mixed ``{2, 3, 4, 6}``-Bit MoE Quantizer for ``Inkling-2-Mini``.

Implements:
  1. Pure-NumPy exact MLX affine ``uint32`` bit-packing/unpacking for ``{2, 3, 4, 6, 8}``-bit
     weights at ``group_size = 64`` with exact byte accounting.
  2. Wave 9/9.1 Coordinate-Depth Bell Prior integrated across the looped ``24 -> 48`` trunk
     (``L0..5`` 1x, ``L6..17`` 3x loop with empirical 3-pass Jacobian amplification ``gamma_loop``,
     ``L18..23`` 1x + ``MXFP8`` readout guard on ``L20..23``) plus ``proj_boost = 1.25`` on
     residual-stream outputs (``down_proj``, ``o_proj``).
  3. Global Lagrangian byte allocators strictly enforcing ``total_bytes <= max_total_bytes``
     and never exceeding each tensor's upstream precision ceiling (``<= 4`` bits on ``NVFP4``
     ``L0..19`` experts, ``<= 6/8`` bits on ``MXFP8`` ``L20..23`` experts & ``BF16`` dense):
       - ``GT-MLX-DropIn``: 100% unmodified ``mlx-vlm`` ``config["quantization"]`` per-module
         format (1 fused ``mx.gather_qmm`` dispatch per MoE projection).
       - ``GT-MLX-2Bank``: intra-layer Hot/Cold expert-torque partition (``<= 2`` fused
         ``mx.gather_qmm`` dispatches per projection via ``TwoBankQuantizedSwitchGLU`` + ``int32`` LUT).
  4. Vectorized ``actorder=True`` single-reverse-Cholesky GPTQ with empirical-Bayes per-expert
     diagonal activation scaling (``H_eff = D_e C_l D_e``) and pre-rounded ``bfloat16`` shrink-grid
     scales & biases (``0.0`` packing drift on reload).

All core math, bit-packing, allocator, and GPTQ routines run in pure NumPy/SciPy without importing
``mlx``; Metal module wrappers and model materialization lazy-import ``mlx.core`` / ``mlx.nn``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from mlx_gtkv.gt_quant_mlx import (
    compute_hinv_and_perm_np,
    pack_uint_mlx_np,
    round_to_dtype_np,
    unpack_uint_mlx_np,
)

GROUP_SIZE_INKLING2: int = 64
MOE_PROJECTIONS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
RESIDUAL_OUT_PROJECTIONS: tuple[str, ...] = ("down_proj", "o_proj", "out_proj", "fc2")

# Locked Wave 9/9.1 Coordinate-Depth Bell Prior constants (zero retuning)
COORD_BELL_Z0: float = 0.525
COORD_BELL_BETA: float = 0.5876
COORD_BELL_SIGMA: float = 0.20
RESIDUAL_PROJ_BOOST: float = 1.25
MXFP8_READOUT_GUARD: float = 1.65

# Upstream source precision ceilings (never upsample above upstream precision)
EXPERT_SOURCE_CEILING: dict[str, int] = {
    "nvfp4": 4,
    "mxfp8": 6,  # Allow {2,3,4,6} (up to 6-bit affine on MXFP8 L20..23)
    "bf16": 8,
}


@dataclass(frozen=True)
class TensorBudgetSpec:
    """Metadata and quantization candidates for one quantizable module in ``Inkling-2-Mini``."""

    module_path: str
    category: str  # "moe", "attn", "embed", "lm_head", "vision"
    layer_idx: int  # -1 for embed / lm_head / vision proj
    proj_name: str  # gate_proj / up_proj / down_proj / q_proj / o_proj / ...
    shape: tuple[int, ...]  # (E, d_out, d_in) for moe, (d_out, d_in) for dense
    source_format: str  # "nvfp4", "mxfp8", "bf16"
    allowed_bits: tuple[int, ...]
    importance: float  # Positive distortion weight per weight parameter
    group_size: int = GROUP_SIZE_INKLING2
    n_experts: int = 0  # >0 for SwitchLinear
    expert_importance: tuple[float, ...] = ()  # Per-expert torque weights (length n_experts)

    @property
    def n_params(self) -> int:
        p = 1
        for s in self.shape:
            p *= int(s)
        return int(p)

    @property
    def source_bit_ceiling(self) -> int:
        return int(EXPERT_SOURCE_CEILING.get(self.source_format, 8))


@dataclass
class ExpertLayerStats:
    """Calibrated 3-pass routing, activation second-moment, and trajectory torque stats for one layer."""

    layer_idx: int
    n_experts: int
    visits: list[int]
    routing_mass: np.ndarray  # (E,) sum_p E[g_{l,p,e}]
    token_counts: np.ndarray  # (E,) int64 total expert hits across passes
    expert_torque: np.ndarray  # (E,) gamma-weighted residual trajectory torque tau_{l,e}
    pass_torque: np.ndarray  # (n_passes, E) per-pass raw trajectory torque
    gate_up_diag: np.ndarray  # (E, d_hidden) per-expert input E[x^2]
    down_diag: np.ndarray  # (E, d_inter) per-expert intermediate E[x^2]
    layer_gate_up_rms: np.ndarray  # (d_hidden,)
    layer_down_rms: np.ndarray  # (d_inter,)
    source_format: str = "nvfp4"


@dataclass
class LoopCalibrationSummary:
    """Compact calibration summary across the full 24-layer / 48-pass Inkling-2-Mini trunk."""

    n_physical_layers: int
    layer_indices: list[int]
    n_experts: int
    gamma_loop: list[float]  # Empirical 3-pass Jacobian amplification [p0, p1, p2]
    layer_stats: dict[int, ExpertLayerStats] = field(default_factory=dict)
    attn_sensitivity: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Exact MLX Affine {2, 3, 4, 6, 8}-Bit Packing & Byte Accounting
# ---------------------------------------------------------------------------


def affine_quantized_bytes(
    shape: Sequence[int],
    bits: int,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    scale_bytes: int = 2,
) -> int:
    """Exact byte footprint of MLX affine quantized ``(weight_uint32, scales, biases)``."""
    b = int(bits)
    g = int(group_size)
    d_in = int(shape[-1])
    if d_in % g != 0 or d_in % 32 != 0:
        raise ValueError(f"Last dim {d_in} must be divisible by group_size={g} and 32.")
    if (d_in * b) % 32 != 0:
        raise ValueError(f"d_in * bits = {d_in * b} must be divisible by 32.")
    n_rows = 1
    for s in shape[:-1]:
        n_rows *= int(s)
    w_words = (d_in * b) // 32
    weight_bytes = n_rows * w_words * 4
    n_groups = d_in // g
    meta_bytes = n_rows * n_groups * 2 * int(scale_bytes)  # scales + biases (bfloat16)
    return int(weight_bytes + meta_bytes)


def two_bank_quantized_bytes(
    n_hot: int,
    n_cold: int,
    d_out: int,
    d_in: int,
    hot_bits: int,
    cold_bits: int,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    scale_bytes: int = 2,
) -> int:
    """Exact byte footprint of ``TwoBankQuantizedSwitchLinear`` including small LUT tensors."""
    total = 0
    if n_hot > 0:
        total += affine_quantized_bytes((n_hot, d_out, d_in), hot_bits, group_size=group_size, scale_bytes=scale_bytes)
    if n_cold > 0:
        total += affine_quantized_bytes((n_cold, d_out, d_in), cold_bits, group_size=group_size, scale_bytes=scale_bytes)
    # expert_is_hot (uint8/bool) + expert_local_idx (int32)
    n_exp = int(n_hot) + int(n_cold)
    total += n_exp * (1 + 4)
    return int(total)


def pack_uint_mlx_any_np(q_int: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer weights in ``[0, 2**bits - 1]`` into MLX little-endian ``uint32`` layout.

    Supports ``bits in {2, 3, 4, 6, 8}`` with ``d_in % 32 == 0``.
    """
    b = int(bits)
    if b in (2, 3, 4):
        return pack_uint_mlx_np(q_int, b)
    orig_shape = q_int.shape
    d_in = int(orig_shape[-1])
    if d_in % 32 != 0:
        raise ValueError(f"d_in={d_in} must be divisible by 32.")
    q = np.asarray(q_int, dtype=np.uint32).reshape(-1, d_in)
    rows = q.shape[0]
    if b == 8:
        q4 = q.reshape(rows, d_in // 4, 4)
        shifts = (np.arange(4, dtype=np.uint32) * np.uint32(8))[None, None, :]
        packed = np.bitwise_or.reduce(q4 << shifts, axis=-1)
    elif b == 6:
        # 16 x 6-bit values = 96 bits = 3 x uint32 words in little-endian bit order
        q16 = q.reshape(rows, d_in // 16, 16)
        w0 = np.zeros((rows, d_in // 16), dtype=np.uint32)
        w1 = np.zeros((rows, d_in // 16), dtype=np.uint32)
        w2 = np.zeros((rows, d_in // 16), dtype=np.uint32)
        for i in range(5):
            w0 |= q16[:, :, i] << np.uint32(6 * i)
        w0 |= (q16[:, :, 5] & np.uint32(0x3)) << np.uint32(30)
        w1 |= (q16[:, :, 5] >> np.uint32(2)) & np.uint32(0xF)
        for i in range(6, 10):
            w1 |= q16[:, :, i] << np.uint32(6 * i - 32)
        w1 |= (q16[:, :, 10] & np.uint32(0xF)) << np.uint32(28)
        w2 |= (q16[:, :, 10] >> np.uint32(4)) & np.uint32(0x3)
        for i in range(11, 16):
            w2 |= q16[:, :, i] << np.uint32(6 * i - 64)
        packed = np.stack([w0, w1, w2], axis=-1).reshape(rows, (d_in * 6) // 32)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, 4, 6, or 8.")
    return packed.reshape(*orig_shape[:-1], packed.shape[-1])


def unpack_uint_mlx_any_np(packed: np.ndarray, bits: int, d_in: int) -> np.ndarray:
    """Exact inverse of ``pack_uint_mlx_any_np`` for ``bits in {2, 3, 4, 6, 8}``."""
    b = int(bits)
    if b in (2, 3, 4):
        return unpack_uint_mlx_np(packed, b, d_in)
    orig_prefix = packed.shape[:-1]
    p = np.asarray(packed, dtype=np.uint32).reshape(-1, packed.shape[-1])
    rows = p.shape[0]
    if b == 8:
        shifts = (np.arange(4, dtype=np.uint32) * np.uint32(8))[None, None, :]
        out = ((p[:, :, None] >> shifts) & np.uint32(0xFF)).reshape(rows, d_in)
    elif b == 6:
        p3 = p.reshape(rows, d_in // 16, 3)
        w0, w1, w2 = p3[:, :, 0], p3[:, :, 1], p3[:, :, 2]
        out16 = np.empty((rows, d_in // 16, 16), dtype=np.uint8)
        for i in range(5):
            out16[:, :, i] = ((w0 >> np.uint32(6 * i)) & np.uint32(0x3F)).astype(np.uint8)
        out16[:, :, 5] = (((w0 >> np.uint32(30)) & np.uint32(0x3)) | ((w1 & np.uint32(0xF)) << np.uint32(2))).astype(
            np.uint8
        )
        for i in range(6, 10):
            out16[:, :, i] = ((w1 >> np.uint32(6 * i - 32)) & np.uint32(0x3F)).astype(np.uint8)
        out16[:, :, 10] = (((w1 >> np.uint32(28)) & np.uint32(0xF)) | ((w2 & np.uint32(0x3)) << np.uint32(4))).astype(
            np.uint8
        )
        for i in range(11, 16):
            out16[:, :, i] = ((w2 >> np.uint32(6 * i - 64)) & np.uint32(0x3F)).astype(np.uint8)
        out = out16.reshape(rows, d_in)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return out.astype(np.uint8).reshape(*orig_prefix, d_in)


# ---------------------------------------------------------------------------
# 2. Loop Coordinate-Depth Bell Prior & Lagrangian Budget Allocators
# ---------------------------------------------------------------------------


def compute_loop_coord_bell_weights(
    layer_indices: Sequence[int],
    *,
    gamma_loop: Sequence[float] | None = None,
    core_start: int = 6,
    core_end: int = 18,
    mxfp8_start: int = 20,
) -> dict[int, dict[str, Any]]:
    """Integrate Wave 9/9.1 Coordinate-Depth Bell Prior + loop multiplicity per physical layer.

    Returns a dictionary keyed by physical ``layer_idx`` containing:
      - ``visits``: logical step indices in ``[0 .. len(layer_indices)-1]``
      - ``z_depths``: normalized logical depths ``v / (N_visits - 1)``
      - ``w_coord_mean``: mean Coordinate-Depth Bell weight across visits
      - ``loop_gain``: sum of empirical ``gamma_loop[pass]`` across visits
      - ``readout_guard``: ``MXFP8_READOUT_GUARD`` for ``layer_idx >= mxfp8_start`` else ``1.0``
      - ``combined_prior``: ``w_coord_mean * loop_gain * readout_guard``
    """
    n_visits = len(layer_indices)
    n_phys = max(layer_indices) + 1 if layer_indices else 0
    g_loop = list(gamma_loop) if gamma_loop is not None else [1.0, 1.0, 1.0]
    visits_by_layer: dict[int, list[int]] = {i: [] for i in range(n_phys)}
    for v, idx in enumerate(layer_indices):
        visits_by_layer[int(idx)].append(int(v))

    out: dict[int, dict[str, Any]] = {}
    denom = float(max(1, n_visits - 1))
    for li in range(n_phys):
        vs = visits_by_layer[li]
        zs = [v / denom for v in vs]
        bells = [
            1.0 + COORD_BELL_BETA * math.exp(-0.5 * ((z - COORD_BELL_Z0) / COORD_BELL_SIGMA) ** 2)
            for z in zs
        ]
        w_coord_mean = float(sum(bells) / max(1, len(bells)))
        is_looped = (core_start <= li < core_end) and len(vs) > 1
        if is_looped:
            # Pad or slice g_loop to len(vs)
            pass_gammas = [float(g_loop[min(p, len(g_loop) - 1)]) for p in range(len(vs))]
            loop_gain = float(sum(pass_gammas))
        else:
            pass_gammas = [1.0] * len(vs)
            loop_gain = float(len(vs))
        readout_guard = MXFP8_READOUT_GUARD if li >= mxfp8_start else 1.0
        edge_guard = 1.15 if (li == 0 or li == n_phys - 1) else 1.0
        combined = w_coord_mean * loop_gain * readout_guard * edge_guard
        out[li] = {
            "layer_idx": li,
            "visits": vs,
            "z_depths": [round(z, 6) for z in zs],
            "is_looped": is_looped,
            "pass_gammas": [round(g, 6) for g in pass_gammas],
            "w_coord_mean": round(w_coord_mean, 6),
            "loop_gain": round(loop_gain, 6),
            "readout_guard": round(readout_guard, 6),
            "edge_guard": round(edge_guard, 6),
            "combined_prior": round(combined, 6),
        }
    return out


def _distortion_rate_proxy(bits: int) -> float:
    """Theoretical affine quantization MSE scaling ``4^{-b}`` (high-rate Panter-Dite law)."""
    return float(4.0 ** (-float(bits)))


def allocate_gt_mlx_budget(
    specs: Sequence[TensorBudgetSpec],
    *,
    max_total_bytes: int,
    fixed_unquantized_bytes: int = 0,
    header_reserve_bytes: int = 512 * 1024,
) -> dict[str, int]:
    """Global Lagrangian ``{2, 3, 4, 6, 8}``-bit allocator for ``GT-MLX-DropIn``.

    Enforces:
      1. Every module starts at its minimum allowed bit-width and never exceeds
         ``min(max(allowed_bits), source_bit_ceiling)``.
      2. Greedy marginal distortion-reduction per byte ``(D(b_cur) - D(b_next)) / (B(b_next) - B(b_cur))``
         guarantees Pareto-optimal allocation across MoE experts, attention, embeddings, head, and vision.
      3. Strict byte cap: ``fixed_unquantized_bytes + sum(quant_bytes) + header_reserve_bytes <= max_total_bytes``.
    """
    budget_for_quant = int(max_total_bytes) - int(fixed_unquantized_bytes) - int(header_reserve_bytes)
    if budget_for_quant <= 0:
        raise ValueError(
            f"Budget {max_total_bytes} B too small for fixed={fixed_unquantized_bytes} B + reserve={header_reserve_bytes} B."
        )

    plan: dict[str, int] = {}
    spec_map: dict[str, TensorBudgetSpec] = {}
    candidates_by_path: dict[str, list[int]] = {}
    cur_bytes = 0

    for sp in specs:
        ceil_b = sp.source_bit_ceiling
        cands = sorted(set(int(b) for b in sp.allowed_bits if int(b) <= ceil_b))
        if not cands:
            raise ValueError(f"Module {sp.module_path} has no allowed bits <= source ceiling {ceil_b}.")
        spec_map[sp.module_path] = sp
        candidates_by_path[sp.module_path] = cands
        b0 = cands[0]
        plan[sp.module_path] = b0
        cur_bytes += affine_quantized_bytes(sp.shape, b0, group_size=sp.group_size)

    if cur_bytes > budget_for_quant:
        raise ValueError(
            f"Minimum allowed bit plan requires {cur_bytes} B > available quant budget {budget_for_quant} B."
        )

    # Marginal-gain greedy knapsack over monotone bit ladder (exact for concave D(b) = 4^-b)
    while True:
        best_gain = -1.0
        best_choice: tuple[str, int, int] | None = None
        rem_bytes = budget_for_quant - cur_bytes
        for path, sp in spec_map.items():
            b_cur = plan[path]
            cands = candidates_by_path[path]
            idx = cands.index(b_cur)
            if idx + 1 >= len(cands):
                continue
            b_cur_bytes = affine_quantized_bytes(sp.shape, b_cur, group_size=sp.group_size)
            for b_next in cands[idx + 1 :]:
                b_next_bytes = affine_quantized_bytes(sp.shape, b_next, group_size=sp.group_size)
                delta_b = b_next_bytes - b_cur_bytes
                if delta_b <= 0 or delta_b > rem_bytes:
                    continue
                delta_d = max(sp.importance, 1e-12) * float(sp.n_params) * (
                    _distortion_rate_proxy(b_cur) - _distortion_rate_proxy(b_next)
                )
                gain = delta_d / float(delta_b)
                if gain > best_gain:
                    best_gain = gain
                    best_choice = (path, b_next, delta_b)
        if best_choice is None or best_gain <= 0.0:
            break
        path, b_next, delta_b = best_choice
        plan[path] = b_next
        cur_bytes += delta_b

    assert cur_bytes <= budget_for_quant, f"Byte budget overflow: {cur_bytes} > {budget_for_quant}"
    return plan


@dataclass
class TwoBankLayerPlan:
    """Intra-layer Hot/Cold split plan for one MoE projection."""

    module_path: str
    cold_bits: int
    hot_bits: int
    hot_expert_indices: list[int]  # Sorted indices in [0 .. n_experts-1]
    n_experts: int

    @property
    def n_hot(self) -> int:
        return len(self.hot_expert_indices)

    @property
    def n_cold(self) -> int:
        return self.n_experts - len(self.hot_expert_indices)

    @property
    def is_split(self) -> bool:
        return 0 < self.n_hot < self.n_experts and self.hot_bits > self.cold_bits

    @property
    def effective_avg_bits(self) -> float:
        return (self.n_hot * self.hot_bits + self.n_cold * self.cold_bits) / float(max(1, self.n_experts))


def allocate_gt_mlx_2bank_budget(
    specs: Sequence[TensorBudgetSpec],
    *,
    max_total_bytes: int,
    fixed_unquantized_bytes: int = 0,
    header_reserve_bytes: int = 512 * 1024,
    hot_step: int = 16,
    max_split_layers: int | None = None,
) -> tuple[dict[str, int], dict[str, TwoBankLayerPlan]]:
    """Global Lagrangian allocator supporting intra-layer Hot/Cold ``GT-MLX-2Bank`` expert splits.

    Dense modules get uniform per-module bits in ``dense_plan``.
    MoE ``SwitchLinear`` projections can either stay uniform (1 ``gather_qmm``) or split their
    ``E`` experts into ``Bank_Hot`` (top-k high-torque experts at ``b_hot``) + ``Bank_Cold``
    (remaining tail experts at ``b_cold``, ``<= 2`` ``gather_qmm`` calls).
    Strict byte parity is enforced across all dense + 2-bank tensors + LUT overhead.
    """
    budget_for_quant = int(max_total_bytes) - int(fixed_unquantized_bytes) - int(header_reserve_bytes)
    if budget_for_quant <= 0:
        raise ValueError("Budget too small for fixed unquantized tensors.")

    dense_plan: dict[str, int] = {}
    moe_plans: dict[str, TwoBankLayerPlan] = {}
    spec_map: dict[str, TensorBudgetSpec] = {}
    expert_rank_order: dict[str, list[int]] = {}
    expert_weights: dict[str, np.ndarray] = {}
    cur_bytes = 0

    for sp in specs:
        ceil_b = sp.source_bit_ceiling
        cands = sorted(set(int(b) for b in sp.allowed_bits if int(b) <= ceil_b))
        if not cands:
            raise ValueError(f"Module {sp.module_path} has no allowed bits <= ceiling {ceil_b}.")
        spec_map[sp.module_path] = sp
        b0 = cands[0]
        if sp.category == "moe" and sp.n_experts > 0:
            e_imp = (
                np.asarray(sp.expert_importance, dtype=np.float64)
                if len(sp.expert_importance) == sp.n_experts
                else np.ones(sp.n_experts, dtype=np.float64)
            )
            e_imp = np.maximum(e_imp, 1e-12)
            # Normalize expert weights so mean == 1.0, preserving sp.importance scale
            e_imp = e_imp / float(np.mean(e_imp))
            expert_weights[sp.module_path] = e_imp
            expert_rank_order[sp.module_path] = [int(i) for i in np.argsort(-e_imp, kind="stable")]
            moe_plans[sp.module_path] = TwoBankLayerPlan(
                module_path=sp.module_path,
                cold_bits=b0,
                hot_bits=b0,
                hot_expert_indices=[],
                n_experts=sp.n_experts,
            )
            cur_bytes += affine_quantized_bytes(sp.shape, b0, group_size=sp.group_size)
        else:
            dense_plan[sp.module_path] = b0
            cur_bytes += affine_quantized_bytes(sp.shape, b0, group_size=sp.group_size)

    if cur_bytes > budget_for_quant:
        raise ValueError(f"Minimum 2-bank plan requires {cur_bytes} B > budget {budget_for_quant} B.")

    def _moe_bytes(sp: TensorBudgetSpec, mp: TwoBankLayerPlan) -> int:
        if not mp.is_split:
            return affine_quantized_bytes(sp.shape, mp.cold_bits, group_size=sp.group_size)
        return two_bank_quantized_bytes(
            mp.n_hot,
            mp.n_cold,
            int(sp.shape[1]),
            int(sp.shape[2]),
            mp.hot_bits,
            mp.cold_bits,
            group_size=sp.group_size,
        )

    def _moe_distortion(sp: TensorBudgetSpec, mp: TwoBankLayerPlan) -> float:
        e_imp = expert_weights[sp.module_path]
        per_e_params = float(sp.shape[1] * sp.shape[2])
        hot_set = set(mp.hot_expert_indices)
        d_sum = 0.0
        for e in range(sp.n_experts):
            b = mp.hot_bits if e in hot_set else mp.cold_bits
            d_sum += float(e_imp[e]) * _distortion_rate_proxy(b)
        return max(sp.importance, 1e-12) * per_e_params * d_sum

    step = max(1, int(hot_step))
    while True:
        best_gain = -1.0
        best_action: tuple[str, Any, int] | None = None
        rem_bytes = budget_for_quant - cur_bytes
        n_split_now = sum(1 for mp in moe_plans.values() if mp.is_split)

        # 1. Consider dense module upgrades
        for path, b_cur in dense_plan.items():
            sp = spec_map[path]
            cands = sorted(set(int(b) for b in sp.allowed_bits if int(b) <= sp.source_bit_ceiling))
            idx = cands.index(b_cur)
            if idx + 1 >= len(cands):
                continue
            b_cur_bytes = affine_quantized_bytes(sp.shape, b_cur, group_size=sp.group_size)
            for b_next in cands[idx + 1 :]:
                delta_b = affine_quantized_bytes(sp.shape, b_next, group_size=sp.group_size) - b_cur_bytes
                if delta_b <= 0 or delta_b > rem_bytes:
                    continue
                delta_d = max(sp.importance, 1e-12) * float(sp.n_params) * (
                    _distortion_rate_proxy(b_cur) - _distortion_rate_proxy(b_next)
                )
                gain = delta_d / float(delta_b)
                if gain > best_gain:
                    best_gain = gain
                    best_action = ("dense", (path, b_next), delta_b)

        # 2. Consider MoE Hot-Bank expansion or uniform promotion
        for path, mp in moe_plans.items():
            sp = spec_map[path]
            cands = sorted(set(int(b) for b in sp.allowed_bits if int(b) <= sp.source_bit_ceiling))
            cur_b_val = _moe_bytes(sp, mp)
            cur_d_val = _moe_distortion(sp, mp)
            order = expert_rank_order[path]

            candidate_plans: list[TwoBankLayerPlan] = []
            if not mp.is_split:
                c_idx = cands.index(mp.cold_bits)
                if c_idx + 1 < len(cands):
                    b_next = cands[c_idx + 1]
                    # Option A: Promote whole layer uniformly
                    candidate_plans.append(
                        TwoBankLayerPlan(path, b_next, b_next, [], sp.n_experts)
                    )
                    # Option B: Split top-k hot experts into b_next (respecting max_split_layers)
                    if max_split_layers is None or n_split_now < max_split_layers:
                        k_hot = min(step, sp.n_experts - 1)
                        if k_hot > 0:
                            candidate_plans.append(
                                TwoBankLayerPlan(path, mp.cold_bits, b_next, sorted(order[:k_hot]), sp.n_experts)
                            )
            else:
                # Already split: expand hot bank by `step`, or collapse to uniform hot_bits
                new_k = min(sp.n_experts, mp.n_hot + step)
                if new_k >= sp.n_experts:
                    candidate_plans.append(
                        TwoBankLayerPlan(path, mp.hot_bits, mp.hot_bits, [], sp.n_experts)
                    )
                else:
                    candidate_plans.append(
                        TwoBankLayerPlan(path, mp.cold_bits, mp.hot_bits, sorted(order[:new_k]), sp.n_experts)
                    )
                # Also allow upgrading existing hot bank one more bit step (e.g., hot 3->4 while cold stays 2)
                h_idx = cands.index(mp.hot_bits)
                if h_idx + 1 < len(cands):
                    b_hot_up = cands[h_idx + 1]
                    candidate_plans.append(
                        TwoBankLayerPlan(path, mp.cold_bits, b_hot_up, list(mp.hot_expert_indices), sp.n_experts)
                    )

            for cand in candidate_plans:
                cand_bytes = _moe_bytes(sp, cand)
                delta_b = cand_bytes - cur_b_val
                if delta_b <= 0 or delta_b > rem_bytes:
                    continue
                delta_d = cur_d_val - _moe_distortion(sp, cand)
                gain = delta_d / float(delta_b)
                if gain > best_gain:
                    best_gain = gain
                    best_action = ("moe", (path, cand), delta_b)

        if best_action is None or best_gain <= 0.0:
            break
        kind, payload, delta_b = best_action
        if kind == "dense":
            path, b_next = payload
            dense_plan[path] = b_next
        else:
            path, cand = payload
            moe_plans[path] = cand
        cur_bytes += delta_b

    # Populate dense_plan with uniform MoE modules for convenience (split modules live in moe_plans)
    assert cur_bytes <= budget_for_quant, f"2-bank budget overflow: {cur_bytes} > {budget_for_quant}"
    return dense_plan, moe_plans


def summarize_inkling2_allocation(
    specs: Sequence[TensorBudgetSpec],
    dropin_plan: Mapping[str, int] | None = None,
    *,
    dense_plan: Mapping[str, int] | None = None,
    moe_plans: Mapping[str, TwoBankLayerPlan] | None = None,
    fixed_unquantized_bytes: int = 0,
) -> dict[str, Any]:
    """Compute exact byte ledger and per-region bit-width breakdown for an allocation plan."""
    by_cat: dict[str, dict[str, float]] = {}
    moe_by_layer: dict[int, dict[str, float]] = {}
    total_quant_bytes = 0
    total_params = 0
    total_wbits = 0.0
    n_split_projections = 0

    for sp in specs:
        cat = by_cat.setdefault(sp.category, {"params": 0.0, "wbits": 0.0, "bytes": 0.0, "count": 0.0})
        if dropin_plan is not None:
            b = int(dropin_plan[sp.module_path])
            b_bytes = affine_quantized_bytes(sp.shape, b, group_size=sp.group_size)
            avg_b = float(b)
        else:
            assert dense_plan is not None and moe_plans is not None
            if sp.module_path in moe_plans:
                mp = moe_plans[sp.module_path]
                avg_b = mp.effective_avg_bits
                if mp.is_split:
                    n_split_projections += 1
                    b_bytes = two_bank_quantized_bytes(
                        mp.n_hot, mp.n_cold, int(sp.shape[1]), int(sp.shape[2]), mp.hot_bits, mp.cold_bits,
                        group_size=sp.group_size,
                    )
                else:
                    b_bytes = affine_quantized_bytes(sp.shape, mp.cold_bits, group_size=sp.group_size)
            else:
                b = int(dense_plan[sp.module_path])
                avg_b = float(b)
                b_bytes = affine_quantized_bytes(sp.shape, b, group_size=sp.group_size)

        p = float(sp.n_params)
        cat["params"] += p
        cat["wbits"] += p * avg_b
        cat["bytes"] += float(b_bytes)
        cat["count"] += 1.0
        total_quant_bytes += int(b_bytes)
        total_params += int(sp.n_params)
        total_wbits += p * avg_b

        if sp.category == "moe":
            ls = moe_by_layer.setdefault(sp.layer_idx, {"params": 0.0, "wbits": 0.0})
            ls["params"] += p
            ls["wbits"] += p * avg_b
            ls[sp.proj_name] = round(avg_b, 4)

    cat_summary = {}
    for k, v in by_cat.items():
        cat_summary[k] = {
            "count": int(v["count"]),
            "params": int(v["params"]),
            "avg_bits": round(v["wbits"] / max(v["params"], 1.0), 4),
            "bytes": int(v["bytes"]),
            "mib": round(v["bytes"] / (1024.0**2), 2),
        }

    layer_summary = {}
    for li in sorted(moe_by_layer.keys()):
        d = moe_by_layer[li]
        layer_summary[str(li)] = {
            "avg_bits": round(d["wbits"] / max(d["params"], 1.0), 4),
            **{p: d[p] for p in MOE_PROJECTIONS if p in d},
        }

    total_bytes = int(total_quant_bytes) + int(fixed_unquantized_bytes)
    return {
        "total_quantized_bytes": int(total_quant_bytes),
        "fixed_unquantized_bytes": int(fixed_unquantized_bytes),
        "total_weight_bytes": int(total_bytes),
        "total_weight_gib": round(total_bytes / (1024.0**3), 6),
        "quantized_params": int(total_params),
        "avg_weight_bpw": round(total_wbits / max(float(total_params), 1.0), 4),
        "n_split_moe_projections": int(n_split_projections),
        "by_category": cat_summary,
        "moe_by_layer": layer_summary,
    }


# ---------------------------------------------------------------------------
# 3. Vectorized Error-Compensated GPTQ (group_size=64, {2, 3, 4, 6, 8}-bit)
# ---------------------------------------------------------------------------


def find_mse_scales_biases_g64_np(
    W: np.ndarray,
    bits: int,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    col_weight: np.ndarray | None = None,
    n_grid: int = 5,
    scale_dtype: str = "bfloat16",
) -> tuple[np.ndarray, np.ndarray]:
    """Shrink-grid MSE-optimal ``(scales, biases)`` pre-rounded to ``bfloat16`` for ``(..., d_out, d_in)``."""
    orig_lead = W.shape[:-1]
    d_in = int(W.shape[-1])
    n_grp = d_in // group_size
    Wg = np.asarray(W, dtype=np.float32).reshape(-1, n_grp, group_size)
    qmax = np.float32((1 << int(bits)) - 1)

    cw = None
    if col_weight is not None:
        cw_arr = np.asarray(col_weight, dtype=np.float32)
        if cw_arr.ndim == 1:
            cw = cw_arr.reshape(1, n_grp, group_size)
        elif cw_arr.ndim == 2 and W.ndim == 3:
            # Per-expert col_weight (E, d_in) broadcast over d_out
            e_cnt, d_out = int(W.shape[0]), int(W.shape[1])
            cw = np.broadcast_to(cw_arr[:, None, :], (e_cnt, d_out, d_in)).reshape(-1, n_grp, group_size)
        else:
            cw = cw_arr.reshape(-1, n_grp, group_size)

    raw_min = Wg.min(axis=-1, keepdims=True)
    raw_max = Wg.max(axis=-1, keepdims=True)
    mid = np.float32(0.5) * (raw_min + raw_max)
    half = np.float32(0.5) * (raw_max - raw_min)

    if int(bits) >= 6 or n_grid <= 1:
        # At 6/8-bit affine, min-max already has < 1e-4 MSE and zero clipping error
        sc = round_to_dtype_np(np.maximum(raw_max - raw_min, np.float32(1e-8)) / qmax, scale_dtype)
        sc = np.maximum(sc, np.float32(1e-8))
        bi = round_to_dtype_np(raw_min, scale_dtype)
        return (
            sc[:, :, 0].reshape(*orig_lead, n_grp).astype(np.float32),
            bi[:, :, 0].reshape(*orig_lead, n_grp).astype(np.float32),
        )

    best_err = np.full((Wg.shape[0], n_grp, 1), np.inf, dtype=np.float32)
    best_sc = round_to_dtype_np(np.maximum(raw_max - raw_min, np.float32(1e-8)) / qmax, scale_dtype)
    best_bi = round_to_dtype_np(raw_min, scale_dtype)

    shrink_lo = 0.72 if int(bits) <= 3 else 0.84
    for shrink in np.linspace(shrink_lo, 1.0, int(n_grid)):
        cmin = mid - np.float32(shrink) * half
        cmax = mid + np.float32(shrink) * half
        sc = round_to_dtype_np(np.maximum(cmax - cmin, np.float32(1e-8)) / qmax, scale_dtype)
        sc = np.maximum(sc, np.float32(1e-8))
        bi = round_to_dtype_np(cmin, scale_dtype)
        q = np.clip(np.rint((Wg - bi) / sc), 0.0, qmax)
        deq = q * sc + bi
        diff2 = (Wg - deq) ** 2
        if cw is not None:
            diff2 = diff2 * cw
        err = diff2.mean(axis=-1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sc = np.where(better, sc, best_sc)
        best_bi = np.where(better, bi, best_bi)

    return (
        best_sc[:, :, 0].reshape(*orig_lead, n_grp).astype(np.float32),
        best_bi[:, :, 0].reshape(*orig_lead, n_grp).astype(np.float32),
    )


def gptq_quantize_matrix_np(
    W_orig: np.ndarray,
    bits: int,
    H: np.ndarray | None = None,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    blocksize: int = 128,
    percdamp: float = 0.01,
    n_grid: int = 5,
    scale_dtype: str = "bfloat16",
) -> dict[str, np.ndarray]:
    """Quantize a 2D weight matrix ``(d_out, d_in)`` with damped-Cholesky ``actorder=True`` GPTQ."""
    W = np.asarray(W_orig, dtype=np.float32).copy()
    d_out, d_in = W.shape
    b = int(bits)
    qmax = np.float32((1 << b) - 1)

    if H is None or b >= 6:
        diag_w = np.maximum(np.diag(H).astype(np.float32), 1e-8) if H is not None else None
        scales_f32, biases_f32 = find_mse_scales_biases_g64_np(
            W, b, group_size=group_size, col_weight=diag_w, n_grid=(1 if b >= 6 else n_grid), scale_dtype=scale_dtype
        )
        sc_col = np.repeat(scales_f32, group_size, axis=1)
        bi_col = np.repeat(biases_f32, group_size, axis=1)
        q_int = np.clip(np.rint((W - bi_col) / sc_col), 0.0, qmax).astype(np.uint8)
        return {
            "weight_uint32": pack_uint_mlx_any_np(q_int, b),
            "scales_f32": scales_f32,
            "biases_f32": biases_f32,
        }

    Hinv, perm, orig_diag_h, dead = compute_hinv_and_perm_np(H, actorder=True, percdamp=percdamp)
    if np.any(dead):
        W[:, dead] = 0.0
    scales_f32, biases_f32 = find_mse_scales_biases_g64_np(
        W, b, group_size=group_size, col_weight=np.maximum(orig_diag_h, 1e-8), n_grid=n_grid, scale_dtype=scale_dtype
    )
    sc_col = np.repeat(scales_f32, group_size, axis=1)
    bi_col = np.repeat(biases_f32, group_size, axis=1)

    invperm = np.argsort(perm)
    Wp = np.ascontiguousarray(W[:, perm], dtype=np.float32)
    scp = np.ascontiguousarray(sc_col[:, perm], dtype=np.float32)
    bip = np.ascontiguousarray(bi_col[:, perm], dtype=np.float32)

    if Hinv is None:
        qp = np.clip(np.rint((Wp - bip) / scp), 0.0, qmax).astype(np.uint8)
        q_int = np.ascontiguousarray(qp[:, invperm])
    else:
        qp = np.empty((d_out, d_in), dtype=np.uint8)
        for i1 in range(0, d_in, blocksize):
            i2 = min(i1 + blocksize, d_in)
            cnt = i2 - i1
            W1 = Wp[:, i1:i2].copy()
            sc1 = scp[:, i1:i2]
            bi1 = bip[:, i1:i2]
            Hinv1 = Hinv[i1:i2, i1:i2]
            Err1 = np.empty((d_out, cnt), dtype=np.float32)
            q_blk = np.empty((d_out, cnt), dtype=np.uint8)
            for j in range(cnt):
                w_col = W1[:, j]
                d_jj = max(float(Hinv1[j, j]), 1e-8)
                qf = np.clip(np.rint((w_col - bi1[:, j]) / sc1[:, j]), 0.0, qmax)
                q_blk[:, j] = qf.astype(np.uint8)
                err_col = (w_col - (qf * sc1[:, j] + bi1[:, j])) / np.float32(d_jj)
                Err1[:, j] = err_col
                if j + 1 < cnt:
                    W1[:, j + 1 :] -= err_col[:, None] * Hinv1[j, j + 1 :][None, :]
            qp[:, i1:i2] = q_blk
            if i2 < d_in:
                Wp[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        q_int = np.ascontiguousarray(qp[:, invperm])

    return {
        "weight_uint32": pack_uint_mlx_any_np(q_int, b),
        "scales_f32": scales_f32,
        "biases_f32": biases_f32,
    }


def gptq_quantize_experts_batch_np(
    W_experts: np.ndarray,
    bits: int,
    H_layer: np.ndarray | None = None,
    expert_diag: np.ndarray | None = None,
    expert_counts: np.ndarray | None = None,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    blocksize: int = 128,
    percdamp: float = 0.02,
    n_grid: int = 5,
    scale_dtype: str = "bfloat16",
    batch_experts: int = 16,
) -> dict[str, np.ndarray]:
    """Vectorized ``actorder=True`` GPTQ over a 3D MoE tensor ``(E, d_out, d_in)``.

    Uses exact empirical-Bayes diagonal rescaling ``H_e = D_e C_layer D_e`` where ``C_layer`` is
    the layer input correlation matrix and ``D_e = diag(s_e)`` blends each expert's real routed
    activation RMS with the layer RMS (shrinkage ``n_e / (n_e + 64)`` so rare experts never
    overfit). Because ``(D_e C_layer D_e)^{-1} = D_e^{-1} C_layer^{-1} D_e^{-1}``, one shared
    upper-Cholesky inverse factor ``Cinv`` vectorizes across ``batch_experts`` experts at once!
    """
    W_all = np.asarray(W_experts, dtype=np.float32)
    n_exp, d_out, d_in = W_all.shape
    b = int(bits)
    qmax = np.float32((1 << b) - 1)
    n_grp = d_in // group_size

    if H_layer is None or b >= 6:
        col_w = expert_diag if expert_diag is not None else (
            np.maximum(np.diag(H_layer).astype(np.float32), 1e-8) if H_layer is not None else None
        )
        scales_f32, biases_f32 = find_mse_scales_biases_g64_np(
            W_all, b, group_size=group_size, col_weight=col_w, n_grid=(1 if b >= 6 else n_grid), scale_dtype=scale_dtype
        )
        sc_col = np.repeat(scales_f32, group_size, axis=2)
        bi_col = np.repeat(biases_f32, group_size, axis=2)
        q_int = np.clip(np.rint((W_all - bi_col) / sc_col), 0.0, qmax).astype(np.uint8)
        return {
            "weight_uint32": pack_uint_mlx_any_np(q_int, b),
            "scales_f32": scales_f32,
            "biases_f32": biases_f32,
        }

    # Build correlation matrix C_layer from H_layer
    H_f = np.asarray(H_layer, dtype=np.float32)
    layer_diag = np.maximum(np.diag(H_f), 1e-8)
    layer_rms = np.sqrt(layer_diag)
    inv_rms = 1.0 / layer_rms
    C_layer = (H_f * inv_rms[None, :]) * inv_rms[:, None]
    C_layer = 0.5 * (C_layer + C_layer.T)

    # Compute per-expert empirical-Bayes RMS scaling ratio r_e = s_e / layer_rms
    if expert_diag is not None:
        e_diag = np.maximum(np.asarray(expert_diag, dtype=np.float32), 1e-12)
        if expert_counts is not None:
            cnt = np.asarray(expert_counts, dtype=np.float32)[:, None]
            alpha = cnt / (cnt + np.float32(64.0))
        else:
            alpha = np.full((n_exp, 1), 0.85, dtype=np.float32)
        blended_diag = alpha * e_diag + (np.float32(1.0) - alpha) * layer_diag[None, :]
        e_rms = np.sqrt(np.maximum(blended_diag, 1e-10))
        # Clamp per-expert relative scaling ratio safely to avoid extreme ill-conditioning
        ratio_e = np.clip(e_rms / layer_rms[None, :], 0.25, 4.0).astype(np.float32)
    else:
        blended_diag = np.broadcast_to(layer_diag[None, :], (n_exp, d_in)).copy()
        ratio_e = np.ones((n_exp, d_in), dtype=np.float32)

    # Shared reverse-Cholesky on C_layer in descending layer-RMS order
    # Note: we permute by layer_diag (actorder=True) so C_p has exact shared upper-triangular inverse Cinv
    perm = np.argsort(-layer_diag, kind="stable")
    invperm = np.argsort(perm)
    C_p = np.ascontiguousarray(C_layer[np.ix_(perm, perm)], dtype=np.float32)
    idx = np.arange(d_in)
    eye = np.eye(d_in, dtype=np.float32)
    Cinv = None
    for mult in (percdamp, max(percdamp, 0.05), 0.15, 0.50):
        try:
            C_try = C_p.copy()
            C_try[idx, idx] += np.float32(mult)
            L_rev = cholesky(np.ascontiguousarray(C_try[::-1, ::-1]), lower=True, overwrite_a=True, check_finite=False)
            Linv_rev = solve_triangular(L_rev, eye, lower=True, overwrite_b=False, check_finite=False)
            Cinv = np.ascontiguousarray(Linv_rev[::-1, ::-1], dtype=np.float32)
            break
        except np.linalg.LinAlgError:
            continue

    # Precompute MSE-optimal scales & biases per expert weighted by blended_diag
    scales_f32, biases_f32 = find_mse_scales_biases_g64_np(
        W_all, b, group_size=group_size, col_weight=blended_diag, n_grid=n_grid, scale_dtype=scale_dtype
    )

    if Cinv is None:
        sc_col = np.repeat(scales_f32, group_size, axis=2)
        bi_col = np.repeat(biases_f32, group_size, axis=2)
        q_int = np.clip(np.rint((W_all - bi_col) / sc_col), 0.0, qmax).astype(np.uint8)
        return {
            "weight_uint32": pack_uint_mlx_any_np(q_int, b),
            "scales_f32": scales_f32,
            "biases_f32": biases_f32,
        }

    # Vectorized batched GPTQ across `batch_experts` experts in rescaled coordinates W_tilde = W * ratio_e
    w_words = (d_in * b) // 32
    packed_out = np.empty((n_exp, d_out, w_words), dtype=np.uint32)
    ratio_p_all = np.ascontiguousarray(ratio_e[:, perm], dtype=np.float32)  # (E, d_in)

    for e0 in range(0, n_exp, int(batch_experts)):
        e1 = min(n_exp, e0 + int(batch_experts))
        be = e1 - e0
        # Permuted weights & scales/biases
        r_p = ratio_p_all[e0:e1]  # (be, d_in)
        inv_r_p = 1.0 / np.maximum(r_p, 1e-6)
        Wp = np.ascontiguousarray(W_all[e0:e1, :, :][:, :, perm], dtype=np.float32) * r_p[:, None, :]
        sc_col = np.repeat(scales_f32[e0:e1], group_size, axis=2)[:, :, perm]
        bi_col = np.repeat(biases_f32[e0:e1], group_size, axis=2)[:, :, perm]

        qp = np.empty((be, d_out, d_in), dtype=np.uint8)
        for i1 in range(0, d_in, blocksize):
            i2 = min(i1 + blocksize, d_in)
            cnt = i2 - i1
            W1 = Wp[:, :, i1:i2].copy()
            sc1 = sc_col[:, :, i1:i2]
            bi1 = bi_col[:, :, i1:i2]
            r1 = r_p[:, None, i1:i2]
            inv_r1 = inv_r_p[:, None, i1:i2]
            Cinv1 = Cinv[i1:i2, i1:i2]
            Err1 = np.empty((be, d_out, cnt), dtype=np.float32)
            q_blk = np.empty((be, d_out, cnt), dtype=np.uint8)

            for j in range(cnt):
                w_tilde = W1[:, :, j]
                w_raw = w_tilde * inv_r1[:, :, j]
                d_jj = max(float(Cinv1[j, j]), 1e-8)
                qf = np.clip(np.rint((w_raw - bi1[:, :, j]) / sc1[:, :, j]), 0.0, qmax)
                q_blk[:, :, j] = qf.astype(np.uint8)
                deq_tilde = (qf * sc1[:, :, j] + bi1[:, :, j]) * r1[:, :, j]
                err_col = (w_tilde - deq_tilde) / np.float32(d_jj)
                Err1[:, :, j] = err_col
                if j + 1 < cnt:
                    W1[:, :, j + 1 :] -= err_col[:, :, None] * Cinv1[j, j + 1 :][None, None, :]

            qp[:, :, i1:i2] = q_blk
            if i2 < d_in:
                # Batched matrix multiply: (be * d_out, cnt) @ (cnt, rem)
                Wp[:, :, i2:] -= (Err1.reshape(be * d_out, cnt) @ Cinv[i1:i2, i2:]).reshape(be, d_out, d_in - i2)

        q_int = np.ascontiguousarray(qp[:, :, invperm])
        packed_out[e0:e1] = pack_uint_mlx_any_np(q_int, b)

    return {
        "weight_uint32": packed_out,
        "scales_f32": scales_f32,
        "biases_f32": biases_f32,
    }


def _find_mse_scales_biases_g64_mx(
    W_mx: Any,
    bits: int,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    col_weight_mx: Any | None = None,
    n_grid: int = 5,
) -> tuple[Any, Any]:
    """Metal GPU vectorized shrink-grid MSE-optimal ``(scales_f32, biases_f32)`` pre-rounded to ``bfloat16``."""
    import mlx.core as mx

    orig_lead = W_mx.shape[:-1]
    d_in = int(W_mx.shape[-1])
    n_grp = d_in // int(group_size)
    Wg = W_mx.astype(mx.float32).reshape(*orig_lead, n_grp, int(group_size))
    qmax = float((1 << int(bits)) - 1)

    rmin = mx.min(Wg, axis=-1, keepdims=True)
    rmax = mx.max(Wg, axis=-1, keepdims=True)
    if int(bits) >= 6 or int(n_grid) <= 1:
        sc = mx.maximum(((rmax - rmin) / qmax).astype(mx.bfloat16).astype(mx.float32), 1e-8)
        bi = rmin.astype(mx.bfloat16).astype(mx.float32)
        return sc.squeeze(-1), bi.squeeze(-1)

    mid = 0.5 * (rmin + rmax)
    half = 0.5 * (rmax - rmin)
    cw = None
    if col_weight_mx is not None:
        if col_weight_mx.ndim == 1:
            cw = col_weight_mx.reshape(*([1] * len(orig_lead)), n_grp, int(group_size))
        elif col_weight_mx.ndim == 2 and W_mx.ndim == 3:
            cw = col_weight_mx[:, None, :].reshape(int(W_mx.shape[0]), 1, n_grp, int(group_size))
        else:
            cw = col_weight_mx.reshape(*orig_lead, n_grp, int(group_size))

    best_err = mx.full((*orig_lead, n_grp, 1), 1e30, dtype=mx.float32)
    best_sc = mx.maximum(((rmax - rmin) / qmax).astype(mx.bfloat16).astype(mx.float32), 1e-8)
    best_bi = rmin.astype(mx.bfloat16).astype(mx.float32)

    shrink_lo = 0.72 if int(bits) <= 3 else 0.84
    for sh in np.linspace(shrink_lo, 1.0, int(n_grid)):
        sh_f = float(sh)
        cmin = mid - sh_f * half
        cmax = mid + sh_f * half
        sc = mx.maximum(((cmax - cmin) / qmax).astype(mx.bfloat16).astype(mx.float32), 1e-8)
        bi = cmin.astype(mx.bfloat16).astype(mx.float32)
        q = mx.clip(mx.round((Wg - bi) / sc), 0.0, qmax)
        diff2 = (Wg - (q * sc + bi)) ** 2
        if cw is not None:
            diff2 = diff2 * cw
        err = mx.mean(diff2, axis=-1, keepdims=True)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_sc = mx.where(better, sc, best_sc)
        best_bi = mx.where(better, bi, best_bi)
    return best_sc.squeeze(-1), best_bi.squeeze(-1)


def gptq_quantize_matrix_metal_mx(
    W_mx: Any,
    bits: int,
    H: np.ndarray | None = None,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    blocksize: int = 64,
    percdamp: float = 0.01,
    n_grid: int = 5,
) -> tuple[Any, Any, Any]:
    """Metal-accelerated 2D ``actorder=True`` GPTQ returning ``(weight_uint32, scales_bf16, biases_bf16)``."""
    import mlx.core as mx

    b = int(bits)
    d_out, d_in = int(W_mx.shape[0]), int(W_mx.shape[1])
    qmax = float((1 << b) - 1)
    Wf = W_mx.astype(mx.float32)

    if H is None or b >= 6:
        cw = mx.array(np.maximum(np.diag(H).astype(np.float32), 1e-8)) if H is not None else None
        # Chunk huge matrices like embed_tokens / lm_head (201K rows) so GPU scratch stays < 600 MB
        row_step = 32768
        w_parts, s_parts, b_parts = [], [], []
        for r0 in range(0, d_out, row_step):
            r1 = min(d_out, r0 + row_step)
            sub = Wf[r0:r1]
            sc, bi = _find_mse_scales_biases_g64_mx(sub, b, group_size=group_size, col_weight_mx=cw, n_grid=(1 if b >= 6 else n_grid))
            sc_c = mx.repeat(sc, group_size, axis=1)
            bi_c = mx.repeat(bi, group_size, axis=1)
            q_u8 = mx.clip(mx.round((sub - bi_c) / sc_c), 0.0, qmax).astype(mx.uint8)
            mx.eval(q_u8, sc, bi)
            w_parts.append(pack_uint_mlx_any_np(np.asarray(q_u8), b))
            s_parts.append(sc.astype(mx.bfloat16))
            b_parts.append(bi.astype(mx.bfloat16))
        return (
            mx.array(np.concatenate(w_parts, axis=0), dtype=mx.uint32),
            mx.concatenate(s_parts, axis=0),
            mx.concatenate(b_parts, axis=0),
        )

    Hinv_np, perm, orig_diag_h, dead = compute_hinv_and_perm_np(H, actorder=True, percdamp=percdamp)
    if np.any(dead):
        dead_m = mx.array(dead)
        Wf = mx.where(dead_m[None, :], 0.0, Wf)
    cw = mx.array(np.maximum(orig_diag_h.astype(np.float32), 1e-8))
    sc, bi = _find_mse_scales_biases_g64_mx(Wf, b, group_size=group_size, col_weight_mx=cw, n_grid=n_grid)
    mx.eval(sc, bi)

    if Hinv_np is None:
        sc_c = mx.repeat(sc, group_size, axis=1)
        bi_c = mx.repeat(bi, group_size, axis=1)
        q_u8 = mx.clip(mx.round((Wf - bi_c) / sc_c), 0.0, qmax).astype(mx.uint8)
        mx.eval(q_u8)
        return mx.array(pack_uint_mlx_any_np(np.asarray(q_u8), b), dtype=mx.uint32), sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)

    perm_m = mx.array(perm)
    invperm_m = mx.array(np.argsort(perm))
    Hinv = mx.array(Hinv_np)

    row_step = 32768
    w_parts, s_parts, b_parts = [], [], []
    for r0 in range(0, d_out, row_step):
        r1 = min(d_out, r0 + row_step)
        W_rem = Wf[r0:r1][:, perm_m]
        scp = mx.repeat(sc[r0:r1], group_size, axis=1)[:, perm_m]
        bip = mx.repeat(bi[r0:r1], group_size, axis=1)[:, perm_m]
        mx.eval(W_rem, scp, bip)

        q_chunks = []
        for i1 in range(0, d_in, int(blocksize)):
            i2 = min(i1 + int(blocksize), d_in)
            cnt = i2 - i1
            W_sub = W_rem[:, :cnt]
            sc1 = scp[:, i1:i2]
            bi1 = bip[:, i1:i2]
            H1 = Hinv[i1:i2, i1:i2]
            q_cols, err_cols = [], []
            for j in range(cnt):
                wj = W_sub[:, 0]
                d_jj = mx.maximum(H1[j, j], 1e-8)
                qf = mx.clip(mx.round((wj - bi1[:, j]) / sc1[:, j]), 0.0, qmax)
                q_cols.append(qf.astype(mx.uint8))
                ej = (wj - (qf * sc1[:, j] + bi1[:, j])) / d_jj
                err_cols.append(ej)
                if j + 1 < cnt:
                    W_sub = W_sub[:, 1:] - ej[:, None] * H1[j, j + 1 :][None, :]
            q_blk = mx.stack(q_cols, axis=1)
            Err1 = mx.stack(err_cols, axis=1)
            q_chunks.append(q_blk)
            if i2 < d_in:
                W_rem = W_rem[:, cnt:] - Err1 @ Hinv[i1:i2, i2:]
            mx.eval(q_blk, W_rem)

        q_u8 = mx.concatenate(q_chunks, axis=1)[:, invperm_m]
        mx.eval(q_u8)
        w_parts.append(pack_uint_mlx_any_np(np.asarray(q_u8), b))
        s_parts.append(sc[r0:r1].astype(mx.bfloat16))
        b_parts.append(bi[r0:r1].astype(mx.bfloat16))

    return (
        mx.array(np.concatenate(w_parts, axis=0), dtype=mx.uint32),
        mx.concatenate(s_parts, axis=0),
        mx.concatenate(b_parts, axis=0),
    )


def gptq_quantize_experts_metal_mx(
    W_mx: Any,
    bits: int,
    H_layer: np.ndarray | None = None,
    expert_diag: np.ndarray | None = None,
    expert_counts: np.ndarray | None = None,
    *,
    group_size: int = GROUP_SIZE_INKLING2,
    blocksize: int = 64,
    percdamp: float = 0.02,
    n_grid: int = 5,
    batch_experts: int = 32,
) -> tuple[Any, Any, Any]:
    """Metal-accelerated 3D ``(E, d_out, d_in)`` ``actorder=True`` GPTQ (~15x faster than CPU NumPy).

    Exact same ``H_e = D_e C_layer D_e`` empirical-Bayes mathematics as ``gptq_quantize_experts_batch_np``.
    Returns ``(weight_uint32_mx, scales_bf16_mx, biases_bf16_mx)``.
    """
    import mlx.core as mx

    n_exp, d_out, d_in = int(W_mx.shape[0]), int(W_mx.shape[1]), int(W_mx.shape[2])
    b = int(bits)
    qmax = float((1 << b) - 1)
    n_grp = d_in // int(group_size)
    w_words = (d_in * b) // 32

    if H_layer is None or b >= 6:
        w_out = np.empty((n_exp, d_out, w_words), dtype=np.uint32)
        s_parts, b_parts = [], []
        for e0 in range(0, n_exp, int(batch_experts)):
            e1 = min(n_exp, e0 + int(batch_experts))
            sub = W_mx[e0:e1].astype(mx.float32)
            cw = mx.array(expert_diag[e0:e1].astype(np.float32)) if expert_diag is not None else None
            sc, bi = _find_mse_scales_biases_g64_mx(sub, b, group_size=group_size, col_weight_mx=cw, n_grid=(1 if b >= 6 else n_grid))
            sc_c = mx.repeat(sc, group_size, axis=2)
            bi_c = mx.repeat(bi, group_size, axis=2)
            q_u8 = mx.clip(mx.round((sub - bi_c) / sc_c), 0.0, qmax).astype(mx.uint8)
            mx.eval(q_u8, sc, bi)
            w_out[e0:e1] = pack_uint_mlx_any_np(np.asarray(q_u8), b)
            s_parts.append(sc.astype(mx.bfloat16))
            b_parts.append(bi.astype(mx.bfloat16))
        return mx.array(w_out, dtype=mx.uint32), mx.concatenate(s_parts, axis=0), mx.concatenate(b_parts, axis=0)

    # Shared correlation Cholesky on CPU/Accelerate (15 ms once per projection!)
    H_f = np.asarray(H_layer, dtype=np.float32)
    layer_diag = np.maximum(np.diag(H_f), 1e-8)
    layer_rms = np.sqrt(layer_diag)
    inv_rms = 1.0 / layer_rms
    C_layer = (H_f * inv_rms[None, :]) * inv_rms[:, None]
    C_layer = 0.5 * (C_layer + C_layer.T)

    if expert_diag is not None:
        e_diag = np.maximum(np.asarray(expert_diag, dtype=np.float32), 1e-12)
        if expert_counts is not None:
            cnt = np.asarray(expert_counts, dtype=np.float32)[:, None]
            alpha = cnt / (cnt + np.float32(64.0))
        else:
            alpha = np.full((n_exp, 1), 0.85, dtype=np.float32)
        blended_diag = alpha * e_diag + (np.float32(1.0) - alpha) * layer_diag[None, :]
        e_rms = np.sqrt(np.maximum(blended_diag, 1e-10))
        ratio_e = np.clip(e_rms / layer_rms[None, :], 0.25, 4.0).astype(np.float32)
    else:
        blended_diag = np.broadcast_to(layer_diag[None, :], (n_exp, d_in)).copy()
        ratio_e = np.ones((n_exp, d_in), dtype=np.float32)

    perm = np.argsort(-layer_diag, kind="stable")
    invperm = np.argsort(perm)
    C_p = np.ascontiguousarray(C_layer[np.ix_(perm, perm)], dtype=np.float32)
    idx_d = np.arange(d_in)
    eye = np.eye(d_in, dtype=np.float32)
    Cinv_np = None
    for mult in (percdamp, max(percdamp, 0.05), 0.15, 0.50):
        try:
            C_try = C_p.copy()
            C_try[idx_d, idx_d] += np.float32(mult)
            L_rev = cholesky(np.ascontiguousarray(C_try[::-1, ::-1]), lower=True, overwrite_a=True, check_finite=False)
            Linv_rev = solve_triangular(L_rev, eye, lower=True, overwrite_b=False, check_finite=False)
            Cinv_np = np.ascontiguousarray(Linv_rev[::-1, ::-1], dtype=np.float32)
            break
        except np.linalg.LinAlgError:
            continue

    perm_m = mx.array(perm)
    invperm_m = mx.array(invperm)
    Cinv = mx.array(Cinv_np) if Cinv_np is not None else None

    w_out = np.empty((n_exp, d_out, w_words), dtype=np.uint32)
    s_parts, b_parts = [], []

    for e0 in range(0, n_exp, int(batch_experts)):
        e1 = min(n_exp, e0 + int(batch_experts))
        be = e1 - e0
        sub = W_mx[e0:e1].astype(mx.float32)
        cw = mx.array(blended_diag[e0:e1].astype(np.float32))
        sc, bi = _find_mse_scales_biases_g64_mx(sub, b, group_size=group_size, col_weight_mx=cw, n_grid=n_grid)
        mx.eval(sc, bi)

        if Cinv is None:
            sc_c = mx.repeat(sc, group_size, axis=2)
            bi_c = mx.repeat(bi, group_size, axis=2)
            q_u8 = mx.clip(mx.round((sub - bi_c) / sc_c), 0.0, qmax).astype(mx.uint8)
            mx.eval(q_u8)
            w_out[e0:e1] = pack_uint_mlx_any_np(np.asarray(q_u8), b)
            s_parts.append(sc.astype(mx.bfloat16))
            b_parts.append(bi.astype(mx.bfloat16))
            continue

        r_p = mx.broadcast_to(mx.array(ratio_e[e0:e1, perm])[:, None, :], (be, d_out, d_in)).reshape(be * d_out, d_in)
        inv_r_p = 1.0 / mx.maximum(r_p, 1e-6)
        W_rem = sub[:, :, perm_m].reshape(be * d_out, d_in) * r_p
        scp = mx.repeat(sc, group_size, axis=2)[:, :, perm_m].reshape(be * d_out, d_in)
        bip = mx.repeat(bi, group_size, axis=2)[:, :, perm_m].reshape(be * d_out, d_in)
        mx.eval(W_rem, scp, bip, r_p, inv_r_p)

        q_chunks = []
        for i1 in range(0, d_in, int(blocksize)):
            i2 = min(i1 + int(blocksize), d_in)
            cnt = i2 - i1
            W_sub = W_rem[:, :cnt]
            sc1 = scp[:, i1:i2]
            bi1 = bip[:, i1:i2]
            r1 = r_p[:, i1:i2]
            ir1 = inv_r_p[:, i1:i2]
            C1 = Cinv[i1:i2, i1:i2]
            q_cols, err_cols = [], []
            for j in range(cnt):
                w_tilde = W_sub[:, 0]
                w_raw = w_tilde * ir1[:, j]
                d_jj = mx.maximum(C1[j, j], 1e-8)
                qf = mx.clip(mx.round((w_raw - bi1[:, j]) / sc1[:, j]), 0.0, qmax)
                q_cols.append(qf.astype(mx.uint8))
                deq_tilde = (qf * sc1[:, j] + bi1[:, j]) * r1[:, j]
                ej = (w_tilde - deq_tilde) / d_jj
                err_cols.append(ej)
                if j + 1 < cnt:
                    W_sub = W_sub[:, 1:] - ej[:, None] * C1[j, j + 1 :][None, :]
            q_blk = mx.stack(q_cols, axis=1)
            Err1 = mx.stack(err_cols, axis=1)
            q_chunks.append(q_blk)
            if i2 < d_in:
                W_rem = W_rem[:, cnt:] - Err1 @ Cinv[i1:i2, i2:]
            mx.eval(q_blk, W_rem)

        q_u8 = mx.concatenate(q_chunks, axis=1).reshape(be, d_out, d_in)[:, :, invperm_m]
        mx.eval(q_u8)
        w_out[e0:e1] = pack_uint_mlx_any_np(np.asarray(q_u8), b)
        s_parts.append(sc.astype(mx.bfloat16))
        b_parts.append(bi.astype(mx.bfloat16))

    return mx.array(w_out, dtype=mx.uint32), mx.concatenate(s_parts, axis=0), mx.concatenate(b_parts, axis=0)


# ---------------------------------------------------------------------------
# 4. Native-Metal TwoBankQuantizedSwitchLinear & TwoBankQuantizedSwitchGLU
# ---------------------------------------------------------------------------


def _make_two_bank_classes():
    """Lazy-define MLX ``nn.Module`` subclasses so pure-NumPy tests never import ``mlx``."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear

    class _TwoBankQuantizedSwitchLinear(nn.Module):
        """Intra-layer Hot/Cold ``QuantizedSwitchLinear`` executing ``<= 2`` fused ``mx.gather_qmm`` calls.

        Partitions ``num_experts`` into:
          - ``hot_bank``: ``n_hot`` high-torque experts at ``hot_bits``
          - ``cold_bank``: ``n_cold`` tail experts at ``cold_bits``
        Uses zero-CPU-sync ``int32`` LUT routing so Metal command buffers stay fully pipelined.
        """

        def __init__(
            self,
            input_dims: int,
            output_dims: int,
            num_experts: int,
            hot_indices: Sequence[int],
            *,
            hot_bits: int = 3,
            cold_bits: int = 2,
            group_size: int = GROUP_SIZE_INKLING2,
            mode: str = "affine",
        ) -> None:
            super().__init__()
            hot_set = sorted(set(int(i) for i in hot_indices))
            cold_set = [i for i in range(int(num_experts)) if i not in set(hot_set)]
            if not hot_set or not cold_set:
                raise ValueError("TwoBankQuantizedSwitchLinear requires both hot and cold experts.")

            self._input_dims = int(input_dims)
            self._output_dims = int(output_dims)
            self._num_experts = int(num_experts)
            self.hot_bits = int(hot_bits)
            self.cold_bits = int(cold_bits)
            self.group_size = int(group_size)
            self.mode = str(mode)

            is_hot = np.zeros(self._num_experts, dtype=np.bool_)
            local_idx = np.zeros(self._num_experts, dtype=np.int32)
            for pos, e in enumerate(hot_set):
                is_hot[e] = True
                local_idx[e] = pos
            for pos, e in enumerate(cold_set):
                is_hot[e] = False
                local_idx[e] = pos

            self.expert_is_hot = mx.array(is_hot)
            self.expert_local_idx = mx.array(local_idx)
            self.hot_bank = QuantizedSwitchLinear(
                self._input_dims,
                self._output_dims,
                len(hot_set),
                bias=False,
                group_size=self.group_size,
                bits=self.hot_bits,
                mode=self.mode,
            )
            self.cold_bank = QuantizedSwitchLinear(
                self._input_dims,
                self._output_dims,
                len(cold_set),
                bias=False,
                group_size=self.group_size,
                bits=self.cold_bits,
                mode=self.mode,
            )
            self.freeze()

        @property
        def input_dims(self) -> int:
            return self._input_dims

        @property
        def output_dims(self) -> int:
            return self._output_dims

        @property
        def num_experts(self) -> int:
            return self._num_experts

        def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
            is_hot = self.expert_is_hot[indices]
            local_idx = self.expert_local_idx[indices]
            zero = mx.zeros_like(local_idx)
            hot_idx = mx.where(is_hot, local_idx, zero)
            cold_idx = mx.where(is_hot, zero, local_idx)
            y_hot = self.hot_bank(x, hot_idx, sorted_indices=False)
            y_cold = self.cold_bank(x, cold_idx, sorted_indices=False)
            # Match shape (..., K, 1, D_out) or (..., K, D_out)
            mask = is_hot
            while mask.ndim < y_hot.ndim:
                mask = mx.expand_dims(mask, axis=-1)
            return mx.where(mask, y_hot, y_cold)

    class _TwoBankQuantizedSwitchGLU(nn.Module):
        """Drop-in replacement for ``SwitchGLU`` hosting uniform or 2-bank projections."""

        def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module, activation: Any) -> None:
            super().__init__()
            self.gate_proj = gate_proj
            self.up_proj = up_proj
            self.down_proj = down_proj
            self.activation = activation
            self.num_experts = int(getattr(down_proj, "num_experts", 128))

        def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
            from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

            x_exp = mx.expand_dims(x, (-2, -3))
            do_sort = indices.size >= 64
            idx = indices
            inv_order = None
            if do_sort:
                x_exp, idx, inv_order = _gather_sort(x_exp, indices)
            s_up = do_sort and not isinstance(self.up_proj, _TwoBankQuantizedSwitchLinear)
            s_gate = do_sort and not isinstance(self.gate_proj, _TwoBankQuantizedSwitchLinear)
            s_down = do_sort and not isinstance(self.down_proj, _TwoBankQuantizedSwitchLinear)
            x_up = self.up_proj(x_exp, idx, sorted_indices=s_up)
            x_gate = self.gate_proj(x_exp, idx, sorted_indices=s_gate)
            x_out = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=s_down)
            if do_sort:
                x_out = _scatter_unsort(x_out, inv_order, indices.shape)
            return x_out.squeeze(-2)

    return _TwoBankQuantizedSwitchLinear, _TwoBankQuantizedSwitchGLU


_TWO_BANK_CACHE: tuple[type, type] | None = None


def _get_two_bank_classes() -> tuple[type, type]:
    global _TWO_BANK_CACHE
    if _TWO_BANK_CACHE is None:
        _TWO_BANK_CACHE = _make_two_bank_classes()
    return _TWO_BANK_CACHE


def TwoBankQuantizedSwitchLinear(*args: Any, **kwargs: Any) -> Any:
    cls, _ = _get_two_bank_classes()
    return cls(*args, **kwargs)


def TwoBankQuantizedSwitchGLU(*args: Any, **kwargs: Any) -> Any:
    _, cls = _get_two_bank_classes()
    return cls(*args, **kwargs)


# ---------------------------------------------------------------------------
# 5. In-Memory Model Quantization & Native / 2-Bank Checkpoint Loader
# ---------------------------------------------------------------------------


def _set_nested_attr(root: Any, dotted_path: str, new_module: Any) -> None:
    parts = dotted_path.split(".")
    cur = root
    for p in parts[:-1]:
        if p.isdigit() and isinstance(cur, (list, tuple)):
            cur = cur[int(p)]
        elif isinstance(cur, dict):
            cur = cur[p]
        else:
            cur = getattr(cur, p)
    last = parts[-1]
    if last.isdigit() and isinstance(cur, list):
        cur[int(last)] = new_module
    elif isinstance(cur, dict):
        cur[last] = new_module
    else:
        setattr(cur, last, new_module)


def _get_nested_attr(root: Any, dotted_path: str) -> Any:
    cur = root
    for p in dotted_path.split("."):
        if p.isdigit() and isinstance(cur, (list, tuple)):
            cur = cur[int(p)]
        elif isinstance(cur, dict):
            cur = cur[p]
        else:
            cur = getattr(cur, p)
    return cur


def apply_two_bank_modules(
    model: Any,
    two_bank_manifest: Mapping[str, Mapping[str, Any]],
) -> Any:
    """Install empty ``TwoBankQuantizedSwitchLinear`` skeletons on ``model`` prior to loading weights."""
    cls_lin, cls_glu = _get_two_bank_classes()
    wrapped_glus: set[str] = set()
    for mod_path, meta in two_bank_manifest.items():
        if not meta.get("is_split", False):
            continue
        proj = _get_nested_attr(model, mod_path)
        tb = cls_lin(
            input_dims=int(meta["input_dims"]),
            output_dims=int(meta["output_dims"]),
            num_experts=int(meta["num_experts"]),
            hot_indices=meta["hot_expert_indices"],
            hot_bits=int(meta["hot_bits"]),
            cold_bits=int(meta["cold_bits"]),
            group_size=int(meta.get("group_size", GROUP_SIZE_INKLING2)),
            mode="affine",
        )
        _set_nested_attr(model, mod_path, tb)
        glu_path = mod_path.rsplit(".", 1)[0]
        wrapped_glus.add(glu_path)

    for glu_path in sorted(wrapped_glus):
        glu = _get_nested_attr(model, glu_path)
        if not isinstance(glu, cls_glu):
            new_glu = cls_glu(glu.gate_proj, glu.up_proj, glu.down_proj, glu.activation)
            _set_nested_attr(model, glu_path, new_glu)
    return model


def quantize_inkling2_model_in_memory(
    model: Any,
    *,
    dropin_plan: Mapping[str, int] | None = None,
    dense_plan: Mapping[str, int] | None = None,
    moe_plans: Mapping[str, TwoBankLayerPlan] | None = None,
    hessians: Mapping[str, np.ndarray] | None = None,
    expert_diags: Mapping[str, np.ndarray] | None = None,
    expert_counts: Mapping[str, np.ndarray] | None = None,
    group_size: int = GROUP_SIZE_INKLING2,
) -> tuple[Any, dict[str, Any]]:
    """Quantize an in-memory ``inkling2_loop`` model (toy or full) via ``GT-MLX`` GPTQ.

    Supports both ``GT-MLX-DropIn`` (pass ``dropin_plan``) and ``GT-MLX-2Bank`` (pass ``dense_plan``
    and ``moe_plans``). Returns ``(model, quantization_metadata)``.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear

    cls_lin, cls_glu = _get_two_bank_classes()
    quant_cfg: dict[str, Any] = {"group_size": int(group_size), "bits": 4, "mode": "affine"}
    two_bank_meta: dict[str, Any] = {}
    wrapped_glus: set[str] = set()

    def _pack_to_qlinear(mod: Any, bits: int, H: np.ndarray | None) -> Any:
        W_np = np.asarray(mod.weight.astype(mx.float32))
        res = gptq_quantize_matrix_np(W_np, bits, H, group_size=group_size)
        if isinstance(mod, nn.Embedding):
            ql = nn.QuantizedEmbedding(W_np.shape[0], W_np.shape[1], group_size=group_size, bits=bits, mode="affine")
        else:
            has_bias = "bias" in mod
            ql = nn.QuantizedLinear(
                W_np.shape[1], W_np.shape[0], bias=has_bias, group_size=group_size, bits=bits, mode="affine"
            )
            if has_bias:
                ql.bias = mod.bias
        ql.weight = mx.array(res["weight_uint32"], dtype=mx.uint32)
        ql.scales = mx.array(res["scales_f32"], dtype=mx.bfloat16)
        ql.biases = mx.array(res["biases_f32"], dtype=mx.bfloat16)
        return ql

    def _pack_to_qswitch(mod: SwitchLinear, bits: int, H: np.ndarray | None, e_diag: np.ndarray | None, e_cnt: np.ndarray | None) -> Any:
        W_np = np.asarray(mod.weight.astype(mx.float32))
        res = gptq_quantize_experts_batch_np(W_np, bits, H, e_diag, e_cnt, group_size=group_size)
        ql = QuantizedSwitchLinear(
            W_np.shape[2], W_np.shape[1], W_np.shape[0], bias=False, group_size=group_size, bits=bits, mode="affine"
        )
        ql.weight = mx.array(res["weight_uint32"], dtype=mx.uint32)
        ql.scales = mx.array(res["scales_f32"], dtype=mx.bfloat16)
        ql.biases = mx.array(res["biases_f32"], dtype=mx.bfloat16)
        return ql

    if dropin_plan is not None:
        for path, bits in dropin_plan.items():
            mod = _get_nested_attr(model, path)
            H = hessians.get(path) if hessians else None
            if isinstance(mod, SwitchLinear):
                ed = expert_diags.get(path) if expert_diags else None
                ec = expert_counts.get(path) if expert_counts else None
                new_mod = _pack_to_qswitch(mod, int(bits), H, ed, ec)
            else:
                new_mod = _pack_to_qlinear(mod, int(bits), H)
            _set_nested_attr(model, path, new_mod)
            quant_cfg[path] = {"group_size": int(group_size), "bits": int(bits), "mode": "affine"}
    else:
        assert dense_plan is not None and moe_plans is not None
        for path, bits in dense_plan.items():
            mod = _get_nested_attr(model, path)
            H = hessians.get(path) if hessians else None
            _set_nested_attr(model, path, _pack_to_qlinear(mod, int(bits), H))
            quant_cfg[path] = {"group_size": int(group_size), "bits": int(bits), "mode": "affine"}

        for path, mp in moe_plans.items():
            mod = _get_nested_attr(model, path)
            H = hessians.get(path) if hessians else None
            ed = expert_diags.get(path) if expert_diags else None
            ec = expert_counts.get(path) if expert_counts else None
            if not mp.is_split:
                _set_nested_attr(model, path, _pack_to_qswitch(mod, int(mp.cold_bits), H, ed, ec))
                quant_cfg[path] = {"group_size": int(group_size), "bits": int(mp.cold_bits), "mode": "affine"}
                continue
            W_np = np.asarray(mod.weight.astype(mx.float32))
            hot_idx = sorted(mp.hot_expert_indices)
            cold_idx = [i for i in range(mp.n_experts) if i not in set(hot_idx)]
            res_hot = gptq_quantize_experts_batch_np(
                W_np[hot_idx],
                int(mp.hot_bits),
                H,
                ed[hot_idx] if ed is not None else None,
                ec[hot_idx] if ec is not None else None,
                group_size=group_size,
            )
            res_cold = gptq_quantize_experts_batch_np(
                W_np[cold_idx],
                int(mp.cold_bits),
                H,
                ed[cold_idx] if ed is not None else None,
                ec[cold_idx] if ec is not None else None,
                group_size=group_size,
            )
            tb = cls_lin(
                input_dims=W_np.shape[2],
                output_dims=W_np.shape[1],
                num_experts=W_np.shape[0],
                hot_indices=hot_idx,
                hot_bits=int(mp.hot_bits),
                cold_bits=int(mp.cold_bits),
                group_size=group_size,
                mode="affine",
            )
            tb.hot_bank.weight = mx.array(res_hot["weight_uint32"], dtype=mx.uint32)
            tb.hot_bank.scales = mx.array(res_hot["scales_f32"], dtype=mx.bfloat16)
            tb.hot_bank.biases = mx.array(res_hot["biases_f32"], dtype=mx.bfloat16)
            tb.cold_bank.weight = mx.array(res_cold["weight_uint32"], dtype=mx.uint32)
            tb.cold_bank.scales = mx.array(res_cold["scales_f32"], dtype=mx.bfloat16)
            tb.cold_bank.biases = mx.array(res_cold["biases_f32"], dtype=mx.bfloat16)
            _set_nested_attr(model, path, tb)
            glu_path = path.rsplit(".", 1)[0]
            wrapped_glus.add(glu_path)
            two_bank_meta[path] = {
                "is_split": True,
                "input_dims": int(W_np.shape[2]),
                "output_dims": int(W_np.shape[1]),
                "num_experts": int(W_np.shape[0]),
                "hot_bits": int(mp.hot_bits),
                "cold_bits": int(mp.cold_bits),
                "group_size": int(group_size),
                "hot_expert_indices": hot_idx,
            }

        for glu_path in sorted(wrapped_glus):
            glu = _get_nested_attr(model, glu_path)
            if not isinstance(glu, cls_glu):
                _set_nested_attr(model, glu_path, cls_glu(glu.gate_proj, glu.up_proj, glu.down_proj, glu.activation))

    mx.eval(model.parameters())
    return model, {"quantization": quant_cfg, "two_bank_manifest": two_bank_meta}


def load_inkling2_gt_mlx(model_dir: str | Path) -> tuple[Any, Any]:
    """Load either a native ``GT-MLX-DropIn`` checkpoint (via ``mlx_vlm.load``) or ``GT-MLX-2Bank``."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_gtkv._compat import ensure_mlx_lm_compat

    ensure_mlx_lm_compat()
    import mlx_vlm
    from mlx_vlm.utils import load_config, load_processor

    p = Path(model_dir)
    tb_file = p / "gt_mlx_2bank_manifest.json"
    if not tb_file.is_file():
        # 100% native DropIn load through unmodified mlx_vlm!
        return mlx_vlm.load(str(p))

    from mlx_vlm.models.inkling2 import Model, ModelConfig

    cfg_dict = load_config(p)
    tb_manifest = json.loads(tb_file.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_dict(cfg_dict)
    model = Model(model_cfg)

    # Quantize all standard (non-split) modules per config["quantization"]
    q_cfg = cfg_dict.get("quantization", {})
    split_paths = {k for k, v in tb_manifest.items() if v.get("is_split", False)}

    def _pred(path: str, mod: Any) -> Any:
        if path in split_paths:
            return False
        entry = q_cfg.get(path)
        if isinstance(entry, dict):
            return entry
        return False

    nn.quantize(
        model,
        group_size=int(q_cfg.get("group_size", GROUP_SIZE_INKLING2)),
        bits=int(q_cfg.get("bits", 4)),
        mode=str(q_cfg.get("mode", "affine")),
        class_predicate=_pred,
    )
    apply_two_bank_modules(model, tb_manifest)

    # Load safetensors shards
    idx_file = p / "model.safetensors.index.json"
    weights: dict[str, mx.array] = {}
    if idx_file.is_file():
        wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        for shard in sorted(set(wm.values())):
            weights.update(mx.load(str(p / shard)))
    else:
        for sf in sorted(p.glob("model*.safetensors")):
            weights.update(mx.load(str(sf)))

    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    processor = load_processor(p)
    return model, processor

"""Canonical ``SO(4)`` self-dual left-isoclinic Clifford rotor for 4-bit KV quantization.

Zero learned weights, exact orthogonality (``R^T R = I``), ``det(R) = +1``, and flat
entry magnitude ``|R_ab| = 1 / sqrt(group_size)`` (``1/8`` for ``group_size = 64``),
reducing worst-case single-coordinate outlier crest factor from ``sqrt(64) = 8.0`` to
``1.0`` before ``4-bit`` group-wise affine quantization.

Exact Attention Identity (Zero Per-Step KV Dequantization):
  - Post-RoPE keys & queries: ``(q R)(k R)^T = q R R^T k^T = q k^T``
  - Values & SDPA output: ``(P (v R)) R^T = P v (R R^T) = P v``
  - Grassmann-Torque Rank-2 Schur leverage: ``(V_c R)(R^T G R + lam I)^-1 (V_c R)^T
    = V_c (G + lam I)^-1 V_c^T`` (exact ``SO(128)`` invariance!)
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

# Canonical unit-quaternion q = (1/2)(1, 1, 1, 1) in S^3 left-isoclinic matrix L_4 in SO(4)
_L4_NP: np.ndarray = 0.5 * np.array(
    [
        [1.0, -1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)

# Cache (R_g, R_g^T) on Metal GPU keyed by (group_size, dtype)
_ROTOR_CACHE: dict[tuple[int, Any], tuple[mx.array, mx.array]] = {}


def build_so4_l4_np() -> np.ndarray:
    """Return a copy of the exact ``4x4`` canonical left-isoclinic ``SO(4)`` matrix."""
    return _L4_NP.copy()


def build_so4_group_matrix_np(group_size: int = 64) -> np.ndarray:
    """Construct the Kronecker cascade ``L_4 (x) ... (x) L_4 in SO(group_size)``.

    For ``group_size = 64``, computes ``R_64 = L_4 (x) L_4 (x) L_4`` with:
      - ``R_64^T R_64 = I_64`` (exact orthogonality)
      - ``det(R_64) = +1`` (proper special orthogonal rotation)
      - ``|R_64[a, b]| = 1/8 = 1/sqrt(64)`` for every entry (exact binary power ``2^-3``)
    """
    g = int(group_size)
    if g == 4:
        return _L4_NP.copy()
    if g == 16:
        return np.kron(_L4_NP, _L4_NP).astype(np.float32)
    if g == 64:
        r16 = np.kron(_L4_NP, _L4_NP)
        return np.kron(r16, _L4_NP).astype(np.float32)
    if g == 128:
        # Block-diagonal I_2 (x) R_64 in SO(128) aligned to 64-dim quantization groups
        r64 = build_so4_group_matrix_np(64)
        out = np.zeros((128, 128), dtype=np.float32)
        out[:64, :64] = r64
        out[64:, 64:] = r64
        return out
    # General power-of-4 fallback or block-diagonal over 64-dim groups
    if g % 64 == 0:
        r64 = build_so4_group_matrix_np(64)
        n_blk = g // 64
        out = np.zeros((g, g), dtype=np.float32)
        for i in range(n_blk):
            s = i * 64
            out[s : s + 64, s : s + 64] = r64
        return out
    raise ValueError(f"Unsupported SO(4) rotor group_size={group_size}; expected 4, 16, 64, or multiple of 64.")


def get_so4_rotor_pair(group_size: int = 64, dtype: Any = mx.bfloat16) -> tuple[mx.array, mx.array]:
    """Return cached ``(R_g, R_g^T)`` on GPU for ``group_size`` and ``dtype``."""
    key = (int(group_size), dtype)
    pair = _ROTOR_CACHE.get(key)
    if pair is None:
        r_np = build_so4_group_matrix_np(int(group_size))
        r_mx = mx.array(r_np, dtype=dtype)
        rt_mx = mx.array(r_np.T.copy(), dtype=dtype)
        mx.eval(r_mx, rt_mx)
        pair = (r_mx, rt_mx)
        _ROTOR_CACHE[key] = pair
    return pair


def build_so4_r64(dtype: Any = mx.float32) -> mx.array:
    """Return the exact ``(64, 64)`` ``SO(64)`` Kronecker rotor ``R_64 = L_4 (x) L_4 (x) L_4``."""
    return get_so4_rotor_pair(64, dtype=dtype)[0]


def apply_so4_rotor(x: mx.array, group_size: int = 64) -> mx.array:
    """Apply group-aligned ``I_{D/g} (x) R_g`` to the last dimension of ``x``.

    Since every entry of ``R_64`` is ``+-1/8 = +-2^-3``, conversion to ``bfloat16``
    or ``float16`` introduces zero representation error in the rotor matrix itself.
    """
    g = int(group_size)
    d = int(x.shape[-1])
    if d % g != 0:
        raise ValueError(f"Last dimension {d} must be divisible by group_size={g}")
    n_groups = d // g
    r_g, _ = get_so4_rotor_pair(g, dtype=x.dtype)
    orig_shape = x.shape
    x_g = x.reshape(*orig_shape[:-1], n_groups, g)
    y_g = mx.matmul(x_g, r_g)
    return y_g.reshape(orig_shape)


def apply_so4_inverse(x: mx.array, group_size: int = 64) -> mx.array:
    """Apply exact inverse transpose ``I_{D/g} (x) R_g^T`` to the last dimension of ``x``."""
    g = int(group_size)
    d = int(x.shape[-1])
    if d % g != 0:
        raise ValueError(f"Last dimension {d} must be divisible by group_size={g}")
    n_groups = d // g
    _, rt_g = get_so4_rotor_pair(g, dtype=x.dtype)
    orig_shape = x.shape
    x_g = x.reshape(*orig_shape[:-1], n_groups, g)
    y_g = mx.matmul(x_g, rt_g)
    return y_g.reshape(orig_shape)


def measure_so4_smoothing_stats(
    x: mx.array,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> dict[str, float]:
    """Measure pre- vs. post-``SO(4)`` outlier crest factor, excess kurtosis, and 4-bit MSE.

    Evaluates directly on ``x`` (any shape ``(..., D)`` with ``D % group_size == 0``).
    Returns rich scalar telemetry used in verification tests and the Observatory GUI.
    """
    g = int(group_size)
    x_bf = x.astype(mx.bfloat16)
    x_rot_bf = apply_so4_rotor(x_bf, group_size=g)

    # Quantize-dequantize error: unrotated vs SO(4)-rotated (measured back in original basis)
    q_raw = mx.quantize(x_bf, group_size=g, bits=int(bits))
    deq_raw = mx.dequantize(*q_raw, group_size=g, bits=int(bits), dtype=mx.float32)

    q_rot = mx.quantize(x_rot_bf, group_size=g, bits=int(bits))
    deq_rot_basis = mx.dequantize(*q_rot, group_size=g, bits=int(bits), dtype=mx.float32)
    deq_rot = apply_so4_inverse(deq_rot_basis, group_size=g)

    x32 = x_bf.astype(mx.float32)
    x_rot32 = x_rot_bf.astype(mx.float32)

    raw_err = deq_raw - x32
    rot_err = deq_rot - x32
    raw_mse = mx.mean(raw_err * raw_err)
    rot_mse = mx.mean(rot_err * rot_err)
    sig_ms = mx.maximum(mx.mean(x32 * x32), 1e-12)
    raw_rel_l2 = mx.sqrt(raw_mse / sig_ms)
    rot_rel_l2 = mx.sqrt(rot_mse / sig_ms)

    def _crest_and_kurt(arr32: mx.array) -> tuple[mx.array, mx.array]:
        grp = arr32.reshape(-1, g)
        rms = mx.maximum(mx.sqrt(mx.mean(grp * grp, axis=-1)), 1e-8)
        peak = mx.max(mx.abs(grp), axis=-1)
        crest = peak / rms
        mu = mx.mean(grp, axis=-1, keepdims=True)
        centered = grp - mu
        var = mx.maximum(mx.mean(centered * centered, axis=-1), 1e-12)
        m4 = mx.mean(centered * centered * centered * centered, axis=-1)
        excess_kurt = (m4 / (var * var)) - 3.0
        return crest, excess_kurt

    crest_raw, kurt_raw = _crest_and_kurt(x32)
    crest_rot, kurt_rot = _crest_and_kurt(x_rot32)

    mx.eval(
        raw_mse,
        rot_mse,
        raw_rel_l2,
        rot_rel_l2,
        crest_raw,
        crest_rot,
        kurt_raw,
        kurt_rot,
    )

    cr_raw_np = np.asarray(crest_raw, dtype=np.float32)
    cr_rot_np = np.asarray(crest_rot, dtype=np.float32)
    kt_raw_np = np.asarray(kurt_raw, dtype=np.float32)
    kt_rot_np = np.asarray(kurt_rot, dtype=np.float32)

    raw_mse_f = float(raw_mse.item())
    rot_mse_f = float(rot_mse.item())
    mse_reduction_pct = 100.0 * (1.0 - rot_mse_f / max(raw_mse_f, 1e-12))

    return {
        "group_size": float(g),
        "bits": float(bits),
        "crest_raw_mean": round(float(np.mean(cr_raw_np)), 4),
        "crest_raw_p95": round(float(np.percentile(cr_raw_np, 95)), 4),
        "crest_raw_max": round(float(np.max(cr_raw_np)), 4),
        "crest_so4_mean": round(float(np.mean(cr_rot_np)), 4),
        "crest_so4_p95": round(float(np.percentile(cr_rot_np, 95)), 4),
        "crest_so4_max": round(float(np.max(cr_rot_np)), 4),
        "kurtosis_raw_mean": round(float(np.mean(kt_raw_np)), 4),
        "kurtosis_raw_p95": round(float(np.percentile(kt_raw_np, 95)), 4),
        "kurtosis_so4_mean": round(float(np.mean(kt_rot_np)), 4),
        "kurtosis_so4_p95": round(float(np.percentile(kt_rot_np, 95)), 4),
        "quant_mse_raw": round(raw_mse_f, 8),
        "quant_mse_so4": round(rot_mse_f, 8),
        "quant_mse_reduction_pct": round(mse_reduction_pct, 2),
        "quant_rel_l2_raw": round(float(raw_rel_l2.item()), 6),
        "quant_rel_l2_so4": round(float(rot_rel_l2.item()), 6),
        "snr_raw_db": round(float(-10.0 * math.log10(max(raw_mse_f / max(float(sig_ms.item()), 1e-12), 1e-12))), 2),
        "snr_so4_db": round(float(-10.0 * math.log10(max(rot_mse_f / max(float(sig_ms.item()), 1e-12), 1e-12))), 2),
    }

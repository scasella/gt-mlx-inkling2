"""Native Apple Silicon MLX Rank-2 Schur ``GT-KV v1.2 / v1.3`` kernel and depth schedulers.

Uses Metal GPU for ``(B, N_mid, 128)`` Gram matrix construction and leverage projection,
and Apple Accelerate AMX via ``stream=mx.cpu`` for zero-copy unified-memory Cholesky +
triangular inverse on compact ``(B, 128, 128)`` Gram matrices.

Supports both ``16-bit bfloat16`` and ``4-bit`` quantized KV caches (dequantizing strictly
within memory-bounded layer batches ``<= ~280 MB`` scratch RAM; mathematically invariant
under the ``SO(4)`` orthogonal rotor ``R_head`` since ``(V_c R)(R^T G R + lam I)^-1 (V_c R)^T
= V_c (G + lam I)^-1 V_c^T``).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import mlx.core as mx

from mlx_gtkv.config import MLXGTKVConfig, N_REF_MID


def avg_pool_1d_replicate(x: mx.array, kernel_size: int) -> mx.array:
    """Exact replicate-padded 1D average pooling along the last axis ``(..., N)``."""
    if kernel_size <= 1 or x.shape[-1] <= 1:
        return x
    pad = kernel_size // 2
    n = x.shape[-1]
    left = mx.repeat(x[..., :1], pad, axis=-1)
    right = mx.repeat(x[..., -1:], pad, axis=-1)
    x_pad = mx.concatenate([left, x, right], axis=-1)
    acc = x_pad[..., :n]
    for offset in range(1, kernel_size):
        acc = acc + x_pad[..., offset : offset + n]
    return acc * (1.0 / float(kernel_size))


def max_pool_1d_replicate(x: mx.array, kernel_size: int) -> mx.array:
    """Exact replicate-padded 1D max pooling along the last axis ``(..., N)``."""
    if kernel_size <= 1 or x.shape[-1] <= 1:
        return x
    pad = kernel_size // 2
    n = x.shape[-1]
    left = mx.repeat(x[..., :1], pad, axis=-1)
    right = mx.repeat(x[..., -1:], pad, axis=-1)
    x_pad = mx.concatenate([left, x, right], axis=-1)
    acc = x_pad[..., :n]
    for offset in range(1, kernel_size):
        acc = mx.maximum(acc, x_pad[..., offset : offset + n])
    return acc


def _zscore_last_dim(x: mx.array) -> mx.array:
    mu = x.mean(axis=-1, keepdims=True)
    var = mx.mean((x - mu) * (x - mu), axis=-1, keepdims=True)
    sd = mx.maximum(mx.sqrt(var), 1e-6)
    return (x - mu) / sd


# ---------------------------------------------------------------------------
# 1. Scale-Invariant Focus Gate (GT-KV v1.2, N_ref = 864)
# ---------------------------------------------------------------------------


def coord_band_indices(n_layers: int) -> tuple[int, int]:
    """Return ``(c_lo, c_hi)`` slice bounds for the mid-network Coordinate band ``z in [0.45, 0.60]``."""
    c_lo = max(0, int(math.floor(0.45 * n_layers)))
    c_hi = min(n_layers, max(c_lo + 1, int(math.ceil(0.60 * n_layers))))
    return c_lo, c_hi


def compute_focus_c_v1_1(snap_raw: mx.array, gqa_max_pooled: mx.array) -> mx.array:
    """Legacy Wave 8 focus sensor ``psi_h = ent_focus * top_far_share``."""
    n_mid = int(snap_raw.shape[-1])
    p_dist = snap_raw / mx.maximum(snap_raw.sum(axis=-1, keepdims=True), 1e-12)
    ent = -(p_dist * mx.log(mx.maximum(p_dist, 1e-12))).sum(axis=-1)
    ent_focus = mx.clip(1.0 - ent / max(math.log(float(n_mid)), 1e-6), 0.0, 1.0)

    n_far = max(1, int(0.80 * n_mid))
    k_far = max(1, min(n_far, max(4, n_mid // 50)))
    far_slice = gqa_max_pooled[..., :n_far]
    if k_far >= n_far:
        far_top = far_slice.sum(axis=-1)
    else:
        far_top = mx.topk(far_slice, k=k_far, axis=-1).sum(axis=-1)
    top_far_share = far_top / mx.maximum(gqa_max_pooled.sum(axis=-1), 1e-12)
    return mx.clip(ent_focus * top_far_share, 0.0, 1.0)


def compute_focus_c_v1_2(
    snap_raw: mx.array,
    gqa_max_pooled: mx.array,
    *,
    n_ref_mid: int = N_REF_MID,
) -> mx.array:
    """Scale-invariant ``N_ref = 864`` focus sensor (exact 1K backward identity)."""
    n_mid = int(snap_raw.shape[-1])
    psi_v11 = compute_focus_c_v1_1(snap_raw, gqa_max_pooled)
    if n_mid <= int(n_ref_mid):
        return psi_v11
    log_ratio = math.log(float(n_ref_mid)) / max(math.log(float(n_mid)), 1e-6)
    return mx.clip(psi_v11 * (log_ratio * log_ratio), 0.0, 1.0)


def compute_coord_focus_psi(focus_c_all: mx.array) -> float:
    """Mean focus scalar over the mid-network Coordinate band ``z in [0.45, 0.60]``."""
    n_layers = int(focus_c_all.shape[0])
    c_lo, c_hi = coord_band_indices(n_layers)
    return float(focus_c_all[c_lo:c_hi].mean().item())


# ---------------------------------------------------------------------------
# 2. Exact Water-Filling Layer Budget Schedulers (Byte Parity: sum == L * B_bar)
# ---------------------------------------------------------------------------


def _normalize_integer_budgets(
    raw_weights: Sequence[float],
    total_tokens: int,
    min_per_layer: int,
    max_per_layer: int,
) -> list[int]:
    """Convert positive layer weights into integer budgets summing EXACTLY to ``total_tokens``."""
    n_layers = len(raw_weights)
    if n_layers == 0:
        return []
    lo = int(min_per_layer)
    hi = int(max_per_layer)
    if total_tokens < n_layers * lo:
        lo = total_tokens // n_layers
    if total_tokens > n_layers * hi:
        hi = (total_tokens + n_layers - 1) // n_layers

    w = [max(float(x), 1e-9) for x in raw_weights]
    w_sum = sum(w)
    floats = [x * (float(total_tokens) / w_sum) for x in w]

    for _ in range(32):
        clipped = [min(float(hi), max(float(lo), f)) for f in floats]
        diff = float(total_tokens) - sum(clipped)
        if abs(diff) < 1e-9:
            floats = clipped
            break
        free = [(c > lo + 1e-9) if diff < 0 else (c < hi - 1e-9) for c in clipped]
        if not any(free):
            floats = clipped
            break
        free_w = [wi if is_f else 0.0 for wi, is_f in zip(w, free)]
        fw_sum = max(sum(free_w), 1e-12)
        floats = [c + diff * (fw / fw_sum) for c, fw in zip(clipped, free_w)]

    floats = [min(float(hi), max(float(lo), f)) for f in floats]
    ints = [int(math.floor(f)) for f in floats]
    rem = int(total_tokens - sum(ints))
    if rem > 0:
        order = sorted(range(n_layers), key=lambda i: -(floats[i] - ints[i]))
        for idx in order:
            if rem == 0:
                break
            if ints[idx] < hi:
                ints[idx] += 1
                rem -= 1
    elif rem < 0:
        order = sorted(range(n_layers), key=lambda i: (floats[i] - ints[i]))
        for idx in order:
            if rem == 0:
                break
            if ints[idx] > lo:
                ints[idx] -= 1
                rem += 1
    if sum(ints) != int(total_tokens):
        raise AssertionError(f"Budget sum mismatch: {sum(ints)} != {total_tokens}")
    return ints


def compute_coordinate_layer_budgets(
    n_layers: int,
    available_seq_len: int,
    target_avg_budget: int,
    *,
    config: MLXGTKVConfig | None = None,
    keep_tail: int | None = None,
) -> list[int]:
    """Compute ``GT_KV_Full_v1_1`` mid-network Coordinate bell-curve per-layer budgets.

    Every layer's budget is bounded by ``<= available_seq_len`` and the total across
    all layers equals ``n_layers * min(target_avg_budget, available_seq_len)`` exactly.
    """
    cfg = config or MLXGTKVConfig()
    b_bar = min(int(target_avg_budget), int(available_seq_len))
    if cfg.uniform_layers or n_layers <= 1 or b_bar >= available_seq_len:
        return [b_bar] * n_layers

    k_sink = int(cfg.k_sink)
    tail_eff = int(keep_tail) if keep_tail is not None else min(int(cfg.w_obs), max(1, available_seq_len - k_sink - 2))
    fixed_slots = k_sink + tail_eff
    mid_avail = max(0, b_bar - fixed_slots)
    n_mid_total = max(0, available_seq_len - fixed_slots)
    if mid_avail <= 0 or n_mid_total <= mid_avail:
        return [b_bar] * n_layers

    beta_eff = float(cfg.depth_beta_mid) * max(0.0, min(1.0, (float(mid_avail) - 64.0) / 160.0))
    if beta_eff <= 1e-12:
        return [b_bar] * n_layers

    sigma = max(float(cfg.depth_sigma), 0.05)
    raw_mid = [
        1.0 + beta_eff * math.exp(-0.5 * (((i / float(n_layers - 1)) - float(cfg.depth_z0)) / sigma) ** 2)
        for i in range(n_layers)
    ]
    min_mid = max(2, int(math.floor(0.65 * float(mid_avail))))
    max_mid = min(n_mid_total, int(math.ceil(1.45 * float(mid_avail))))
    mid_budgets = _normalize_integer_budgets(
        raw_mid,
        n_layers * mid_avail,
        min_per_layer=min_mid,
        max_per_layer=max_mid,
    )
    budgets = [fixed_slots + m for m in mid_budgets]
    if sum(budgets) != n_layers * b_bar:
        raise AssertionError(f"Coordinate byte parity drift: {sum(budgets)} != {n_layers * b_bar}")
    return budgets


def compute_pyramid_layer_budgets(
    n_layers: int,
    available_seq_len: int,
    target_avg_budget: int,
    *,
    k_sink: int = 4,
    keep_tail: int = 32,
) -> list[int]:
    """Compute ``PyramidKV`` Layer-0-heavy linear ramp (``1.5*B_bar`` down to ``0.5*B_bar``)."""
    b_bar = min(int(target_avg_budget), int(available_seq_len))
    if n_layers <= 1 or b_bar >= available_seq_len:
        return [b_bar] * n_layers

    fixed_slots = int(k_sink) + int(keep_tail)
    raw_w = [1.5 - (i / float(n_layers - 1)) for i in range(n_layers)]
    lo = max(fixed_slots + 2, int(math.floor(0.50 * float(b_bar))))
    hi = min(int(available_seq_len), int(math.ceil(1.50 * float(b_bar))))
    budgets = _normalize_integer_budgets(
        raw_w,
        n_layers * b_bar,
        min_per_layer=lo,
        max_per_layer=hi,
    )
    if sum(budgets) != n_layers * b_bar:
        raise AssertionError(f"Pyramid byte parity drift: {sum(budgets)} != {n_layers * b_bar}")
    return budgets


# ---------------------------------------------------------------------------
# 3. Unified-Memory Batched Rank-2 Schur Cholesky Kernel in MLX
# ---------------------------------------------------------------------------


def _schur_lev_from_Z(Z: mx.array, Q_eff: mx.array, C: mx.array) -> mx.array:
    """Exact rank-2 deconfounded leverage ``||Z - Q_eff @ C||_2^2`` without copying ``(B, N, d)``."""
    z_sq = mx.sum(Z * Z, axis=-1)
    cross = mx.sum(mx.matmul(Z, C.swapaxes(-1, -2)) * Q_eff, axis=-1)
    cct = mx.matmul(C, C.swapaxes(-1, -2))
    q_term = mx.sum(mx.matmul(Q_eff, cct) * Q_eff, axis=-1)
    return mx.maximum(z_sq - 2.0 * cross + q_term, 0.0)


def _solve_cholesky_inv_cpu(G: mx.array, diag_add: mx.array) -> mx.array:
    """Zero-copy unified-memory Cholesky + triangular inverse on ``stream=mx.cpu`` (Accelerate AMX)."""
    d = int(G.shape[-1])
    eye_d = mx.eye(d, dtype=mx.float32)
    G_reg = G + diag_add[:, None, None] * eye_d[None, :, :]
    L = mx.linalg.cholesky(G_reg, stream=mx.cpu)
    return mx.linalg.tri_inv(L, upper=False, stream=mx.cpu)


def compute_rank2_schur_leverage_mlx(
    X: mx.array,
    *,
    ridge_alpha: float = 0.50,
) -> mx.array:
    """Standalone exact Rank-2 carrier-deconfounded leverage for ``X: (B, N, d)``."""
    X32 = X.astype(mx.float32)
    b, n, d = int(X32.shape[0]), int(X32.shape[1]), int(X32.shape[2])
    mu_eig = max(float(n) / max(float(d), 1.0), 1.0)
    lam_lev = max(float(ridge_alpha) * mu_eig, 0.1)

    if n > 2:
        t_lin = mx.linspace(-1.0, 1.0, n, dtype=mx.float32)
        q0 = mx.full((n, 1), 1.0 / math.sqrt(float(n)), dtype=mx.float32)
        q1 = (t_lin / mx.maximum(mx.linalg.norm(t_lin), 1e-12))[:, None]
        Q = mx.concatenate([q0, q1], axis=1)
        Qt = Q.T
        P = mx.matmul(Qt[None, :, :], X32)
        G_raw = mx.matmul(X32.swapaxes(-1, -2), X32) - mx.matmul(P.swapaxes(-1, -2), P)
        diag_idx = mx.arange(d)
        rms_sq = mx.maximum(G_raw[:, diag_idx, diag_idx].sum(axis=-1) / float(n), 1e-12)
        L_inv = _solve_cholesky_inv_cpu(G_raw, lam_lev * rms_sq)
        Z = mx.matmul(X32, L_inv.swapaxes(-1, -2))
        C = mx.matmul(P, L_inv.swapaxes(-1, -2))
        return _schur_lev_from_Z(Z, Q[None, :, :], C)

    Q = mx.full((n, 1), 1.0 / math.sqrt(float(max(1, n))), dtype=mx.float32)
    P = mx.matmul(Q.T[None, :, :], X32)
    X_c = X32 - mx.matmul(Q[None, :, :], P)
    rms_sq = mx.maximum(mx.sum(X_c * X_c, axis=(1, 2)) / float(max(1, n)), 1e-12)
    X_hat = X_c / mx.sqrt(rms_sq)[:, None, None]
    G_s = mx.matmul(X_hat.swapaxes(-1, -2), X_hat)
    L_inv = _solve_cholesky_inv_cpu(G_s, mx.full((b,), lam_lev, dtype=mx.float32))
    Z = mx.matmul(X_hat, L_inv.swapaxes(-1, -2))
    return mx.maximum(mx.sum(Z * Z, axis=-1), 0.0)


def _layer_kv_shape(item: Any, *, quant_bits: int | None = None) -> tuple[int, int, int]:
    """Return ``(h_kv, k_cur, head_dim)`` for either a dense ``mx.array`` or quantized 3-tuple."""
    if isinstance(item, tuple):
        w_q = item[0]
        el_per_u32 = 32 // int(quant_bits or 4)
        if w_q.ndim == 4:
            return int(w_q.shape[1]), int(w_q.shape[2]), int(w_q.shape[3]) * el_per_u32
        return int(w_q.shape[0]), int(w_q.shape[1]), int(w_q.shape[2]) * el_per_u32
    if item.ndim == 4:
        return int(item.shape[1]), int(item.shape[2]), int(item.shape[3])
    return int(item.shape[0]), int(item.shape[1]), int(item.shape[2])


def _stack_mid_float32(
    layers_seq: Sequence[Any],
    *,
    k_sink: int,
    mid_end: int,
    quant_bits: int | None = None,
    quant_group_size: int = 64,
) -> mx.array:
    """Extract and stack middle slice ``[k_sink:mid_end]`` as ``(L_chunk * H_kv, N_mid, d)`` float32.

    For 4-bit quantized caches, slices the packed tuple BEFORE dequantizing so sinks/tail
    are never dequantized and scratch memory stays bounded to this small layer batch.
    """
    slices: list[mx.array] = []
    for t in layers_seq:
        if isinstance(t, tuple):
            # Quantized 3-tuple (w_q, scales, biases)
            q_sl = tuple((arr[0] if arr.ndim == 4 else arr)[:, k_sink:mid_end, :] for arr in t)
            deq = mx.dequantize(
                q_sl[0],
                q_sl[1],
                q_sl[2],
                group_size=int(quant_group_size),
                bits=int(quant_bits or 4),
                dtype=mx.float32,
            )
            slices.append(deq)
        else:
            t3 = t[0] if t.ndim == 4 else t
            slices.append(t3[:, k_sink:mid_end, :].astype(mx.float32))
    return mx.concatenate(slices, axis=0) if len(slices) > 1 else slices[0]


def _compute_gt_kv_scores_chunk(
    k_layers_chunk: Sequence[Any],
    v_layers_chunk: Sequence[Any],
    gqa_max_chunk: Optional[mx.array],
    gqa_disp_chunk: Optional[mx.array],
    coord_focus_psi: float,
    *,
    k_sink: int,
    mid_end: int,
    config: MLXGTKVConfig,
    quant_bits: int | None = None,
    quant_group_size: int = 64,
) -> mx.array:
    """Compute exact GT-KV v1.2/v1.3 middle-token scores for a slice of layers."""
    n_layers = len(v_layers_chunk)
    h_kv, _, d = _layer_kv_shape(v_layers_chunk[0], quant_bits=quant_bits)
    n_mid = int(mid_end - k_sink)
    b_lh = n_layers * h_kv

    c0_safe = max(float(config.focus_c0), 1e-4)
    g_f = max(0.0, min(1.0, (float(coord_focus_psi) - c0_safe) / c0_safe))
    g_d = 1.0 - g_f

    w = config.w_within
    eff_tq = g_f * float(w[0])
    eff_lv = g_d * float(w[1])
    eff_lk = g_d * float(w[2])
    eff_gm = g_f * float(w[3])
    eff_gd = g_f * float(w[4])

    need_tq = (not config.prune_zero_weights) or (abs(eff_tq) > 1e-12)
    need_lv = (not config.prune_zero_weights) or (abs(eff_lv) > 1e-12)
    need_lk = (not config.prune_zero_weights) or (abs(eff_lk) > 1e-12)
    need_gm = abs(eff_gm) > 1e-12
    need_gd = abs(eff_gd) > 1e-12
    need_v = need_tq or need_lv

    gmax: Optional[mx.array] = None
    gdisp: Optional[mx.array] = None
    if (need_tq or need_gm) and gqa_max_chunk is not None:
        gmax = gqa_max_chunk.astype(mx.float32).reshape(b_lh, n_mid)
    if need_gd and gqa_disp_chunk is not None:
        gdisp = gqa_disp_chunk.astype(mx.float32).reshape(b_lh, n_mid)

    mu_eig = max(float(n_mid) / max(float(d), 1.0), 1.0)
    lam_lev = max(float(config.ridge_alpha) * mu_eig, 0.1)
    diag_idx = mx.arange(d)

    raw_scores = mx.zeros((b_lh, n_mid), dtype=mx.float32)

    if n_mid > 2:
        t_lin = mx.linspace(-1.0, 1.0, n_mid, dtype=mx.float32)
        q0 = mx.full((n_mid, 1), 1.0 / math.sqrt(float(n_mid)), dtype=mx.float32)
        q1 = (t_lin / mx.maximum(mx.linalg.norm(t_lin), 1e-12))[:, None]
        Q = mx.concatenate([q0, q1], axis=1)
    else:
        Q = mx.full((n_mid, 1), 1.0 / math.sqrt(float(max(1, n_mid))), dtype=mx.float32)
    Qt = Q.T

    p_rel: mx.array | None = None

    if need_v:
        V = _stack_mid_float32(
            v_layers_chunk,
            k_sink=k_sink,
            mid_end=mid_end,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
        )
        P = mx.matmul(Qt[None, :, :], V)
        G_raw = mx.matmul(V.swapaxes(-1, -2), V) - mx.matmul(P.swapaxes(-1, -2), P)
        v_rms_sq = mx.maximum(G_raw[:, diag_idx, diag_idx].sum(axis=-1) / float(n_mid), 1e-12)

        if need_lv:
            if n_mid > 2:
                L_inv = _solve_cholesky_inv_cpu(G_raw, lam_lev * v_rms_sq)
                Z = mx.matmul(V, L_inv.swapaxes(-1, -2))
                C = mx.matmul(P, L_inv.swapaxes(-1, -2))
                lev_v_raw = _schur_lev_from_Z(Z, Q[None, :, :], C)
            else:
                V_hat = (V - mx.matmul(Q[None, :, :], P)) / mx.sqrt(v_rms_sq)[:, None, None]
                G_s = mx.matmul(V_hat.swapaxes(-1, -2), V_hat)
                L_inv = _solve_cholesky_inv_cpu(G_s, mx.full((b_lh,), lam_lev, dtype=mx.float32))
                Z = mx.matmul(V_hat, L_inv.swapaxes(-1, -2))
                lev_v_raw = mx.maximum(mx.sum(Z * Z, axis=-1), 0.0)
            lev_v_norm = lev_v_raw / mx.maximum(lev_v_raw.mean(axis=-1, keepdims=True), 1e-8)

            sp_k = max(1, int(config.span_pool_kernel))
            sp_b = max(0.0, min(1.0, float(config.span_max_blend)))
            if sp_b > 1e-9 and sp_k > 1:
                lev_v_pool = (1.0 - sp_b) * avg_pool_1d_replicate(lev_v_norm, sp_k) + sp_b * max_pool_1d_replicate(
                    lev_v_norm, sp_k
                )
            else:
                lev_v_pool = avg_pool_1d_replicate(lev_v_norm, sp_k)

            z_lev_v = _zscore_last_dim(mx.log1p(mx.maximum(lev_v_pool, 0.0)))
            if abs(eff_lv) > 1e-12:
                raw_scores = raw_scores + eff_lv * z_lev_v

        if need_tq:
            assert gmax is not None, "gqa_max_chunk required when focal torque is active"
            p_rel = mx.clip(gmax / mx.maximum(gmax.mean(axis=-1, keepdims=True), 1e-12), 0.05, 50.0)
            w_tok = mx.sqrt(p_rel) / mx.sqrt(v_rms_sq)[:, None]
            Vw = V * w_tok[:, :, None]
            if n_mid > 2:
                Q_w = Q[None, :, :] * w_tok[:, :, None]
                G_tq = mx.matmul(Vw.swapaxes(-1, -2), Vw)
                A = mx.matmul(Q_w.swapaxes(-1, -2), Vw)
                S = mx.matmul(Q_w.swapaxes(-1, -2), Q_w)
                AtP = mx.matmul(A.swapaxes(-1, -2), P)
                G_tq = G_tq - AtP - AtP.swapaxes(-1, -2) + mx.matmul(P.swapaxes(-1, -2), mx.matmul(S, P))
                tr_l = mx.maximum(
                    (G_tq[:, diag_idx, diag_idx].sum(axis=-1) / float(n_mid))
                    .reshape(n_layers, h_kv)
                    .mean(axis=1),
                    1e-4,
                )
                lam_tq_b = mx.broadcast_to(
                    mx.maximum(float(config.torque_lambda) * tr_l * mu_eig, 0.1)[:, None],
                    (n_layers, h_kv),
                ).reshape(b_lh)
                L_inv = _solve_cholesky_inv_cpu(G_tq, lam_tq_b)
                Z = mx.matmul(Vw, L_inv.swapaxes(-1, -2))
                C = mx.matmul(P, L_inv.swapaxes(-1, -2))
                torque_v_raw = _schur_lev_from_Z(Z, Q_w, C)
            else:
                U_att = Vw - mx.matmul(Q[None, :, :] * w_tok[:, :, None], P)
                u_ms_l = mx.maximum(
                    mx.sum(U_att * U_att, axis=-1).reshape(n_layers, h_kv, n_mid).mean(axis=(1, 2)),
                    1e-4,
                )
                lam_tq_b = mx.broadcast_to(
                    mx.maximum(float(config.torque_lambda) * u_ms_l * mu_eig, 0.1)[:, None],
                    (n_layers, h_kv),
                ).reshape(b_lh)
                G_s = mx.matmul(U_att.swapaxes(-1, -2), U_att)
                L_inv = _solve_cholesky_inv_cpu(G_s, lam_tq_b)
                Z = mx.matmul(U_att, L_inv.swapaxes(-1, -2))
                torque_v_raw = mx.maximum(mx.sum(Z * Z, axis=-1), 0.0)
            torque_v_norm = torque_v_raw / mx.maximum(torque_v_raw.mean(axis=-1, keepdims=True), 1e-8)
            torque_v_pool = avg_pool_1d_replicate(torque_v_norm, 3)
            z_torque = _zscore_last_dim(mx.log1p(mx.maximum(torque_v_pool, 0.0)))
            if abs(eff_tq) > 1e-12:
                raw_scores = raw_scores + eff_tq * z_torque

    if need_lk:
        K = _stack_mid_float32(
            k_layers_chunk,
            k_sink=k_sink,
            mid_end=mid_end,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
        )
        Pk = mx.matmul(Qt[None, :, :], K)
        Gk = mx.matmul(K.swapaxes(-1, -2), K) - mx.matmul(Pk.swapaxes(-1, -2), Pk)
        k_rms_sq = mx.maximum(Gk[:, diag_idx, diag_idx].sum(axis=-1) / float(n_mid), 1e-12)
        if n_mid > 2:
            L_inv = _solve_cholesky_inv_cpu(Gk, lam_lev * k_rms_sq)
            Z = mx.matmul(K, L_inv.swapaxes(-1, -2))
            C = mx.matmul(Pk, L_inv.swapaxes(-1, -2))
            lev_k_raw = _schur_lev_from_Z(Z, Q[None, :, :], C)
        else:
            K_hat = (K - mx.matmul(Q[None, :, :], Pk)) / mx.sqrt(k_rms_sq)[:, None, None]
            G_s = mx.matmul(K_hat.swapaxes(-1, -2), K_hat)
            L_inv = _solve_cholesky_inv_cpu(G_s, mx.full((b_lh,), lam_lev, dtype=mx.float32))
            Z = mx.matmul(K_hat, L_inv.swapaxes(-1, -2))
            lev_k_raw = mx.maximum(mx.sum(Z * Z, axis=-1), 0.0)
        lev_k_norm = lev_k_raw / mx.maximum(lev_k_raw.mean(axis=-1, keepdims=True), 1e-8)
        lev_k_pool = avg_pool_1d_replicate(lev_k_norm, 3)
        z_lev_k = _zscore_last_dim(mx.log1p(mx.maximum(lev_k_pool, 0.0)))
        if abs(eff_lk) > 1e-12:
            raw_scores = raw_scores + eff_lk * z_lev_k

    if need_gm:
        assert gmax is not None
        if p_rel is None:
            p_rel = mx.clip(gmax / mx.maximum(gmax.mean(axis=-1, keepdims=True), 1e-12), 0.05, 50.0)
        z_gmax = _zscore_last_dim(mx.log1p(p_rel))
        raw_scores = raw_scores + eff_gm * z_gmax

    if need_gd:
        assert gdisp is not None
        z_gdisp = _zscore_last_dim(mx.log1p(mx.maximum(gdisp, 0.0)))
        raw_scores = raw_scores + eff_gd * z_gdisp

    return avg_pool_1d_replicate(raw_scores, 3).reshape(n_layers, h_kv, n_mid)


def compute_gt_kv_scores_mlx(
    k_layers: Sequence[Any],
    v_layers: Sequence[Any],
    gqa_max_pooled_mid: Optional[mx.array],
    gqa_disp_pooled_mid: Optional[mx.array],
    coord_focus_psi: float,
    *,
    k_sink: int = 4,
    keep_tail: int = 32,
    config: MLXGTKVConfig | None = None,
    quant_bits: int | None = None,
    quant_group_size: int = 64,
) -> mx.array:
    """Memory-bounded batched ``GT-KV v1.2/v1.3`` scoring across all ``L`` layers in MLX.

    Dynamically caps the layer batch size by ``N_mid`` so Metal float32 scratch memory
    stays strictly ``<= ~280 MB`` even at ``14,560+`` KV slots.
    """
    cfg = config or MLXGTKVConfig()
    n_layers = len(v_layers)
    h_kv, k_cur, d = _layer_kv_shape(v_layers[0], quant_bits=quant_bits)
    mid_end = k_cur - int(keep_tail)
    n_mid = mid_end - int(k_sink)
    if n_mid <= 0:
        raise ValueError(f"Sequence too short for k_sink={k_sink}, keep_tail={keep_tail}: K_cur={k_cur}")

    bytes_per_layer_f32 = max(1, h_kv * n_mid * d * 4)
    ram_cap_layers = max(1, (280 * 1024 * 1024) // bytes_per_layer_f32)
    step = max(1, min(int(cfg.layer_batch_size), ram_cap_layers))

    out_chunks: list[mx.array] = []
    for start in range(0, n_layers, step):
        end = min(n_layers, start + step)
        sc = _compute_gt_kv_scores_chunk(
            k_layers[start:end],
            v_layers[start:end],
            gqa_max_pooled_mid[start:end] if gqa_max_pooled_mid is not None else None,
            gqa_disp_pooled_mid[start:end] if gqa_disp_pooled_mid is not None else None,
            coord_focus_psi,
            k_sink=int(k_sink),
            mid_end=mid_end,
            config=cfg,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
        )
        mx.eval(sc)
        out_chunks.append(sc)
    return mx.concatenate(out_chunks, axis=0) if len(out_chunks) > 1 else out_chunks[0]


def compute_gt_kv_scores_per_layer(
    k_layers: Sequence[Any],
    v_layers: Sequence[Any],
    gqa_max_list: Optional[Sequence[mx.array]],
    gqa_disp_list: Optional[Sequence[mx.array]],
    coord_focus_psi: float,
    *,
    k_sink: int = 4,
    keep_tail: int = 32,
    config: MLXGTKVConfig | None = None,
    quant_bits: int | None = None,
    quant_group_size: int = 64,
) -> list[mx.array]:
    """Compute ``GT-KV`` scores for either uniform or non-uniform per-layer caches."""
    cfg = config or MLXGTKVConfig()
    lens = [_layer_kv_shape(v, quant_bits=quant_bits)[1] for v in v_layers]
    has_obs = bool(gqa_max_list) and bool(gqa_disp_list)

    if len(set(lens)) == 1:
        gmax_st = mx.stack(list(gqa_max_list), axis=0) if has_obs and gqa_max_list is not None else None
        gdisp_st = mx.stack(list(gqa_disp_list), axis=0) if has_obs and gqa_disp_list is not None else None
        scores_all = compute_gt_kv_scores_mlx(
            k_layers,
            v_layers,
            gmax_st,
            gdisp_st,
            coord_focus_psi,
            k_sink=k_sink,
            keep_tail=keep_tail,
            config=cfg,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
        )
        return [scores_all[li] for li in range(len(v_layers))]

    out: list[mx.array] = []
    for li, k_cur in enumerate(lens):
        mid_end = k_cur - int(keep_tail)
        sc = _compute_gt_kv_scores_chunk(
            [k_layers[li]],
            [v_layers[li]],
            gqa_max_list[li][None, :, :] if (has_obs and gqa_max_list is not None) else None,
            gqa_disp_list[li][None, :, :] if (has_obs and gqa_disp_list is not None) else None,
            coord_focus_psi,
            k_sink=int(k_sink),
            mid_end=mid_end,
            config=cfg,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
        )[0]
        mx.eval(sc)
        out.append(sc)
    return out


def select_topk_keep_indices(
    scores_l: mx.array,
    *,
    k_cur: int,
    budget: int,
    k_sink: int,
    keep_tail: int,
    split_old_mid: int | None = None,
    new_chunk_quota: int | None = None,
) -> mx.array:
    """Select ``(H_kv, budget)`` sorted int32 indices preserving sinks + top-k middle + tail."""
    h_kv = int(scores_l.shape[0])
    b_l = min(int(budget), int(k_cur))
    if b_l >= k_cur:
        return mx.broadcast_to(mx.arange(k_cur, dtype=mx.int32)[None, :], (h_kv, k_cur))

    sink_idx = mx.broadcast_to(mx.arange(0, k_sink, dtype=mx.int32)[None, :], (h_kv, k_sink))
    tail_start = k_cur - keep_tail
    tail_idx = mx.broadcast_to(mx.arange(tail_start, k_cur, dtype=mx.int32)[None, :], (h_kv, keep_tail))

    n_pick = max(0, b_l - k_sink - keep_tail)
    n_mid = int(scores_l.shape[-1])
    if n_pick <= 0:
        return mx.concatenate([sink_idx, tail_idx], axis=-1)[:, :b_l]
    if n_pick >= n_mid:
        mid_idx = mx.broadcast_to(mx.arange(k_sink, tail_start, dtype=mx.int32)[None, :], (h_kv, n_mid))
        return mx.concatenate([sink_idx, mid_idx, tail_idx], axis=-1)[:, :b_l]

    if split_old_mid is not None and new_chunk_quota is not None and 0 < split_old_mid < n_mid:
        n_old = int(split_old_mid)
        n_new = n_mid - n_old
        q_new = max(1, min(n_new, int(new_chunk_quota), n_pick))
        q_old = n_pick - q_new
        if q_old > n_old:
            q_old = n_old
            q_new = n_pick - q_old

        parts = [sink_idx]
        if q_old > 0:
            if q_old >= n_old:
                old_sel = mx.broadcast_to(mx.arange(0, n_old, dtype=mx.int32)[None, :], (h_kv, n_old))
            else:
                old_sel = mx.argpartition(-scores_l[:, :n_old], kth=q_old - 1, axis=-1)[:, :q_old].astype(mx.int32)
            parts.append(old_sel + int(k_sink))
        if q_new > 0:
            if q_new >= n_new:
                new_sel = mx.broadcast_to(mx.arange(0, n_new, dtype=mx.int32)[None, :], (h_kv, n_new))
            else:
                new_sel = mx.argpartition(-scores_l[:, n_old:], kth=q_new - 1, axis=-1)[:, :q_new].astype(mx.int32)
            parts.append(new_sel + int(k_sink + n_old))
        parts.append(tail_idx)
        return mx.sort(mx.concatenate(parts, axis=-1), axis=-1)

    top_rel = mx.argpartition(-scores_l, kth=n_pick - 1, axis=-1)[:, :n_pick].astype(mx.int32)
    combined = mx.concatenate([sink_idx, top_rel + int(k_sink), tail_idx], axis=-1)
    return mx.sort(combined, axis=-1)

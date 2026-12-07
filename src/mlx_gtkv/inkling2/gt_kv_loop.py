# Copyright 2026 Stephen Casella (GT-KV 8-global-pass SO(4) engine & compaction).
# Built for Thinking Machines Lab's Inkling-2-Mini (thinkingmachines/Inkling-2-Mini,
# commit fcd43a4241eb71e9f56f5f4d4bb125438cc613d9, Apache License 2.0).
# The Attention forward-pass adapter below incorporates and adapts the Inkling2
# Attention structure from mlx-vlm / HuggingFace Transformers:
#   Copyright 2026 the HuggingFace Team. All rights reserved.
#   Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
#
"""``GT-KV`` ``8``-Global-Pass ``SO(4)`` ``4-Bit`` Cache for ``Inkling-2-Mini`` (``inkling2_loop``).

Surgically attaches ``MLXQuantizedRollingKVCache`` (``group_size = 64``, ``bits = 4``,
canonical ``SO(4)`` Clifford rotor ``R_128 = I_2 (x) R_64``, locked 8-weight Grassmann-Torque
+ Rank-2 Schur clone-splitter) strictly to the ``8`` Global Full-Attention visits
(``L5``, ``L11 x 3``, ``L17 x 3``, ``L23``) while leaving:
  - all ``40`` local ``sliding_window = 1024`` rotating caches 100% untouched,
  - all ``48`` ``ArraysCache(4)`` short-convolution states 100% untouched, and
  - every global layer's query-dependent learned attention sink (``sink_proj(x)``) and
    post-attention output gate (``sigmoid(gate_proj(x))``) mathematically exact!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import numpy as np

from mlx_gtkv.config import (
    LOCKED_DEPTH_BETA_MID,
    LOCKED_DEPTH_SIGMA,
    LOCKED_DEPTH_Z0,
    MLXGTKVConfig,
    bytes_per_token_kv,
    max_slots_for_kv_mib,
)

Inkling2KVPolicy = Literal[
    "Uncompressed_Global_BF16_KV",
    "Sliding_Global_Truncate",
    "GTKV_4Bit_NoRotor",
    "GTKV_4Bit_SO4_Uniform",
    "GTKV_4Bit_SO4_LoopWorkbench",
    "GTKV_16Bit_SO4_Parity",
]


@dataclass(frozen=True)
class GlobalVisitSpec:
    """Metadata for one Global Full-Attention visit in an ``inkling2_loop`` execution schedule."""

    global_idx: int  # 0..7 in Inkling-2-Mini
    visit_idx: int  # 0..47 logical pass index in layer_indices
    physical_layer: int  # 5, 11, 17, 23
    pass_idx: int  # 0 for non-looped, 0..2 for looped L11/L17
    logical_depth_z: float  # visit_idx / (n_visits - 1)


def discover_inkling2_global_visits(text_config: Any) -> list[GlobalVisitSpec]:
    """Identify every Global Full-Attention visit and its true logical depth ``z = visit / (N-1)``."""
    layer_indices = list(text_config.layer_indices)
    n_visits = len(layer_indices)
    denom = float(max(1, n_visits - 1))
    seen_counts: dict[int, int] = {}
    out: list[GlobalVisitSpec] = []
    for visit, phys in enumerate(layer_indices):
        p_idx = seen_counts.get(int(phys), 0)
        seen_counts[int(phys)] = p_idx + 1
        if not text_config.layer_is_sliding(int(phys)):
            out.append(
                GlobalVisitSpec(
                    global_idx=len(out),
                    visit_idx=int(visit),
                    physical_layer=int(phys),
                    pass_idx=int(p_idx),
                    logical_depth_z=float(visit) / denom,
                )
            )
    return out


def _normalize_int_budgets_pure(
    raw_weights: Sequence[float],
    total_tokens: int,
    min_per_layer: int,
    max_per_layer: int,
) -> list[int]:
    """Pure-Python integer water-filling matching ``mlx_gtkv.kernel._normalize_integer_budgets``."""
    n = len(raw_weights)
    if n == 0:
        return []
    lo = int(min_per_layer)
    hi = int(max_per_layer)
    if total_tokens < n * lo:
        lo = total_tokens // n
    if total_tokens > n * hi:
        hi = (total_tokens + n - 1) // n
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
        fw = [wi if f_ok else 0.0 for wi, f_ok in zip(w, free)]
        fw_sum = max(sum(fw), 1e-12)
        floats = [c + diff * (wi / fw_sum) for c, wi in zip(clipped, fw)]
    floats = [min(float(hi), max(float(lo), f)) for f in floats]
    ints = [int(math.floor(f)) for f in floats]
    rem = int(total_tokens - sum(ints))
    if rem > 0:
        for idx in sorted(range(n), key=lambda i: -(floats[i] - ints[i])):
            if rem == 0:
                break
            if ints[idx] < hi:
                ints[idx] += 1
                rem -= 1
    elif rem < 0:
        for idx in sorted(range(n), key=lambda i: (floats[i] - ints[i])):
            if rem == 0:
                break
            if ints[idx] > lo:
                ints[idx] -= 1
                rem += 1
    assert sum(ints) == int(total_tokens)
    return ints


def compute_inkling2_global_budgets(
    global_visits: Sequence[GlobalVisitSpec],
    available_seq_len: int,
    target_avg_budget: int,
    *,
    config: MLXGTKVConfig | None = None,
    keep_tail: int | None = None,
    uniform: bool = False,
) -> list[int]:
    """Loop-Workbench per-visit slot allocation using locked Wave 8 depth constants (0 retuned weights).

    Evaluates ``1 + beta_eff * exp(-0.5 * ((z_k - LOCKED_DEPTH_Z0) / LOCKED_DEPTH_SIGMA)^2)`` at each
    global visit's true logical depth ``z_k = visit_idx / 47.0``, so middle loop passes
    (``L11_p1`` at ``z=23/47=0.489``, ``L17_p0`` at ``0.362``, ``L17_p1`` at ``0.617``) automatically
    receive larger KV workbenches while preserving exact byte parity ``sum == n_global * target_avg``.
    """
    cfg = config or MLXGTKVConfig()
    n_g = len(global_visits)
    b_bar = min(int(target_avg_budget), int(available_seq_len))
    if uniform or cfg.uniform_layers or n_g <= 1 or b_bar >= available_seq_len:
        return [b_bar] * n_g

    k_sink = int(cfg.k_sink)
    tail_eff = int(keep_tail) if keep_tail is not None else min(int(cfg.w_obs), max(1, available_seq_len - k_sink - 2))
    fixed_slots = k_sink + tail_eff
    mid_avail = max(0, b_bar - fixed_slots)
    n_mid_total = max(0, available_seq_len - fixed_slots)
    if mid_avail <= 0 or n_mid_total <= mid_avail:
        return [b_bar] * n_g

    beta_eff = float(LOCKED_DEPTH_BETA_MID) * max(0.0, min(1.0, (float(mid_avail) - 64.0) / 160.0))
    if beta_eff <= 1e-12:
        return [b_bar] * n_g

    sigma = max(float(LOCKED_DEPTH_SIGMA), 0.05)
    raw_mid = [
        1.0 + beta_eff * math.exp(-0.5 * ((gv.logical_depth_z - float(LOCKED_DEPTH_Z0)) / sigma) ** 2)
        for gv in global_visits
    ]
    min_mid = max(2, int(math.floor(0.65 * float(mid_avail))))
    max_mid = min(n_mid_total, int(math.ceil(1.45 * float(mid_avail))))
    mid_budgets = _normalize_int_budgets_pure(
        raw_mid,
        n_g * mid_avail,
        min_per_layer=min_mid,
        max_per_layer=max_mid,
    )
    budgets = [fixed_slots + m for m in mid_budgets]
    assert sum(budgets) == n_g * b_bar
    return budgets


def waterfill_active_global_budgets(
    cur_sizes: Sequence[int],
    target_budgets: Sequence[int],
    *,
    min_slots: int = 8,
) -> list[int]:
    """Dynamically water-fill ``sum(target_budgets)`` across active per-visit capacities ``cur_sizes``.

    Prevents intermediate sequence lengths (e.g. ``14,560 < L < 18,218`` such as ``L = 16,384``)
    from stranding unused slots in high-cap mid-loop visits while over-evicting outer readout
    visits (``L5``, ``L23``), and converges identically to ``list(target_budgets)`` once every
    visit reaches its asymptotic budget cap (``32K..128K``).
    """
    cur = [max(0, int(s)) for s in cur_sizes]
    tgt = [max(1, int(b)) for b in target_budgets]
    n = len(cur)
    if n == 0 or len(tgt) != n:
        return list(tgt)
    total_cap = sum(tgt)
    if sum(cur) <= total_cap:
        return list(cur)

    eff_min = min(max(1, int(min_slots)), max(1, total_cap // n))
    lo = [min(c, tgt[i], eff_min) for i, c in enumerate(cur)]
    hi = list(cur)
    if sum(lo) >= total_cap:
        return lo

    w = [float(b) for b in tgt]
    w_sum = max(sum(w), 1e-12)
    floats = [wi * (float(total_cap) / w_sum) for wi in w]
    for _ in range(32):
        clipped = [min(float(hi[i]), max(float(lo[i]), floats[i])) for i in range(n)]
        diff = float(total_cap) - sum(clipped)
        if abs(diff) < 1e-9:
            floats = clipped
            break
        free = [
            (clipped[i] > float(lo[i]) + 1e-9) if diff < 0.0 else (clipped[i] < float(hi[i]) - 1e-9)
            for i in range(n)
        ]
        if not any(free):
            floats = clipped
            break
        fw = [w[i] if free[i] else 0.0 for i in range(n)]
        fw_sum = max(sum(fw), 1e-12)
        floats = [clipped[i] + diff * (fw[i] / fw_sum) for i in range(n)]

    floats = [min(float(hi[i]), max(float(lo[i]), floats[i])) for i in range(n)]
    ints = [min(hi[i], max(lo[i], int(math.floor(floats[i])))) for i in range(n)]
    rem = int(total_cap - sum(ints))
    if rem > 0:
        for idx in sorted(range(n), key=lambda i: -(floats[i] - ints[i])):
            while rem > 0 and ints[idx] < hi[idx]:
                ints[idx] += 1
                rem -= 1
            if rem == 0:
                break
    elif rem < 0:
        for idx in sorted(range(n), key=lambda i: (floats[i] - ints[i])):
            while rem < 0 and ints[idx] > lo[idx]:
                ints[idx] -= 1
                rem += 1
            if rem == 0:
                break
    assert sum(ints) == total_cap
    return ints


def inkling2_global_kv_bytes_per_token(
    *,
    n_global_visits: int = 8,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
    dtype_bytes: int = 2,
) -> int:
    """Exact physical bytes/token across the ``8`` global full-attention passes."""
    return bytes_per_token_kv(
        n_layers=n_global_visits,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        quantize_bits=quantize_bits,
        quantize_group_size=quantize_group_size,
        dtype_bytes=dtype_bytes,
    )


def inkling2_max_global_slots_for_mib(
    max_kv_mib: float = 128.0,
    *,
    n_global_visits: int = 8,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
    align: int = 16,
) -> int:
    """Largest aligned per-global-visit slot count whose exact footprint is ``<= max_kv_mib`` MiB."""
    return max_slots_for_kv_mib(
        max_kv_mib,
        n_layers=n_global_visits,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        quantize_bits=quantize_bits,
        quantize_group_size=quantize_group_size,
        align=align,
    )


# ---------------------------------------------------------------------------
# Lazy-MLX Runtime: Sliding Global Truncate Baseline, Patched Attention & Engine
# ---------------------------------------------------------------------------


class SlidingGlobalTruncateCache:
    """Bounded 16-bit sink+tail sliding baseline strictly for the ``8`` global passes."""

    def __init__(self, max_size: int, keep: int = 4) -> None:
        self.max_size = int(max_size)
        self.keep = int(keep)
        self.use_so4_rotor = False
        self.keys: Any = None
        self.values: Any = None
        self.kept_positions: Any = None
        self.offset: int = 0
        self._len: int = 0

    def size(self) -> int:
        return self._len

    def empty(self) -> bool:
        return self.keys is None or self._len == 0

    @property
    def nbytes(self) -> int:
        if self.keys is None or self._len == 0:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    def active_kv(self) -> tuple[Any, Any]:
        return self.keys[..., : self._len, :], self.values[..., : self._len, :]

    def active_positions(self) -> Any:
        return self.kept_positions[:, : self._len]

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        import mlx.core as mx

        bsz, n_kv_heads, num_steps, _ = keys.shape
        prev_off = self.offset
        new_pos = mx.broadcast_to(
            mx.arange(prev_off, prev_off + num_steps, dtype=mx.int32)[None, :],
            (n_kv_heads, num_steps),
        )
        if self.keys is None or self._len == 0:
            self.keys = keys
            self.values = values
            self.kept_positions = new_pos
        else:
            cur_k, cur_v = self.active_kv()
            cur_p = self.active_positions()
            self.keys = mx.concatenate([cur_k, keys], axis=2)
            self.values = mx.concatenate([cur_v, values], axis=2)
            self.kept_positions = mx.concatenate([cur_p, new_pos], axis=1)
        self._len = int(self.keys.shape[2])
        self.offset = prev_off + num_steps
        return self.keys, self.values

    def truncate_to_budget(self) -> None:
        import mlx.core as mx

        if self._len <= self.max_size or self.keys is None:
            return
        k_s = min(self.keep, self.max_size // 4)
        tail = self.max_size - k_s
        cur_k, cur_v = self.active_kv()
        cur_p = self.active_positions()
        if k_s > 0:
            self.keys = mx.concatenate([cur_k[..., :k_s, :], cur_k[..., -tail:, :]], axis=2)
            self.values = mx.concatenate([cur_v[..., :k_s, :], cur_v[..., -tail:, :]], axis=2)
            self.kept_positions = mx.concatenate([cur_p[:, :k_s], cur_p[:, -tail:]], axis=1)
        else:
            self.keys = cur_k[..., -tail:, :]
            self.values = cur_v[..., -tail:, :]
            self.kept_positions = cur_p[:, -tail:]
        self._len = int(self.keys.shape[2])


def make_inkling2_gtkv_cache(
    model: Any,
    *,
    policy: Inkling2KVPolicy = "GTKV_4Bit_SO4_LoopWorkbench",
    max_kv_mib: float = 128.0,
    max_global_slots: int | None = None,
    group_size: int = 64,
    bits: int = 4,
    config: MLXGTKVConfig | None = None,
) -> tuple[list[Any], list[GlobalVisitSpec], dict[str, Any]]:
    """Create hybrid ``48``-visit cache: ``40`` untouched local caches + ``8`` policy global caches."""
    from mlx_gtkv.cache import MLXQuantizedRollingKVCache, MLXRollingKVCache
    from mlx_vlm.models.cache import ArraysCache, AttentionSinkKVCache, CacheList

    lm = model.language_model if hasattr(model, "language_model") else model
    text_cfg = lm.config
    global_visits = discover_inkling2_global_visits(text_cfg)
    n_global = len(global_visits)
    n_kv = int(text_cfg.num_key_value_heads)
    head_dim = int(text_cfg.head_dim)

    if policy == "Uncompressed_Global_BF16_KV":
        caches = lm.make_cache()
        meta = {
            "policy": policy,
            "n_visits": len(caches),
            "n_local_visits": len(caches) - n_global,
            "n_global_visits": n_global,
            "global_visit_indices": [gv.visit_idx for gv in global_visits],
            "global_budgets": None,
            "max_kv_mib": None,
        }
        return caches, global_visits, meta

    is_quant = policy in ("GTKV_4Bit_NoRotor", "GTKV_4Bit_SO4_Uniform", "GTKV_4Bit_SO4_LoopWorkbench")
    use_so4 = policy in ("GTKV_4Bit_SO4_Uniform", "GTKV_4Bit_SO4_LoopWorkbench", "GTKV_16Bit_SO4_Parity")
    use_workbench = policy == "GTKV_4Bit_SO4_LoopWorkbench"

    if max_global_slots is not None:
        avg_slots = int(max_global_slots)
    else:
        avg_slots = inkling2_max_global_slots_for_mib(
            max_kv_mib,
            n_global_visits=n_global,
            n_kv_heads=n_kv,
            head_dim=head_dim,
            quantize_bits=(int(bits) if is_quant else None),
            quantize_group_size=int(group_size),
            align=16,
        )

    cfg = config or MLXGTKVConfig(
        max_kv_size=avg_slots,
        quantize_bits=(int(bits) if is_quant else None),
        quantize_group_size=int(group_size),
        use_so4_rotor=use_so4,
        uniform_layers=(not use_workbench),
    )

    # Precompute target per-global-visit slot caps (at huge available_seq_len so relative ratios are locked)
    target_budgets = compute_inkling2_global_budgets(
        global_visits,
        available_seq_len=max(avg_slots * 4, 131072),
        target_avg_budget=avg_slots,
        config=cfg,
        uniform=(not use_workbench),
    )
    global_by_visit = {gv.visit_idx: (gv, target_budgets[i]) for i, gv in enumerate(global_visits)}

    caches: list[Any] = []
    for visit, phys_idx in enumerate(lm.model.layer_indices):
        layer = lm.model.layers[phys_idx]
        if layer.is_sliding:
            # 100% untouched native rotating local window + short-conv cache
            kv_sub = AttentionSinkKVCache(text_cfg.sliding_window_size)
        else:
            gv, b_v = global_by_visit[visit]
            if policy == "Sliding_Global_Truncate":
                kv_sub = SlidingGlobalTruncateCache(max_size=avg_slots, keep=int(cfg.k_sink))
            elif is_quant:
                kv_sub = MLXQuantizedRollingKVCache(
                    max_size=b_v,
                    bits=int(bits),
                    group_size=int(group_size),
                    use_so4_rotor=use_so4,
                    gtkv_config=cfg,
                )
            else:
                kv_sub = MLXRollingKVCache(max_size=b_v, gtkv_config=cfg)
                kv_sub.use_so4_rotor = use_so4  # type: ignore[attr-defined]
            kv_sub.global_visit_spec = gv  # type: ignore[attr-defined]
        caches.append(CacheList(kv_sub, ArraysCache(4)))

    bpt = inkling2_global_kv_bytes_per_token(
        n_global_visits=n_global,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        quantize_bits=(int(bits) if is_quant else None),
        quantize_group_size=int(group_size),
    )
    meta = {
        "policy": policy,
        "n_visits": len(caches),
        "n_local_visits": len(caches) - n_global,
        "n_global_visits": n_global,
        "global_visit_indices": [gv.visit_idx for gv in global_visits],
        "global_physical_layers": [gv.physical_layer for gv in global_visits],
        "global_logical_depths": [round(gv.logical_depth_z, 6) for gv in global_visits],
        "avg_global_slots": int(avg_slots),
        "global_budgets": [int(b) for b in target_budgets],
        "bytes_per_token_global": int(bpt),
        "max_global_bytes": int(sum(target_budgets) * (bpt // max(1, n_global))),
        "max_global_mib": round((sum(target_budgets) * (bpt / max(1, n_global))) / (1024.0**2), 3),
        "use_so4_rotor": bool(use_so4),
        "quantize_bits": int(bits) if is_quant else None,
        "group_size": int(group_size),
    }
    return caches, global_visits, meta


def _cache_kv_nbytes(kv_obj: Any) -> int:
    """Exact byte count of a single KV subcache (native AttentionSinkKVCache or GT-KV cache)."""
    if hasattr(kv_obj, "nbytes"):
        return int(kv_obj.nbytes)
    keys = getattr(kv_obj, "keys", None)
    values = getattr(kv_obj, "values", None)
    if keys is None or values is None:
        return 0
    if isinstance(keys, tuple):
        return int(sum(x.nbytes for x in keys) + sum(x.nbytes for x in values))
    return int(keys.nbytes + values.nbytes)


def global_kv_nbytes(cache: Sequence[Any], global_visits: Sequence[GlobalVisitSpec]) -> int:
    """Sum exact physical KV bytes strictly across the ``8`` global full-attention visits."""
    return int(sum(_cache_kv_nbytes(cache[gv.visit_idx][0]) for gv in global_visits))


def local_kv_nbytes(cache: Sequence[Any], global_visits: Sequence[GlobalVisitSpec]) -> int:
    """Sum exact physical KV bytes across the ``40`` local sliding-window visits."""
    g_set = {gv.visit_idx for gv in global_visits}
    return int(sum(_cache_kv_nbytes(c[0]) for i, c in enumerate(cache) if i not in g_set))


def _compute_compacted_banded_mask(
    r: Any,
    rel_proj: Any,
    kept_positions: Any,
    q_offset: int,
    rel_extent: int,
) -> Any:
    """Exact banded relative positional bias ``[B, H_q, LQ, S]`` using true ``kept_positions: (H_kv, S)``.

    For every query position ``q_pos`` and retained key slot ``j`` with original token index
    ``k_pos = kept_positions[h_kv, j]``:
      - ``dist = q_pos - k_pos < 0`` -> ``-1e30`` (causal)
      - ``0 <= dist < rel_extent`` -> ``(r @ rel_proj)[..., dist]``
      - ``dist >= rel_extent`` -> ``0.0`` (long-range global attention)
    """
    import mlx.core as mx

    b, lq, n_q, _ = r.shape
    h_kv, s_len = kept_positions.shape
    g = n_q // h_kv
    dtype = r.dtype

    # rl: [B, H_kv, G, LQ, rel_extent]
    rl = (r @ rel_proj.astype(dtype)).transpose(0, 2, 1, 3).reshape(b, h_kv, g, lq, rel_extent)
    q_pos = mx.arange(lq, dtype=mx.int32) + int(q_offset)  # [LQ]
    # dist: [H_kv, LQ, S]
    dist = q_pos[None, :, None] - kept_positions[:, None, :]
    gidx = mx.broadcast_to(mx.clip(dist, 0, rel_extent - 1)[None, :, None, :, :], (b, h_kv, g, lq, s_len))
    pb = mx.take_along_axis(rl, gidx, axis=-1)
    pb = mx.where((dist >= rel_extent)[None, :, None, :, :], mx.array(0.0, dtype=dtype), pb)
    pb = mx.where((dist < 0)[None, :, None, :, :], mx.array(-1e30, dtype=dtype), pb)
    return pb.reshape(b, n_q, lq, s_len).astype(dtype)


def _compute_inkling2_obs_with_sinks(
    q_obs: Any,
    keys_dense: Any,
    mask_obs: Any,
    sinks_obs: Any,
    *,
    scale: float,
    k_sink: int,
    keep_tail: int,
    pool_kernel: int,
    n_ref_mid: int,
) -> tuple[Any, Any, Any, Any]:
    """Compute exact observation attention statistics including learned sinks & relative bias."""
    import mlx.core as mx
    from mlx_gtkv.kernel import avg_pool_1d_replicate, compute_focus_c_v1_2

    n_q_heads, w_q, head_dim = int(q_obs.shape[0]), int(q_obs.shape[1]), int(q_obs.shape[2])
    h_kv, k_cur = int(keys_dense.shape[1]), int(keys_dense.shape[2])
    g = n_q_heads // h_kv
    mid_end = k_cur - int(keep_tail)

    q_g = q_obs.reshape(h_kv, g, w_q, head_dim).astype(mx.float32)
    k_t = keys_dense[0].astype(mx.float32).swapaxes(-1, -2)[:, None, :, :]
    logits = mx.matmul(q_g, k_t) * float(scale)
    if mask_obs is not None:
        logits = logits + mask_obs[0].reshape(h_kv, g, w_q, k_cur).astype(mx.float32)
    if sinks_obs is not None:
        s_log = sinks_obs[0].reshape(h_kv, g, w_q, 1).astype(mx.float32)
        logits_aug = mx.concatenate([logits, s_log], axis=-1)
        probs = mx.softmax(logits_aug, axis=-1)[..., :-1]
    else:
        probs = mx.softmax(logits, axis=-1)

    probs_mid = probs[:, :, :, k_sink:mid_end]
    # Denominator over causal-valid queries for each middle slot
    if mask_obs is not None:
        valid = (mask_obs[0, 0, :, k_sink:mid_end] > -1e20).astype(mx.float32)
        denom = mx.maximum(valid.sum(axis=0), 1.0)
    else:
        denom = mx.full((mid_end - k_sink,), float(max(1, w_q)), dtype=mx.float32)
    obs_mean_qh = probs_mid.sum(axis=2) / denom[None, None, :]
    snap_raw = obs_mean_qh.mean(axis=1)
    snap_pooled = avg_pool_1d_replicate(snap_raw, pool_kernel)
    gqa_max = obs_mean_qh.max(axis=1)
    gqa_disp = (gqa_max - snap_raw) / mx.maximum(snap_raw, 1e-8)
    gqa_max_pooled = avg_pool_1d_replicate(gqa_max, pool_kernel)
    gqa_disp_pooled = avg_pool_1d_replicate(gqa_disp, pool_kernel)
    focus_c = compute_focus_c_v1_2(snap_raw, gqa_max_pooled, n_ref_mid=n_ref_mid)
    return snap_pooled, gqa_max_pooled, gqa_disp_pooled, focus_c


def patch_inkling2_gtkv_attention(model: Any) -> Any:
    """Reversibly patch ``Inkling-2-Mini`` ``Attention.__call__`` for ``8``-global-pass ``SO(4)`` ``GT-KV``.

    Guarantees:
      - Zero overhead passthrough on all ``40`` sliding-window visits and on standard ``AttentionSinkKVCache``.
      - Exact ``SO(4)`` ``R_128 = I_2 (x) R_64`` applied to ``q, k, v`` and exact ``R_128^T`` applied
        to attended output BEFORE ``sigmoid(gate_proj(x))`` and ``o_proj``.
      - Query-dependent learned attention sinks ``sink_proj(x)`` preserved 100% untouched in softmax.
      - Fused 4-bit ``quantized_scaled_dot_product_attention(..., sinks=sinks)`` during decode (``L <= 32``).
    """
    import inspect
    import mlx.core as mx
    from mlx_gtkv.cache import MLXQuantizedRollingKVCache, MLXRollingKVCache
    from mlx_gtkv.rotor import apply_so4_inverse, apply_so4_rotor, measure_so4_smoothing_stats
    from mlx_vlm.models.base import kv_sequence_length, quantized_scaled_dot_product_attention
    from mlx_vlm.models.inkling.language import banded_additive_mask
    from mlx_vlm.models.inkling2.language import Attention

    _qsdpa_supports_sinks = "sinks" in inspect.signature(quantized_scaled_dot_product_attention).parameters

    if not getattr(Attention, "_mlx_gtkv_inkling2_hooked", False):
        orig_call = Attention.__call__

        def _gtkv_attention_call(
            self: Any,
            x: mx.array,
            key_input: Any = None,
            value_input: Any = None,
            cache: Any = None,
            conv_mask: Any = None,
        ) -> mx.array:
            kv, conv = cache if cache is not None else (None, None)
            if (
                kv is None
                or self.is_sliding
                or not isinstance(kv, (MLXQuantizedRollingKVCache, MLXRollingKVCache, SlidingGlobalTruncateCache))
            ):
                res = orig_call(self, x, key_input=key_input, value_input=value_input, cache=cache, conv_mask=conv_mask)
                if kv is not None and not self.is_sliding and x.shape[1] > 1 and int(kv.size()) >= 8192:
                    # Flush one global visit's banded attention mask before next global visit allocates its own
                    mx.eval(res)
                return res

            b, length, _ = x.shape
            cfg = self.config
            key_input = x if key_input is None else key_input
            value_input = x if value_input is None else value_input
            k = self._project(self.k_proj, key_input)
            v = self._project(self.v_proj, value_input)
            k = self.k_sconv(k, key_input, conv, conv_mask)
            v = self.v_sconv(v, value_input, conv, conv_mask)
            q, k, v, r = self._prepare_heads(x, k, v)

            if not self.is_sliding and cfg.log_scaling_n_floor is not None:
                offset = kv.offset
                positions = mx.arange(length) + mx.array(offset)[..., None] + 1
                tau = 1 + cfg.log_scaling_alpha * mx.log(mx.maximum(positions / cfg.log_scaling_n_floor, 1))
                q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)

            q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))

            # Optional smoothing telemetry hook (post-k_sconv / post-l2_clip real global K, V)
            stats_sink = getattr(kv, "_capture_smoothing_sink", None)
            if stats_sink is not None and length >= 16:
                g_stat = int(getattr(kv, "group_size", 64))
                stats_sink.append(
                    {
                        "visit_idx": getattr(getattr(kv, "global_visit_spec", None), "visit_idx", -1),
                        "physical_layer": getattr(getattr(kv, "global_visit_spec", None), "physical_layer", -1),
                        "pass_idx": getattr(getattr(kv, "global_visit_spec", None), "pass_idx", -1),
                        "k_stats": measure_so4_smoothing_stats(k, group_size=g_stat, bits=4),
                        "v_stats": measure_so4_smoothing_stats(v, group_size=g_stat, bits=4),
                    }
                )

            use_so4 = bool(getattr(kv, "use_so4_rotor", False))
            g_size = int(getattr(kv, "group_size", 64))
            q_offset_before = int(kv.offset)

            if use_so4:
                q_eff = apply_so4_rotor(q, group_size=g_size)
                if isinstance(kv, MLXQuantizedRollingKVCache):
                    # MLXQuantizedRollingKVCache.update_and_fetch rotates k, v internally when use_so4_rotor=True
                    k_state, v_state = kv.update_and_fetch(k, v)
                else:
                    k_rot = apply_so4_rotor(k, group_size=g_size)
                    v_rot = apply_so4_rotor(v, group_size=g_size)
                    k_state, v_state = kv.update_and_fetch(k_rot, v_rot)
            else:
                q_eff = q
                k_state, v_state = kv.update_and_fetch(k, v)

            size = kv_sequence_length(k_state)
            packed = not isinstance(k_state, mx.array)
            is_compacted = int(kv.size()) < int(kv.offset)

            if not is_compacted:
                shape_ref = mx.broadcast_to(q_eff[:1, :1, :1, :1], (1, 1, size, 1)) if packed else k_state
                mask = banded_additive_mask(
                    r,
                    self.rel_proj.astype(x.dtype),
                    size - length,
                    size,
                    self.sliding,
                    self.rel_extent,
                    shape_ref=shape_ref,
                )
            else:
                mask = _compute_compacted_banded_mask(
                    r,
                    self.rel_proj.astype(x.dtype),
                    kv.active_positions(),
                    q_offset=q_offset_before,
                    rel_extent=self.rel_extent,
                )

            # Query-dependent learned attention sinks: 100% UNTOUCHED!
            sinks = self.sink_proj(x)
            if self.sharding_group is not None:
                sinks = sinks[..., self.head_start : self.head_start + self.n_heads]
            sinks = sinks.transpose(0, 2, 1)[..., None]

            k_deq_cache = None
            if packed:
                if length <= 32 and _qsdpa_supports_sinks:
                    # Fused native Metal 4-bit quantized SDPA with learned sinks in softmax denominator!
                    out = quantized_scaled_dot_product_attention(
                        q_eff,
                        k_state,
                        v_state,
                        scale=self.head_dim**-0.5,
                        mask=mask,
                        group_size=int(kv.group_size),
                        bits=int(kv.bits),
                        sinks=sinks,
                    )
                else:
                    # Prefill or mlx-vlm builds whose quantized_scaled_dot_product_attention lacks `sinks=`:
                    # dequantize ONE global visit at a time (~15 MB) into exact sink-augmented FlashAttention.
                    k_deq_cache = mx.dequantize(
                        *k_state, group_size=int(kv.group_size), bits=int(kv.bits), dtype=q_eff.dtype
                    )
                    v_deq = mx.dequantize(
                        *v_state, group_size=int(kv.group_size), bits=int(kv.bits), dtype=q_eff.dtype
                    )
                    mask_full = mx.concatenate([mask, sinks], axis=-1)
                    z_kv = mx.zeros((b, self.n_kv, 1, self.head_dim), k_deq_cache.dtype)
                    out = mx.fast.scaled_dot_product_attention(
                        q_eff,
                        mx.concatenate([k_deq_cache, z_kv], axis=2),
                        mx.concatenate([v_deq, z_kv], axis=2),
                        scale=self.head_dim**-0.5,
                        mask=mask_full,
                    )
            else:
                k_deq_cache = k_state
                mask_full = mx.concatenate([mask, sinks], axis=-1)
                z_kv = mx.zeros((b, self.n_kv, 1, self.head_dim), k_state.dtype)
                out = mx.fast.scaled_dot_product_attention(
                    q_eff,
                    mx.concatenate([k_state, z_kv], axis=2),
                    mx.concatenate([v_state, z_kv], axis=2),
                    scale=self.head_dim**-0.5,
                    mask=mask_full,
                )

            # Optional observation capture for focal/query-turn compaction
            obs_req = getattr(kv, "_obs_capture_req", None)
            if obs_req is not None and size > int(obs_req["k_sink"]) + int(obs_req["keep_tail"]) + 2:
                w_obs = min(int(obs_req["w_obs"]), length)
                q_obs = q_eff[0, :, length - w_obs :, :]
                mask_obs = mask[:, :, length - w_obs :, :]
                sinks_obs = sinks[:, :, length - w_obs :, :]
                if k_deq_cache is None and packed:
                    k_deq_cache = mx.dequantize(
                        *k_state, group_size=int(kv.group_size), bits=int(kv.bits), dtype=q_eff.dtype
                    )
                kv._obs_capture_out = _compute_inkling2_obs_with_sinks(
                    q_obs,
                    k_deq_cache,
                    mask_obs,
                    sinks_obs,
                    scale=self.head_dim**-0.5,
                    k_sink=int(obs_req["k_sink"]),
                    keep_tail=int(obs_req["keep_tail"]),
                    pool_kernel=int(obs_req["pool_kernel"]),
                    n_ref_mid=int(obs_req["n_ref_mid"]),
                )

            # Apply exact inverse SO(4) rotor R_128^T BEFORE attention output gate & o_proj!
            if use_so4:
                out = apply_so4_inverse(out, group_size=g_size)

            out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
            out = (
                out.astype(mx.float32)
                * mx.sigmoid(self._project(self.gate_proj, x).astype(mx.float32))
            ).astype(x.dtype)
            res = self._gather_features(self._project(self.o_proj, self._gather_features(out)))
            if length > 1 and size >= 8192:
                # Flush temporary mask & dequantized K/V before next global visit runs
                mx.eval(res)
            return res

        Attention._mlx_gtkv_orig_call = orig_call
        Attention.__call__ = _gtkv_attention_call
        Attention._mlx_gtkv_inkling2_hooked = True

    model._mlx_gtkv_inkling2_patched = True
    return model


def unpatch_inkling2_gtkv_attention(model: Any) -> Any:
    """Restore unmodified ``Attention.__call__``."""
    from mlx_vlm.models.inkling2.language import Attention

    if getattr(Attention, "_mlx_gtkv_inkling2_hooked", False):
        Attention.__call__ = Attention._mlx_gtkv_orig_call
        Attention._mlx_gtkv_inkling2_hooked = False
    model._mlx_gtkv_inkling2_patched = False
    return model


def _effective_sink_tail(
    k_sink: int,
    keep_tail: int,
    target_budgets: Sequence[int] | None,
    *,
    cur_min_len: int | None = None,
) -> tuple[int, int, int]:
    """Compute consistent ``(k_sink_eff, tail_eff, min_slots)`` shared across observation capture, compaction, and decode."""
    min_tgt = min(int(b) for b in target_budgets) if target_budgets else max(int(k_sink) + int(keep_tail) + 2, 8)
    k_sink_eff = min(int(k_sink), max(1, min_tgt - 2))
    tail_cap = max(1, min_tgt - k_sink_eff - 1)
    if cur_min_len is not None and cur_min_len > 0:
        tail_cap = min(tail_cap, max(1, int(cur_min_len) - k_sink_eff - 1))
    tail_eff = min(int(keep_tail), tail_cap)
    min_slots = min(min_tgt, k_sink_eff + tail_eff + 1)
    return k_sink_eff, tail_eff, min_slots


def compact_inkling2_global_caches(
    cache: Sequence[Any],
    global_visits: Sequence[GlobalVisitSpec],
    *,
    target_budgets: Sequence[int],
    config: MLXGTKVConfig,
    is_query_turn: bool = False,
    keep_tail: int = 64,
    dynamic_waterfill: bool = True,
) -> dict[str, Any]:
    """Run locked 8-weight Grassmann-Torque + Rank-2 Schur compaction strictly on the ``8`` global passes."""
    import mlx.core as mx
    from mlx_gtkv.kernel import compute_gt_kv_scores_per_layer, select_topk_keep_indices

    g_kvs = [cache[gv.visit_idx][0] for gv in global_visits]
    if isinstance(g_kvs[0], SlidingGlobalTruncateCache):
        for kv in g_kvs:
            kv.truncate_to_budget()
        return {"compacted": True, "mode": "sliding_truncate", "sizes": [kv.size() for kv in g_kvs]}

    cur_sizes = [kv.size() for kv in g_kvs]
    cur_min = min(cur_sizes) if cur_sizes else None
    k_sink_eff, tail_eff, min_slots = _effective_sink_tail(
        int(config.k_sink), int(keep_tail), target_budgets, cur_min_len=cur_min
    )
    eff_budgets = (
        waterfill_active_global_budgets(
            cur_sizes,
            target_budgets,
            min_slots=min_slots,
        )
        if dynamic_waterfill
        else [int(b) for b in target_budgets]
    )
    needs_compact = any(sz > int(b) for sz, b in zip(cur_sizes, eff_budgets))
    if not needs_compact:
        return {"compacted": False, "sizes": cur_sizes, "effective_budgets": eff_budgets}

    is_quant = hasattr(g_kvs[0], "bits")
    q_bits = int(g_kvs[0].bits) if is_quant else None
    q_gs = int(getattr(g_kvs[0], "group_size", 64))

    # Query-blind diffuse lock (v1.3 Upgrade C): during document prefix ingestion, lock psi=0
    # so Rank-2 Schur value leverage protects unique needles/facts across 16K-128K cleanly!
    obs_list = [getattr(kv, "_obs_capture_out", None) for kv in g_kvs]
    has_obs = is_query_turn and all(o is not None for o in obs_list)
    if has_obs:
        gmax_list = [o[1] for o in obs_list]
        gdisp_list = [o[2] for o in obs_list]
        fc_vals = [float(o[3].mean().item()) for o in obs_list]
        # Mid-network global visits (logical depth z in [0.35, 0.65]) drive coord_focus_psi
        mid_fc = [fc_vals[i] for i, gv in enumerate(global_visits) if 0.30 <= gv.logical_depth_z <= 0.70]
        coord_focus_psi = float(np.mean(mid_fc)) if mid_fc else float(np.mean(fc_vals))
    else:
        gmax_list = None
        gdisp_list = None
        coord_focus_psi = 0.0

    k_layers = [kv.active_kv()[0] for kv in g_kvs]
    v_layers = [kv.active_kv()[1] for kv in g_kvs]

    scores_per_layer = compute_gt_kv_scores_per_layer(
        k_layers,
        v_layers,
        gmax_list,
        gdisp_list,
        coord_focus_psi,
        k_sink=k_sink_eff,
        keep_tail=tail_eff,
        config=config,
        quant_bits=q_bits,
        quant_group_size=q_gs,
    )

    for kv, b_target, sc in zip(g_kvs, eff_budgets, scores_per_layer):
        k_cur = kv.size()
        if k_cur <= int(b_target):
            continue
        keep_idx = select_topk_keep_indices(
            sc,
            k_cur=k_cur,
            budget=int(b_target),
            k_sink=k_sink_eff,
            keep_tail=tail_eff,
        )
        kv.compact(keep_idx)
        kv._obs_capture_out = None

    mx.eval(*[kv.active_kv() for kv in g_kvs], *[kv.active_positions() for kv in g_kvs])
    return {
        "compacted": True,
        "coord_focus_psi": round(coord_focus_psi, 6),
        "sizes": [kv.size() for kv in g_kvs],
        "effective_budgets": eff_budgets,
        "global_kv_nbytes": global_kv_nbytes(cache, global_visits),
    }


def _assign_step_alloc_caps(
    g_kvs: Sequence[Any],
    target_budgets: Sequence[int],
    *,
    incoming_tokens: int,
    min_slots: int,
    max_step_slack: int = 64,
) -> list[int]:
    """Assign per-pass ``_alloc_cap`` for steady-state global KV budget enforcement.

    When well below the global cap, grants up to ``max_step_slack`` (64) slots of amortized
    decode pre-allocation headroom per pass so throughput is preserved; near the cap boundary,
    slack shrinks cleanly to 0 so steady-state post-compaction K/V buffers never overshoot
    ``sum(target_budgets)`` (note: multi-token prefill temporarily holds up to ``chunk_size``
    incoming tokens before chunk-end compaction).
    """
    cur_sizes = [int(kv.size()) for kv in g_kvs]
    next_sizes = [sz + max(0, int(incoming_tokens)) for sz in cur_sizes]
    eff_cap = waterfill_active_global_budgets(next_sizes, target_budgets, min_slots=min_slots)
    n_g = max(1, len(g_kvs))
    total_cap = sum(int(b) for b in target_budgets)
    rem_slack = max(0, total_cap - sum(int(b) for b in eff_cap))
    per_pass_slack = min(int(max_step_slack), rem_slack // n_g)
    for kv, b_lim in zip(g_kvs, eff_cap):
        kv._alloc_cap = int(b_lim) + int(per_pass_slack)
    return eff_cap


def prefill_inkling2_chunked(
    model: Any,
    input_ids: Any,
    cache: list[Any],
    global_visits: Sequence[GlobalVisitSpec],
    *,
    policy: Inkling2KVPolicy,
    target_budgets: Sequence[int] | None = None,
    config: MLXGTKVConfig | None = None,
    chunk_size: int = 256,
    keep_tail: int = 64,
    is_query_turn: bool = False,
    capture_smoothing_stats: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Prefill ``input_ids`` ``[1, L]`` in bounded-RAM chunks with surgical global KV compaction."""
    import mlx.core as mx
    from mlx_gtkv._compat import clear_metal_memory

    patch_inkling2_gtkv_attention(model)
    lm = model.language_model if hasattr(model, "language_model") else model
    cfg = config or MLXGTKVConfig()
    seq_len = int(input_ids.shape[1])
    g_kvs = [cache[gv.visit_idx][0] for gv in global_visits]

    smoothing_sink: list[dict[str, Any]] = []
    if capture_smoothing_stats:
        for kv in g_kvs:
            kv._capture_smoothing_sink = smoothing_sink

    n_compactions = 0
    t0 = time.perf_counter()
    last_logits = None

    try:
        for start in range(0, seq_len, int(chunk_size)):
            end = min(seq_len, start + int(chunk_size))
            chunk = input_ids[:, start:end]
            is_last = end == seq_len

            if (
                policy != "Uncompressed_Global_BF16_KV"
                and policy != "Sliding_Global_Truncate"
                and is_query_turn
                and is_last
                and target_budgets is not None
            ):
                post_chunk_min = min(int(kv.size()) + int(chunk.shape[1]) for kv in g_kvs)
                k_sink_obs, tail_obs, _ = _effective_sink_tail(
                    int(cfg.k_sink), int(keep_tail), target_budgets, cur_min_len=post_chunk_min
                )
                for kv in g_kvs:
                    kv._obs_capture_req = {
                        "w_obs": int(cfg.w_obs),
                        "k_sink": int(k_sink_obs),
                        "keep_tail": int(tail_obs),
                        "pool_kernel": int(cfg.pool_kernel),
                        "n_ref_mid": int(cfg.n_ref_mid),
                    }
            else:
                for kv in g_kvs:
                    kv._obs_capture_req = None

            if policy != "Uncompressed_Global_BF16_KV" and target_budgets is not None:
                post_chunk_min_pf = min(int(kv.size()) + int(chunk.shape[1]) for kv in g_kvs)
                _, _, min_slots_pf = _effective_sink_tail(
                    int(cfg.k_sink), int(keep_tail), target_budgets, cur_min_len=post_chunk_min_pf
                )
                _assign_step_alloc_caps(
                    g_kvs,
                    target_budgets,
                    incoming_tokens=int(chunk.shape[1]),
                    min_slots=min_slots_pf,
                )

            out = lm(chunk, cache=cache, skip_logits=(not is_last))
            if is_last:
                last_logits = out.logits
                mx.eval(last_logits)
            else:
                # Materialize caches cleanly per chunk to keep graph & scratch tiny
                eval_targets = []
                for c in cache:
                    kv_sub, conv_sub = c[0], c[1]
                    if hasattr(kv_sub, "active_kv") and not kv_sub.empty():
                        eval_targets.append(kv_sub.active_kv())
                    elif getattr(kv_sub, "keys", None) is not None:
                        eval_targets.append(kv_sub.keys)
                        eval_targets.append(kv_sub.values)
                    if hasattr(conv_sub, "state"):
                        eval_targets.append(conv_sub.state)
                mx.eval(eval_targets)

            if policy != "Uncompressed_Global_BF16_KV" and target_budgets is not None:
                res = compact_inkling2_global_caches(
                    cache,
                    global_visits,
                    target_budgets=target_budgets,
                    config=cfg,
                    is_query_turn=(is_query_turn and is_last),
                    keep_tail=keep_tail,
                )
                if res.get("compacted"):
                    n_compactions += 1
                # If a pre-existing cache was reused with a smaller budget, trim excess allocated padding
                total_slot_cap_pf = sum(int(b) for b in target_budgets)
                alloc_total_pf = sum(
                    int(kv.keys[0].shape[2])
                    if (getattr(kv, "keys", None) is not None and not isinstance(kv.keys, mx.array))
                    else (int(kv.keys.shape[2]) if getattr(kv, "keys", None) is not None else int(kv.size()))
                    for kv in g_kvs
                )
                if total_slot_cap_pf > 0 and alloc_total_pf > total_slot_cap_pf:
                    for kv in g_kvs:
                        if hasattr(kv, "trim_to_active"):
                            kv.trim_to_active()
                    mx.eval(*[kv.active_kv() for kv in g_kvs])

            # Clear temporary smoothing sink after first chunk so we don't duplicate
            if capture_smoothing_stats and smoothing_sink:
                for kv in g_kvs:
                    kv._capture_smoothing_sink = None
            if (start // int(chunk_size)) % 4 == 3:
                clear_metal_memory()
    finally:
        for kv in g_kvs:
            kv._capture_smoothing_sink = None
            kv._obs_capture_req = None
            if hasattr(kv, "_alloc_cap"):
                kv._alloc_cap = None

    elapsed = max(time.perf_counter() - t0, 1e-6)
    return last_logits, {
        "prefill_tokens": seq_len,
        "prefill_s": round(elapsed, 4),
        "prefill_tok_s": round(seq_len / elapsed, 2),
        "n_compactions": int(n_compactions),
        "global_kv_bytes": global_kv_nbytes(cache, global_visits),
        "global_kv_mib": round(global_kv_nbytes(cache, global_visits) / (1024.0**2), 3),
        "local_kv_bytes": local_kv_nbytes(cache, global_visits),
        "local_kv_mib": round(local_kv_nbytes(cache, global_visits) / (1024.0**2), 3),
        "global_sizes": [int(cache[gv.visit_idx][0].size()) for gv in global_visits],
        "smoothing_stats": smoothing_sink,
    }


def generate_inkling2_greedy(
    model: Any,
    input_ids: Any,
    cache: list[Any],
    global_visits: Sequence[GlobalVisitSpec],
    *,
    policy: Inkling2KVPolicy,
    target_budgets: Sequence[int] | None = None,
    config: MLXGTKVConfig | None = None,
    max_tokens: int = 64,
    eos_token_id: int | None = 200006,
    chunk_size: int = 256,
    keep_tail: int = 64,
    decode_compact_headroom: int = 64,
) -> tuple[list[int], dict[str, Any]]:
    """Greedy ``temperature=0.0`` prefill + decode loop for ``Inkling-2-Mini`` with ``GT-KV``.

    Enforces ``target_budgets`` during both chunked prefill and token-by-token decode (evicting
    with a bounded hysteresis headroom when any global pass exceeds its active budget so decode
    never drifts past the configured KV cap) and reports live post-decode KV sizes/bytes.
    """
    import mlx.core as mx

    cfg = config or MLXGTKVConfig()
    lm = model.language_model if hasattr(model, "language_model") else model
    logits, pf_info = prefill_inkling2_chunked(
        model,
        input_ids,
        cache,
        global_visits,
        policy=policy,
        target_budgets=target_budgets,
        config=cfg,
        chunk_size=chunk_size,
        keep_tail=keep_tail,
        is_query_turn=True,
    )
    tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    generated: list[int] = []
    if eos_token_id is not None and tok == int(eos_token_id):
        return generated, {
            **pf_info,
            "decode_tokens": 0,
            "decode_s": 0.0,
            "decode_tok_s": 0.0,
            "decode_compactions": 0,
        }
    generated.append(tok)

    g_kvs = [cache[gv.visit_idx][0] for gv in global_visits]
    enforce_decode_cap = policy != "Uncompressed_Global_BF16_KV" and target_budgets is not None
    _, tail_eff, min_slots = _effective_sink_tail(int(cfg.k_sink), int(keep_tail), target_budgets)
    total_slot_cap = sum(int(b) for b in target_budgets) if target_budgets is not None else 0
    decode_compactions = 0

    def _sync_alloc_caps_and_trim(*, incoming_tokens: int) -> None:
        if target_budgets is None:
            return
        _assign_step_alloc_caps(
            g_kvs,
            target_budgets,
            incoming_tokens=incoming_tokens,
            min_slots=min_slots,
        )
        alloc_total = sum(
            int(kv.keys[0].shape[2])
            if (getattr(kv, "keys", None) is not None and not isinstance(kv.keys, mx.array))
            else (int(kv.keys.shape[2]) if getattr(kv, "keys", None) is not None else int(kv.size()))
            for kv in g_kvs
        )
        if total_slot_cap > 0 and alloc_total > total_slot_cap:
            for kv in g_kvs:
                if hasattr(kv, "trim_to_active"):
                    kv.trim_to_active()
            mx.eval(*[kv.active_kv() for kv in g_kvs])

    def _enforce_decode_budget(*, reserve_for_next_append: bool) -> None:
        nonlocal decode_compactions
        if not enforce_decode_cap or target_budgets is None:
            return
        cur_sizes = [int(kv.size()) for kv in g_kvs]
        next_sizes = [sz + (1 if reserve_for_next_append else 0) for sz in cur_sizes]
        eff_cap = waterfill_active_global_budgets(next_sizes, target_budgets, min_slots=min_slots)
        if any(nsz > int(b_lim) for nsz, b_lim in zip(next_sizes, eff_cap)):
            hr = max(1 if reserve_for_next_append else 0, int(decode_compact_headroom))
            compact_targets = []
            for sz, nsz, b_lim in zip(cur_sizes, next_sizes, eff_cap):
                b_i = int(b_lim)
                if nsz > b_i:
                    floor_i = min(b_i - (1 if reserve_for_next_append and b_i > 1 else 0), min_slots)
                    drop = min(hr, max(1 if reserve_for_next_append else 0, b_i - floor_i))
                    compact_targets.append(max(1, b_i - drop))
                else:
                    compact_targets.append(b_i)
            res = compact_inkling2_global_caches(
                cache,
                global_visits,
                target_budgets=compact_targets,
                config=cfg,
                is_query_turn=False,
                keep_tail=tail_eff,
                dynamic_waterfill=False,
            )
            if res.get("compacted"):
                decode_compactions += 1
        _sync_alloc_caps_and_trim(incoming_tokens=(1 if reserve_for_next_append else 0))

    t0 = time.perf_counter()
    try:
        for _ in range(max(0, int(max_tokens) - 1)):
            _enforce_decode_budget(reserve_for_next_append=True)
            step_in = mx.array([[tok]], dtype=mx.int32)
            out = lm(step_in, cache=cache)
            tok = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
            _enforce_decode_budget(reserve_for_next_append=False)

            if eos_token_id is not None and tok == int(eos_token_id):
                break
            generated.append(tok)
    finally:
        for kv in g_kvs:
            if hasattr(kv, "_alloc_cap"):
                kv._alloc_cap = None
    elapsed = max(time.perf_counter() - t0, 1e-6)
    n_dec = max(0, len(generated) - 1)
    post_global_bytes = global_kv_nbytes(cache, global_visits)
    post_local_bytes = local_kv_nbytes(cache, global_visits)
    return generated, {
        **pf_info,
        "prefill_global_kv_mib": pf_info["global_kv_mib"],
        "global_kv_bytes": post_global_bytes,
        "global_kv_mib": round(post_global_bytes / (1024.0**2), 3),
        "local_kv_bytes": post_local_bytes,
        "local_kv_mib": round(post_local_bytes / (1024.0**2), 3),
        "global_sizes": [int(kv.size()) for kv in g_kvs],
        "n_compactions": int(pf_info["n_compactions"]) + int(decode_compactions),
        "decode_compactions": int(decode_compactions),
        "decode_tokens": len(generated),
        "decode_s": round(elapsed, 4),
        "decode_tok_s": round(n_dec / elapsed, 2) if n_dec > 0 else 0.0,
    }

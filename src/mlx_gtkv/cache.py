"""MLX-native rolling bounded KV caches (16-bit & SO(4) 4-bit quantized) adhering to ``mlx-lm``.

Invariants enforced by ``MLXRollingKVCache`` and ``MLXQuantizedRollingKVCache``:
  1. Monotonic true RoPE ``offset``: always equals ``total_tokens_seen`` (never shrunk on eviction).
  2. Exact ``make_mask`` contract:
     - ``N == 1`` (decode): returns ``None`` for 100% native unmasked Metal SDPA (supports
       both uniform and non-uniform per-layer budgets, and fused 4-bit ``quantized_matmul``).
     - ``N > 1`` (chunk prefill): returns ``"causal"`` when empty, or a boolean mask of shape
       ``(N, K_kept + N)`` with all-``True`` prefix columns and lower-triangular trailing block.
  3. Exact ``kept_positions`` ``(H_kv, K_kept)`` ``int32`` tracking of retained original token
     indices for the GUI Token-Retention X-Ray and retention hit-rate telemetry.
  4. Strict physical byte accounting: ``MLXQuantizedRollingKVCache.nbytes`` sums all 6 buffers
     ``(packed_uint32, scales, biases)`` for both keys and values.
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
from mlx.utils import tree_map

from mlx_gtkv._compat import ensure_mlx_lm_compat
from mlx_gtkv.config import MLXGTKVConfig
from mlx_gtkv.rotor import apply_so4_rotor

QuantTuple = tuple[mx.array, mx.array, mx.array]


class MLXRollingKVCache:
    """Rolling bounded 16-bit KV cache with exact RoPE offset, causal mask, and position tracking."""

    decode_step: int = 64

    def __init__(
        self,
        max_size: int,
        *,
        gtkv_config: Optional[MLXGTKVConfig] = None,
    ) -> None:
        self.max_size = int(max_size)
        self.gtkv_config: Optional[MLXGTKVConfig] = gtkv_config
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.kept_positions: Optional[mx.array] = None  # (H_kv, K_kept) int32
        self.offset: int = 0  # Monotonic total_tokens_seen (NEVER shrunk!)
        self._len: int = 0  # Active valid entries in self.keys / self.values

    def size(self) -> int:
        return self._len

    def empty(self) -> bool:
        return self.keys is None or self._len == 0

    @property
    def state(self) -> tuple[Optional[mx.array], Optional[mx.array]]:
        if self.keys is None or self._len == 0:
            return self.keys, self.values
        return self.active_kv()

    @state.setter
    def state(self, v: tuple[mx.array, mx.array]) -> None:
        self.keys, self.values = v
        if self.keys is not None:
            self._len = int(self.keys.shape[2])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n_eff = min(self._len, int(n))
        if n_eff <= 0:
            return 0
        self._len -= n_eff
        self.offset = max(0, self.offset - n_eff)
        if self.keys is not None:
            self.keys = self.keys[..., : self._len, :]
            self.values = self.values[..., : self._len, :]
        if self.kept_positions is not None:
            self.kept_positions = self.kept_positions[:, : self._len]
        return n_eff

    @property
    def nbytes(self) -> int:
        if self.keys is None or self._len == 0:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def active_kv_nbytes(self) -> int:
        if self.keys is None or self._len == 0:
            return 0
        elem_k = int(self.keys.shape[0]) * int(self.keys.shape[1]) * self._len * int(self.keys.shape[3])
        elem_v = int(self.values.shape[0]) * int(self.values.shape[1]) * self._len * int(self.values.shape[3])
        return elem_k * int(self.keys.dtype.size) + elem_v * int(self.values.dtype.size)

    def active_kv(self) -> tuple[mx.array, mx.array]:
        assert self.keys is not None and self.values is not None
        if self._len == int(self.keys.shape[2]):
            return self.keys, self.values
        return self.keys[..., : self._len, :], self.values[..., : self._len, :]

    def active_positions(self) -> mx.array:
        assert self.kept_positions is not None
        if self._len == int(self.kept_positions.shape[1]):
            return self.kept_positions
        return self.kept_positions[:, : self._len]

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        bsz, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = int(values.shape[3])
        prev_offset = self.offset
        prev_len = self._len
        new_pos = mx.broadcast_to(
            mx.arange(prev_offset, prev_offset + num_steps, dtype=mx.int32)[None, :],
            (n_kv_heads, num_steps),
        )

        if num_steps == 1:
            if self.keys is None or (prev_len + 1) > int(self.keys.shape[2]):
                step = self.decode_step
                alloc_limit = getattr(self, "_alloc_cap", None)
                if alloc_limit is None:
                    alloc_limit = self.max_size
                if alloc_limit is not None:
                    cap_rem = int(alloc_limit) - prev_len
                    step = max(1, min(step, cap_rem)) if cap_rem > 0 else 1
                new_k = mx.zeros((bsz, n_kv_heads, step, k_head_dim), dtype=keys.dtype)
                new_v = mx.zeros((bsz, n_kv_heads, step, v_head_dim), dtype=values.dtype)
                new_p = mx.full((n_kv_heads, step), -1, dtype=mx.int32)
                if self.keys is not None:
                    if prev_len < int(self.keys.shape[2]):
                        self.keys = self.keys[..., :prev_len, :]
                        self.values = self.values[..., :prev_len, :]
                        self.kept_positions = self.kept_positions[:, :prev_len]
                    self.keys = mx.concatenate([self.keys, new_k], axis=2)
                    self.values = mx.concatenate([self.values, new_v], axis=2)
                    self.kept_positions = mx.concatenate([self.kept_positions, new_p], axis=1)
                else:
                    self.keys, self.values, self.kept_positions = new_k, new_v, new_p
            self.keys[..., prev_len : prev_len + 1, :] = keys
            self.values[..., prev_len : prev_len + 1, :] = values
            self.kept_positions[:, prev_len : prev_len + 1] = new_pos
            self._len = prev_len + 1
            self.offset = prev_offset + 1
            return self.keys[..., : self._len, :], self.values[..., : self._len, :]

        if self.keys is None or prev_len == 0:
            self.keys = keys
            self.values = values
            self.kept_positions = new_pos
        else:
            cur_k, cur_v = self.active_kv()
            cur_p = self.active_positions()
            self.keys = mx.concatenate([cur_k, keys], axis=2)
            self.values = mx.concatenate([cur_v, values], axis=2)
            self.kept_positions = mx.concatenate([cur_p, new_pos], axis=1)
        self._len = prev_len + num_steps
        self.offset = prev_offset + num_steps
        return self.keys, self.values

    def trim_to_active(self) -> None:
        """Materialize fresh contiguous buffers of exact length ``self._len`` (releasing any larger backing buffer)."""
        if self.keys is None or self.values is None or self.kept_positions is None:
            return
        if int(self.keys.shape[2]) > self._len:
            idx_t = mx.arange(self._len, dtype=mx.int32)
            self.keys = mx.take(self.keys, idx_t, axis=2)
            self.values = mx.take(self.values, idx_t, axis=2)
            self.kept_positions = mx.take(self.kept_positions, idx_t, axis=1)

    def compact(self, keep_indices: mx.array) -> None:
        """Compact active KV entries to ``keep_indices: (H_kv, B_l)`` while preserving ``offset``."""
        assert self.keys is not None and self.values is not None and self.kept_positions is not None
        cur_k, cur_v = self.active_kv()
        cur_p = self.active_positions()
        idx_4d = keep_indices[None, :, :, None]
        self.keys = mx.take_along_axis(cur_k, idx_4d, axis=2)
        self.values = mx.take_along_axis(cur_v, idx_4d, axis=2)
        self.kept_positions = mx.take_along_axis(cur_p, keep_indices, axis=1)
        self._len = int(keep_indices.shape[1])

    def make_mask(
        self,
        N: int,
        window_size: Optional[int] = None,
        return_array: bool = False,
    ) -> Any:
        """Exact ``mlx-lm`` causal mask contract for rolling compacted caches."""
        _ = window_size
        if N == 1:
            return None
        k_kept = self._len
        if k_kept == 0:
            if return_array:
                idx = mx.arange(N)
                return idx[:, None] >= idx[None, :]
            return "causal"
        prefix_ok = mx.ones((N, k_kept), dtype=mx.bool_)
        tri = mx.arange(N)[:, None] >= mx.arange(N)[None, :]
        return mx.concatenate([prefix_ok, tri], axis=1)

    def clone_for_continuation(self) -> "MLXRollingKVCache":
        dup = MLXRollingKVCache(max_size=self.max_size, gtkv_config=self.gtkv_config)
        if self.keys is not None and self._len > 0:
            k, v = self.active_kv()
            dup.keys = k
            dup.values = v
            dup.kept_positions = self.active_positions()
        dup.offset = self.offset
        dup._len = self._len
        return dup


class MLXQuantizedRollingKVCache:
    """Rolling bounded 4-bit quantized KV cache with optional ``SO(4)`` isoclinic rotor.

    Exposes ``bits`` and ``group_size`` attributes so Apple's ``mlx_lm`` dispatches
    directly to native fused ``mx.quantized_matmul`` during autoregressive decode
    without dequantizing the KV cache to ``bfloat16`` in memory.
    """

    decode_step: int = 64

    def __init__(
        self,
        max_size: int,
        *,
        bits: int = 4,
        group_size: int = 64,
        use_so4_rotor: bool = True,
        gtkv_config: Optional[MLXGTKVConfig] = None,
    ) -> None:
        self.max_size = int(max_size)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.use_so4_rotor = bool(use_so4_rotor)
        self.gtkv_config: Optional[MLXGTKVConfig] = gtkv_config
        self.keys: Optional[QuantTuple] = None
        self.values: Optional[QuantTuple] = None
        self.kept_positions: Optional[mx.array] = None  # (H_kv, K_kept) int32
        self.offset: int = 0  # Monotonic total_tokens_seen (NEVER shrunk!)
        self._len: int = 0  # Active valid entries in self.keys / self.values

    def size(self) -> int:
        return self._len

    def empty(self) -> bool:
        return self.keys is None or self._len == 0

    @property
    def state(self) -> tuple[Optional[QuantTuple], Optional[QuantTuple]]:
        if self.keys is None or self._len == 0:
            return self.keys, self.values
        return self.active_kv()

    @state.setter
    def state(self, v: tuple[QuantTuple, QuantTuple]) -> None:
        self.keys, self.values = v
        if self.keys is not None:
            self._len = int(self.keys[0].shape[2])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n_eff = min(self._len, int(n))
        if n_eff <= 0:
            return 0
        self._len -= n_eff
        self.offset = max(0, self.offset - n_eff)
        if self.keys is not None and self.values is not None:
            self.keys = tuple(arr[..., : self._len, :] for arr in self.keys)
            self.values = tuple(arr[..., : self._len, :] for arr in self.values)
        if self.kept_positions is not None:
            self.kept_positions = self.kept_positions[:, : self._len]
        return n_eff

    @property
    def nbytes(self) -> int:
        """Exact physical bytes across all 6 tensors ``(packed_uint32, scales, biases)``."""
        if self.keys is None or self.values is None or self._len == 0:
            return 0
        return int(sum(arr.nbytes for arr in self.keys) + sum(arr.nbytes for arr in self.values))

    @property
    def active_kv_nbytes(self) -> int:
        if self.keys is None or self.values is None or self._len == 0:
            return 0
        total = 0
        for q_tup in (self.keys, self.values):
            for arr in q_tup:
                total += int(arr.shape[0]) * int(arr.shape[1]) * self._len * int(arr.shape[3]) * int(arr.dtype.size)
        return total

    def active_kv(self) -> tuple[QuantTuple, QuantTuple]:
        assert self.keys is not None and self.values is not None
        if self._len == int(self.keys[0].shape[2]):
            return self.keys, self.values
        return (
            tuple(arr[..., : self._len, :] for arr in self.keys),
            tuple(arr[..., : self._len, :] for arr in self.values),
        )

    def active_positions(self) -> mx.array:
        assert self.kept_positions is not None
        if self._len == int(self.kept_positions.shape[1]):
            return self.kept_positions
        return self.kept_positions[:, : self._len]

    def dequantize_keys(self, dtype: Any = mx.bfloat16) -> mx.array:
        q_k, _ = self.active_kv()
        return mx.dequantize(*q_k, group_size=self.group_size, bits=self.bits, dtype=dtype)

    def dequantize_values(self, dtype: Any = mx.bfloat16) -> mx.array:
        _, q_v = self.active_kv()
        return mx.dequantize(*q_v, group_size=self.group_size, bits=self.bits, dtype=dtype)

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        *,
        already_rotated: bool = False,
    ) -> tuple[QuantTuple, QuantTuple]:
        """Optionally apply ``SO(4)`` rotor, quantize new KV tokens, and append to cache."""
        if self.use_so4_rotor and not already_rotated:
            keys = apply_so4_rotor(keys, group_size=self.group_size)
            values = apply_so4_rotor(values, group_size=self.group_size)

        bsz, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = int(values.shape[3])
        prev_offset = self.offset
        prev_len = self._len
        new_pos = mx.broadcast_to(
            mx.arange(prev_offset, prev_offset + num_steps, dtype=mx.int32)[None, :],
            (n_kv_heads, num_steps),
        )

        q_keys_new = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        q_vals_new = mx.quantize(values, group_size=self.group_size, bits=self.bits)

        if num_steps == 1:
            el_per_int = 8 * mx.uint32.size // self.bits
            if self.keys is None or (prev_len + 1) > int(self.keys[0].shape[2]):
                step = self.decode_step
                alloc_limit = getattr(self, "_alloc_cap", None)
                if alloc_limit is None:
                    alloc_limit = self.max_size
                if alloc_limit is not None:
                    cap_rem = int(alloc_limit) - prev_len
                    step = max(1, min(step, cap_rem)) if cap_rem > 0 else 1
                shape = (bsz, n_kv_heads, step)

                def _init_quant(dim: int, dtype: Any) -> QuantTuple:
                    return (
                        mx.zeros((*shape, dim // el_per_int), dtype=mx.uint32),
                        mx.zeros((*shape, dim // self.group_size), dtype=dtype),
                        mx.zeros((*shape, dim // self.group_size), dtype=dtype),
                    )

                def _expand_quant(x: mx.array) -> mx.array:
                    pad = mx.zeros((*shape, int(x.shape[-1])), dtype=x.dtype)
                    return mx.concatenate([x, pad], axis=2)

                new_p = mx.full((n_kv_heads, step), -1, dtype=mx.int32)
                if self.keys is not None and self.values is not None and self.kept_positions is not None:
                    if prev_len < int(self.keys[0].shape[2]):
                        self.keys, self.values = tree_map(lambda x: x[..., :prev_len, :], (self.keys, self.values))
                        self.kept_positions = self.kept_positions[:, :prev_len]
                    self.keys, self.values = tree_map(_expand_quant, (self.keys, self.values))
                    self.kept_positions = mx.concatenate([self.kept_positions, new_p], axis=1)
                else:
                    self.keys = _init_quant(k_head_dim, keys.dtype)
                    self.values = _init_quant(v_head_dim, values.dtype)
                    self.kept_positions = new_p

            assert self.keys is not None and self.values is not None and self.kept_positions is not None
            k_list = list(self.keys)
            v_list = list(self.values)
            for i in range(3):
                k_list[i][..., prev_len : prev_len + 1, :] = q_keys_new[i]
                v_list[i][..., prev_len : prev_len + 1, :] = q_vals_new[i]
            self.keys = (k_list[0], k_list[1], k_list[2])
            self.values = (v_list[0], v_list[1], v_list[2])
            self.kept_positions[:, prev_len : prev_len + 1] = new_pos
            self._len = prev_len + 1
            self.offset = prev_offset + 1
            return self.active_kv()

        # Chunk prefill (num_steps > 1): exact contiguous concatenation (zero wasted padding)
        if self.keys is None or self.values is None or prev_len == 0:
            self.keys = (q_keys_new[0], q_keys_new[1], q_keys_new[2])
            self.values = (q_vals_new[0], q_vals_new[1], q_vals_new[2])
            self.kept_positions = new_pos
        else:
            cur_k, cur_v = self.active_kv()
            cur_p = self.active_positions()
            self.keys = tuple(mx.concatenate([cur_k[i], q_keys_new[i]], axis=2) for i in range(3))  # type: ignore[assignment]
            self.values = tuple(mx.concatenate([cur_v[i], q_vals_new[i]], axis=2) for i in range(3))  # type: ignore[assignment]
            self.kept_positions = mx.concatenate([cur_p, new_pos], axis=1)
        self._len = prev_len + num_steps
        self.offset = prev_offset + num_steps
        assert self.keys is not None and self.values is not None
        return self.keys, self.values

    def trim_to_active(self) -> None:
        """Materialize fresh contiguous buffers of exact length ``self._len`` (releasing any larger backing buffer)."""
        if self.keys is None or self.values is None or self.kept_positions is None:
            return
        if int(self.keys[0].shape[2]) > self._len:
            idx_t = mx.arange(self._len, dtype=mx.int32)
            self.keys = tuple(mx.take(x, idx_t, axis=2) for x in self.keys)  # type: ignore[assignment]
            self.values = tuple(mx.take(x, idx_t, axis=2) for x in self.values)  # type: ignore[assignment]
            self.kept_positions = mx.take(self.kept_positions, idx_t, axis=1)

    def compact(self, keep_indices: mx.array) -> None:
        """Compact quantized ``(w_q, scales, biases)`` to ``keep_indices: (H_kv, B_l)``."""
        assert self.keys is not None and self.values is not None and self.kept_positions is not None
        cur_k, cur_v = self.active_kv()
        cur_p = self.active_positions()
        idx_4d = keep_indices[None, :, :, None]
        self.keys = tuple(mx.take_along_axis(cur_k[i], idx_4d, axis=2) for i in range(3))  # type: ignore[assignment]
        self.values = tuple(mx.take_along_axis(cur_v[i], idx_4d, axis=2) for i in range(3))  # type: ignore[assignment]
        self.kept_positions = mx.take_along_axis(cur_p, keep_indices, axis=1)
        self._len = int(keep_indices.shape[1])
        # CRITICAL INVARIANT: self.offset is NEVER modified during compaction!

    def make_mask(
        self,
        N: int,
        window_size: Optional[int] = None,
        return_array: bool = False,
    ) -> Any:
        _ = window_size
        if N == 1:
            return None
        k_kept = self._len
        if k_kept == 0:
            if return_array:
                idx = mx.arange(N)
                return idx[:, None] >= idx[None, :]
            return "causal"
        prefix_ok = mx.ones((N, k_kept), dtype=mx.bool_)
        tri = mx.arange(N)[:, None] >= mx.arange(N)[None, :]
        return mx.concatenate([prefix_ok, tri], axis=1)

    def clone_for_continuation(self) -> "MLXQuantizedRollingKVCache":
        dup = MLXQuantizedRollingKVCache(
            max_size=self.max_size,
            bits=self.bits,
            group_size=self.group_size,
            use_so4_rotor=self.use_so4_rotor,
            gtkv_config=self.gtkv_config,
        )
        if self.keys is not None and self.values is not None and self._len > 0:
            cur_k, cur_v = self.active_kv()
            dup.keys = tuple(mx.array(x) for x in cur_k)  # type: ignore[assignment]
            dup.values = tuple(mx.array(x) for x in cur_v)  # type: ignore[assignment]
            dup.kept_positions = mx.array(self.active_positions())
        dup.offset = self.offset
        dup._len = self._len
        return dup


def make_rolling_cache(
    n_layers: int,
    max_kv_size: int,
    *,
    gtkv_config: Optional[MLXGTKVConfig] = None,
) -> list[MLXRollingKVCache]:
    return [MLXRollingKVCache(max_size=max_kv_size, gtkv_config=gtkv_config) for _ in range(n_layers)]


def make_quantized_rolling_cache(
    n_layers: int,
    max_kv_size: int,
    *,
    bits: int = 4,
    group_size: int = 64,
    use_so4_rotor: bool = True,
    gtkv_config: Optional[MLXGTKVConfig] = None,
) -> list[MLXQuantizedRollingKVCache]:
    return [
        MLXQuantizedRollingKVCache(
            max_size=max_kv_size,
            bits=bits,
            group_size=group_size,
            use_so4_rotor=use_so4_rotor,
            gtkv_config=gtkv_config,
        )
        for _ in range(n_layers)
    ]


class TrackedRotatingKVCache:
    """Thin wrapper around official ``mlx_lm.models.cache.RotatingKVCache(keep=4)``."""

    def __init__(self, max_size: int, keep: int = 4) -> None:
        ensure_mlx_lm_compat()
        from mlx_lm.models.cache import RotatingKVCache

        self._inner = RotatingKVCache(max_size=int(max_size), keep=int(keep))
        self.max_size = int(max_size)
        self.keep = int(keep)
        self._n_kv_heads: int = 0

    @property
    def offset(self) -> int:
        return int(self._inner.offset)

    @property
    def keys(self) -> Optional[mx.array]:
        return self._inner.keys

    @property
    def values(self) -> Optional[mx.array]:
        return self._inner.values

    @property
    def state(self) -> Any:
        return self._inner.state

    def size(self) -> int:
        return int(self._inner.size())

    def empty(self) -> bool:
        return bool(self._inner.empty())

    @property
    def nbytes(self) -> int:
        return int(self._inner.nbytes)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self._n_kv_heads = int(keys.shape[1])
        return self._inner.update_and_fetch(keys, values)

    def make_mask(
        self,
        N: int,
        window_size: Optional[int] = None,
        return_array: bool = False,
    ) -> Any:
        return self._inner.make_mask(N, window_size=window_size, return_array=return_array)

    def finalize_trim(self) -> None:
        inner = self._inner
        if inner.keys is None:
            return
        cur_len = int(inner.keys.shape[2])
        if cur_len > inner.max_size:
            inner.keys = inner._temporal_order(inner.keys)
            inner.values = inner._temporal_order(inner.values)
            trim_size = int(inner.keys.shape[2]) - inner.max_size
            if trim_size > 0:
                inner.keys = inner._trim(trim_size, inner.keys)
                inner.values = inner._trim(trim_size, inner.values)
            inner._idx = int(inner.keys.shape[2])

    def active_positions(self) -> mx.array:
        n_heads = max(1, self._n_kv_heads)
        total = self.offset
        if total <= self.max_size:
            pos = mx.arange(0, total, dtype=mx.int32)
        else:
            sinks = mx.arange(0, self.keep, dtype=mx.int32)
            tail_len = self.max_size - self.keep
            tail = mx.arange(total - tail_len, total, dtype=mx.int32)
            pos = mx.concatenate([sinks, tail], axis=0)
        return mx.broadcast_to(pos[None, :], (n_heads, int(pos.shape[0])))

    def clone_for_continuation(self) -> "TrackedRotatingKVCache":
        dup = TrackedRotatingKVCache(max_size=self.max_size, keep=self.keep)
        dup._n_kv_heads = self._n_kv_heads
        if self._inner.keys is not None:
            dup._inner.keys = mx.array(self._inner.keys)
            dup._inner.values = mx.array(self._inner.values)
        dup._inner.offset = self._inner.offset
        dup._inner._idx = self._inner._idx
        return dup


class TrackedFullKVCache:
    """Thin wrapper around official ``mlx_lm.models.cache.KVCache`` with X-Ray & clone support."""

    def __init__(self, step: int = 256) -> None:
        ensure_mlx_lm_compat()
        from mlx_lm.models.cache import KVCache

        self._inner = KVCache()
        self._inner.step = int(step)
        self._n_kv_heads: int = 0

    @property
    def offset(self) -> int:
        return int(self._inner.offset)

    @property
    def keys(self) -> Optional[mx.array]:
        return self._inner.keys

    @property
    def values(self) -> Optional[mx.array]:
        return self._inner.values

    @property
    def state(self) -> Any:
        return self._inner.state

    def size(self) -> int:
        return int(self._inner.size())

    def empty(self) -> bool:
        return bool(self._inner.empty())

    @property
    def nbytes(self) -> int:
        if self._inner.keys is None or self._inner.offset == 0:
            return 0
        k = self._inner.keys
        v = self._inner.values
        n = int(self._inner.offset)
        k_bytes = int(k.shape[0]) * int(k.shape[1]) * n * int(k.shape[3]) * int(k.dtype.size)
        v_bytes = int(v.shape[0]) * int(v.shape[1]) * n * int(v.shape[3]) * int(v.dtype.size)
        return k_bytes + v_bytes

    def trim(self, n: int) -> int:
        return int(self._inner.trim(int(n)))

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self._n_kv_heads = int(keys.shape[1])
        return self._inner.update_and_fetch(keys, values)

    def make_mask(
        self,
        N: int,
        window_size: Optional[int] = None,
        return_array: bool = False,
    ) -> Any:
        return self._inner.make_mask(N, window_size=window_size, return_array=return_array)

    def active_positions(self) -> mx.array:
        n_heads = max(1, self._n_kv_heads)
        pos = mx.arange(0, self.offset, dtype=mx.int32)
        return mx.broadcast_to(pos[None, :], (n_heads, self.offset))

    def clone_for_continuation(self) -> "TrackedFullKVCache":
        dup = TrackedFullKVCache()
        dup._n_kv_heads = self._n_kv_heads
        if self._inner.keys is not None:
            n = self._inner.offset
            dup._inner.keys = mx.array(self._inner.keys[..., :n, :])
            dup._inner.values = mx.array(self._inner.values[..., :n, :])
        dup._inner.offset = self._inner.offset
        return dup


def total_cache_nbytes(cache: list[Any]) -> int:
    return int(sum(c.nbytes for c in cache))


def total_cache_tokens(cache: list[Any]) -> int:
    return int(sum(c.size() for c in cache))


def clone_prompt_cache(cache: list[Any]) -> list[Any]:
    return [c.clone_for_continuation() for c in cache]

"""Compatibility helpers and Apple Silicon Metal memory telemetry."""

from __future__ import annotations

import gc
from typing import Any

import mlx.core as mx

_MLX_LM_PATCHED = False


def ensure_mlx_lm_compat() -> None:
    """Guard ``transformers`` 5.x ``AutoTokenizer.register`` for ``mlx_lm`` 0.31.x."""
    global _MLX_LM_PATCHED
    if _MLX_LM_PATCHED:
        return
    try:
        from transformers.models.auto import auto_factory
    except Exception:
        return

    orig_register = auto_factory._LazyAutoMapping.register

    def _compat_register(self: Any, key: Any, value: Any, exist_ok: bool = False) -> Any:
        if isinstance(key, str):
            self._extra_content[key] = value
            return None
        return orig_register(self, key, value, exist_ok=exist_ok)

    auto_factory._LazyAutoMapping.register = _compat_register
    _MLX_LM_PATCHED = True


def get_metal_device_info() -> dict[str, Any]:
    """Return Apple Silicon Metal device telemetry and 82% safe working-set ceiling."""
    if hasattr(mx, "device_info"):
        raw = dict(mx.device_info())
    else:
        raw = dict(mx.metal.device_info())
    max_rec = int(raw.get("max_recommended_working_set_size", 0))
    mem_size = int(raw.get("memory_size", 0))
    safe_bytes = int(0.82 * max_rec) if max_rec > 0 else 0
    return {
        "device_name": str(raw.get("device_name", "Apple Silicon")),
        "architecture": str(raw.get("architecture", "unknown")),
        "memory_size_bytes": mem_size,
        "memory_size_gb": round(mem_size / 1e9, 3),
        "memory_size_gib": round(mem_size / (1024**3), 2),
        "max_recommended_working_set_bytes": max_rec,
        "max_recommended_working_set_gb": round(max_rec / 1e9, 3),
        "max_recommended_working_set_gib": round(max_rec / (1024**3), 2),
        "safe_working_set_82pct_bytes": safe_bytes,
        "safe_working_set_82pct_gb": round(safe_bytes / 1e9, 3),
        "safe_working_set_82pct_gib": round(safe_bytes / (1024**3), 2),
    }


def clear_metal_memory() -> None:
    """Release MLX Metal allocator cache and Python references between runs."""
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def reset_peak_metal_memory() -> None:
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
        mx.metal.reset_peak_memory()


def get_peak_metal_bytes() -> int:
    if hasattr(mx, "get_peak_memory"):
        return int(mx.get_peak_memory())
    return int(mx.metal.get_peak_memory())


def get_active_metal_bytes() -> int:
    if hasattr(mx, "get_active_memory"):
        return int(mx.get_active_memory())
    return int(mx.metal.get_active_memory())


def projected_kv_bytes(
    n_tokens: int,
    *,
    n_layers: int = 8,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    dtype_bytes: int = 2,
) -> int:
    """Exact uncompressed KV cache byte footprint for ``n_tokens`` tokens."""
    return int(n_layers) * 2 * int(n_kv_heads) * int(n_tokens) * int(head_dim) * int(dtype_bytes)


def check_safe_working_set(
    projected_extra_bytes: int,
    *,
    active_weights_bytes: int | None = None,
    safety_fraction: float = 0.82,
) -> tuple[bool, dict[str, float]]:
    """Verify ``active_weights + projected_extra <= safety_fraction * max_recommended``."""
    info = get_metal_device_info()
    active_b = int(active_weights_bytes) if active_weights_bytes is not None else get_active_metal_bytes()
    limit_b = int(safety_fraction * info["max_recommended_working_set_bytes"])
    total_b = active_b + int(projected_extra_bytes)
    ok = total_b <= limit_b
    return ok, {
        "active_weights_gb": round(active_b / 1e9, 3),
        "projected_kv_gb": round(projected_extra_bytes / 1e9, 3),
        "projected_total_gb": round(total_b / 1e9, 3),
        "safe_limit_gb": round(limit_b / 1e9, 3),
        "max_recommended_gb": round(info["max_recommended_working_set_bytes"] / 1e9, 3),
    }

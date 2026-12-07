"""``mlx_gtkv.inkling2``: Loop-Torque ``{2,3,4,6}``-Bit ``GT-MLX`` MoE Quantizer & ``GT-KV`` ``8``-Global-Pass ``SO(4)`` Cache.

Built for Thinking Machines Lab's ``thinkingmachines/Inkling-2-Mini`` (``model_type: inkling2_loop``):
  - 24 physical layers -> 48 logical passes (``L0..5`` 1x, ``L6..17`` 3x weight-sharing loop, ``L18..23`` 1x)
  - 128-expert Sparse MoE (top-8 active, ``NVFP4`` L0..19 + ``MXFP8`` L20..23)
  - Hybrid 40 local (``sliding_window = 1024``) + 8 global full-attention passes with learned attention sinks
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    # gt_quant_moe
    "GROUP_SIZE_INKLING2": "mlx_gtkv.inkling2.gt_quant_moe",
    "MOE_PROJECTIONS": "mlx_gtkv.inkling2.gt_quant_moe",
    "EXPERT_SOURCE_CEILING": "mlx_gtkv.inkling2.gt_quant_moe",
    "TensorBudgetSpec": "mlx_gtkv.inkling2.gt_quant_moe",
    "ExpertLayerStats": "mlx_gtkv.inkling2.gt_quant_moe",
    "LoopCalibrationSummary": "mlx_gtkv.inkling2.gt_quant_moe",
    "affine_quantized_bytes": "mlx_gtkv.inkling2.gt_quant_moe",
    "pack_uint_mlx_any_np": "mlx_gtkv.inkling2.gt_quant_moe",
    "unpack_uint_mlx_any_np": "mlx_gtkv.inkling2.gt_quant_moe",
    "compute_loop_coord_bell_weights": "mlx_gtkv.inkling2.gt_quant_moe",
    "allocate_gt_mlx_budget": "mlx_gtkv.inkling2.gt_quant_moe",
    "allocate_gt_mlx_2bank_budget": "mlx_gtkv.inkling2.gt_quant_moe",
    "summarize_inkling2_allocation": "mlx_gtkv.inkling2.gt_quant_moe",
    "gptq_quantize_matrix_np": "mlx_gtkv.inkling2.gt_quant_moe",
    "gptq_quantize_experts_batch_np": "mlx_gtkv.inkling2.gt_quant_moe",
    "gptq_quantize_matrix_metal_mx": "mlx_gtkv.inkling2.gt_quant_moe",
    "gptq_quantize_experts_metal_mx": "mlx_gtkv.inkling2.gt_quant_moe",
    "TwoBankQuantizedSwitchLinear": "mlx_gtkv.inkling2.gt_quant_moe",
    "TwoBankQuantizedSwitchGLU": "mlx_gtkv.inkling2.gt_quant_moe",
    "apply_two_bank_modules": "mlx_gtkv.inkling2.gt_quant_moe",
    "quantize_inkling2_model_in_memory": "mlx_gtkv.inkling2.gt_quant_moe",
    "load_inkling2_gt_mlx": "mlx_gtkv.inkling2.gt_quant_moe",
    # gt_kv_loop
    "GlobalVisitSpec": "mlx_gtkv.inkling2.gt_kv_loop",
    "SlidingGlobalTruncateCache": "mlx_gtkv.inkling2.gt_kv_loop",
    "discover_inkling2_global_visits": "mlx_gtkv.inkling2.gt_kv_loop",
    "compute_inkling2_global_budgets": "mlx_gtkv.inkling2.gt_kv_loop",
    "waterfill_active_global_budgets": "mlx_gtkv.inkling2.gt_kv_loop",
    "inkling2_global_kv_bytes_per_token": "mlx_gtkv.inkling2.gt_kv_loop",
    "inkling2_max_global_slots_for_mib": "mlx_gtkv.inkling2.gt_kv_loop",
    "make_inkling2_gtkv_cache": "mlx_gtkv.inkling2.gt_kv_loop",
    "patch_inkling2_gtkv_attention": "mlx_gtkv.inkling2.gt_kv_loop",
    "unpatch_inkling2_gtkv_attention": "mlx_gtkv.inkling2.gt_kv_loop",
    "global_kv_nbytes": "mlx_gtkv.inkling2.gt_kv_loop",
    "local_kv_nbytes": "mlx_gtkv.inkling2.gt_kv_loop",
    "compact_inkling2_global_caches": "mlx_gtkv.inkling2.gt_kv_loop",
    "prefill_inkling2_chunked": "mlx_gtkv.inkling2.gt_kv_loop",
    "generate_inkling2_greedy": "mlx_gtkv.inkling2.gt_kv_loop",
    # exporter
    "VI_2BIT_EXACT_BYTES": "mlx_gtkv.inkling2.exporter",
    "VI_3BIT_EXACT_BYTES": "mlx_gtkv.inkling2.exporter",
    "export_gt_mlx_checkpoint": "mlx_gtkv.inkling2.exporter",
    "materialize_gt_mlx_checkpoint_cli": "mlx_gtkv.inkling2.exporter",
}


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'mlx_gtkv.inkling2' has no attribute {name!r}")


__all__ = list(_LAZY_EXPORTS.keys())

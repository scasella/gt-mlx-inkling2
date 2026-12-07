#!/usr/bin/env python3
"""Shippable CLI for ``GT-MLX`` + ``GT-KV`` on ``thinkingmachines/Inkling-2-Mini`` (Apple Silicon).

Subcommands:
  - ``quantize``: Materialize a local ``Inkling-2-Mini-GT-MLX`` checkpoint at any target
    memory tier (e.g. ``--budget-gib 9.06`` for 16 GB Macs or ``--budget-gib 11.91`` for 24 GB Macs)
    using 3-stage bounded-RAM streaming calibration and ``--export-dir <path>``.
  - ``generate``: Run greedy inference on any ``Inkling-2-Mini`` MLX checkpoint with optional
    ``--use-gtkv --max-kv-mib 128`` (``14,560`` slots/pass = ``127.969 MiB``) 8-global-pass ``SO(4)`` 4-bit KV cache.
  - ``inspect-loop-torque``: Inspect calibrated 24-layer x 3-loop (48-pass) trajectory torque,
    empirical 3-pass Jacobian amplification ``gamma_loop``, and bit allocation plans.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "src", _HERE.parents[1] if len(_HERE.parents) > 1 else _HERE):
    if (_cand / "mlx_gtkv").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))


def _default_calib_json() -> Path:
    try:
        from importlib import resources as _ilr

        pkg_res = _ilr.files("mlx_gtkv.inkling2").joinpath("data/calibration_loop_torque.json")
        if pkg_res.is_file():
            return Path(str(pkg_res))
    except Exception:
        pass
    search_roots = (_HERE, *_HERE.parents[:4], Path.cwd())
    for root in search_roots:
        for cand in (
            root / "data" / "calibration_loop_torque.json",
            root / "calibration_loop_torque.json",
        ):
            if cand.is_file():
                return cand
    return _HERE.parent / "data" / "calibration_loop_torque.json"


def _cmd_inspect_loop_torque(args: argparse.Namespace) -> int:
    from mlx_gtkv.inkling2.gt_quant_moe import compute_loop_coord_bell_weights

    calib_path = Path(args.calib_json)
    if calib_path.is_file():
        data = json.loads(calib_path.read_text(encoding="utf-8"))
        print("=== Inkling-2-Mini Calibrated Loop-Torque Summary ===")
        print(f"Source JSON: {calib_path}")
        print(f"Empirical 3-pass Jacobian gamma_loop: {data.get('gamma_loop')}")
        layers = data.get("layers", {})
        print(f"{'Layer':>5} {'Mode':>7} {'Src':>6} {'Prior':>7} {'MeanTau':>9} {'Top8/Bot8':>10} {'PeakRout':>9}")
        for li in range(24):
            row = layers.get(str(li), {})
            mode = "3xLoop" if 6 <= li < 18 else "1xPass"
            print(
                f"{li:>5d} {mode:>7} {row.get('source_format', '?'):>6} "
                f"{row.get('combined_prior', 0.0):>7.3f} "
                f"{row.get('mean_expert_torque', 0.0):>9.5f} "
                f"{row.get('routing_skew_top8_bot8', 0.0):>10.1f}x "
                f"{row.get('max_routing_mass', 0.0):>9.4f}"
            )
        return 0

    layer_indices = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    priors = compute_loop_coord_bell_weights(layer_indices)
    print("=== Inkling-2-Mini Analytical Loop Coordinate-Depth Prior (Pre-Calibration) ===")
    for li, row in priors.items():
        print(
            f"L{li:02d} visits={row['visits']} looped={str(row['is_looped']):<5} "
            f"w_coord={row['w_coord_mean']:.4f} loop_gain={row['loop_gain']:.2f} "
            f"readout_guard={row['readout_guard']:.2f} combined={row['combined_prior']:.4f}"
        )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_gtkv._compat import ensure_mlx_lm_compat, get_peak_metal_bytes, reset_peak_metal_memory
    from mlx_gtkv.inkling2.gt_kv_loop import generate_inkling2_greedy, make_inkling2_gtkv_cache
    from mlx_gtkv.inkling2.gt_quant_moe import load_inkling2_gt_mlx
    from mlx_vlm.prompt_utils import apply_chat_template

    ensure_mlx_lm_compat()
    mx.set_memory_limit(int(float(args.memory_limit_gib) * (1024**3)))
    mx.set_cache_limit(512 * 1024 * 1024)
    reset_peak_metal_memory()
    model, processor = load_inkling2_gt_mlx(args.model)

    if args.raw_prompt:
        prompt_text = args.prompt
    else:
        prompt_text = apply_chat_template(
            processor,
            model.config,
            args.prompt,
            reasoning_effort=args.reasoning_effort,
        )
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    ids = tok.encode(prompt_text)
    inp = mx.array([ids], dtype=mx.int32)

    if args.policy is not None:
        policy = args.policy
    else:
        policy = "GTKV_4Bit_SO4_LoopWorkbench" if args.use_gtkv else "Uncompressed_Global_BF16_KV"

    cache, global_visits, meta = make_inkling2_gtkv_cache(
        model,
        policy=policy,  # type: ignore[arg-type]
        max_kv_mib=float(args.max_kv_mib),
        max_global_slots=args.max_global_slots,
    )
    gen_ids, stats = generate_inkling2_greedy(
        model,
        inp,
        cache,
        global_visits,
        policy=policy,  # type: ignore[arg-type]
        target_budgets=meta.get("global_budgets"),
        max_tokens=int(args.max_tokens),
        eos_token_id=int(getattr(model.config, "eos_token_id", 200006)),
        chunk_size=int(args.chunk_size),
    )
    raw_text = tok.decode(gen_ids, skip_special_tokens=False)
    print(raw_text)
    peak_gib = get_peak_metal_bytes() / (1024.0**3)
    print(
        f"\n[GT-MLX/GT-KV] policy={policy} prefill={stats['prefill_tokens']}tok ({stats['prefill_tok_s']} tok/s) "
        f"decode={stats['decode_tokens']}tok ({stats['decode_tok_s']} tok/s) "
        f"global_kv={stats['global_kv_mib']:.2f} MiB peak_metal={peak_gib:.2f} GiB",
        file=sys.stderr,
    )
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    from mlx_gtkv.inkling2.exporter import (
        VI_2BIT_EXACT_BYTES,
        VI_3BIT_EXACT_BYTES,
        materialize_gt_mlx_checkpoint_cli,
    )

    if args.budget_bytes is not None:
        budget_bytes = int(args.budget_bytes)
    elif abs(float(args.budget_gib) - 9.06) < 0.02:
        budget_bytes = VI_2BIT_EXACT_BYTES
    elif abs(float(args.budget_gib) - 11.91) < 0.02:
        budget_bytes = VI_3BIT_EXACT_BYTES
    else:
        budget_bytes = int(round(float(args.budget_gib) * (1024.0**3)))

    out_dir = Path(args.export_dir).expanduser().resolve()
    res = materialize_gt_mlx_checkpoint_cli(
        upstream_dir=Path(args.upstream_dir).expanduser().resolve() if args.upstream_dir else None,
        export_dir=out_dir,
        budget_bytes=budget_bytes,
        architecture=args.arch,
        calib_dir=Path(args.calib_dir).expanduser().resolve() if args.calib_dir else None,
        ephemeral_dir=Path(args.ephemeral_dir).expanduser().resolve(),
        include_mtp=(not args.no_mtp),
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gt_mlx_inkling_cli",
        description="GT-MLX Loop-Torque MoE Quantizer + GT-KV 8-Global-Pass SO(4) CLI for Inkling-2-Mini",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_q = sub.add_parser("quantize", help="Quantize thinkingmachines/Inkling-2-Mini to a strict byte budget")
    p_q.add_argument("--budget-gib", type=float, default=9.06, help="Strict model .safetensors byte cap in GiB (e.g. 9.06 or 11.91)")
    p_q.add_argument("--budget-bytes", type=int, default=None, help="Optional exact byte cap overriding --budget-gib")
    p_q.add_argument("--export-dir", type=str, required=True, help="Output directory for permanent local MLX checkpoint")
    p_q.add_argument("--arch", choices=["dropin", "2bank"], default="dropin", help="Quantization format: native mlx-vlm DropIn or 2Bank")
    p_q.add_argument("--upstream-dir", type=str, default=None, help="Optional existing local thinkingmachines/Inkling-2-Mini snapshot")
    p_q.add_argument("--calib-dir", type=str, default=None, help="Optional precomputed 3-stage calibration directory")
    p_q.add_argument("--ephemeral-dir", type=str, default="/tmp/gt_mlx_inkling_publish", help="Ephemeral scratch & HF cache root")
    p_q.add_argument("--overwrite", action="store_true", help="Allow replacing an existing non-empty --export-dir")
    p_q.add_argument("--no-mtp", action="store_true", help="Omit optional mtp.safetensors speculative decoding head")
    p_q.set_defaults(func=_cmd_quantize)

    p_g = sub.add_parser("generate", help="Run greedy generation with optional 8-global-pass SO(4) GT-KV")
    p_g.add_argument("--model", type=str, required=True, help="Path or HF repo ID of Inkling-2-Mini MLX checkpoint")
    p_g.add_argument("--prompt", type=str, required=True, help="Prompt text")
    p_g.add_argument("--use-gtkv", action="store_true", help="Enable 8-global-pass SO(4) 4-bit GT-KV cache")
    p_g.add_argument(
        "--policy",
        choices=[
            "Uncompressed_Global_BF16_KV",
            "Sliding_Global_Truncate",
            "GTKV_4Bit_NoRotor",
            "GTKV_4Bit_SO4_Uniform",
            "GTKV_4Bit_SO4_LoopWorkbench",
        ],
        default=None,
        help="Explicit global KV policy override",
    )
    p_g.add_argument(
        "--max-kv-mib",
        type=float,
        default=128.0,
        help="Steady-state post-compaction global KV cache cap in MiB (default 128.0 = 14,560 slots/pass = 127.969 MiB; prefill chunks add up to +chunk_size transient tokens before compaction)",
    )
    p_g.add_argument("--max-global-slots", type=int, default=None, help="Optional explicit average slots per global pass")
    p_g.add_argument("--max-tokens", type=int, default=256, help="Maximum tokens to generate")
    p_g.add_argument("--chunk-size", type=int, default=256, help="Chunk size for bounded-RAM prefill")
    p_g.add_argument("--reasoning-effort", type=str, default="low", help="Inkling-2-Mini chat template reasoning effort")
    p_g.add_argument("--raw-prompt", action="store_true", help="Skip chat template wrapping")
    p_g.add_argument("--memory-limit-gib", type=float, default=16.0, help="MLX Metal working-set limit in GiB")
    p_g.set_defaults(func=_cmd_generate)

    p_i = sub.add_parser("inspect-loop-torque", help="Display per-layer 3x loop trajectory torque & routing skew")
    p_i.add_argument("--calib-json", type=str, default=str(_default_calib_json()), help="Path to calibration_loop_torque.json")
    p_i.set_defaults(func=_cmd_inspect_loop_torque)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fast (< 60s) 16K 100%-Unique Dense-Codebase KL & Dynamic Water-Filling Verifier.

Compares all four global KV policies at L = 16,384 prefix + 96 unseen continuation tokens on
``GT_MLX_2bit_DropIn``:
  1. ``Uncompressed_Global_BF16_KV`` (exact BF16 teacher reference, 520.0 MiB global KV @ 16K)
  2. ``GTKV_4Bit_NoRotor`` (uniform 14,560 slots/pass = 127.969 MiB, no SO(4) rotor)
  3. ``GTKV_4Bit_SO4_Uniform`` (uniform 14,560 slots/pass = 127.969 MiB, with SO(4) R_128 rotor)
  4. ``GTKV_4Bit_SO4_LoopWorkbench`` (dynamic_waterfill=True, 127.969 MiB full utilization,
     verifying 0 stranded slots and L23 lifted from static 11,288 -> 11,799 slots!)

Optimization (mathematically bit-identical to 256-token prefill):
  - Across tokens 0..14,336, ``sum(cur_sizes) <= 8 * 14,560``, so ZERO compactions occur in any
    of the 4 policies. Moreover, ``GTKV_4Bit_SO4_Uniform`` and ``GTKV_4Bit_SO4_LoopWorkbench`` have
    bit-identical 4-bit SO(4)-rotated caches at token 14,336, so they share the 0..14,336 prefill
    and fork only for the final 2,048 tokens (8 x 256-token compaction steps 14,592..16,384).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import wilcoxon

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "src", _HERE):
    if (_cand / "mlx_gtkv").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))


def _paired_kl_stats(a: Sequence[float], b: Sequence[float], seed: int = 202692) -> dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(4000, len(diff)))
    boots = np.mean(diff[idx], axis=1)
    if np.allclose(diff, 0.0):
        w_stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        w_stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "n_tokens": int(len(diff)),
        "mean_a": round(float(np.mean(xa)), 6),
        "mean_b": round(float(np.mean(xb)), 6),
        "delta_a_minus_b": round(float(np.mean(diff)), 6),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 6),
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_p": float(f"{p_val:.4e}"),
    }


def _build_stdlib_dense_16k(tok: Any, target_tokens: int = 16384, kl_eval_tokens: int = 96) -> tuple[list[int], list[int], str]:
    """Standalone 100%-unique Python stdlib dense codebase benchmark (0% repetitive log clutter)."""
    stdlib_dir = Path(os.__file__).resolve().parent
    py_files = sorted(
        [p for p in stdlib_dir.glob("*.py") if 3500 <= p.stat().st_size <= 80000],
        key=lambda p: p.name,
    )
    all_ids: list[int] = []
    header = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|># DENSE 100%-UNIQUE PYTHON CODEBASE SNAPSHOT (clutter=0%)\n"
    )
    all_ids.extend(tok.encode(header, add_special_tokens=False))
    needed = target_tokens + kl_eval_tokens + 64
    for p in py_files:
        if len(all_ids) >= needed:
            break
        txt = p.read_text(encoding="utf-8", errors="ignore")
        seg = f"\n# ===== FILE: stdlib/{p.name} =====\n{txt[:6000]}\n"
        all_ids.extend(tok.encode(seg, add_special_tokens=False)[:1200])
    assert len(all_ids) >= target_tokens + kl_eval_tokens
    return all_ids[:target_tokens], all_ids[target_tokens : target_tokens + kl_eval_tokens], "python_stdlib_100pct_unique"


def _load_dense_16k_tokens(tok: Any, wave15_corpus_root: str | None) -> tuple[list[int], list[int], str]:
    if wave15_corpus_root:
        c_root = Path(wave15_corpus_root).expanduser().resolve()
        c_src = c_root / "src"
        if (c_src / "mlx_gtkv" / "corpus.py").is_file():
            import importlib.util

            spec = importlib.util.spec_from_file_location("_w15_corpus", c_src / "mlx_gtkv" / "corpus.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_w15_corpus"] = mod
            spec.loader.exec_module(mod)
            sources, incidents = mod.load_real_repo_sources(c_root)
            bundle = mod.build_dense_unique_benchmark(
                tok,
                target_tokens=16384,
                context_idx=0,
                kl_eval_tokens=96,
                sources=sources,
                incidents=incidents,
            )
            return bundle.prefix_token_ids[:16384], bundle.kl_eval_token_ids[:96], "wave15_locked_dense16k_ctx0"
    return _build_stdlib_dense_16k(tok, target_tokens=16384, kl_eval_tokens=96)


def _clone_hybrid_48_cache(cache: Sequence[Any]) -> list[Any]:
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache, AttentionSinkKVCache, CacheList

    out = []
    for cl in cache:
        kv, conv = cl[0], cl[1]
        if hasattr(kv, "clone_for_continuation"):
            kv_c = kv.clone_for_continuation()
            if hasattr(kv, "use_so4_rotor"):
                kv_c.use_so4_rotor = kv.use_so4_rotor
            if hasattr(kv, "global_visit_spec"):
                kv_c.global_visit_spec = kv.global_visit_spec
        else:
            kv_c = AttentionSinkKVCache(kv.max_size)
            kv_c.offset = int(kv.offset)
            kv_c._end = int(getattr(kv, "_end", kv.offset))
            kv_c._written = int(getattr(kv, "_written", kv_c._end))
            if kv.keys is not None:
                kv_c.keys = mx.array(kv.keys)
                kv_c.values = mx.array(kv.values)
        conv_c = ArraysCache(len(conv.cache))
        conv_c.cache = [mx.array(x) if isinstance(x, mx.array) else x for x in conv.cache]
        if hasattr(conv, "offset"):
            conv_c.offset = conv.offset
        out.append(CacheList(kv_c, conv_c))
    return out


def _eval_cache_materialized(cache: Sequence[Any]) -> None:
    import mlx.core as mx

    targets = []
    for c in cache:
        kv_sub, conv_sub = c[0], c[1]
        if hasattr(kv_sub, "active_kv") and not kv_sub.empty():
            targets.append(kv_sub.active_kv())
        elif getattr(kv_sub, "keys", None) is not None:
            targets.append(kv_sub.keys)
            targets.append(kv_sub.values)
        if hasattr(conv_sub, "state"):
            targets.append(conv_sub.state)
    mx.eval(targets)


def run_waterfill_16k_kl_audit(
    model_dir: Path,
    *,
    out_json: Path,
    wave15_corpus_root: str | None = None,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_gtkv._compat import clear_metal_memory, ensure_mlx_lm_compat
    from mlx_gtkv.config import MLXGTKVConfig
    from mlx_gtkv.inkling2.gt_kv_loop import (
        compact_inkling2_global_caches,
        global_kv_nbytes,
        make_inkling2_gtkv_cache,
        patch_inkling2_gtkv_attention,
        unpatch_inkling2_gtkv_attention,
    )
    from mlx_gtkv.inkling2.gt_quant_moe import load_inkling2_gt_mlx

    ensure_mlx_lm_compat()
    mx.set_memory_limit(16 * (1024**3))
    mx.set_cache_limit(512 * (1024**2))
    mx.reset_peak_memory()

    t_all = time.perf_counter()
    model, processor = load_inkling2_gt_mlx(model_dir)
    lm = model.language_model
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    patch_inkling2_gtkv_attention(model)

    try:
        pf_ids, cont_ids, corpus_tag = _load_dense_16k_tokens(tok, wave15_corpus_root)
        assert len(pf_ids) == 16384 and len(cont_ids) == 96
        corpus_sha = hashlib.sha256(json.dumps({"pf": pf_ids, "cont": cont_ids}).encode()).hexdigest()

        pf_arr = mx.array([pf_ids], dtype=mx.int32)
        cont_arr = mx.array([cont_ids], dtype=mx.int32)
        targets = mx.array(cont_ids[1:], dtype=mx.int32)

        def _continuation_logp(cache_obj: list[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            logits_c = lm(cont_arr, cache=cache_obj).logits[0, :-1, :].astype(mx.float32)
            lse = mx.logsumexp(logits_c, axis=-1, keepdims=True)
            logp = logits_c - lse
            nll_c = -mx.take_along_axis(logp, targets[:, None], axis=-1)[:, 0]
            top1_c = mx.argmax(logp, axis=-1).astype(mx.int32)
            mx.eval(logp, nll_c, top1_c)
            return np.asarray(logp, dtype=np.float32), np.asarray(nll_c, dtype=np.float32), np.asarray(top1_c, dtype=np.int32)

        # 1. Uncompressed_Global_BF16_KV (pre-allocated 8 global buffers, fast 1024-token chunks)
        t0 = time.perf_counter()
        c_bf16, gvs, _ = make_inkling2_gtkv_cache(model, policy="Uncompressed_Global_BF16_KV")
        n_kv_h = int(lm.config.num_key_value_heads)
        hd = int(lm.config.head_dim)
        for gv in gvs:
            kv_g = c_bf16[gv.visit_idx][0]
            kv_g.keys = mx.zeros((1, n_kv_h, 16640, hd), dtype=mx.bfloat16)
            kv_g.values = mx.zeros((1, n_kv_h, 16640, hd), dtype=mx.bfloat16)
            kv_g.offset = 0
            kv_g._end = 0
            kv_g._written = 0
            mx.eval(kv_g.keys, kv_g.values)
        for s in range(0, 16384, 1024):
            _ = lm(pf_arr[:, s : s + 1024], cache=c_bf16, skip_logits=True)
            _eval_cache_materialized(c_bf16)
        bf16_mib = round(global_kv_nbytes(c_bf16, gvs) / (1024.0**2), 3)
        bf16_sizes = [int(c_bf16[gv.visit_idx][0].size()) for gv in gvs]
        ref_logp, ref_nll, ref_top1 = _continuation_logp(c_bf16)
        bf16_s = round(time.perf_counter() - t0, 2)

        # Extract exact top-64 teacher distribution (matching Wave 15 65-bin KL estimator)
        top_k = 64
        part_idx = np.argpartition(-ref_logp, kth=top_k - 1, axis=-1)[:, :top_k]
        rows = np.arange(ref_logp.shape[0])[:, None]
        part_lp = ref_logp[rows, part_idx]
        order = np.argsort(-part_lp, axis=-1)
        r_ids = part_idx[rows, order]
        r_lp = part_lp[rows, order].astype(np.float16).astype(np.float32)
        p_p = np.exp(r_lp)
        p_r = np.clip(1.0 - np.sum(p_p, axis=-1), 1e-7, 1.0)
        del c_bf16, ref_logp
        clear_metal_memory()

        def _score_vs_ref(q_logp: np.ndarray, q_nll: np.ndarray, q_top1: np.ndarray) -> tuple[float, float, float, list[float]]:
            q_lp64 = q_logp[rows, r_ids]
            q_p = np.exp(q_lp64)
            q_r = np.clip(1.0 - np.sum(q_p, axis=-1), 1e-7, 1.0)
            kl_v = np.maximum(np.sum(p_p * (r_lp - q_lp64), axis=-1) + p_r * (np.log(p_r) - np.log(q_r)), 0.0)
            return (
                round(float(np.mean(kl_v)), 6),
                round(float(np.mean(q_nll)), 6),
                round(float(np.mean(q_top1 == ref_top1)), 6),
                [round(float(x), 6) for x in kl_v],
            )

        # 2. GTKV_4Bit_NoRotor (14,560 uniform slots: 14x1024 uncompacted + 8x256 compacted)
        t1 = time.perf_counter()
        c_nr, gvs_nr, meta_nr = make_inkling2_gtkv_cache(
            model, policy="GTKV_4Bit_NoRotor", max_kv_mib=192.0, max_global_slots=14560
        )
        cfg_nr = MLXGTKVConfig(max_kv_size=14560, quantize_bits=4, quantize_group_size=64, use_so4_rotor=False, uniform_layers=True)
        for s in range(0, 14336, 1024):
            _ = lm(pf_arr[:, s : s + 1024], cache=c_nr, skip_logits=True)
            _eval_cache_materialized(c_nr)
        n_comp_nr = 0
        for s in range(14336, 16384, 256):
            _ = lm(pf_arr[:, s : s + 256], cache=c_nr, skip_logits=True)
            _eval_cache_materialized(c_nr)
            r_c = compact_inkling2_global_caches(
                c_nr, gvs_nr, target_budgets=meta_nr["global_budgets"], config=cfg_nr, keep_tail=64, dynamic_waterfill=True
            )
            if r_c.get("compacted"):
                n_comp_nr += 1
        nr_mib = round(global_kv_nbytes(c_nr, gvs_nr) / (1024.0**2), 3)
        nr_sizes = [int(c_nr[gv.visit_idx][0].size()) for gv in gvs_nr]
        nr_logp, nr_nll, nr_top1 = _continuation_logp(c_nr)
        nr_kl, nr_mnll, nr_t1, nr_tok_kl = _score_vs_ref(nr_logp, nr_nll, nr_top1)
        nr_s = round(time.perf_counter() - t1, 2)
        del c_nr, nr_logp
        clear_metal_memory()

        # 3 & 4. Shared SO(4) 0..14,336 prefill -> fork into GTKV_4Bit_SO4_Uniform & GTKV_4Bit_SO4_LoopWorkbench
        t2 = time.perf_counter()
        c_so4_base, gvs_wb, meta_wb = make_inkling2_gtkv_cache(
            model, policy="GTKV_4Bit_SO4_LoopWorkbench", max_kv_mib=192.0, max_global_slots=14560
        )
        _, _, meta_un = make_inkling2_gtkv_cache(
            model, policy="GTKV_4Bit_SO4_Uniform", max_kv_mib=192.0, max_global_slots=14560
        )
        for s in range(0, 14336, 1024):
            _ = lm(pf_arr[:, s : s + 1024], cache=c_so4_base, skip_logits=True)
            _eval_cache_materialized(c_so4_base)
        shared_so4_s = time.perf_counter() - t2

        # Fork A: GTKV_4Bit_SO4_Uniform
        t_un = time.perf_counter()
        c_un = _clone_hybrid_48_cache(c_so4_base)
        for gv in gvs_wb:
            c_un[gv.visit_idx][0].max_size = 14560
        cfg_un = MLXGTKVConfig(max_kv_size=14560, quantize_bits=4, quantize_group_size=64, use_so4_rotor=True, uniform_layers=True)
        n_comp_un = 0
        for s in range(14336, 16384, 256):
            _ = lm(pf_arr[:, s : s + 256], cache=c_un, skip_logits=True)
            _eval_cache_materialized(c_un)
            r_c = compact_inkling2_global_caches(
                c_un, gvs_wb, target_budgets=meta_un["global_budgets"], config=cfg_un, keep_tail=64, dynamic_waterfill=True
            )
            if r_c.get("compacted"):
                n_comp_un += 1
        un_mib = round(global_kv_nbytes(c_un, gvs_wb) / (1024.0**2), 3)
        un_sizes = [int(c_un[gv.visit_idx][0].size()) for gv in gvs_wb]
        un_logp, un_nll, un_top1 = _continuation_logp(c_un)
        un_kl, un_mnll, un_t1, un_tok_kl = _score_vs_ref(un_logp, un_nll, un_top1)
        un_s = round(shared_so4_s * 0.5 + (time.perf_counter() - t_un), 2)
        del c_un, un_logp
        clear_metal_memory()

        # Fork B: GTKV_4Bit_SO4_LoopWorkbench (dynamic_waterfill=True)
        t_wb = time.perf_counter()
        c_wb = c_so4_base
        cfg_wb = MLXGTKVConfig(max_kv_size=14560, quantize_bits=4, quantize_group_size=64, use_so4_rotor=True, uniform_layers=False)
        n_comp_wb = 0
        for s in range(14336, 16384, 256):
            _ = lm(pf_arr[:, s : s + 256], cache=c_wb, skip_logits=True)
            _eval_cache_materialized(c_wb)
            r_c = compact_inkling2_global_caches(
                c_wb, gvs_wb, target_budgets=meta_wb["global_budgets"], config=cfg_wb, keep_tail=64, dynamic_waterfill=True
            )
            if r_c.get("compacted"):
                n_comp_wb += 1
        wb_mib = round(global_kv_nbytes(c_wb, gvs_wb) / (1024.0**2), 3)
        wb_sizes = [int(c_wb[gv.visit_idx][0].size()) for gv in gvs_wb]
        wb_logp, wb_nll, wb_top1 = _continuation_logp(c_wb)
        wb_kl, wb_mnll, wb_t1, wb_tok_kl = _score_vs_ref(wb_logp, wb_nll, wb_top1)
        wb_s = round(shared_so4_s * 0.5 + (time.perf_counter() - t_wb), 2)
        peak_gib = round(mx.get_peak_memory() / (1024.0**3), 4)
        del c_wb, wb_logp
        clear_metal_memory()

        total_s = round(time.perf_counter() - t_all, 2)

        # Mandatory water-fill assertions!
        assert sum(wb_sizes) == 8 * 14560, f"Stranded slots in LoopWorkbench @ 16K: {wb_sizes} (sum={sum(wb_sizes)})"
        assert wb_sizes[7] == 11799, f"Expected L23 slots == 11,799 with dynamic_waterfill=True, got {wb_sizes[7]}"
        assert abs(wb_mib - 127.969) < 0.01, f"Expected 127.969 MiB full utilization, got {wb_mib}"
        assert un_sizes == [14560] * 8 and abs(un_mib - 127.969) < 0.01

        import subprocess as _sp

        try:
            _repo_rev = _sp.check_output(
                ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"],
                text=True,
                stderr=_sp.DEVNULL,
            ).strip()
        except Exception:
            _repo_rev = "unknown"

        WAVE15_LOCKED_DENSE16K_SHA256 = "18d8a412e943e1396f26d52a8dc5865ed679f99f25da902af1a263a99d631dd2"
        payload = {
            "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "repo_commit": _repo_rev,
            "waterfill_algorithm_commit": "57df5a0",
            "dynamic_waterfill": True,
            "corpus_tag": corpus_tag,
            "expected_wave15_locked_corpus_sha256": WAVE15_LOCKED_DENSE16K_SHA256,
            "corpus_matches_wave15_locked": bool(corpus_sha == WAVE15_LOCKED_DENSE16K_SHA256),
            "corpus_tokens_sha256": corpus_sha,
            "prefix_tokens": 16384,
            "eval_tokens": int(len(ref_nll)),
            "total_elapsed_s": total_s,
            "peak_metal_gib": peak_gib,
            "waterfill_verification": {
                "asymptotic_target_budgets": meta_wb["global_budgets"],
                "static_pre_fix_16k_sizes": [min(16384, b) for b in meta_wb["global_budgets"]],
                "static_pre_fix_16k_mib": 124.765,
                "static_pre_fix_l23_slots": 11288,
                "static_pre_fix_16k_kl_nats": 0.064587,
                "dynamic_waterfill_16k_sizes": wb_sizes,
                "dynamic_waterfill_16k_total_slots": int(sum(wb_sizes)),
                "dynamic_waterfill_16k_stranded_slots": int(8 * 14560 - sum(wb_sizes)),
                "dynamic_waterfill_16k_mib": wb_mib,
                "dynamic_waterfill_l23_slots": int(wb_sizes[7]),
                "l23_slot_lift": int(wb_sizes[7] - 11288),
            },
            "policies": {
                "Uncompressed_Global_BF16_KV": {
                    "mean_kl_nats": 0.0,
                    "mean_nll_nats": round(float(np.mean(ref_nll)), 6),
                    "top1_agreement": 1.0,
                    "global_kv_mib": bf16_mib,
                    "global_sizes": bf16_sizes,
                    "elapsed_s": bf16_s,
                },
                "GTKV_4Bit_NoRotor": {
                    "mean_kl_nats": nr_kl,
                    "mean_nll_nats": nr_mnll,
                    "top1_agreement": nr_t1,
                    "global_kv_mib": nr_mib,
                    "global_sizes": nr_sizes,
                    "n_compactions": n_comp_nr,
                    "elapsed_s": nr_s,
                },
                "GTKV_4Bit_SO4_Uniform": {
                    "mean_kl_nats": un_kl,
                    "mean_nll_nats": un_mnll,
                    "top1_agreement": un_t1,
                    "global_kv_mib": un_mib,
                    "global_sizes": un_sizes,
                    "n_compactions": n_comp_un,
                    "elapsed_s": un_s,
                },
                "GTKV_4Bit_SO4_LoopWorkbench": {
                    "mean_kl_nats": wb_kl,
                    "mean_nll_nats": wb_mnll,
                    "top1_agreement": wb_t1,
                    "global_kv_mib": wb_mib,
                    "global_sizes": wb_sizes,
                    "n_compactions": n_comp_wb,
                    "elapsed_s": wb_s,
                },
            },
            "paired_comparisons": {
                "so4_uniform_vs_norotor": _paired_kl_stats(un_tok_kl, nr_tok_kl, seed=202693),
                "so4_loop_workbench_waterfill_vs_norotor": _paired_kl_stats(wb_tok_kl, nr_tok_kl, seed=202694),
                "so4_loop_workbench_waterfill_vs_so4_uniform": _paired_kl_stats(wb_tok_kl, un_tok_kl, seed=202695),
            },
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"[waterfill-16k-kl] DONE in {total_s}s | "
            f"NoRotor={nr_kl:.5f} | SO4_Uniform={un_kl:.5f} | SO4_LoopWB(waterfill, L23={wb_sizes[7]})={wb_kl:.5f} nats "
            f"| global_kv={wb_mib} MiB | peak_metal={peak_gib} GiB",
            flush=True,
        )
        return payload
    finally:
        unpatch_inkling2_gtkv_attention(model)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run fast 16K dense-codebase KL & dynamic water-filling audit")
    p.add_argument("--model", type=str, required=True, help="Path to GT_MLX_2bit_DropIn checkpoint")
    p.add_argument("--out-json", type=str, required=True, help="Output JSON path for waterfill_16k_kl_check.json")
    p.add_argument("--wave15-corpus-root", type=str, default=None, help="Optional read-only corpus root for exact Wave 15 dense16k parity")
    args = p.parse_args(argv)

    run_waterfill_16k_kl_audit(
        Path(args.model).expanduser().resolve(),
        out_json=Path(args.out_json).expanduser().resolve(),
        wave15_corpus_root=args.wave15_corpus_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

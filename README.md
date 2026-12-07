# `gt-mlx-inkling2`

**`GT-MLX` Loop-Torque `(2, 3, 4, 6)`-Bit MoE Quantizer & `GT-KV` `8`-Global-Pass `SO(4)` `128K` Cache Engine for Thinking Machines Lab's [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on Apple Silicon**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

Pre-quantized native `mlx-vlm` Drop-In checkpoints & live interactive observatory:
- **1-Click Live Interactive Observatory (Zero-CDN):** [GitHub Pages](https://scasella.github.io/gt-mlx-inkling2/) · [Hugging Face Static Space](https://huggingface.co/spaces/scasella91/Inkling-2-Mini-GT-MLX-Observatory)
- **16 GB / 18 GB Mac Tier (`9.06 GiB` trunk):** [`scasella91/Inkling-2-Mini-GT-MLX-2bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit)
- **24 GB+ Mac Flagship (`11.91 GiB` trunk):** [`scasella91/Inkling-2-Mini-GT-MLX-3bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit)

[![35s Split-Screen Apple Silicon Showcase](./assets/demo_inkling2_gt_mlx_128k.gif)](./assets/demo_inkling2_gt_mlx_128k.mp4)

---

## Highlights (Apple M4 Pro `24 GB` Unified Memory)

1. **Cross-Tier Pareto Inversion (`9.06 GiB` beats `11.91 GiB`):** `GT-MLX 2-bit Drop-In` (`9.061 GiB` disk, `11.52 GiB` Peak Metal measured on `24 GB` M4 Pro — sized for `16 GB / 18 GB` Macs) outperforms `VisualInference/Inkling-2-Mini-MLX-2bit` by **`+16.50 pp`** on `Pooled-400` (`+52.50 pp` on `GSM8K`, `63 vs 0` discordant, `McNemar p = 2.17e-19`, `-31.3%` Teacher `KL`, `32/32` sequences won, `Wilcoxon p = 4.66e-10`) and **beats `VisualInference/Inkling-2-Mini-MLX-3bit` (`11.911 GiB`)** by **`+6.00 pp` on `Pooled-400`** (`80.50%` vs `74.50%`) and **`+25.83 pp` on `GSM8K`** (`91.67%` vs `65.83%`, `31/120` tasks) while saving **`2.85 GiB` disk / `2.84 GiB` Peak Metal**.
2. **24 GB Flagship (`11.91 GiB`):** `GT-MLX 3-bit Drop-In` achieves `0.02133` nats Teacher `KL` (`93.98%` top-1 agreement), `68.75%` `MBPP-Verified pass@1`, `86.67%` `GSM8K` (`+20.83 pp` vs `VI 3-bit`, `p = 1.62e-06`), and `80.25%` `Pooled-400` (`+5.75 pp`, `p = 8.24e-04`) at `29.9 tok/s`.
3. **`128K` `GT-KV` `8`-Global-Pass `SO(4)` `4-Bit` Engine:** Surgically compresses only the `8` global full-attention passes (`L5, L11x3, L17x3, L23`) while leaving all `40` local `1024`-window caches, `48` short-conv `ArraysCache(4)` states, banded relative bias, and learned attention sinks untouched — delivering **`32.1x`** global KV compression (`4,112 -> 127.97 MiB`), **`30/30` (`100.0%`)** multi-needle retrieval across `16K–128K` on 2-bit (`10/10` across `64K–128K` on 3-bit) vs `20/30` (`66.7%`) uncompressed `BF16`, **`2.1x` faster `128K` decode** (`29.4` vs `14.0 tok/s`), flat **`11.38 GiB`** (`2-bit`) / **`14.19 GiB`** (`3-bit`) `128K` Peak Metal, and **`0` stranded slots at `16K`** via `waterfill_active_global_budgets`.
4. **Zero-CDN Interactive Observatory:** Open [`observatory/inkling2_loop_observatory.html`](./observatory/inkling2_loop_observatory.html) locally in any browser (zero external network calls; includes FP64 JS `#rotorSinkTestBtn` verifying exact `SO(128)` + learned-sink invariance `< 1e-12`).

![Pareto Frontier](./assets/chart1_pareto_memory_vs_accuracy.png)
![Head-to-Head Benchmarks](./assets/chart2_paired_benchmarks_and_kl.png)
![Loop-Torque Allocation](./assets/chart3_loop_torque_bit_allocation.png)
![GT-KV 128K Scaling](./assets/chart4_gtkv_128k_long_context.png)

---

## Installation & Quickstart

```bash
git clone https://github.com/scasella/gt-mlx-inkling2.git
cd gt-mlx-inkling2
pip install -e ".[dev]"        # Pure-NumPy/SciPy offline core + tests (0 mlx/torch/transformers imports)
pip install -e ".[mlx,dev]"    # Full Apple Silicon Metal runtime (requires mlx-vlm>=0.8.3 with inkling2 support)
```

> **Runtime Note:** `GT-KV` automatically dispatches fused `quantized_scaled_dot_product_attention(..., sinks=sinks)` on `mlx-vlm` builds that support `sinks=` (e.g., `Neywa-Labs/mlx-vlm@e46fb77`) and falls back cleanly to exact sink-augmented FlashAttention on builds without `sinks=`.

### Generate with `128K` `GT-KV` (`SO(4)` `4-Bit` Global KV Cache)

> **Policy Tip:** Use `--policy GTKV_4Bit_SO4_Uniform` (`0.01880` nats `16K` dense `KL`, `94.74%` top-1 on the `16K` dense prefix check) for **short/medium dense-context coding**, and `--use-gtkv` (`GTKV_4Bit_SO4_LoopWorkbench`, `30/30` multi-needle retrieval across `16K–128K`, `11.38 GiB` Peak Metal @ `128K`) for **long-horizon retrieval**. `--max-kv-mib 128` (default) allocates **`14,560` slots/pass (`127.969 MiB`)**, matching the exact benchmarked configuration.

```bash
# Long-horizon retrieval (LoopWorkbench + SO(4) 4-bit, 14,560 slots/pass = 127.969 MiB):
python scripts/gt_mlx_inkling_cli.py generate \
  --model scasella91/Inkling-2-Mini-GT-MLX-2bit \
  --use-gtkv \
  --max-kv-mib 128 \
  --prompt "Explain how 3x weight-sharing looped MoE layers amplify quantization error."

# Dense-context coding / continuation fidelity (Uniform SO(4) 4-bit, lowest measured 16K KL):
python scripts/gt_mlx_inkling_cli.py generate \
  --model scasella91/Inkling-2-Mini-GT-MLX-2bit \
  --policy GTKV_4Bit_SO4_Uniform \
  --max-kv-mib 128 \
  --prompt "Explain Rank-2 Schur value leverage."
```

### Reproduce Local Quantization (3-Stage Bounded-RAM `<= 12.5 GiB` Peak Metal)
```bash
python scripts/gt_mlx_inkling_cli.py quantize \
  --budget-gib 9.06 \
  --export-dir ~/models/Inkling-2-Mini-GT-MLX-2bit
```

### Inspect Calibrated Loop-Torque & Rebuild Charts
```bash
python scripts/gt_mlx_inkling_cli.py inspect-loop-torque
python scripts/build_release_charts.py
```

### Dynamic `16K` Water-Filling (`57df5a0`) Verification Summary

| `16K` Dense-Codebase Policy (`L = 16,384` + `95` Eval Tokens) | Active Global KV RAM | `L23` Readout Slots | `16K` Dense `KL` (nats) | Top-1 Agreement |
| :--- | :---: | :---: | :---: | :---: |
| `Uncompressed_Global_BF16_KV` (reference) | `520.000 MiB` | `16,384` | `0.00000` | `100.00%` |
| `Sliding_Global_Truncate` (Wave 15 locked) | `192.000 MiB` | `6,144` | `0.07653` | `88.42%` |
| `GTKV_4Bit_NoRotor` (`14,560` uniform) | `127.969 MiB` | `14,560` | `0.02592` | `92.63%` |
| `GTKV_4Bit_SO4_Uniform` (`v1.1`, `14,560` uniform + `SO(4)`) | `127.969 MiB` | `14,560` | `0.01880` | `94.74%` |
| `GTKV_4Bit_SO4_LoopWorkbench` (Wave 15 pre-`57df5a0` static) | `124.765 MiB` (`3.20 MiB` stranded) | `11,288` | `0.06459` | `93.68%` |
| **`GTKV_4Bit_SO4_LoopWorkbench` (`v1.1` `57df5a0` dynamic water-fill)** | **`127.969 MiB` (`0` stranded)** | **`11,799` (`+511`)** | **`0.04602`** | **`89.47%`** |


### Run Automated Verification Suite
```bash
GT_MLX_SKIP_METAL=1 pytest -v tests/   # Pure-NumPy zero-MLX/torch/transformers offline suite + SVG/PNG + Node.js HTML
pytest -v tests/                       # Full suite including Metal GPU toy inkling2_loop (8-pass, SO(4), learned sinks)
```

---

## Attribution & License

Licensed under **Apache-2.0** ([`LICENSE`](./LICENSE), [`NOTICE`](./NOTICE)). Built for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`commit fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, Apache-2.0) by **Thinking Machines Lab**.

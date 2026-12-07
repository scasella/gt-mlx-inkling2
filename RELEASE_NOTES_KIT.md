# Multi-Channel Launch & Publicity Kit (`Inkling-2-Mini` `GT-MLX` + `GT-KV` `v1.1.0`)

> **External Posting Safety:** Nothing in Sections 2–8 has been auto-posted to third-party repos or external social platforms. Copy-paste any draft below directly when you are ready to announce.

---

## 1. Live Public Release URLs & Optional PyPI Publish

- **GitHub Repository & `v1.1.0` Release:** `https://github.com/scasella/gt-mlx-inkling2` · `https://github.com/scasella/gt-mlx-inkling2/releases/tag/v1.1.0`
- **1-Click Live Interactive Observatory (GitHub Pages):** `https://scasella.github.io/gt-mlx-inkling2/`
- **1-Click Live Interactive Observatory (HF Static Space):** `https://huggingface.co/spaces/scasella91/Inkling-2-Mini-GT-MLX-Observatory`
- **HF Model 1 (`16 GB / 18 GB` Mac Tier — `9.061 GiB`):** `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit`
- **HF Model 2 (`24 GB+` Mac Flagship — `11.909 GiB`):** `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit`
- **HF Collection:** `https://huggingface.co/collections/scasella91/inkling-2-mini-gt-mlx-16gb-and-24gb-mac-128k-gt-kv-6b16cfd27e1554201b27ea27`
- **35-Second 1080p Showcase Video (Native X / Reddit Upload):** [`assets/demo_inkling2_gt_mlx_128k.mp4`](./assets/demo_inkling2_gt_mlx_128k.mp4)

Optional 1-line PyPI publish (after setting `UV_PUBLISH_TOKEN`):
```bash
uv publish dist/gt_mlx_inkling2-1.1.0-py3-none-any.whl dist/gt_mlx_inkling2-1.1.0.tar.gz
```

---

## 2. Draft: Hugging Face Hub Post / Article

**Title:** Why Uniform MoE Quantization Breaks on Looped Transformers — `Inkling-2-Mini` `GT-MLX` (`16 GB` & `24 GB` Macs) + `128K` `GT-KV`

When Thinking Machines Lab released [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` total / `5.4B` active, Apache-2.0), its architecture broke the standard quantization recipe: **24 physical layers execute 48 logical passes** (`L0..5` once, `L6..17` **looped `3x`**, `L18..23` once), with `128` experts stored upstream in `NVFP4` (`L0..19`) and `MXFP8` (`L20..23`), plus hybrid `40` local (`1024`-window) + `8` global learned-sink attention passes.

Standard uniform recipes (`8-bit` dense embeddings/vision/attention + flat `2-bit` or `3-bit` MoE experts) spend `1,911.1 MiB` (`1.87 GiB`) on non-MoE dense layers while crushing the `3x`-looped core—where our empirical Jacobian probe measures **`gamma_loop = [1.3741, 1.0382, 1.0]`** error amplification across loop passes.

Today we are releasing two **100% native `mlx_vlm.load` Drop-In checkpoints** (strictly `<=` the exact `.safetensors` byte counts of `VisualInference`'s calibrated GPTQ checkpoints, bundling optional unindexed `mtp.safetensors` matching upstream layout), our standalone Apache-2.0 [`gt-mlx-inkling2`](https://github.com/scasella/gt-mlx-inkling2) engine, and a **1-click Live Interactive Observatory**:

- **Live Observatory (Zero-CDN, In-Browser FP64 `SO(128)` Proof):** [https://scasella.github.io/gt-mlx-inkling2/](https://scasella.github.io/gt-mlx-inkling2/) · [HF Space](https://huggingface.co/spaces/scasella91/Inkling-2-Mini-GT-MLX-Observatory)
- **16 GB / 18 GB Mac Tier (`9.061 GiB` trunk, `11.52 GiB` Peak Metal measured on `24 GB` M4 Pro):** [`scasella91/Inkling-2-Mini-GT-MLX-2bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit)
- **24 GB+ Mac Flagship (`11.909 GiB` trunk, `14.36 GiB` Peak Metal):** [`scasella91/Inkling-2-Mini-GT-MLX-3bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit)

### Key Verified Results (Apple M4 Pro `24 GB`, Locked Wave 15 Campaign A/B + Live `16K` Water-Fill Check)
- **Cross-Tier Inversion:** Our `9.061 GiB` `2-bit` Drop-In beats `VisualInference` `2-bit` by **`+52.50 pp` on `GSM8K`** (`91.67%` vs `39.17%`, `63 vs 0` discordant, `McNemar p = 2.17e-19`), **`+16.50 pp` on `Pooled-400`** (`80.50%` vs `64.00%`, `p = 2.40e-13`), and **`-31.3%` Teacher `KL`** (`32/32` sequences won, `Wilcoxon p = 4.66e-10`)—and **beats `VisualInference` `3-bit` (`11.911 GiB`)** by **`+6.00 pp` on `Pooled-400`** (`80.50%` vs `74.50%`) and **`+25.83 pp` on `GSM8K`** (`91.67%` vs `65.83%`, `31/120` tasks) while saving **`2.85 GiB` disk / `2.84 GiB` Peak Metal**.
- **24 GB Flagship (`11.909 GiB`):** `GT-MLX 3-bit Drop-In` reaches `0.02133` nats Teacher `KL` (`93.98%` top-1), `68.75%` `MBPP-Verified pass@1`, `80.25%` `Pooled-400` (`+5.75 pp`, `p = 8.24e-04`), and `+20.83 pp` on `GSM8K` (`86.67%` vs `65.83%`, `p = 1.62e-06`) at `29.9 tok/s`.
- **`128K` `GT-KV` (`8`-Global-Pass `SO(4)` `4-Bit`):** Leaves all `40` local windows, `48` short-conv states, and learned sinks untouched; compresses global KV **`32.1x`** (`4,112 -> 127.97 MiB` @ `14,560` slots/pass), hits **`30/30` (`100.0%`)** multi-needle retrieval across `16K–128K` on 2-bit (`10/10` across `64K–128K` on 3-bit) vs `20/30` (`66.7%`) uncompressed `BF16` (Rank-2 Schur value leverage evicts repetitive CI logs), runs **`2.1x` faster** at `128K` (`29.4` vs `14.0 tok/s`), and keeps `128K` Peak Metal flat at **`11.38 GiB`** (`2-bit`) / **`14.19 GiB`** (`3-bit`). With `v1.1` dynamic water-filling (`57df5a0`), `16K` uses the full `127.969 MiB` (`0` stranded slots, `L23` `11,288 -> 11,799`) with `16K` dense codebase `KL` = `0.04602` nats (`SO(4)` Uniform: `0.01880` nats, `NoRotor`: `0.02592` nats).
- **Candid Trade-Offs:** `Tool-JSON` (`N=40`) scored `36/40` (`2-bit`) and `37/40` (`3-bit`) vs `40/40` on `VisualInference` (`McNemar p = 0.125` / `0.25`, non-significant). A leading hypothesis is calibration composition (`0` `<|content_invoke_tool_json|>` sequences in the `64 × 512` general-prose/code/math GPTQ calibration set) rather than `4-bit` `embed_tokens` alone, since our `2Bank` ablation shared the exact same `4-bit` `embed_tokens` and hit `40/40`.

*(Embed `assets/demo_inkling2_gt_mlx_128k.mp4` + `assets/chart1..4.png`)*

---

## 3. Draft: `r/LocalLLaMA` Benchmark Breakdown

**Title:** [Release] Loop-Torque `GT-MLX` Quants for `Inkling-2-Mini` (`26.4B / 5.4B` active) on Apple Silicon — `9.06 GiB` 2-bit (`16 GB` Mac tier) beats `11.91 GiB` Uniform 3-bit (`+25.83 pp` GSM8K, `+6.00 pp` Pooled-400) + `128K` `GT-KV` in `11.38 GiB` Metal

**TL;DR:**
- **1-Click Live Interactive Observatory:** [https://scasella.github.io/gt-mlx-inkling2/](https://scasella.github.io/gt-mlx-inkling2/) · [HF Static Space](https://huggingface.co/spaces/scasella91/Inkling-2-Mini-GT-MLX-Observatory)
- **16 GB / 18 GB Mac Tier (`9.061 GiB` main + optional `606.35 MiB` `mtp.safetensors`):** [`scasella91/Inkling-2-Mini-GT-MLX-2bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit) — 100% native `mlx_vlm.load` Drop-In (`29.6 tok/s`, `11.52 GiB` Peak Metal on M4 Pro).
- **24 GB+ Mac Flagship (`11.909 GiB` main + optional `606.35 MiB` `mtp.safetensors`):** [`scasella91/Inkling-2-Mini-GT-MLX-3bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit) — 100% native `mlx_vlm.load` Drop-In (`29.9 tok/s`, `14.36 GiB` Peak Metal on M4 Pro).
- **Code, CLI, Tests & `v1.1.0` Release (Apache-2.0):** [`github.com/scasella/gt-mlx-inkling2`](https://github.com/scasella/gt-mlx-inkling2)

### Why Standard MoE Recipes Underperform on `Inkling-2-Mini`
`Inkling-2-Mini` runs `L6..17` **3 times in a weight-shared loop** (`24 -> 48` logical passes), with `L0..19` upstream in `NVFP4` and `L20..23` in `MXFP8`. Keeping `embed_tokens` + `vision_tower` + `attn` + `lm_head` rigidly at `8-bit` spends `1,911.1 MiB` (`1.87 GiB`) and starves the `3x`-looped core (empirical Jacobian gain `gamma_loop = [1.3741, 1.0382, 1.0]`). By quantizing sparse lookup tables (`embed`/`vision`) to `4-bit`, `self_attn` to `4.23b`/`5.28b`, and `lm_head` to `6-bit`, `GT-MLX` reinvests **`771.5 MiB` (`0.75 GiB` @ 2-bit) / `690.4 MiB` (`0.67 GiB` @ 3-bit)** into `3-bit`/`4-bit` looped `down_proj` and `L14..17` experts via empirical-Bayes `actorder=True` GPTQ—strictly respecting upstream `NVFP4 <= 4b` and `MXFP8 <= 6b` ceilings at **strictly fewer bytes** than `VisualInference`'s calibrated GPTQ checkpoints.

### Paired Benchmarks (`24 GB` M4 Pro, `temp=0.0`, `0` Calib/KL Overlap & Disjoint Eval Suites)
| Model | Main `.safetensors` | Teacher `KL` (32x512) | `GSM8K` (120) | `MBPP` (80) | `ARC+STEM` (160) | `Tool-JSON` (40) | `Pooled-400` | Decode | Peak Metal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VI_Uniform_2bit` | `9.063 GiB` | `0.10930` | `39.17%` | `63.75%` | `73.75%` | `100.0%` | `64.00%` | `28.5 tok/s` | `11.53 GiB` |
| **`GT_MLX_2bit_DropIn`** | **`9.061 GiB`** | **`0.07506`** (`-31.3%`) | **`91.67%`** (`+52.50 pp`) | `62.50%` | **`78.75%`** | `90.0%` (`36/40`) | **`80.50%`** (`+16.50 pp`) | **`29.6 tok/s`** | **`11.52 GiB`** |
| `VI_Uniform_3bit` | `11.911 GiB` | `0.02296` | `65.83%` | `66.25%` | `78.75%` | `100.0%` | `74.50%` | `28.8 tok/s` | `14.37 GiB` |
| **`GT_MLX_3bit_DropIn`** | **`11.909 GiB`** | **`0.02133`** (`-7.1%`) | **`86.67%`** (`+20.83 pp`) | **`68.75%`** | `78.12%` | `92.5%` (`37/40`) | **`80.25%`** (`+5.75 pp`) | **`29.9 tok/s`** | **`14.36 GiB`** |

### `128K` Context on a `24 GB` Mac (`GT-KV` `8`-Global-Pass `SO(4)` `4-Bit`)
Only `8` of `48` passes are global attention (`40` are `1024`-token sliding windows). `GT-KV` applies an orthogonal `SO(4)` `R_128` rotor (exact attention & learned-sink invariance, cutting `4-bit` Key/Value MSE by `24.3%` / `34.4%` and collapsing `L23` Value kurtosis `48.2 -> 0.84`) plus Rank-2 Schur value leverage compaction strictly on those `8` global passes:
- `128K` Global KV: `4,112 MiB` (`4.016 GiB`) -> `127.97 MiB` (**`32.1x`** compression, `14,560` slots/pass)
- `16K–128K` Multi-Needle Codebase + CI-Log Retrieval: **`30/30` (`100%`)** on 2-bit (`10/10` across `64K–128K` on 3-bit) vs `20/30` (`66.7%`) uncompressed `BF16` vs `6/30` (`20%`, `0%` @ `64K/128K`) sliding truncate
- `128K` Decode Speed: **`29.4 tok/s`** vs `14.0 tok/s` uncompressed (**`2.1x` faster**), Peak Metal flat at **`11.38 GiB`** (`2-bit`) / **`14.19 GiB`** (`3-bit`)
- `16K` `100%`-Unique Dense Codebase `KL` (`v1.1` `57df5a0` dynamic water-fill):

| `16K` Dense-Codebase Policy | Active Global KV RAM | `L23` Readout Slots | `16K` Dense `KL` (nats) | Top-1 Agree |
| :--- | :---: | :---: | :---: | :---: |
| `Uncompressed_Global_BF16_KV` (reference) | `520.000 MiB` | `16,384` | `0.00000` | `100.00%` |
| `Sliding_Global_Truncate` (Wave 15 locked) | `192.000 MiB` | `6,144` | `0.07653` | `88.42%` |
| `GTKV_4Bit_NoRotor` (`14,560` uniform) | `127.969 MiB` | `14,560` | `0.02592` | `92.63%` |
| `GTKV_4Bit_SO4_Uniform` (`v1.1`, `14,560` uniform + `SO(4)`) | `127.969 MiB` | `14,560` | `0.01880` | `94.74%` |
| `GTKV_4Bit_SO4_LoopWorkbench` (Wave 15 pre-`57df5a0` static) | `124.765 MiB` (`3.20 MiB` stranded) | `11,288` | `0.06459` | `93.68%` |
| **`GTKV_4Bit_SO4_LoopWorkbench` (`v1.1` `57df5a0` dynamic water-fill)** | **`127.969 MiB` (`0` stranded)** | **`11,799` (`+511`)** | **`0.04602`** | **`89.47%`** |


**Limitations (nothing swept under the rug):**
- `Tool-JSON` (`N=40`) dropped `3–4` strict schema edge cases (`36/40` on 2-bit, `37/40` on 3-bit vs `40/40` on `VI`, `McNemar p = 0.125`/`0.25` n.s.). A leading hypothesis is calibration composition (`0` `<|content_invoke_tool_json|>` sequences in the `64 × 512` general-prose/code/math GPTQ calibration set) rather than `4-bit` `embed_tokens` alone, since our `2Bank` run shared the exact same `4-bit` `embed_tokens` and hit `40/40`.
- All runtime benchmarks were measured on a `24 GB` Apple M4 Pro (`16 GB` Mac tier fit is estimated from the `11.52 GiB` / `11.38 GiB` Peak Metal working set).

*(Upload `assets/demo_inkling2_gt_mlx_128k.mp4` directly or attach `chart1..4.png`)*

---

## 4. Draft: 4-Bullet X Thread

1. **1/4 — Loop-Torque `GT-MLX` for Thinking Machines Lab's `Inkling-2-Mini` (`26.4B / 5.4B` active) on Apple Silicon:** Standard `8-bit dense + flat 2-bit MoE` quants break on `3x`-looped transformers (`24 -> 48` passes, empirical Jacobian gain `gamma_loop = [1.3741, 1.0382, 1.0]`). Reinvesting `771.5 MiB` (2b) / `690.4 MiB` (3b) from `4b` sparse `embed`/`vision` & `6b` `lm_head` into `3b`/`4b` looped core experts flips the Pareto frontier. *(Attach `assets/demo_inkling2_gt_mlx_128k.mp4` — 35s 1080p split-screen showcase!)*
2. **2/4 — Cross-Tier Inversion on M4 Pro (`N=400`, locked Wave 15 eval):** Our `9.061 GiB` `2-bit` Drop-In (`11.52 GiB` Peak Metal, `16 GB` Mac tier) beats uniform `2-bit` by `+52.50 pp` on `GSM8K` (`p = 2.17e-19`) and `-31.3%` Teacher `KL` (`32/32` seqs won), AND beats uniform `3-bit` (`11.911 GiB`) by `+6.00 pp` on `Pooled-400` (`80.50%` vs `74.50%`) and `+25.83 pp` on `GSM8K` while saving `2.85 GiB` disk / `2.84 GiB` Metal. Candid caveat: `Tool-JSON` `36/40` vs `40/40` (`p = 0.125` n.s.). *(Attach `chart1_pareto_memory_vs_accuracy.png` & `chart3_loop_torque_bit_allocation.png`)*
3. **3/4 — `128K` Context in `11.38 GiB` Metal with `GT-KV`:** Compressing only the `8` global passes with an `SO(4)` `R_128` rotor (`-24.3%` Key / `-34.4%` Value MSE, `L23` kurtosis `48.21 -> 0.84`) + Rank-2 Schur value leverage cuts `128K` global KV `32.1x` (`4,112 -> 127.97 MiB`, `14,560` slots/pass), runs `2.1x` faster (`29.4` vs `14.0 tok/s`), and scores `30/30` (`100%`) multi-needle retrieval vs `20/30` uncompressed BF16. *(Attach `chart4_gtkv_128k_long_context.png`)*
4. **4/4 — 100% Native `mlx_vlm.load` Drop-In + 1-Click Live Observatory (Apache-2.0) — built on Apple MLX & `mlx-vlm` (shout-out to @awnihannun & @Prince_Canuma for the MLX ecosystem!):**
   - Live Interactive Observatory: `https://scasella.github.io/gt-mlx-inkling2/` (mirror: `https://huggingface.co/spaces/scasella91/Inkling-2-Mini-GT-MLX-Observatory`)
   - `16 GB` Mac Tier (`9.061 GiB`): `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit`
   - `24 GB+` Mac Flagship (`11.909 GiB`): `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit`
   - Code & `v1.1.0` Release: `https://github.com/scasella/gt-mlx-inkling2`

---

## 5. Draft: Hacker News (`Show HN`)

- **Exact Title (`73` chars `<= 80`):** `Show HN: GT-MLX and 128K GT-KV for Inkling-2-Mini (26.4B Looped MoE) on Mac`
- **Target URL:** `https://github.com/scasella/gt-mlx-inkling2`

**Author Top Comment (paste immediately after submitting):**
> Hi HN — author here. When Thinking Machines Lab open-sourced `Inkling-2-Mini` (`26.4B` total / `5.4B` active, Apache-2.0), we noticed something surprising when quantizing it for Apple Silicon (`mlx-vlm`): its `24` physical layers actually execute **`48` logical passes** because layers `L6..17` run in a **`3x` weight-shared loop**, with `L0..19` upstream in `NVFP4` and `L20..23` in `MXFP8`, plus `40` local (`1024`-window) and `8` global learned-sink attention passes.
>
> Standard MLX community quantization recipes hold `embed_tokens`, `vision_tower`, `self_attn`, and `lm_head` rigidly at `8-bit` (`1,911.1 MiB`) while crushing all `3x`-looped MoE experts flat to `2-bit` or `3-bit`. Measuring the empirical 3-pass Jacobian gain (`gamma_loop = [1.3741, 1.0382, 1.0]`), we found that quantizing sparse lookup tables (`embed_tokens`/`vision_tower`) to `4-bit`, `self_attn` to `4.23b`/`5.28b`, and `lm_head` to `6-bit` frees **`771.5 MiB` (`2-bit`) / `690.4 MiB` (`3-bit`)** to reinvest directly into `3-bit`/`4-bit` looped core experts (`L8..17` `down_proj` and `L14..17`) via empirical-Bayes `actorder=True` GPTQ—strictly respecting upstream `NVFP4 <= 4b` and `MXFP8 <= 6b` ceilings and staying strictly under `VisualInference`'s `.safetensors` byte caps.
>
> On a `24 GB` Apple M4 Pro (locked Wave 15 eval, `temp=0.0`, `0` calib/KL hash & 64-char shingle overlap):
> - Our `9.061 GiB` `2-bit` Drop-In (`11.52 GiB` Peak Metal — sized for `16 GB` Macs, `100%` native `mlx_vlm.load`) beats uniform `2-bit` by `+52.50 pp` on `GSM8K` (`p = 2.17e-19`) and `-31.3%` Teacher `KL` (`32/32` sequences won), and beats uniform `3-bit` (`11.911 GiB`) by **`+25.83 pp` on `GSM8K`** (`91.67%` vs `65.83%`) and **`+6.00 pp` on `Pooled-400`** (`80.50%` vs `74.50%`) while saving `2.85 GiB` disk / `2.84 GiB` Peak Metal.
> - Our `11.909 GiB` `3-bit` Flagship hits `0.02133` nats Teacher `KL`, `68.75%` `MBPP-Verified pass@1`, and `80.25%` `Pooled-400` at `29.9 tok/s`.
> - For `128K` context, `GT-KV` touches only the `8` global attention passes (leaving all `40` local windows, `48` short-conv states, and learned attention sinks untouched), applying an orthogonal `SO(4)` `R_128` rotor (Key MSE `-24.3%`, Value MSE `-34.4%`, `L23` Value kurtosis `48.21 -> 0.84`) + Rank-2 Schur value leverage compaction. That cuts `128K` global KV `32.1x` (`4,112 -> 127.97 MiB`, `14,560` slots/pass), runs `2.1x` faster (`29.4` vs `14.0 tok/s`), keeps `128K` Peak Metal flat at `11.38 GiB`, and actually beats uncompressed BF16 on `16K–128K` codebase + CI-log multi-needle retrieval (**`30/30` vs `20/30`**) because Rank-2 Schur leverage prunes repetitive CI heartbeat clutter that dilutes full-BF16 softmax.
>
> **Candid caveat:** On strict `Tool-JSON` (`N=40`), `GT-MLX` scored `36/40` (`2-bit`) and `37/40` (`3-bit`) vs `40/40` for `VisualInference` (`McNemar p = 0.125`/`0.25`, non-significant)—our leading hypothesis is calibration composition (`0` `<|content_invoke_tool_json|>` sequences in the `64 × 512` general-prose/code/math calibration corpus, since our `2Bank` ablation shared identical `4-bit` `embed_tokens` and hit `40/40`).
>
> There's also a zero-CDN interactive observatory (with a live FP64 JS check of `SO(128)` + learned-sink invariance `< 1e-12`): `https://scasella.github.io/gt-mlx-inkling2/` (HF Space mirror: `https://huggingface.co/spaces/scasella91/Inkling-2-Mini-GT-MLX-Observatory`). Happy to answer any questions about MLX, looped-MoE quantization, or `SO(4)` KV compaction!

---

## 6. Draft: `r/mlx` & `r/MacLLM` Mac-Tier Quickstart Post

**Title:** Running `Inkling-2-Mini` (`26.4B / 5.4B` active) on `16 GB` & `24 GB` Macs with Native `mlx-vlm` Drop-In Quants + `128K` `GT-KV` (`11.38 GiB` Metal)

If you want to run Thinking Machines Lab's `Inkling-2-Mini` (`26.4B` total / `5.4B` active looped MoE) natively on Apple Silicon, here are two Apache-2.0 Loop-Torque `GT-MLX` Drop-In checkpoints (`100%` standard `mlx_vlm.load`, zero custom model code) plus a `128K` `GT-KV` CLI:

- **`16 GB / 18 GB` Mac Tier (`9.061 GiB` trunk, `11.52 GiB` Peak Metal measured on `24 GB` M4 Pro):** `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit` — beats uniform 3-bit (`11.911 GiB`) by `+25.83 pp` on `GSM8K` (`91.67%` vs `65.83%`) and `+6.00 pp` on `Pooled-400` (`80.50%` vs `74.50%`) at `29.6 tok/s`.
- **`24 GB+` Mac Flagship (`11.909 GiB` trunk, `14.36 GiB` Peak Metal):** `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit` — lowest Teacher `KL` (`0.02133` nats), `68.75%` `MBPP-Verified`, `80.25%` `Pooled-400`, `29.9 tok/s`.
- **1-Click Live Interactive Observatory:** `https://scasella.github.io/gt-mlx-inkling2/` · `https://huggingface.co/spaces/scasella91/Inkling-2-Mini-GT-MLX-Observatory`

### Copy-Paste Quickstarts
```bash
# 1. Install CLI & 128K GT-KV engine (Apple Silicon):
git clone https://github.com/scasella/gt-mlx-inkling2.git && cd gt-mlx-inkling2
pip install -e ".[mlx]"

# 2. 16 GB / 18 GB Mac Tier — 128K long-horizon retrieval (127.97 MiB Global KV, 11.38 GiB Peak Metal @ 128K):
gt-mlx-inkling generate \
  --model scasella91/Inkling-2-Mini-GT-MLX-2bit \
  --use-gtkv --max-kv-mib 128 \
  --prompt "Explain how 3x weight-sharing looped MoE layers amplify quantization error."

# 3. 24 GB+ Mac Flagship — dense-context coding (SO(4) Uniform, 0.0188 nats 16K KL, 94.74% top-1):
gt-mlx-inkling generate \
  --model scasella91/Inkling-2-Mini-GT-MLX-3bit \
  --policy GTKV_4Bit_SO4_Uniform --max-kv-mib 128 \
  --prompt "Write a vectorized Rank-2 Schur leverage scorer in MLX."
```

*(Note: candid caveat — `Tool-JSON` scored `36/40` on 2-bit and `37/40` on 3-bit vs `40/40` on `VisualInference`, `McNemar p = 0.125`/`0.25` n.s.; all hardware numbers measured on a `24 GB` M4 Pro.)*

---

## 7. Draft: Discord Blurbs

### Apple MLX Discord (`#showcase`)
> Shipped **`gt-mlx-inkling2` `v1.1.0`** (Apache-2.0) — native `mlx-vlm` Loop-Torque `(2, 3, 4, 6)`-bit MoE checkpoints + an `8`-global-pass `SO(4)` `4-bit` `128K` `GT-KV` engine for Thinking Machines Lab's `Inkling-2-Mini` (`26.4B / 5.4B` active, `24 -> 48` looped passes):
> - **`9.061 GiB` 2-bit Drop-In** (`11.52 GiB` Peak Metal on M4 Pro, `16 GB` Mac tier) beats uniform `3-bit` (`11.911 GiB`) by **`+25.83 pp` GSM8K** (`91.67%` vs `65.83%`) and **`+6.00 pp` Pooled-400** (`80.50%` vs `74.50%`) at `29.6 tok/s`, using standard `mlx_vlm.load` (`1` fused `gather_qmm`, `0` custom model code).
> - **`128K` `GT-KV`** compresses only the `8` global passes `32.1x` (`4,112 -> 127.97 MiB`, `14,560` slots/pass), leaves `40` local windows / `48` conv states / learned sinks untouched, runs `2.1x` faster (`29.4` vs `14.0 tok/s`), and hits `30/30` multi-needle retrieval vs `20/30` BF16 in `11.38 GiB` Peak Metal.
> - Repo: `https://github.com/scasella/gt-mlx-inkling2` | 2-bit: `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit` | 3-bit: `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit` | Live Observatory: `https://scasella.github.io/gt-mlx-inkling2/`

### Latent Space Discord
> Open-sourced **`gt-mlx-inkling2`** (Apache-2.0) for running Thinking Machines Lab's looped MoE `Inkling-2-Mini` (`26.4B / 5.4B` active, `L6..17` looped `3x` -> `48` passes) on MacBook Pros:
> - Measuring the `3x`-loop Jacobian gain (`gamma_loop = [1.3741, 1.0382, 1.0]`) and reinvesting `771.5 MiB` from `4-bit` sparse `embed`/`vision` & `6-bit` `lm_head` into `3-bit` looped core experts yields a **`9.061 GiB` 2-bit native MLX checkpoint** that beats uniform `3-bit` (`11.911 GiB`) by **`+25.83 pp` GSM8K** and **`+6.00 pp` Pooled-400** (`29.6 tok/s`, candid `Tool-JSON` caveat `36/40` vs `40/40`, `p = 0.125` n.s.).
> - Companion `8`-global-pass `SO(4)` `4-bit` `GT-KV` engine runs `128K` context in `11.38 GiB` Metal (`32.1x` global KV compression, `2.1x` faster decode, `30/30` vs `20/30` BF16 retrieval).
> - Code: `https://github.com/scasella/gt-mlx-inkling2` | Interactive Observatory: `https://scasella.github.io/gt-mlx-inkling2/` | HF Collection: `https://huggingface.co/collections/scasella91/inkling-2-mini-gt-mlx-16gb-and-24gb-mac-128k-gt-kv-6b16cfd27e1554201b27ea27`

---

## 8. Staged Upstream Community Discussion Drafts *(Manual Copy-Paste Only — Never Auto-Posted)*

### 8.1 `thinkingmachines/Inkling-2-Mini` (Hugging Face Community Tab)
**Title:** Community Apple Silicon MLX Loop-Torque Quants (`9.06 GiB` 2-bit & `11.91 GiB` 3-bit) + `128K` `GT-KV` Engine (Apache-2.0)

> Thank you to the Thinking Machines Lab team for releasing `Inkling-2-Mini` under Apache-2.0! We built and benchmarked two native `mlx-vlm` Drop-In checkpoints (`100%` standard `mlx_vlm.load`, strictly respecting upstream `NVFP4 <= 4-bit` on `L0..19` and `MXFP8 <= 6-bit` on `L20..23` with unindexed `mtp.safetensors` preserved) tailored specifically to the `3x` weight-shared `L6..17` loop (`gamma_loop = [1.3741, 1.0382, 1.0]`) and hybrid `40`-local / `8`-global learned-sink attention:
> - **`16 GB / 18 GB` Mac Tier (`9.061 GiB`):** `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit` (`91.67%` GSM8K, `80.50%` Pooled-400, `11.52 GiB` Peak Metal, `29.6 tok/s` on `24 GB` M4 Pro; candid caveat: `Tool-JSON` `36/40`, `p = 0.125` n.s.)
> - **`24 GB+` Mac Flagship (`11.909 GiB`):** `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit` (`0.02133` nats KL, `68.75%` MBPP-Verified, `80.25%` Pooled-400, `14.36 GiB` Peak Metal, `29.9 tok/s`)
> - **Standalone `128K` `GT-KV` Engine & Live Observatory (Apache-2.0):** `https://github.com/scasella/gt-mlx-inkling2` · `https://scasella.github.io/gt-mlx-inkling2/`
>
> Both checkpoints include full Apache-2.0 `LICENSE` & `NOTICE` attribution to Thinking Machines Lab (`commit fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`).

### 8.2 `Blaizzy/mlx-vlm` (GitHub Discussions / Showcase + `mlx-community` Mirror Note)
**Title:** [Showcase] Native `mlx-vlm` Drop-In Loop-Torque Quantizer & `128K` `SO(4)` `GT-KV` Cache for `Inkling-2-Mini` (`inkling2_loop`)

> Sharing a native `mlx-vlm` (`inkling2_loop`) open-source release built on Apple Silicon (`24 GB` M4 Pro):
> - **Drop-In Checkpoints (`mlx_vlm.load` compatible, zero custom model code):**
>   - `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit` (`9.061 GiB` trunk, `11.52 GiB` Peak Metal, `29.6 tok/s`, `+25.83 pp` GSM8K & `+6.00 pp` Pooled-400 over uniform 3-bit)
>   - `https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit` (`11.909 GiB` trunk, `14.36 GiB` Peak Metal, `29.9 tok/s`, `0.02133` nats Teacher KL, `68.75%` MBPP-Verified)
> - **`GT-KV` `8`-Global-Pass `SO(4)` `4-Bit` Adapter (`gt_kv_loop.py`):** Compresses only the `8` global passes (`32.1x` global KV reduction at `128K`: `4,112 -> 127.97 MiB` / `14,560` slots/pass), preserves all `40` local `AttentionSinkKVCache` windows, `48` `ArraysCache(4)` conv states, and query-dependent learned sinks, and automatically falls back to exact sink-augmented `mx.fast.scaled_dot_product_attention` on `mlx-vlm` builds whose `quantized_scaled_dot_product_attention` lacks a `sinks=` parameter.
> - **Code, Wheel & Live Observatory:** `https://github.com/scasella/gt-mlx-inkling2` · `https://scasella.github.io/gt-mlx-inkling2/`
> - **`mlx-community` Mirror Note:** Both checkpoints are Apache-2.0 with `library_name: mlx`, `base_model: thinkingmachines/Inkling-2-Mini`, and `base_model_relation: quantized` — happy to mirror or transfer copies under `mlx-community` if useful to the community!

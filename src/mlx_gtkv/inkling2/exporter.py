"""Standalone 3-Stage Bounded-RAM Calibrator & ``GT-MLX`` Checkpoint Exporter for ``Inkling-2-Mini``.

Streams ``thinkingmachines/Inkling-2-Mini`` (18.19 GiB trunk + optional 606 MiB ``mtp.safetensors``)
in three isolated stages (``<= 12.5 GiB`` Peak Metal on 24 GB Apple Silicon) and exports strict
byte-capped ``GT-MLX-DropIn`` (100% unmodified ``mlx_vlm.load`` compatible) or ``GT-MLX-2Bank``
checkpoints without polluting ``~/.cache/huggingface/hub`` or external artifact directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

UPSTREAM_REPO = "thinkingmachines/Inkling-2-Mini"
UPSTREAM_COMMIT_SHA = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

VI_2BIT_EXACT_BYTES = 9_731_607_887
VI_3BIT_EXACT_BYTES = 12_789_255_425

N_CALIB_SEQS = 64
CALIB_SEQ_LEN = 512
N_KL_SEQS = 32
KL_SEQ_LEN = 512
MAX_SHARD_BYTES = 2_600_000_000

HF_GITATTRIBUTES = """*.7z filter=lfs diff=lfs merge=lfs -text
*.arrow filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
*.bz2 filter=lfs diff=lfs merge=lfs -text
*.ckpt filter=lfs diff=lfs merge=lfs -text
*.ftz filter=lfs diff=lfs merge=lfs -text
*.gz filter=lfs diff=lfs merge=lfs -text
*.h5 filter=lfs diff=lfs merge=lfs -text
*.joblib filter=lfs diff=lfs merge=lfs -text
*.lfs.* filter=lfs diff=lfs merge=lfs -text
*.mlmodel filter=lfs diff=lfs merge=lfs -text
*.model filter=lfs diff=lfs merge=lfs -text
*.msgpack filter=lfs diff=lfs merge=lfs -text
*.npy filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
*.onnx filter=lfs diff=lfs merge=lfs -text
*.ot filter=lfs diff=lfs merge=lfs -text
*.parquet filter=lfs diff=lfs merge=lfs -text
*.pb filter=lfs diff=lfs merge=lfs -text
*.pickle filter=lfs diff=lfs merge=lfs -text
*.pkl filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.rar filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
saved_model/**/* filter=lfs diff=lfs merge=lfs -text
*.tar.* filter=lfs diff=lfs merge=lfs -text
*.tar filter=lfs diff=lfs merge=lfs -text
*.tflite filter=lfs diff=lfs merge=lfs -text
*.tgz filter=lfs diff=lfs merge=lfs -text
*.wasm filter=lfs diff=lfs merge=lfs -text
*.xz filter=lfs diff=lfs merge=lfs -text
*.zip filter=lfs diff=lfs merge=lfs -text
*.zst filter=lfs diff=lfs merge=lfs -text
*tfevents* filter=lfs diff=lfs merge=lfs -text
tokenizer.json filter=lfs diff=lfs merge=lfs -text
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def free_ssd_gib(path: Path = Path("/tmp")) -> float:
    p = path if path.exists() else Path("/tmp")
    return round(shutil.disk_usage(p).free / (1024.0**3), 2)


def assert_min_free_ssd(min_gib: float = 22.0, path: Path = Path("/tmp")) -> float:
    avail = free_ssd_gib(path)
    if avail < min_gib:
        raise RuntimeError(f"SSD guardrail triggered: {avail:.2f} GiB free < {min_gib:.2f} GiB minimum!")
    return avail


def init_metal_limits(limit_gib: float = 16.0) -> None:
    """Enforce hard 16.0 GiB Metal working-set limit + 512 MiB cache pool on 24 GB Macs."""
    import mlx.core as mx
    from mlx_gtkv._compat import ensure_mlx_lm_compat

    ensure_mlx_lm_compat()
    mx.set_memory_limit(int(limit_gib * (1024**3)))
    mx.set_cache_limit(512 * 1024 * 1024)
    mx.reset_peak_memory()


def _ru_maxrss_gib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**3), 4)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safetensors_indexed_disk_bytes(model_dir: Path) -> int:
    """Sum exact on-disk bytes strictly of main indexed ``model-*.safetensors`` shards."""
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wm = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        shards = sorted(set(wm.values()))
        return int(sum((model_dir / sh).stat().st_size for sh in shards if (model_dir / sh).is_file()))
    return int(
        sum(
            p.stat().st_size
            for p in model_dir.glob("model*.safetensors")
            if p.is_file()
        )
    )


def purge_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def download_upstream_inkling2(
    target_dir: Path,
    *,
    hf_cache_dir: Path,
    repo_id: str = UPSTREAM_REPO,
    revision: str | None = UPSTREAM_COMMIT_SHA,
    include_mtp: bool = True,
) -> Path:
    """Download ``thinkingmachines/Inkling-2-Mini`` into ``target_dir``, resolve symlinks, and purge blob cache."""
    assert_min_free_ssd(22.0, target_dir.parent if target_dir.parent.exists() else Path("/tmp"))
    os.environ["HF_HUB_CACHE"] = str(hf_cache_dir)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from huggingface_hub import HfApi, snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    ignore = ["extras/*", ".eval_results/*"]
    if not include_mtp:
        ignore.append("mtp.safetensors")

    resolved_sha = revision
    try:
        info = HfApi().model_info(repo_id=repo_id, revision=revision)
        if getattr(info, "sha", None):
            resolved_sha = str(info.sha)
    except Exception:
        pass

    print(
        f"[download] {repo_id}@{resolved_sha or 'default'} -> {target_dir} "
        f"(include_mtp={include_mtp}, free SSD before: {free_ssd_gib()} GiB)",
        flush=True,
    )
    snapshot_download(
        repo_id=repo_id,
        revision=resolved_sha,
        local_dir=str(target_dir),
        cache_dir=str(hf_cache_dir),
        ignore_patterns=ignore,
    )
    for p in list(target_dir.rglob("*")):
        if p.is_symlink():
            real = p.resolve()
            p.unlink()
            shutil.move(str(real), str(p))
    purge_dir(target_dir / ".cache")
    purge_dir(hf_cache_dir)
    _save_json(
        target_dir / ".gt_mlx_upstream_provenance.json",
        {
            "repo_id": repo_id,
            "requested_revision": revision,
            "resolved_commit_sha": resolved_sha,
        },
    )
    assert_min_free_ssd(22.0, target_dir)
    mtp_b = (target_dir / "mtp.safetensors").stat().st_size if (target_dir / "mtp.safetensors").is_file() else 0
    print(
        f"[download] Done {repo_id} | main_st={safetensors_indexed_disk_bytes(target_dir)/1024**3:.3f} GiB "
        f"| mtp={mtp_b/1024**2:.1f} MiB | free SSD={free_ssd_gib()} GiB",
        flush=True,
    )
    return target_dir


def _build_synthetic_math_derivations(count: int, seed: int, *, tag: str) -> list[str]:
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    for i in range(count):
        lines = [f"# {tag} Mathematical Derivation Set {i:03d}"]
        for j in range(14):
            a, b, c = int(rng.integers(3, 47)), int(rng.integers(2, 31)), int(rng.integers(5, 61))
            if (i + j) % 3 == 0:
                x0 = int(rng.integers(-12, 13))
                y0 = int(rng.integers(-12, 13))
                rhs1 = a * x0 + b * y0
                rhs2 = b * x0 - c * y0
                det = -a * c - b * b
                lines.append(
                    f"Problem {j+1}: Solve {a}x + {b}y = {rhs1} and {b}x - {c}y = {rhs2}. "
                    f"Determinant D = -{a}*{c} - {b}^2 = {det}. By Cramer's rule, "
                    f"x = ({rhs1}*(-{c}) - {b}*{rhs2}) / {det} = {x0}, "
                    f"y = ({a}*{rhs2} - {b}*{rhs1}) / {det} = {y0}. Verification: {a}({x0}) + {b}({y0}) = {rhs1}."
                )
            elif (i + j) % 3 == 1:
                n = int(rng.integers(6, 22))
                s_arith = n * (2 * a + (n - 1) * b) // 2
                lines.append(
                    f"Problem {j+1}: Find the sum of the first {n} terms of the arithmetic sequence with "
                    f"a_1 = {a} and common difference d = {b}. The last term is a_{n} = {a} + {n-1}*{b} = {a+(n-1)*b}. "
                    f"Hence S_{n} = {n} * ({a} + {a+(n-1)*b}) / 2 = {s_arith}."
                )
            else:
                g = math.gcd(a * b + c, b)
                rem = (a * c + b * b) % c
                lines.append(
                    f"Problem {j+1}: Evaluate ({a}*{c} + {b}^2) mod {c}. Since {a}*{c} is divisible by {c}, "
                    f"the remainder equals {b}^2 mod {c} = {b*b} mod {c} = {rem}. "
                    f"Also gcd({a*b+c}, {b}) = gcd({c}, {b}) = {g}."
                )
        texts.append("\n".join(lines))
    return texts


def prepare_calibration_data(
    tokenizer_dir: Path,
    *,
    data_dir: Path,
    art_dir: Path,
    hf_cache_dir: Path,
) -> dict[str, Any]:
    """Build deterministic 64x512 calibration + 32x512 held-out KL corpus with 0-overlap audit."""
    os.environ["HF_HUB_CACHE"] = str(hf_cache_dir / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf_cache_dir / "datasets")
    from datasets import load_dataset
    from transformers import AutoTokenizer

    data_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    wt2_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir=str(hf_cache_dir / "datasets"))
    wt2_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=str(hf_cache_dir / "datasets"))

    def _chunk_token_seqs(texts: list[str], n_seqs: int, seq_len: int) -> tuple[list[list[int]], list[str]]:
        buf: list[int] = []
        seqs: list[list[int]] = []
        raw_strs: list[str] = []
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)
            buf.extend(ids)
            while len(buf) >= seq_len and len(seqs) < n_seqs:
                chunk = buf[:seq_len]
                buf = buf[seq_len:]
                seqs.append(chunk)
                raw_strs.append(tok.decode(chunk, skip_special_tokens=True))
            if len(seqs) >= n_seqs:
                break
        return seqs, raw_strs

    train_paras = [t.strip() for t in wt2_train["text"] if len(t.strip()) >= 250]
    test_paras = [t.strip() for t in wt2_test["text"] if len(t.strip()) >= 250]

    stdlib_dir = Path(os.__file__).resolve().parent
    py_files = sorted(
        [p for p in stdlib_dir.glob("*.py") if 4000 <= p.stat().st_size <= 65000],
        key=lambda p: p.name,
    )
    calib_py_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in py_files[0::2][:32]]
    eval_py_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in py_files[1::2][:24]]

    calib_math_texts = _build_synthetic_math_derivations(24, seed=101, tag="CALIB")
    rng_em = np.random.default_rng(909)
    eval_math_texts = []
    for i in range(16):
        lines = [f"## Evaluation Worksheet {i:02d}: Geometry, Combinatorics & Polynomials"]
        for j in range(14):
            u, v, w = int(rng_em.integers(4, 29)), int(rng_em.integers(3, 23)), int(rng_em.integers(2, 17))
            if (i + j) % 3 == 0:
                area2 = u * v
                hyp2 = u * u + v * v
                lines.append(
                    f"Exercise {j+1}: A right triangle has orthogonal legs {u} cm and {v} cm. "
                    f"Its doubled area equals {u}*{v} = {area2} cm^2 (area = {area2/2:.1f} cm^2), "
                    f"while the squared hypotenuse satisfies c^2 = {u}^2 + {v}^2 = {hyp2}."
                )
            elif (i + j) % 3 == 1:
                comb = math.comb(u, min(w, u - 1))
                lines.append(
                    f"Exercise {j+1}: Selecting an unordered subset of size {min(w, u-1)} from {u} distinct sensors "
                    f"yields C({u}, {min(w, u-1)}) = {comb} possible sensor configurations."
                )
            else:
                p_val = u * (w**3) - v * (w**2) + (u + v) * w - 7
                lines.append(
                    f"Exercise {j+1}: For cubic polynomial P(t) = {u}t^3 - {v}t^2 + {u+v}t - 7 evaluated at t = {w}, "
                    f"Horner nesting yields (({u}*{w} - {v})*{w} + {u+v})*{w} - 7 = {p_val}."
                )
        eval_math_texts.append("\n".join(lines))

    c_wt, c_wt_s = _chunk_token_seqs(train_paras, 32, CALIB_SEQ_LEN)
    c_py, c_py_s = _chunk_token_seqs(calib_py_texts, 16, CALIB_SEQ_LEN)
    c_ma, c_ma_s = _chunk_token_seqs(calib_math_texts, 16, CALIB_SEQ_LEN)
    calib_seqs = c_wt + c_py + c_ma
    calib_domains = ["wikitext2_train"] * len(c_wt) + ["python_stdlib_calib"] * len(c_py) + ["synth_math_calib"] * len(c_ma)
    calib_texts = c_wt_s + c_py_s + c_ma_s
    assert len(calib_seqs) == N_CALIB_SEQS

    _cal_sh: set[str] = set()
    for _t in calib_texts:
        _n = re.sub(r"\s+", " ", _t).strip()
        for _o in range(0, max(0, len(_n) - 64), 32):
            _cal_sh.add(_n[_o : _o + 64])

    def _chunk_disjoint_seqs(texts: list[str], n_seqs: int, seq_len: int) -> tuple[list[list[int]], list[str]]:
        cand_seqs, cand_strs = _chunk_token_seqs(texts, n_seqs * 3, seq_len)
        out_s, out_t = [], []
        for sq, st in zip(cand_seqs, cand_strs):
            nm = re.sub(r"\s+", " ", st).strip()
            hit = any(nm[o : o + 64] in _cal_sh for o in range(0, max(0, len(nm) - 64), 32))
            if not hit:
                out_s.append(sq)
                out_t.append(st)
                if len(out_s) >= n_seqs:
                    break
        return out_s, out_t

    e_wt, e_wt_s = _chunk_disjoint_seqs(test_paras, 16, KL_SEQ_LEN)
    e_py, e_py_s = _chunk_disjoint_seqs(eval_py_texts, 8, KL_SEQ_LEN)
    e_ma, e_ma_s = _chunk_disjoint_seqs(eval_math_texts, 8, KL_SEQ_LEN)
    kl_seqs = e_wt + e_py + e_ma
    kl_domains = ["wikitext2_test"] * len(e_wt) + ["python_stdlib_eval"] * len(e_py) + ["synth_math_eval"] * len(e_ma)
    kl_texts = e_wt_s + e_py_s + e_ma_s
    assert len(kl_seqs) == N_KL_SEQS

    calib_hashes = {_sha256_text(t) for t in calib_texts}
    exact_overlap = sum(1 for et in kl_texts if _sha256_text(et) in calib_hashes)
    shingle_overlap = 0
    for et in kl_texts:
        norm = re.sub(r"\s+", " ", et).strip()
        if any(norm[off : off + 64] in _cal_sh for off in range(0, max(0, len(norm) - 64), 32)):
            shingle_overlap += 1
    assert exact_overlap == 0 and shingle_overlap == 0

    _save_json(data_dir / "calib_seqs.json", {"seqs": calib_seqs, "domains": calib_domains})
    _save_json(data_dir / "kl_eval_seqs.json", {"seqs": kl_seqs, "domains": kl_domains})
    prov = {
        "created_at": _now_iso(),
        "n_calib_seqs": len(calib_seqs),
        "calib_seq_len": CALIB_SEQ_LEN,
        "calib_total_tokens": len(calib_seqs) * CALIB_SEQ_LEN,
        "calib_domain_counts": {d: calib_domains.count(d) for d in sorted(set(calib_domains))},
        "n_kl_eval_seqs": len(kl_seqs),
        "kl_seq_len": KL_SEQ_LEN,
        "kl_total_tokens": len(kl_seqs) * KL_SEQ_LEN,
        "kl_domain_counts": {d: kl_domains.count(d) for d in sorted(set(kl_domains))},
        "calib_eval_exact_hash_overlap": exact_overlap,
        "calib_eval_64char_substring_overlap": shingle_overlap,
        "calib_corpus_sha256": hashlib.sha256(json.dumps(calib_seqs).encode()).hexdigest(),
        "eval_corpus_sha256": hashlib.sha256(json.dumps(kl_seqs).encode()).hexdigest(),
    }
    _save_json(art_dir / "dataset_provenance.json", prov)
    purge_dir(hf_cache_dir)
    print(
        f"[prepare-data] Ready: 64x512 calib (sha256={prov['calib_corpus_sha256'][:16]}...) "
        f"& 32x512 KL (sha256={prov['eval_corpus_sha256'][:16]}...), 0 overlap!",
        flush=True,
    )
    return prov


def _load_stage_sanitized_weights(
    upstream_dir: Path,
    layer_range: range,
    *,
    include_embed: bool = False,
    include_loop_queries: bool = False,
    include_head: bool = False,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_vlm.models.inkling2 import Model, ModelConfig

    cfg_dict = json.loads((upstream_dir / "config.json").read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_dict(cfg_dict)
    raw = mx.load(str(upstream_dir / "model-00001-of-00001.safetensors"))
    layer_set = set(layer_range)
    selected: dict[str, Any] = {}

    for k, v in raw.items():
        if k.startswith("model.llm.layers."):
            li = int(k.split(".")[3])
            if li in layer_set:
                selected[k] = v
        elif k.startswith("model.llm.attn_res.attn_queries."):
            idx = int(k.rsplit(".", 1)[1])
            if (idx + 1) in layer_set:
                selected[k] = v
        elif k.startswith("model.llm.attn_res.mlp_queries."):
            idx = int(k.rsplit(".", 1)[1])
            if idx in layer_set:
                selected[k] = v
        elif include_embed and k in ("model.llm.embed.weight", "model.llm.embed_norm.weight"):
            selected[k] = v
        elif include_loop_queries and k in (
            "model.llm.middle_cycle_cross_pass_queries",
            "model.llm.middle_cycle_cross_pass_kv_queries",
        ):
            selected[k] = v
        elif include_head and k in (
            "model.llm.attn_res.output_query",
            "model.llm.norm.weight",
            "model.llm.unembed.weight",
        ):
            selected[k] = v

    del raw

    class _SanProxy:
        config = model_cfg

    sanitized = Model.sanitize(_SanProxy(), selected)
    del selected
    return sanitized


def _build_stage_decoder_layers(text_cfg: Any, layer_range: range, sanitized: dict[str, Any]) -> dict[int, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.inkling2.language import DecoderLayer
    from mlx_vlm.quantization.nvfp4 import replace_scaled_quantized_linears

    layers: dict[int, Any] = {}
    for li in layer_range:
        layer = DecoderLayer(text_cfg, li)
        prefix = f"language_model.model.layers.{li}."
        sub_w = {k[len(prefix) :]: v for k, v in sanitized.items() if k.startswith(prefix)}
        is_mxfp8 = li >= 20
        q_settings = {"group_size": 32, "bits": 8, "mode": "mxfp8"} if is_mxfp8 else {"group_size": 16, "bits": 4, "mode": "nvfp4"}

        def _pred(p: str, m: Any, qs: dict[str, Any] = q_settings) -> Any:
            if p.startswith("mlp.switch_mlp.") and p.rsplit(".", 1)[-1] in ("gate_proj", "up_proj", "down_proj"):
                return qs
            return False

        nn.quantize(layer, group_size=q_settings["group_size"], bits=q_settings["bits"], mode=q_settings["mode"], class_predicate=_pred)
        replace_scaled_quantized_linears(layer, sub_w)
        layer.load_weights(list(sub_w.items()), strict=True)
        mx.eval(layer.parameters())
        layer.eval()
        layers[li] = layer
    return layers


class _LayerCalibAccumulator:
    def __init__(self, layer_idx: int, n_experts: int, hidden: int, inter: int, n_passes: int) -> None:
        self.layer_idx = layer_idx
        self.n_experts = n_experts
        self.hidden = hidden
        self.inter = inter
        self.n_passes = n_passes
        self.H_gate_up = np.zeros((hidden, hidden), dtype=np.float64)
        self.H_down = np.zeros((inter, inter), dtype=np.float64)
        self.H_attn_q = np.zeros((hidden, hidden), dtype=np.float64)
        self.H_attn_o = np.zeros((24 * 128, 24 * 128), dtype=np.float64)
        self.n_tok_layer = 0
        self.n_tok_down = 0
        self.routing_mass = np.zeros(n_experts, dtype=np.float64)
        self.token_counts = np.zeros(n_experts, dtype=np.int64)
        self.pass_torque_sum = np.zeros((n_passes, n_experts), dtype=np.float64)
        self.pass_tok_count = np.zeros(n_passes, dtype=np.int64)
        self.gate_up_diag_sum = np.zeros((n_experts, hidden), dtype=np.float64)
        self.down_diag_sum = np.zeros((n_experts, inter), dtype=np.float64)
        self.attn_out_energy = 0.0
        self.mlp_out_energy = 0.0

    def update(
        self,
        *,
        pass_idx: int,
        x_attn_in: np.ndarray,
        attn_pre_o: np.ndarray,
        attn_out: np.ndarray,
        x_mlp_in: np.ndarray,
        h_before_mlp: np.ndarray,
        indices: np.ndarray,
        weights: np.ndarray,
        act_mid: np.ndarray,
        expert_out: np.ndarray,
    ) -> None:
        t_cnt = x_mlp_in.shape[0]
        self.n_tok_layer += t_cnt
        self.pass_tok_count[pass_idx] += t_cnt

        x_m = x_mlp_in.astype(np.float32, copy=False)
        x_a = x_attn_in.astype(np.float32, copy=False)
        a_o = attn_pre_o.astype(np.float32, copy=False)
        self.H_gate_up += (x_m.T @ x_m).astype(np.float64)
        self.H_attn_q += (x_a.T @ x_a).astype(np.float64)
        self.H_attn_o += (a_o.T @ a_o).astype(np.float64)
        self.attn_out_energy += float(np.mean(np.sum(attn_out.astype(np.float32) ** 2, axis=-1))) * t_cnt

        h_norm_sq = np.sum(h_before_mlp.astype(np.float32) ** 2, axis=-1) + 1e-6
        e_norm_sq = np.sum(expert_out.astype(np.float32) ** 2, axis=-1)
        rel_tq = ((weights.astype(np.float32) ** 2) * e_norm_sq) / h_norm_sq[:, None]
        self.mlp_out_energy += float(np.sum((weights.astype(np.float32) ** 2) * e_norm_sq))

        idx_flat = indices.reshape(-1)
        w_flat = weights.reshape(-1).astype(np.float64)
        tq_flat = rel_tq.reshape(-1).astype(np.float64)
        np.add.at(self.token_counts, idx_flat, 1)
        np.add.at(self.routing_mass, idx_flat, w_flat)
        np.add.at(self.pass_torque_sum[pass_idx], idx_flat, tq_flat)

        act_flat = act_mid.reshape(-1, self.inter).astype(np.float32, copy=False)
        self.n_tok_down += act_flat.shape[0]
        self.H_down += (act_flat.T @ act_flat).astype(np.float64)

        x_sq = (x_m * x_m).astype(np.float64)
        for k in range(indices.shape[1]):
            np.add.at(self.gate_up_diag_sum, indices[:, k], x_sq)
        act_sq = (act_flat * act_flat).astype(np.float64)
        np.add.at(self.down_diag_sum, idx_flat, act_sq)

    def save_npz(self, out_path: Path) -> None:
        nt = max(1, self.n_tok_layer)
        nt_d = max(1, self.n_tok_down)
        cnt_safe = np.maximum(self.token_counts, 1).astype(np.float64)[:, None]
        pass_div = np.maximum(self.pass_tok_count, 1).astype(np.float64)[:, None]
        np.savez(
            out_path,
            layer_idx=np.int32(self.layer_idx),
            H_gate_up=(self.H_gate_up / float(nt)).astype(np.float32),
            H_down=(self.H_down / float(nt_d)).astype(np.float32),
            H_attn_q=(self.H_attn_q / float(nt)).astype(np.float32),
            H_attn_o=(self.H_attn_o / float(nt)).astype(np.float32),
            routing_mass=(self.routing_mass / float(nt)).astype(np.float32),
            token_counts=self.token_counts.astype(np.int64),
            pass_torque=(self.pass_torque_sum / pass_div).astype(np.float32),
            gate_up_diag=(self.gate_up_diag_sum / cnt_safe).astype(np.float32),
            down_diag=(self.down_diag_sum / cnt_safe).astype(np.float32),
            attn_out_energy=np.float32(self.attn_out_energy / float(nt)),
            mlp_out_energy=np.float32(self.mlp_out_energy / float(nt)),
        )


def _forward_decoder_layer_tapped(
    layer: Any,
    x: Any,
    blocks: list[Any],
    messages: Any,
    acc: _LayerCalibAccumulator | None,
    pass_idx: int,
) -> Any:
    import mlx.core as mx
    from mlx_vlm.models.inkling.language import banded_additive_mask
    from mlx_vlm.models.inkling2.language import _combine_routes, _route
    from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

    if acc is None:
        return layer(x, blocks, cache=None, messages=messages)

    mixed = layer.attention_input(blocks, x) if layer.attention_input is not None else x[..., None, :]
    if layer.is_sliding and messages is None:
        x_q_in = layer.input_layernorm(mixed[..., 0, :]).astype(x.dtype)
        parts = [x_q_in, x_q_in, x_q_in]
    else:
        raw_parts = [mixed[..., min(i, mixed.shape[-2] - 1), :] for i in range(3)]
        if messages is not None:
            raw_parts = [
                layer.controllers[name](part, messages[..., i, :])
                for i, (name, part) in enumerate(zip(("attn", "k", "v"), raw_parts))
            ]
        norms = (
            (layer.input_layernorm,) * 3
            if layer.is_sliding
            else (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)
        )
        parts = [norm(part).astype(x.dtype) for norm, part in zip(norms, raw_parts)]
        x_q_in = parts[0]

    attn_mod = layer.self_attn
    b, length, _ = x_q_in.shape
    cfg = attn_mod.config
    k = attn_mod._project(attn_mod.k_proj, parts[1])
    v = attn_mod._project(attn_mod.v_proj, parts[2])
    if attn_mod.is_sliding:
        k = attn_mod.k_sconv(k, None, None)
        v = attn_mod.v_sconv(v, None, None)
    else:
        k = attn_mod.k_sconv(k, parts[1], None, None)
        v = attn_mod.v_sconv(v, parts[2], None, None)
    q, k, v, r = attn_mod._prepare_heads(x_q_in, k, v)
    if not attn_mod.is_sliding and cfg.log_scaling_n_floor is not None:
        positions = mx.arange(length) + 1
        tau = 1 + cfg.log_scaling_alpha * mx.log(mx.maximum(positions / cfg.log_scaling_n_floor, 1))
        q = (q.astype(mx.float32) * tau[..., None, None]).astype(x_q_in.dtype)
        r = (r.astype(mx.float32) * tau[..., None, None]).astype(x_q_in.dtype)
    q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))

    mask = banded_additive_mask(r, attn_mod.rel_proj.astype(x_q_in.dtype), 0, length, attn_mod.sliding, attn_mod.rel_extent, shape_ref=k)
    sinks = attn_mod.sink_proj(x_q_in).transpose(0, 2, 1)[..., None]
    mask = mx.concatenate([mask, sinks], axis=-1)
    k = mx.concatenate([k, mx.zeros((b, attn_mod.n_kv, 1, attn_mod.head_dim), k.dtype)], axis=2)
    v = mx.concatenate([v, mx.zeros((b, attn_mod.n_kv, 1, attn_mod.head_dim), v.dtype)], axis=2)
    a_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn_mod.head_dim**-0.5, mask=mask)
    a_out = a_out.transpose(0, 2, 1, 3).reshape(b, length, -1)
    attn_pre_o = (a_out.astype(mx.float32) * mx.sigmoid(attn_mod._project(attn_mod.gate_proj, x_q_in).astype(mx.float32))).astype(x_q_in.dtype)
    attn = attn_mod._project(attn_mod.o_proj, attn_pre_o)

    residual = layer.attn_sconv(attn, None, None, residual=None if layer.is_block_boundary else x, output_dtype=mx.float32)
    if layer.is_block_boundary:
        blocks.append(x)
    hidden = layer.mlp_input(blocks, residual)[..., 0, :]
    if messages is not None:
        hidden = layer.controllers["mlp"](hidden, messages[..., 3, :])
    x_mlp_in = layer.post_attention_layernorm(hidden).astype(x.dtype)

    moe = layer.mlp
    indices, weights = _route(x_mlp_in, moe.gate_weight, moe.e_score_correction_bias, moe.top_k, moe.route_scale)
    sw = moe.switch_mlp
    x_exp = mx.expand_dims(x_mlp_in, (-2, -3))
    x_s, idx_s, inv_s = _gather_sort(x_exp, indices)
    x_up = sw.up_proj(x_s, idx_s, sorted_indices=True)
    x_gate = sw.gate_proj(x_s, idx_s, sorted_indices=True)
    act_s = sw.activation(x_up, x_gate)
    down_s = sw.down_proj(act_s, idx_s, sorted_indices=True)
    act_mid = _scatter_unsort(act_s, inv_s, indices.shape).squeeze(-2)
    expert_out = _scatter_unsort(down_s, inv_s, indices.shape).squeeze(-2)
    mlp_out = _combine_routes(expert_out, weights)
    out = layer.mlp_sconv(mlp_out, None, None, residual=residual, output_dtype=x.dtype)

    mx.eval(out, x_q_in, attn_pre_o, attn, x_mlp_in, residual, indices, weights, act_mid, expert_out)
    acc.update(
        pass_idx=pass_idx,
        x_attn_in=np.asarray(x_q_in[0].astype(mx.float32)),
        attn_pre_o=np.asarray(attn_pre_o[0].astype(mx.float32)),
        attn_out=np.asarray(attn[0].astype(mx.float32)),
        x_mlp_in=np.asarray(x_mlp_in[0].astype(mx.float32)),
        h_before_mlp=np.asarray(residual[0].astype(mx.float32)),
        indices=np.asarray(indices[0]),
        weights=np.asarray(weights[0].astype(mx.float32)),
        act_mid=np.asarray(act_mid[0].astype(mx.float32)),
        expert_out=np.asarray(expert_out[0].astype(mx.float32)),
    )
    return out


def run_stage1_calibration(upstream_dir: Path, *, data_dir: Path, calib_dir: Path) -> dict[str, Any]:
    """Stage 1 (embed + L0..5, <= 6 GiB Peak Metal)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.inkling2.config import TextConfig

    init_metal_limits(16.0)
    t0 = time.perf_counter()
    calib_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = json.loads((upstream_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = TextConfig.from_dict(cfg_dict["text_config"])

    sanitized = _load_stage_sanitized_weights(upstream_dir, range(0, 6), include_embed=True)
    embed_tokens = nn.Embedding(text_cfg.vocab_size, text_cfg.hidden_size)
    embed_norm = nn.RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    embed_tokens.load_weights([("weight", sanitized["language_model.model.embed_tokens.weight"])], strict=True)
    embed_norm.load_weights([("weight", sanitized["language_model.model.embed_norm.weight"])], strict=True)
    mx.eval(embed_tokens.parameters(), embed_norm.parameters())
    layers = _build_stage_decoder_layers(text_cfg, range(0, 6), sanitized)
    del sanitized
    mx.clear_cache()

    accs = {li: _LayerCalibAccumulator(li, text_cfg.n_routed_experts, text_cfg.hidden_size, text_cfg.intermediate_size, 1) for li in range(0, 6)}
    calib_seqs = json.loads((data_dir / "calib_seqs.json").read_text())["seqs"]
    kl_seqs = json.loads((data_dir / "kl_eval_seqs.json").read_text())["seqs"]

    def _run_batch(seqs: list[list[int]], tap: bool) -> tuple[np.ndarray, np.ndarray]:
        xs, b0s = [], []
        for si, ids in enumerate(seqs):
            inp = mx.array([ids], dtype=mx.int32)
            x = embed_norm(embed_tokens(inp))
            blocks: list[Any] = []
            for li in range(0, 6):
                x = _forward_decoder_layer_tapped(layers[li], x, blocks, None, accs[li] if tap else None, 0)
            mx.eval(x, blocks[0])
            xs.append(np.asarray(x[0].view(mx.uint16)))
            b0s.append(np.asarray(blocks[0][0].view(mx.uint16)))
            if (si + 1) % 16 == 0:
                mx.clear_cache()
                print(f"[stage1] {'calib' if tap else 'kl'} {si+1}/{len(seqs)} peak_metal={mx.get_peak_memory()/1024**3:.2f} GiB", flush=True)
        return np.stack(xs, axis=0), np.stack(b0s, axis=0)

    c_x, c_b0 = _run_batch(calib_seqs, tap=True)
    np.save(calib_dir / "s1_calib_x_bf16u16.npy", c_x)
    np.save(calib_dir / "s1_calib_b0_bf16u16.npy", c_b0)
    del c_x, c_b0

    k_x, k_b0 = _run_batch(kl_seqs, tap=False)
    np.save(calib_dir / "s1_kl_x_bf16u16.npy", k_x)
    np.save(calib_dir / "s1_kl_b0_bf16u16.npy", k_b0)
    del k_x, k_b0

    for li, acc in accs.items():
        acc.save_npz(calib_dir / f"layer_{li:02d}_stats.npz")

    telemetry = {
        "stage": 1,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_metal_gib": round(mx.get_peak_memory() / (1024.0**3), 4),
        "ru_maxrss_gib": _ru_maxrss_gib(),
    }
    _save_json(calib_dir / "stage1_telemetry.json", telemetry)
    print(f"[stage1] Complete in {telemetry['elapsed_s']}s | peak_metal={telemetry['peak_metal_gib']} GiB", flush=True)
    return telemetry


def run_stage2_calibration(upstream_dir: Path, *, calib_dir: Path) -> dict[str, Any]:
    """Stage 2 (L6..17 x 3 loops, seed=42 Jacobian gamma_loop + 3-pass torque & Hessians)."""
    import mlx.core as mx
    from mlx_vlm.models.inkling2.config import TextConfig

    init_metal_limits(16.0)
    t0 = time.perf_counter()

    cfg_dict = json.loads((upstream_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = TextConfig.from_dict(cfg_dict["text_config"])

    sanitized = _load_stage_sanitized_weights(upstream_dir, range(6, 18), include_loop_queries=True)
    message_queries = sanitized["language_model.model.message_queries"]
    mx.eval(message_queries)
    layers = _build_stage_decoder_layers(text_cfg, range(6, 18), sanitized)
    del sanitized
    mx.clear_cache()

    def _run_loop_core(x_in: Any, b0_in: Any, *, accs: dict[int, _LayerCalibAccumulator] | None, perturb: tuple[int, int, Any] | None = None) -> tuple[Any, list[Any]]:
        prelude = x_in
        prelude_blocks = [b0_in]
        x = prelude
        blocks = prelude_blocks.copy()
        bank = None
        for p in range(3):
            if p > 0:
                states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                x, blocks = prelude, prelude_blocks.copy()
            for li in range(6, 18):
                messages = None
                if bank is not None:
                    q = message_queries[li - 6]
                    sc = (q @ bank.swapaxes(-1, -2)) * (x.shape[-1] ** -0.5)
                    messages = mx.softmax(sc, axis=-1) @ bank
                x = _forward_decoder_layer_tapped(layers[li], x, blocks, messages, accs[li] if accs else None, p)
                if perturb is not None and perturb[0] == p and perturb[1] == li:
                    x = (x.astype(mx.float32) + perturb[2]).astype(x.dtype)
        return x, blocks

    c_x_all = np.load(calib_dir / "s1_calib_x_bf16u16.npy", mmap_mode="r")
    c_b0_all = np.load(calib_dir / "s1_calib_b0_bf16u16.npy", mmap_mode="r")

    print("[stage2] Measuring empirical 3-pass Jacobian amplification gamma_loop (seed=42)...", flush=True)
    rng = np.random.default_rng(42)
    probe_ratios: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for si in range(4):
        x0 = mx.array(np.array(c_x_all[si, :256])).view(mx.bfloat16)[None, :, :]
        b0 = mx.array(np.array(c_b0_all[si, :256])).view(mx.bfloat16)[None, :, :]
        x_clean, _ = _run_loop_core(x0, b0, accs=None, perturb=None)
        mx.eval(x_clean)
        x_clean_f32 = x_clean.astype(mx.float32)
        h_rms = float(mx.sqrt(mx.mean(x0.astype(mx.float32) ** 2)).item())
        eps = 0.015 * max(h_rms, 1e-3)
        for p in (0, 1, 2):
            for pli in (8, 12, 16):
                noise_np = rng.standard_normal((1, 256, text_cfg.hidden_size)).astype(np.float32)
                noise_np = noise_np / max(float(np.sqrt(np.mean(noise_np**2))), 1e-8) * eps
                delta = mx.array(noise_np, dtype=mx.float32)
                x_pert, _ = _run_loop_core(x0, b0, accs=None, perturb=(p, pli, delta))
                mx.eval(x_pert)
                num = float(mx.mean((x_pert.astype(mx.float32) - x_clean_f32) ** 2).item())
                den = max(float(mx.mean(delta * delta).item()), 1e-12)
                probe_ratios[p].append(math.sqrt(num / den))
    raw_gamma = [float(np.mean(probe_ratios[p])) for p in (0, 1, 2)]
    g_ref = max(raw_gamma[2], 1e-6)
    gamma_loop = [round(g / g_ref, 4) for g in raw_gamma]
    print(f"[stage2] Empirical 3-pass Jacobian raw={raw_gamma} -> gamma_loop={gamma_loop}", flush=True)

    accs = {li: _LayerCalibAccumulator(li, text_cfg.n_routed_experts, text_cfg.hidden_size, text_cfg.intermediate_size, 3) for li in range(6, 18)}
    n_c = c_x_all.shape[0]
    s2_c_x, s2_c_b1, s2_c_b2 = [], [], []
    for si in range(n_c):
        x0 = mx.array(np.array(c_x_all[si])).view(mx.bfloat16)[None, :, :]
        b0 = mx.array(np.array(c_b0_all[si])).view(mx.bfloat16)[None, :, :]
        x_out, blks = _run_loop_core(x0, b0, accs=accs)
        mx.eval(x_out, blks[1], blks[2])
        s2_c_x.append(np.asarray(x_out[0].view(mx.uint16)))
        s2_c_b1.append(np.asarray(blks[1][0].view(mx.uint16)))
        s2_c_b2.append(np.asarray(blks[2][0].view(mx.uint16)))
        if (si + 1) % 8 == 0:
            mx.clear_cache()
            print(f"[stage2] calib {si+1}/{n_c} peak_metal={mx.get_peak_memory()/1024**3:.2f} GiB", flush=True)

    np.save(calib_dir / "s2_calib_x_bf16u16.npy", np.stack(s2_c_x, axis=0))
    np.save(calib_dir / "s2_calib_b1_bf16u16.npy", np.stack(s2_c_b1, axis=0))
    np.save(calib_dir / "s2_calib_b2_bf16u16.npy", np.stack(s2_c_b2, axis=0))
    del s2_c_x, s2_c_b1, s2_c_b2

    k_x_all = np.load(calib_dir / "s1_kl_x_bf16u16.npy", mmap_mode="r")
    k_b0_all = np.load(calib_dir / "s1_kl_b0_bf16u16.npy", mmap_mode="r")
    s2_k_x, s2_k_b1, s2_k_b2 = [], [], []
    for si in range(k_x_all.shape[0]):
        x0 = mx.array(np.array(k_x_all[si])).view(mx.bfloat16)[None, :, :]
        b0 = mx.array(np.array(k_b0_all[si])).view(mx.bfloat16)[None, :, :]
        x_out, blks = _run_loop_core(x0, b0, accs=None)
        mx.eval(x_out, blks[1], blks[2])
        s2_k_x.append(np.asarray(x_out[0].view(mx.uint16)))
        s2_k_b1.append(np.asarray(blks[1][0].view(mx.uint16)))
        s2_k_b2.append(np.asarray(blks[2][0].view(mx.uint16)))
        if (si + 1) % 8 == 0:
            mx.clear_cache()

    np.save(calib_dir / "s2_kl_x_bf16u16.npy", np.stack(s2_k_x, axis=0))
    np.save(calib_dir / "s2_kl_b1_bf16u16.npy", np.stack(s2_k_b1, axis=0))
    np.save(calib_dir / "s2_kl_b2_bf16u16.npy", np.stack(s2_k_b2, axis=0))

    for li, acc in accs.items():
        acc.save_npz(calib_dir / f"layer_{li:02d}_stats.npz")

    telemetry = {
        "stage": 2,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_metal_gib": round(mx.get_peak_memory() / (1024.0**3), 4),
        "ru_maxrss_gib": _ru_maxrss_gib(),
        "raw_jacobian_gain": [round(g, 6) for g in raw_gamma],
        "gamma_loop": gamma_loop,
    }
    _save_json(calib_dir / "stage2_telemetry.json", telemetry)
    print(f"[stage2] Complete in {telemetry['elapsed_s']}s | peak_metal={telemetry['peak_metal_gib']} GiB | gamma_loop={gamma_loop}", flush=True)
    return telemetry


def run_stage3_calibration(upstream_dir: Path, *, data_dir: Path, calib_dir: Path, art_dir: Path) -> dict[str, Any]:
    """Stage 3 (L18..23 + norm + lm_head, <= 12.5 GiB Peak Metal)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_gtkv.inkling2.gt_quant_moe import compute_loop_coord_bell_weights
    from mlx_vlm.models.inkling2.config import TextConfig
    from mlx_vlm.models.inkling2.language import AttentionResidual

    init_metal_limits(16.0)
    t0 = time.perf_counter()
    art_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = json.loads((upstream_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = TextConfig.from_dict(cfg_dict["text_config"])

    sanitized = _load_stage_sanitized_weights(upstream_dir, range(18, 24), include_head=True)
    final_input = AttentionResidual(text_cfg)
    final_norm = nn.RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)
    final_input.load_weights([("query", sanitized["language_model.model.final_input.query"])], strict=True)
    final_norm.load_weights([("weight", sanitized["language_model.model.norm.weight"])], strict=True)
    lm_head.load_weights([("weight", sanitized["language_model.lm_head.weight"])], strict=True)
    mx.eval(final_input.parameters(), final_norm.parameters(), lm_head.parameters())
    layers = _build_stage_decoder_layers(text_cfg, range(18, 24), sanitized)
    del sanitized
    mx.clear_cache()

    accs = {li: _LayerCalibAccumulator(li, text_cfg.n_routed_experts, text_cfg.hidden_size, text_cfg.intermediate_size, 1) for li in range(18, 24)}
    H_lm_head = np.zeros((text_cfg.hidden_size, text_cfg.hidden_size), dtype=np.float64)
    n_tok_head = 0

    c_x = np.load(calib_dir / "s2_calib_x_bf16u16.npy", mmap_mode="r")
    c_b0 = np.load(calib_dir / "s1_calib_b0_bf16u16.npy", mmap_mode="r")
    c_b1 = np.load(calib_dir / "s2_calib_b1_bf16u16.npy", mmap_mode="r")
    c_b2 = np.load(calib_dir / "s2_calib_b2_bf16u16.npy", mmap_mode="r")
    for si in range(c_x.shape[0]):
        x = mx.array(np.array(c_x[si])).view(mx.bfloat16)[None, :, :]
        blocks = [
            mx.array(np.array(c_b0[si])).view(mx.bfloat16)[None, :, :],
            mx.array(np.array(c_b1[si])).view(mx.bfloat16)[None, :, :],
            mx.array(np.array(c_b2[si])).view(mx.bfloat16)[None, :, :],
        ]
        for li in range(18, 24):
            x = _forward_decoder_layer_tapped(layers[li], x, blocks, None, accs[li], 0)
        h = final_input(blocks, x)[..., 0, :]
        h_norm = final_norm(h).astype(x.dtype)
        mx.eval(h_norm)
        hn_np = np.asarray(h_norm[0].astype(mx.float32))
        H_lm_head += (hn_np.T @ hn_np).astype(np.float64)
        n_tok_head += hn_np.shape[0]
        if (si + 1) % 16 == 0:
            mx.clear_cache()
            print(f"[stage3] calib {si+1}/{c_x.shape[0]} peak_metal={mx.get_peak_memory()/1024**3:.2f} GiB", flush=True)

    for li, acc in accs.items():
        acc.save_npz(calib_dir / f"layer_{li:02d}_stats.npz")
    np.save(calib_dir / "H_lm_head.npy", (H_lm_head / float(max(1, n_tok_head))).astype(np.float32))

    kl_seqs = json.loads((data_dir / "kl_eval_seqs.json").read_text())["seqs"]
    k_x = np.load(calib_dir / "s2_kl_x_bf16u16.npy", mmap_mode="r")
    k_b0 = np.load(calib_dir / "s1_kl_b0_bf16u16.npy", mmap_mode="r")
    k_b1 = np.load(calib_dir / "s2_kl_b1_bf16u16.npy", mmap_mode="r")
    k_b2 = np.load(calib_dir / "s2_kl_b2_bf16u16.npy", mmap_mode="r")

    cap = float(text_cfg.final_logit_softcapping)
    unpad_v = int(text_cfg.unpadded_vocab_size)
    nll_list = []
    w_head_f32 = lm_head.weight.astype(mx.float32)
    mx.eval(w_head_f32)

    for si in range(len(kl_seqs)):
        x = mx.array(np.array(k_x[si])).view(mx.bfloat16)[None, :, :]
        blocks = [
            mx.array(np.array(k_b0[si])).view(mx.bfloat16)[None, :, :],
            mx.array(np.array(k_b1[si])).view(mx.bfloat16)[None, :, :],
            mx.array(np.array(k_b2[si])).view(mx.bfloat16)[None, :, :],
        ]
        for li in range(18, 24):
            x = layers[li](x, blocks, cache=None, messages=None)
        h = final_input(blocks, x)[..., 0, :]
        h_norm = final_norm(h).astype(x.dtype).astype(mx.float32)
        logits = h_norm[0, :-1, :] @ w_head_f32.T
        if cap:
            logits = mx.tanh(logits / cap) * cap
        logits = logits[:, :unpad_v]
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = logits - lse
        targets = mx.array(kl_seqs[si][1:], dtype=mx.int32)
        tok_nll = -mx.take_along_axis(logp, targets[:, None], axis=-1)[:, 0]
        mx.eval(tok_nll)
        nll_list.append(np.asarray(tok_nll.astype(mx.float32)))
        if (si + 1) % 8 == 0:
            mx.clear_cache()

    teacher_nll_arr = np.stack(nll_list, axis=0)
    for f in calib_dir.glob("s[12]_*_bf16u16.npy"):
        f.unlink(missing_ok=True)

    s1_t = json.loads((calib_dir / "stage1_telemetry.json").read_text())
    s2_t = json.loads((calib_dir / "stage2_telemetry.json").read_text())
    gamma_loop = s2_t["gamma_loop"]
    priors = compute_loop_coord_bell_weights(list(text_cfg.layer_indices), gamma_loop=gamma_loop)
    layers_summary: dict[str, Any] = {}
    for li in range(24):
        d = np.load(calib_dir / f"layer_{li:02d}_stats.npz")
        rm = d["routing_mass"].astype(np.float64)
        pt = d["pass_torque"].astype(np.float64)
        if 6 <= li < 18:
            g_vec = np.array(gamma_loop[: pt.shape[0]], dtype=np.float64)[:, None]
            e_tq = np.sum(g_vec * pt, axis=0)
        else:
            e_tq = np.sum(pt, axis=0)
        rm_sorted = np.sort(rm)
        top8_m = float(np.mean(rm_sorted[-8:]))
        bot8_m = max(float(np.mean(rm_sorted[:8])), 1e-8)
        layers_summary[str(li)] = {
            **priors[li],
            "source_format": "mxfp8" if li >= 20 else "nvfp4",
            "mean_expert_torque": round(float(np.mean(e_tq)), 6),
            "max_expert_torque": round(float(np.max(e_tq)), 6),
            "p90_p10_torque_ratio": round(float(np.percentile(e_tq, 90) / max(np.percentile(e_tq, 10), 1e-8)), 3),
            "max_routing_mass": round(float(np.max(rm)), 6),
            "min_routing_mass": round(float(np.min(rm)), 6),
            "routing_skew_top8_bot8": round(top8_m / bot8_m, 2),
            "attn_out_energy": round(float(d["attn_out_energy"]), 6),
            "mlp_out_energy": round(float(d["mlp_out_energy"]), 6),
            "expert_routing_mass": [round(float(x), 6) for x in rm],
            "expert_torque": [round(float(x), 6) for x in e_tq],
            "pass_mean_torque": [round(float(np.mean(pt[p])), 6) for p in range(pt.shape[0])],
        }

    s3_t = {
        "stage": 3,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_metal_gib": round(mx.get_peak_memory() / (1024.0**3), 4),
        "ru_maxrss_gib": _ru_maxrss_gib(),
    }
    _save_json(calib_dir / "stage3_telemetry.json", s3_t)
    mean_teacher_nll = float(np.mean(teacher_nll_arr))
    max_peak = round(max(s1_t["peak_metal_gib"], s2_t["peak_metal_gib"], s3_t["peak_metal_gib"]), 4)
    assert max_peak <= 12.5, f"3-Stage Peak Metal {max_peak} GiB exceeded 12.5 GiB guardrail!"
    summary = {
        "created_at": _now_iso(),
        "upstream_repo": UPSTREAM_REPO,
        "gamma_loop": gamma_loop,
        "raw_jacobian_gain": s2_t["raw_jacobian_gain"],
        "teacher_eval_mean_nll": round(mean_teacher_nll, 6),
        "teacher_eval_ppl": round(math.exp(mean_teacher_nll), 4),
        "teacher_eval_per_seq_nll": [round(float(x), 6) for x in np.mean(teacher_nll_arr, axis=1)],
        "three_stage_ram_telemetry": [s1_t, s2_t, s3_t],
        "max_stage_peak_metal_gib": max_peak,
        "layers": layers_summary,
    }
    _save_json(calib_dir / "calibration_loop_torque.json", summary)
    _save_json(art_dir / "calibration_loop_torque.json", summary)
    print(
        f"[stage3] Complete in {s3_t['elapsed_s']}s | max_stage_peak={max_peak} GiB | "
        f"teacher_nll={mean_teacher_nll:.4f} (PPL={math.exp(mean_teacher_nll):.2f})",
        flush=True,
    )
    return summary


def build_full_inkling2_specs(
    upstream_dir: Path,
    calib_summary: dict[str, Any],
    *,
    tier_mode: str = "2bit",
) -> tuple[list[Any], int, dict[str, Any]]:
    """Construct complete 358-module ``TensorBudgetSpec`` list + exact unquantized fixed bytes."""
    from mlx_gtkv.inkling2.gt_quant_moe import GROUP_SIZE_INKLING2, TensorBudgetSpec

    cfg_dict = json.loads((upstream_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg_dict["text_config"]
    vc = cfg_dict["vision_config"]
    hidden = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])
    n_exp = int(tc["n_routed_experts"])
    vocab = int(tc["vocab_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    d_rel = int(tc["d_rel"])

    layers_cal = calib_summary["layers"]
    raw_torques = [max(float(layers_cal[str(li)]["mean_expert_torque"]), 1e-8) for li in range(24)]
    offset_geomean = {
        off: float(np.exp(np.mean(np.log([raw_torques[li] for li in range(off, 24, 6)]))))
        for off in range(6)
    }
    moe_active_frac = float(tc.get("num_experts_per_tok", 8)) / float(max(1, n_exp))

    specs: list[TensorBudgetSpec] = []
    for li in range(24):
        lc = layers_cal[str(li)]
        src_fmt = lc["source_format"]
        allowed = (2, 3, 4, 6) if src_fmt == "mxfp8" else (2, 3, 4)
        prior = float(lc["combined_prior"])
        rel_tq = float(np.clip((raw_torques[li] / max(offset_geomean[li % 6], 1e-8)) ** 0.25, 0.75, 1.45))
        e_rm = np.asarray(lc["expert_routing_mass"], dtype=np.float64)
        e_tq = np.asarray(lc["expert_torque"], dtype=np.float64)
        e_imp_tup = tuple(float(x) for x in (e_tq * ((e_rm + 1e-4) ** 0.40)))

        for proj, sh in (
            ("gate_proj", (n_exp, inter, hidden)),
            ("up_proj", (n_exp, inter, hidden)),
            ("down_proj", (n_exp, hidden, inter)),
        ):
            p_boost = 1.65 if proj == "down_proj" else 1.0
            mxfp8_tier_boost = 2.60 if (src_fmt == "mxfp8" and tier_mode == "3bit") else (2.85 if src_fmt == "mxfp8" else 1.0)
            imp = moe_active_frac * prior * rel_tq * p_boost * mxfp8_tier_boost
            specs.append(
                TensorBudgetSpec(
                    module_path=f"language_model.model.layers.{li}.mlp.switch_mlp.{proj}",
                    category="moe",
                    layer_idx=li,
                    proj_name=proj,
                    shape=sh,
                    source_format=src_fmt,
                    allowed_bits=allowed,
                    importance=imp,
                    group_size=GROUP_SIZE_INKLING2,
                    n_experts=n_exp,
                    expert_importance=e_imp_tup,
                )
            )

    attn_shapes = {
        "q_proj": (n_heads * hd, hidden),
        "k_proj": (n_kv * hd, hidden),
        "v_proj": (n_kv * hd, hidden),
        "o_proj": (hidden, n_heads * hd),
        "gate_proj": (n_heads * hd, hidden),
        "r_proj": (n_heads * d_rel, hidden),
    }
    attn_role_mult = {
        "o_proj": 3.00,
        "v_proj": 2.80,
        "k_proj": 2.80,
        "q_proj": 1.40,
        "gate_proj": 0.35,
        "r_proj": 0.25,
    }
    for li in range(24):
        lc = layers_cal[str(li)]
        g_mult = 1.65 if li in (5, 11, 17, 23) else 1.0
        loop_mult = float(lc["loop_gain"])
        for pname, sh in attn_shapes.items():
            specs.append(
                TensorBudgetSpec(
                    module_path=f"language_model.model.layers.{li}.self_attn.{pname}",
                    category="attn",
                    layer_idx=li,
                    proj_name=pname,
                    shape=sh,
                    source_format="bf16",
                    allowed_bits=(4, 6, 8),
                    importance=0.85 * loop_mult * g_mult * attn_role_mult[pname],
                    group_size=GROUP_SIZE_INKLING2,
                )
            )

    specs.append(
        TensorBudgetSpec(
            module_path="language_model.model.embed_tokens",
            category="embed",
            layer_idx=-1,
            proj_name="embed_tokens",
            shape=(vocab, hidden),
            source_format="bf16",
            allowed_bits=(4, 6, 8),
            importance=0.18,
            group_size=GROUP_SIZE_INKLING2,
        )
    )
    specs.append(
        TensorBudgetSpec(
            module_path="language_model.lm_head",
            category="lm_head",
            layer_idx=-1,
            proj_name="lm_head",
            shape=(vocab, hidden),
            source_format="bf16",
            allowed_bits=(4, 6, 8),
            importance=22.0 if tier_mode == "3bit" else 16.0,
            group_size=GROUP_SIZE_INKLING2,
        )
    )

    v_hid = int(vc["hidden_size"])
    v_mlp = int(round(v_hid * float(vc["mlp_ratio"])))
    v_proj_h = int(vc["projection_hidden_dim"])
    v_in_dim = v_hid * (int(vc["adapter_merge_size"]) ** 2)
    for vli in range(int(vc["num_hidden_layers"])):
        for pname, sh in (
            ("self_attn.q_proj", (v_hid, v_hid)),
            ("self_attn.k_proj", (v_hid, v_hid)),
            ("self_attn.v_proj", (v_hid, v_hid)),
            ("self_attn.out_proj", (v_hid, v_hid)),
            ("mlp.fc1", (v_mlp, v_hid)),
            ("mlp.fc2", (v_hid, v_mlp)),
        ):
            specs.append(
                TensorBudgetSpec(
                    module_path=f"vision_tower.layers.{vli}.{pname}",
                    category="vision",
                    layer_idx=vli,
                    proj_name=pname,
                    shape=sh,
                    source_format="bf16",
                    allowed_bits=(4, 6, 8),
                    importance=0.05,
                    group_size=GROUP_SIZE_INKLING2,
                )
            )
    specs.append(
        TensorBudgetSpec(
            module_path="vision_tower.proj_in",
            category="vision",
            layer_idx=-1,
            proj_name="proj_in",
            shape=(v_proj_h, v_in_dim),
            source_format="bf16",
            allowed_bits=(4, 6, 8),
            importance=0.08,
            group_size=GROUP_SIZE_INKLING2,
        )
    )
    specs.append(
        TensorBudgetSpec(
            module_path="vision_tower.proj_out",
            category="vision",
            layer_idx=-1,
            proj_name="proj_out",
            shape=(hidden, v_proj_h),
            source_format="bf16",
            allowed_bits=(4, 6, 8),
            importance=0.08,
            group_size=GROUP_SIZE_INKLING2,
        )
    )

    st_path = upstream_dir / "model-00001-of-00001.safetensors"
    with st_path.open("rb") as f:
        hdr_len = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    quant_raw_suffixes = (
        ".attn.wq_du.weight",
        ".attn.wk_dv.weight",
        ".attn.wv_dv.weight",
        ".attn.wr_du.weight",
        ".attn.wo_ud.weight",
        ".attn.gate_attn.weight",
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.out_proj.weight",
        ".mlp.c_fc.weight",
        ".mlp.c_proj.weight",
    )
    quant_raw_exact = {
        "model.llm.embed.weight",
        "model.llm.unembed.weight",
        "model.visual.proj_in.weight",
        "model.visual.proj_out.weight",
    }
    raw_meta_bytes = 0
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        if ".mlp.experts." in k or k in quant_raw_exact or k.endswith(quant_raw_suffixes):
            continue
        if k.startswith("model.mtp.") or k.startswith("mtp."):
            continue
        s0, s1 = info["data_offsets"]
        raw_meta_bytes += int(s1 - s0)

    return specs, int(raw_meta_bytes), cfg_dict


class _ShardedSafetensorsWriter:
    def __init__(self, out_dir: Path, max_shard_bytes: int = MAX_SHARD_BYTES) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self._buf: dict[str, Any] = {}
        self._buf_bytes = 0
        self._shard_files: list[Path] = []
        self._weight_map: dict[str, str] = {}
        self._total_tensor_bytes = 0

    def add(self, name: str, arr: Any) -> None:
        nbytes = int(arr.nbytes)
        if self._buf and (self._buf_bytes + nbytes > self.max_shard_bytes):
            self._flush()
        self._buf[name] = arr
        self._buf_bytes += nbytes
        self._total_tensor_bytes += nbytes

    def _flush(self) -> None:
        import mlx.core as mx

        if not self._buf:
            return
        idx = len(self._shard_files) + 1
        tmp_name = f"_tmp_shard_{idx:05d}.safetensors"
        tmp_path = self.out_dir / tmp_name
        mx.eval(*self._buf.values())
        mx.save_safetensors(str(tmp_path), self._buf)
        for k in self._buf:
            self._weight_map[k] = tmp_name
        self._shard_files.append(tmp_path)
        self._buf.clear()
        self._buf_bytes = 0
        mx.clear_cache()

    def finalize(self) -> tuple[int, dict[str, str], list[dict[str, Any]]]:
        self._flush()
        n = len(self._shard_files)
        rename_map: dict[str, str] = {}
        total_disk = 0
        shard_hashes: list[dict[str, Any]] = []
        for i, tmp_p in enumerate(self._shard_files, start=1):
            final_name = f"model-{i:05d}-of-{n:05d}.safetensors"
            final_p = self.out_dir / final_name
            tmp_p.rename(final_p)
            rename_map[tmp_p.name] = final_name
            sz = int(final_p.stat().st_size)
            total_disk += sz
            shard_hashes.append({"filename": final_name, "size_bytes": sz, "sha256": _sha256_file(final_p)})
        final_wm = {k: rename_map[v] for k, v in sorted(self._weight_map.items())}
        _save_json(
            self.out_dir / "model.safetensors.index.json",
            {
                "metadata": {"total_size": int(self._total_tensor_bytes)},
                "weight_map": final_wm,
            },
        )
        return int(total_disk), final_wm, shard_hashes


def _real_path(p: Path) -> Path:
    return Path(os.path.realpath(str(p.expanduser())))


def _fs_key_parts(p: Path) -> tuple[str, ...]:
    """Normalized path parts (case-folded on macOS/Windows where paths are case-insensitive)."""
    rp = _real_path(p)
    if sys.platform in ("darwin", "win32"):
        return tuple(part.casefold() for part in rp.parts)
    return tuple(rp.parts)


def _existing_ancestor_ids(p: Path) -> set[tuple[int, int]]:
    """Return ``(st_dev, st_ino)`` identities for ``p`` and every existing ancestor of ``p``."""
    rp = _real_path(p)
    ids: set[tuple[int, int]] = set()
    for cand in (rp, *rp.parents):
        try:
            st = os.stat(cand)
            ids.add((int(st.st_dev), int(st.st_ino)))
        except OSError:
            continue
    return ids


def _same_fs_target(a: Path, b: Path) -> bool:
    """Return True if ``a`` and ``b`` point to the same filesystem location (including case variants)."""
    if _fs_key_parts(a) == _fs_key_parts(b):
        return True
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return False


def _paths_overlap(a: Path, b: Path) -> bool:
    """Return True if ``a`` and ``b`` refer to the same path or either is an ancestor/descendant of the other."""
    pa, pb = _fs_key_parts(a), _fs_key_parts(b)
    if pa == pb:
        return True
    n_min = min(len(pa), len(pb))
    if pa[:n_min] == pb[:n_min]:
        return True
    # Also verify via OS inode identity across existing ancestors (handles symlinks & APFS case-variants)
    try:
        if a.exists():
            st_a = os.stat(a)
            if (int(st_a.st_dev), int(st_a.st_ino)) in _existing_ancestor_ids(b):
                return True
    except OSError:
        pass
    try:
        if b.exists():
            st_b = os.stat(b)
            if (int(st_b.st_dev), int(st_b.st_ino)) in _existing_ancestor_ids(a):
                return True
    except OSError:
        pass
    return False


def _validate_safe_export_dir(
    export_dir: Path,
    upstream_dir: Path,
    *,
    calib_dir: Path | None = None,
    overwrite: bool,
) -> None:
    """Refuse destructive overwrites unless explicitly opted in, and never touch dangerous or input paths."""
    exp_res = _real_path(export_dir)
    home_res = _real_path(Path.home())
    if _same_fs_target(exp_res, Path("/")) or _same_fs_target(exp_res, home_res):
        raise ValueError(f"Refusing unsafe --export-dir {exp_res} (must not be / or home directory).")
    if _paths_overlap(exp_res, upstream_dir):
        raise ValueError(
            f"Refusing unsafe --export-dir {exp_res} (must not equal or nest with upstream_dir {upstream_dir})."
        )
    if calib_dir is not None and _paths_overlap(exp_res, calib_dir):
        raise ValueError(
            f"Refusing unsafe --export-dir {exp_res} (must not equal or nest with calib_dir {calib_dir})."
        )
    if exp_res.exists():
        if not exp_res.is_dir():
            raise FileExistsError(f"--export-dir {exp_res} already exists and is not a directory.")
        if any(exp_res.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite non-empty --export-dir {exp_res}. "
                "Specify an empty/new directory or pass --overwrite explicitly."
            )


def _is_full_commit_sha(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in val)


def _detect_upstream_provenance(
    upstream_dir: Path,
    *,
    upstream_repo: str | None = None,
    upstream_revision: str | None = None,
) -> dict[str, Any]:
    """Return verified upstream provenance without fabricating a commit SHA for arbitrary local folders."""
    prov_file = upstream_dir / ".gt_mlx_upstream_provenance.json"
    if prov_file.is_file():
        try:
            loaded = json.loads(prov_file.read_text(encoding="utf-8"))
            resolved_sha = loaded.get("resolved_commit_sha")
            verified = _is_full_commit_sha(resolved_sha)
            return {
                "upstream_repo": loaded.get("repo_id") or upstream_repo or UPSTREAM_REPO,
                "upstream_commit_sha": resolved_sha if verified else "unverified_resolved_revision",
                "upstream_requested_revision": loaded.get("requested_revision") or upstream_revision,
                "upstream_revision_verified": bool(verified),
            }
        except Exception:
            pass
    cfg_p = upstream_dir / "config.json"
    return {
        "upstream_repo": upstream_repo or f"local:{upstream_dir.name}",
        "upstream_commit_sha": "unverified_local",
        "upstream_requested_revision": upstream_revision,
        "upstream_revision_verified": False,
        "upstream_config_sha256": _sha256_file(cfg_p) if cfg_p.is_file() else None,
    }


def export_gt_mlx_checkpoint(
    upstream_dir: Path,
    calib_dir: Path,
    export_dir: Path,
    *,
    budget_bytes: int,
    architecture: str = "dropin",
    tier_mode: str = "2bit",
    tag: str = "gt_mlx",
    include_mtp: bool = True,
    overwrite: bool = False,
    upstream_repo: str | None = None,
    upstream_revision: str | None = None,
) -> dict[str, Any]:
    """Stream-quantize ``thinkingmachines/Inkling-2-Mini`` into a strict ``<= budget_bytes`` checkpoint."""
    import mlx.core as mx
    from mlx_gtkv.inkling2.gt_quant_moe import (
        GROUP_SIZE_INKLING2,
        allocate_gt_mlx_2bank_budget,
        allocate_gt_mlx_budget,
        gptq_quantize_experts_metal_mx,
        gptq_quantize_matrix_metal_mx,
        summarize_inkling2_allocation,
    )
    from mlx_vlm.models.inkling2 import Model, ModelConfig

    _validate_safe_export_dir(export_dir, upstream_dir, calib_dir=calib_dir, overwrite=overwrite)
    assert_min_free_ssd(22.0, export_dir.parent if export_dir.parent.exists() else Path("/tmp"))
    init_metal_limits(16.0)
    t0 = time.perf_counter()

    calib_json = calib_dir / "calibration_loop_torque.json"
    if not calib_json.is_file():
        raise FileNotFoundError(f"Missing calibration summary JSON at {calib_json}")
    calib_summary = json.loads(calib_json.read_text(encoding="utf-8"))
    upstream_prov = _detect_upstream_provenance(
        upstream_dir, upstream_repo=upstream_repo, upstream_revision=upstream_revision
    )
    specs, fixed_bytes, cfg_dict = build_full_inkling2_specs(upstream_dir, calib_summary, tier_mode=tier_mode)

    header_reserve = 2 * 1024 * 1024
    dropin_plan: dict[str, int] | None = None
    dense_plan: dict[str, int] | None = None
    moe_plans: dict[str, Any] | None = None

    if architecture == "dropin":
        dropin_plan = allocate_gt_mlx_budget(
            specs,
            max_total_bytes=budget_bytes,
            fixed_unquantized_bytes=fixed_bytes,
            header_reserve_bytes=header_reserve,
        )
        alloc_summary = summarize_inkling2_allocation(specs, dropin_plan, fixed_unquantized_bytes=fixed_bytes)
    elif architecture == "2bank":
        dense_plan, moe_plans = allocate_gt_mlx_2bank_budget(
            specs,
            max_total_bytes=budget_bytes,
            fixed_unquantized_bytes=fixed_bytes,
            header_reserve_bytes=header_reserve,
            hot_step=16,
            max_split_layers=16,
        )
        alloc_summary = summarize_inkling2_allocation(
            specs, dense_plan=dense_plan, moe_plans=moe_plans, fixed_unquantized_bytes=fixed_bytes
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    print(
        f"[export:{tag}] Planned {alloc_summary['total_weight_bytes']} B ({alloc_summary['total_weight_gib']:.4f} GiB) "
        f"<= cap {budget_bytes} B ({budget_bytes/1024**3:.4f} GiB) | avg_bpw={alloc_summary['avg_weight_bpw']}",
        flush=True,
    )

    if export_dir.exists() and any(export_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite non-empty --export-dir {export_dir} (populated after validation)."
            )
        purge_dir(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    writer = _ShardedSafetensorsWriter(export_dir)

    raw = mx.load(str(upstream_dir / "model-00001-of-00001.safetensors"))
    model_cfg = ModelConfig.from_dict(cfg_dict)

    class _SanProxy:
        config = model_cfg

    quant_cfg_out: dict[str, Any] = {"group_size": GROUP_SIZE_INKLING2, "bits": 4, "mode": "affine"}
    two_bank_manifest: dict[str, Any] = {}
    spec_paths = {sp.module_path for sp in specs}

    def _quant_dense_and_write(mod_path: str, w_mx: Any, bits: int, H: np.ndarray | None = None) -> None:
        wq, sc, bi = gptq_quantize_matrix_metal_mx(w_mx, int(bits), H, group_size=GROUP_SIZE_INKLING2)
        writer.add(f"{mod_path}.weight", wq)
        writer.add(f"{mod_path}.scales", sc)
        writer.add(f"{mod_path}.biases", bi)
        quant_cfg_out[mod_path] = {"group_size": GROUP_SIZE_INKLING2, "bits": int(bits), "mode": "affine"}

    non_layer_keys = [k for k in list(raw.keys()) if not k.startswith("model.llm.layers.") and not k.startswith("model.mtp.") and not k.startswith("mtp.")]
    non_layer_raw = {k: raw.pop(k) for k in non_layer_keys}
    for mk in [k for k in list(raw.keys()) if k.startswith("model.mtp.") or k.startswith("mtp.")]:
        raw.pop(mk, None)
    non_layer_san = Model.sanitize(_SanProxy(), non_layer_raw)
    del non_layer_raw

    H_head = np.load(calib_dir / "H_lm_head.npy") if (calib_dir / "H_lm_head.npy").is_file() else None
    for sk, sv in sorted(non_layer_san.items()):
        mod_path = sk[:-len(".weight")] if sk.endswith(".weight") else ""
        if mod_path in spec_paths:
            bits = int(dropin_plan[mod_path]) if dropin_plan is not None else int(dense_plan[mod_path])  # type: ignore[index]
            H_use = H_head if mod_path == "language_model.lm_head" else None
            _quant_dense_and_write(mod_path, sv, bits, H=H_use)
        else:
            writer.add(sk, sv)
    del non_layer_san, H_head
    mx.clear_cache()

    gptq_rel_err_samples: list[float] = []
    rtn_rel_err_samples: list[float] = []

    for li in range(24):
        prefix_raw = f"model.llm.layers.{li}."
        layer_keys = [k for k in list(raw.keys()) if k.startswith(prefix_raw)]
        layer_raw = {k: raw.pop(k) for k in layer_keys}
        layer_san = Model.sanitize(_SanProxy(), layer_raw)
        del layer_raw

        st_npz = np.load(calib_dir / f"layer_{li:02d}_stats.npz")
        H_gu, H_dn = st_npz["H_gate_up"], st_npz["H_down"]
        H_aq, H_ao = st_npz["H_attn_q"], st_npz["H_attn_o"]
        gu_diag, dn_diag = st_npz["gate_up_diag"], st_npz["down_diag"]
        e_cnt = st_npz["token_counts"]

        is_mxfp8 = li >= 20
        moe_base = f"language_model.model.layers.{li}.mlp.switch_mlp."
        handled_keys: set[str] = set()

        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod_path = moe_base + proj
            w_k, s_k, s2_k = mod_path + ".weight", mod_path + ".scales", mod_path + ".weight_scale_2"
            handled_keys.update([w_k, s_k, s2_k])

            if is_mxfp8:
                W_mx = mx.dequantize(layer_san[w_k], layer_san[s_k], group_size=32, bits=8, mode="mxfp8", dtype=mx.float32)
            else:
                W_mx = mx.dequantize(layer_san[w_k], layer_san[s_k], group_size=16, bits=4, mode="nvfp4", dtype=mx.float32)
                W_mx = W_mx * layer_san[s2_k].astype(mx.float32)[:, None, None]
            mx.eval(W_mx)

            H_use = H_dn if proj == "down_proj" else H_gu
            ed_use = dn_diag if proj == "down_proj" else gu_diag

            if dropin_plan is not None:
                bits = int(dropin_plan[mod_path])
                wq_mx, sc_mx, bi_mx = gptq_quantize_experts_metal_mx(
                    W_mx, bits, H_use, ed_use, e_cnt, group_size=GROUP_SIZE_INKLING2
                )
                writer.add(f"{mod_path}.weight", wq_mx)
                writer.add(f"{mod_path}.scales", sc_mx)
                writer.add(f"{mod_path}.biases", bi_mx)
                quant_cfg_out[mod_path] = {"group_size": GROUP_SIZE_INKLING2, "bits": bits, "mode": "affine"}
                if li == 11 and proj == "down_proj":
                    sample_idx = mx.array(list(range(0, 128, 16)), dtype=mx.int32)
                    W_sub_ref = np.asarray(W_mx[sample_idx])
                    W_sub_gptq = np.asarray(
                        mx.dequantize(
                            wq_mx[sample_idx], sc_mx[sample_idx], bi_mx[sample_idx],
                            group_size=GROUP_SIZE_INKLING2, bits=bits, mode="affine", dtype=mx.float32,
                        )
                    )
                    rtn_q, rtn_s, rtn_b = mx.quantize(W_mx[sample_idx].astype(mx.bfloat16), group_size=GROUP_SIZE_INKLING2, bits=bits, mode="affine")
                    W_sub_rtn = np.asarray(mx.dequantize(rtn_q, rtn_s, rtn_b, group_size=GROUP_SIZE_INKLING2, bits=bits, mode="affine", dtype=mx.float32))
                    for si in range(W_sub_ref.shape[0]):
                        d_g = W_sub_ref[si] - W_sub_gptq[si]
                        d_r = W_sub_ref[si] - W_sub_rtn[si]
                        den = max(float(np.sum((W_sub_ref[si] @ H_use) * W_sub_ref[si])), 1e-12)
                        gptq_rel_err_samples.append(float(np.sum((d_g @ H_use) * d_g)) / den)
                        rtn_rel_err_samples.append(float(np.sum((d_r @ H_use) * d_r)) / den)
            else:
                assert moe_plans is not None
                mp = moe_plans[mod_path]
                if not mp.is_split:
                    bits = int(mp.cold_bits)
                    wq_mx, sc_mx, bi_mx = gptq_quantize_experts_metal_mx(
                        W_mx, bits, H_use, ed_use, e_cnt, group_size=GROUP_SIZE_INKLING2
                    )
                    writer.add(f"{mod_path}.weight", wq_mx)
                    writer.add(f"{mod_path}.scales", sc_mx)
                    writer.add(f"{mod_path}.biases", bi_mx)
                    quant_cfg_out[mod_path] = {"group_size": GROUP_SIZE_INKLING2, "bits": bits, "mode": "affine"}
                else:
                    hot_idx = sorted(mp.hot_expert_indices)
                    hot_set = set(hot_idx)
                    cold_idx = [i for i in range(mp.n_experts) if i not in hot_set]
                    wq_h, sc_h, bi_h = gptq_quantize_experts_metal_mx(
                        W_mx[mx.array(hot_idx, dtype=mx.int32)], int(mp.hot_bits), H_use, ed_use[hot_idx], e_cnt[hot_idx], group_size=GROUP_SIZE_INKLING2
                    )
                    wq_c, sc_c, bi_c = gptq_quantize_experts_metal_mx(
                        W_mx[mx.array(cold_idx, dtype=mx.int32)], int(mp.cold_bits), H_use, ed_use[cold_idx], e_cnt[cold_idx], group_size=GROUP_SIZE_INKLING2
                    )
                    is_hot_arr = np.zeros(mp.n_experts, dtype=np.bool_)
                    loc_arr = np.zeros(mp.n_experts, dtype=np.int32)
                    for pos, e in enumerate(hot_idx):
                        is_hot_arr[e] = True
                        loc_arr[e] = pos
                    for pos, e in enumerate(cold_idx):
                        is_hot_arr[e] = False
                        loc_arr[e] = pos
                    writer.add(f"{mod_path}.expert_is_hot", mx.array(is_hot_arr))
                    writer.add(f"{mod_path}.expert_local_idx", mx.array(loc_arr))
                    writer.add(f"{mod_path}.hot_bank.weight", wq_h)
                    writer.add(f"{mod_path}.hot_bank.scales", sc_h)
                    writer.add(f"{mod_path}.hot_bank.biases", bi_h)
                    writer.add(f"{mod_path}.cold_bank.weight", wq_c)
                    writer.add(f"{mod_path}.cold_bank.scales", sc_c)
                    writer.add(f"{mod_path}.cold_bank.biases", bi_c)
                    two_bank_manifest[mod_path] = {
                        "is_split": True,
                        "input_dims": int(W_mx.shape[2]),
                        "output_dims": int(W_mx.shape[1]),
                        "num_experts": int(W_mx.shape[0]),
                        "hot_bits": int(mp.hot_bits),
                        "cold_bits": int(mp.cold_bits),
                        "group_size": GROUP_SIZE_INKLING2,
                        "hot_expert_indices": hot_idx,
                    }
            del W_mx
            mx.clear_cache()

        for sk, sv in sorted(layer_san.items()):
            if sk in handled_keys:
                continue
            mod_path = sk[:-len(".weight")] if sk.endswith(".weight") else ""
            if mod_path in spec_paths:
                bits = int(dropin_plan[mod_path]) if dropin_plan is not None else int(dense_plan[mod_path])  # type: ignore[index]
                H_use = H_ao if mod_path.endswith(".o_proj") else H_aq
                _quant_dense_and_write(mod_path, sv, bits, H=H_use)
            else:
                writer.add(sk, sv)

        del layer_san
        mx.clear_cache()
        if (li + 1) % 6 == 0:
            print(f"[export:{tag}] layer {li+1}/24 done | peak_metal={mx.get_peak_memory()/1024**3:.2f} GiB | free SSD={free_ssd_gib()} GiB", flush=True)

    del raw
    actual_disk_bytes, _, shard_hashes = writer.finalize()

    for fn in (
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        src_f = upstream_dir / fn
        if src_f.is_file():
            shutil.copy2(src_f, export_dir / fn)
    if (upstream_dir / "tiktoken").is_dir():
        shutil.copytree(upstream_dir / "tiktoken", export_dir / "tiktoken", dirs_exist_ok=True)

    if (upstream_dir / ".gitattributes").is_file():
        shutil.copy2(upstream_dir / ".gitattributes", export_dir / ".gitattributes")
    else:
        (export_dir / ".gitattributes").write_text(HF_GITATTRIBUTES, encoding="utf-8")

    mtp_info: dict[str, Any] | None = None
    if include_mtp and (upstream_dir / "mtp.safetensors").is_file():
        mtp_dst = export_dir / "mtp.safetensors"
        shutil.copy2(upstream_dir / "mtp.safetensors", mtp_dst)
        mtp_info = {
            "filename": "mtp.safetensors",
            "indexed_in_main_weight_map": False,
            "size_bytes": int(mtp_dst.stat().st_size),
            "size_mib": round(mtp_dst.stat().st_size / (1024.0**2), 3),
            "sha256": _sha256_file(mtp_dst),
        }

    out_cfg = dict(cfg_dict)
    out_cfg.pop("quantization_config", None)
    out_cfg["quantization"] = quant_cfg_out
    _save_json(export_dir / "config.json", out_cfg)
    if two_bank_manifest:
        _save_json(export_dir / "gt_mlx_2bank_manifest.json", two_bank_manifest)

    indexed_verify_bytes = safetensors_indexed_disk_bytes(export_dir)
    assert actual_disk_bytes == indexed_verify_bytes
    assert actual_disk_bytes <= budget_bytes, (
        f"BYTE PARITY VIOLATION for {tag}: actual {actual_disk_bytes} B > budget {budget_bytes} B!"
    )
    assert_min_free_ssd(22.0, export_dir)

    export_meta = {
        "tag": tag,
        "upstream_repo": upstream_prov["upstream_repo"],
        "upstream_commit_sha": upstream_prov["upstream_commit_sha"],
        "upstream_revision_verified": upstream_prov["upstream_revision_verified"],
        "license": "Apache-2.0",
        "architecture": architecture,
        "tier_mode": tier_mode,
        "budget_bytes": int(budget_bytes),
        "actual_safetensors_bytes": int(actual_disk_bytes),
        "actual_safetensors_gib": round(actual_disk_bytes / (1024.0**3), 6),
        "byte_margin_under_cap": int(budget_bytes - actual_disk_bytes),
        "shards": shard_hashes,
        "mtp_head": mtp_info,
        "total_safetensors_with_mtp_bytes": int(actual_disk_bytes + (mtp_info["size_bytes"] if mtp_info else 0)),
        "total_safetensors_with_mtp_gib": round((actual_disk_bytes + (mtp_info["size_bytes"] if mtp_info else 0)) / (1024.0**3), 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_metal_gib": round(mx.get_peak_memory() / (1024.0**3), 4),
        "ru_maxrss_gib": _ru_maxrss_gib(),
        "free_ssd_gib_after_export": free_ssd_gib(export_dir),
        "gptq_vs_rtn_l11_down_rel_mse": {
            "gptq_mean": round(float(np.mean(gptq_rel_err_samples)), 6) if gptq_rel_err_samples else None,
            "rtn_mean": round(float(np.mean(rtn_rel_err_samples)), 6) if rtn_rel_err_samples else None,
        },
        "allocation_summary": alloc_summary,
    }
    (export_dir / "extras").mkdir(parents=True, exist_ok=True)
    _save_json(export_dir / "extras" / "gt_mlx_export_meta.json", export_meta)
    print(
        f"[export:{tag}] DONE in {export_meta['elapsed_s']}s | main_st={actual_disk_bytes} B "
        f"({export_meta['actual_safetensors_gib']:.4f} GiB, margin={budget_bytes - actual_disk_bytes} B) "
        f"| peak_metal={export_meta['peak_metal_gib']} GiB | free SSD={free_ssd_gib()} GiB",
        flush=True,
    )
    return export_meta


def _run_stage_subprocess(worker: str, *, upstream_dir: Path, ephemeral_dir: Path) -> None:
    src_root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "-m",
        "mlx_gtkv.inkling2.exporter",
        "--worker",
        worker,
        "--upstream-dir",
        str(upstream_dir),
        "--ephemeral-dir",
        str(ephemeral_dir),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HF_HUB_CACHE"] = str(ephemeral_dir / "hf_cache")
    env["TOKENIZERS_PARALLELISM"] = "false"
    print(f"\n>>> [STAGE SUBPROCESS] {worker} | free SSD={free_ssd_gib(ephemeral_dir)} GiB", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Exporter worker {worker!r} failed with exit code {proc.returncode}")


def materialize_gt_mlx_checkpoint_cli(
    *,
    upstream_dir: Path | None,
    export_dir: Path,
    budget_bytes: int,
    architecture: str = "dropin",
    calib_dir: Path | None = None,
    ephemeral_dir: Path = Path("/tmp/gt_mlx_inkling_publish"),
    include_mtp: bool = True,
    overwrite: bool = False,
    upstream_revision: str | None = UPSTREAM_COMMIT_SHA,
) -> dict[str, Any]:
    """Reusable entry point called by ``gt-mlx-inkling quantize``."""
    import tempfile

    ephemeral_dir.mkdir(parents=True, exist_ok=True)
    cd = calib_dir or (ephemeral_dir / "calib")
    temp_up = False
    up = upstream_dir
    if up is not None:
        _validate_safe_export_dir(export_dir, up, calib_dir=cd, overwrite=overwrite)
    else:
        up = Path(tempfile.mkdtemp(prefix="cli_upstream_", dir=str(ephemeral_dir)))
        temp_up = True
        try:
            _validate_safe_export_dir(export_dir, up, calib_dir=cd, overwrite=overwrite)
            download_upstream_inkling2(
                up,
                hf_cache_dir=ephemeral_dir / "hf_cache",
                revision=upstream_revision,
                include_mtp=include_mtp,
            )
        except Exception:
            purge_dir(up)
            raise
    try:
        if not (cd / "layer_23_stats.npz").is_file() or not (cd / "calibration_loop_torque.json").is_file():
            _run_stage_subprocess("prepare-data", upstream_dir=up, ephemeral_dir=ephemeral_dir)
            _run_stage_subprocess("stage1", upstream_dir=up, ephemeral_dir=ephemeral_dir)
            _run_stage_subprocess("stage2", upstream_dir=up, ephemeral_dir=ephemeral_dir)
            _run_stage_subprocess("stage3", upstream_dir=up, ephemeral_dir=ephemeral_dir)
        tier_mode = "3bit" if budget_bytes >= 11 * (1024**3) else "2bit"
        return export_gt_mlx_checkpoint(
            up,
            cd,
            export_dir,
            budget_bytes=budget_bytes,
            architecture=architecture,
            tier_mode=tier_mode,
            tag=f"GT_MLX_{tier_mode}_{architecture}",
            include_mtp=include_mtp,
            overwrite=overwrite,
            upstream_repo=UPSTREAM_REPO if temp_up else None,
        )
    finally:
        if temp_up and up is not None:
            purge_dir(up)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Standalone 3-Stage Calibrator & GT-MLX Exporter for Inkling-2-Mini")
    p.add_argument("--worker", choices=["download", "prepare-data", "stage1", "stage2", "stage3", "export"], required=True)
    p.add_argument("--upstream-dir", type=str, required=True)
    p.add_argument("--ephemeral-dir", type=str, default="/tmp/gt_mlx_inkling_publish")
    p.add_argument("--export-dir", type=str, default=None)
    p.add_argument("--budget-bytes", type=int, default=VI_2BIT_EXACT_BYTES)
    p.add_argument("--arch", choices=["dropin", "2bank"], default="dropin")
    p.add_argument("--tier", choices=["2bit", "3bit"], default="2bit")
    p.add_argument("--tag", type=str, default="GT_MLX_2bit_DropIn")
    p.add_argument("--revision", type=str, default=UPSTREAM_COMMIT_SHA)
    p.add_argument("--overwrite", action="store_true", help="Allow replacing an existing non-empty --export-dir")
    p.add_argument("--no-mtp", action="store_true")
    args = p.parse_args(argv)

    eph = Path(args.ephemeral_dir).expanduser().resolve()
    up = Path(args.upstream_dir).expanduser().resolve()
    data_dir = eph / "datasets"
    calib_dir = eph / "calib"
    art_dir = eph / "art"
    hf_cache = eph / "hf_cache"

    if args.worker == "download":
        download_upstream_inkling2(up, hf_cache_dir=hf_cache, revision=args.revision, include_mtp=(not args.no_mtp))
    elif args.worker == "prepare-data":
        prepare_calibration_data(up, data_dir=data_dir, art_dir=art_dir, hf_cache_dir=hf_cache)
    elif args.worker == "stage1":
        run_stage1_calibration(up, data_dir=data_dir, calib_dir=calib_dir)
    elif args.worker == "stage2":
        run_stage2_calibration(up, calib_dir=calib_dir)
    elif args.worker == "stage3":
        run_stage3_calibration(up, data_dir=data_dir, calib_dir=calib_dir, art_dir=art_dir)
    elif args.worker == "export":
        if not args.export_dir:
            raise ValueError("--export-dir is required for --worker export")
        export_gt_mlx_checkpoint(
            up,
            calib_dir,
            Path(args.export_dir).expanduser().resolve(),
            budget_bytes=int(args.budget_bytes),
            architecture=args.arch,
            tier_mode=args.tier,
            tag=args.tag,
            include_mtp=(not args.no_mtp),
            overwrite=bool(args.overwrite),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

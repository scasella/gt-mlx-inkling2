"""Unit & Integration Test Suite for ``gt-mlx-inkling2``.

Covers:
  1. Strict zero-``mlx`` / zero-``torch`` / zero-``transformers`` import guarantee in offline mode.
  2. Pure-NumPy unit tests: exact ``{2,3,4,6,8}``-bit MLX ``uint32`` packing, Loop Coordinate-Depth
     Bell Prior, DropIn & 2Bank Lagrangian byte allocators with upstream ``NVFP4 <= 4b`` and
     ``MXFP8 <= 6b`` ceilings, ``actorder=True`` GPTQ vs. RTN on correlated Hessians, and
     ``8``-global-pass ``waterfill_active_global_budgets`` (16K zero-stranded-slots + 32K convergence).
  3. Locked telemetry byte-parity assertions, zero calibration/eval overlap, zero-CDN
     ``inkling2_loop_observatory.html`` Node.js ``#rotorSinkTestBtn`` FP64 ``< 1e-12`` invariance,
     and release SVG/PNG chart validation (``xml_valid=True``, ``0`` text bounding-box collisions,
     ``300 DPI`` PNG metadata).
  4. Toy ``inkling2_loop`` (4 physical layers -> 8 logical passes, 16 experts, learned sinks,
     ``head_dim=128``) Metal GPU end-to-end test covering both ``GTKV_4Bit_SO4_LoopWorkbench``
     and ``GTKV_4Bit_SO4_Uniform`` policies (auto-skipped when ``GT_MLX_SKIP_METAL=1`` or no Metal GPU).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from mlx_gtkv.inkling2 import gt_kv_loop as gkl
from mlx_gtkv.inkling2 import gt_quant_moe as gqm

DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
OBS_HTML = ROOT / "observatory" / "inkling2_loop_observatory.html"


def _audit_svg_zero_text_overlap(svg_text: str) -> list[tuple[str, str]]:
    """Parse SVG XML and verify zero bounding-box collisions among horizontal <text> nodes."""
    root = ET.fromstring(svg_text)
    boxes: list[tuple[float, float, float, float, str]] = []
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = "".join(el.itertext()).strip()
        if not txt:
            continue
        if "rotate" in el.attrib.get("transform", ""):
            continue
        x = float(el.attrib.get("x", "0"))
        y = float(el.attrib.get("y", "0"))
        fs = float(el.attrib.get("font-size", "11").replace("px", ""))
        anchor = el.attrib.get("text-anchor", "start")
        w = max(4.0, len(txt) * fs * 0.54)
        h = fs * 0.85
        if anchor == "middle":
            x0, x1 = x - w / 2.0, x + w / 2.0
        elif anchor == "end":
            x0, x1 = x - w, x
        else:
            x0, x1 = x, x + w
        y0, y1 = y - h, y + 0.1 * fs
        boxes.append((x0, y0, x1, y1, txt))

    overlaps: list[tuple[str, str]] = []
    for i in range(len(boxes)):
        ax0, ay0, ax1, ay1, at = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1, bt = boxes[j]
            if (ax0 < bx1 - 1.0) and (ax1 > bx0 + 1.0) and (ay0 < by1 - 1.0) and (ay1 > by0 + 1.0):
                overlaps.append((at, bt))
    return overlaps


def test_zero_heavy_imports_in_offline_mode() -> None:
    """Importing mlx_gtkv & running pure-NumPy allocators/waterfill must load ZERO mlx/torch/transformers modules."""
    code = (
        "import sys, numpy as np; "
        f"sys.path.insert(0, {str(SRC)!r}); "
        "import mlx_gtkv, mlx_gtkv.inkling2; "
        "from mlx_gtkv.inkling2 import gt_quant_moe, gt_kv_loop; "
        "p = gt_quant_moe.pack_uint_mlx_any_np(np.zeros((1, 32), dtype=np.uint8), 3); "
        "b = gt_kv_loop.waterfill_active_global_budgets([16384]*8, [12561,14829,17417,18218,16433,13757,11977,11288]); "
        "leaked = [m for m in ('mlx', 'mlx.core', 'torch', 'transformers', 'mlx_lm', 'mlx_vlm') if m in sys.modules]; "
        "assert not leaked, f'Leaked heavy modules: {leaked}'; "
        "assert sum(b) == 8 * 14560"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-import check failed: {proc.stderr}"


def test_uint32_packing_roundtrip_all_2_3_4_6_8_bits() -> None:
    rng = np.random.default_rng(15)
    for b in (2, 3, 4, 6, 8):
        q = rng.integers(0, 1 << b, size=(8, 16, 128), dtype=np.uint8)
        packed = gqm.pack_uint_mlx_any_np(q, b)
        assert packed.dtype == np.uint32
        assert packed.shape == (8, 16, (128 * b) // 32)
        unpacked = gqm.unpack_uint_mlx_any_np(packed, b, 128)
        assert np.array_equal(q, unpacked), f"Roundtrip mismatch at bits={b}"


def test_loop_coord_bell_prior_and_strict_ceiling_allocators() -> None:
    layer_indices = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    priors = gqm.compute_loop_coord_bell_weights(layer_indices, gamma_loop=[1.3741, 1.0382, 1.0])
    assert len(priors) == 24
    assert priors[11]["combined_prior"] > 3.0 * priors[2]["combined_prior"]
    assert priors[22]["readout_guard"] > 1.5

    specs = []
    for li in range(24):
        src_fmt = "mxfp8" if li >= 20 else "nvfp4"
        allowed = (2, 3, 4, 6) if src_fmt == "mxfp8" else (2, 3, 4)
        e_imp = tuple(float(20.0 if e < 16 else 1.0) for e in range(128))
        for proj, sh in (("gate_proj", (128, 64, 128)), ("up_proj", (128, 64, 128)), ("down_proj", (128, 128, 64))):
            specs.append(
                gqm.TensorBudgetSpec(
                    module_path=f"layers.{li}.mlp.switch_mlp.{proj}",
                    category="moe",
                    layer_idx=li,
                    proj_name=proj,
                    shape=sh,
                    source_format=src_fmt,
                    allowed_bits=allowed,
                    importance=priors[li]["combined_prior"] * (1.25 if proj == "down_proj" else 1.0),
                    n_experts=128,
                    expert_importance=e_imp,
                )
            )
    cap_bytes = sum(gqm.affine_quantized_bytes(sp.shape, 3, group_size=64) for sp in specs)
    plan_drop = gqm.allocate_gt_mlx_budget(specs, max_total_bytes=cap_bytes, header_reserve_bytes=0)
    summ_drop = gqm.summarize_inkling2_allocation(specs, plan_drop)
    assert summ_drop["total_weight_bytes"] <= cap_bytes
    for sp in specs:
        assert plan_drop[sp.module_path] <= sp.source_bit_ceiling

    dense_p, moe_p = gqm.allocate_gt_mlx_2bank_budget(specs, max_total_bytes=cap_bytes, header_reserve_bytes=0, hot_step=16)
    summ_2b = gqm.summarize_inkling2_allocation(specs, dense_plan=dense_p, moe_plans=moe_p)
    assert summ_2b["total_weight_bytes"] <= cap_bytes
    assert summ_2b["n_split_moe_projections"] > 0


def test_inkling2_8_global_pass_loop_workbench_and_waterfill_budgets() -> None:
    class _FakeCfg:
        layer_indices = tuple(list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24)))

        @staticmethod
        def layer_is_sliding(idx: int) -> bool:
            return idx not in (5, 11, 17, 23)

    gvs = gkl.discover_inkling2_global_visits(_FakeCfg())
    assert [g.visit_idx for g in gvs] == [5, 11, 17, 23, 29, 35, 41, 47]
    assert [g.physical_layer for g in gvs] == [5, 11, 17, 11, 17, 11, 17, 23]

    unif = gkl.compute_inkling2_global_budgets(gvs, available_seq_len=131072, target_avg_budget=14560, uniform=True)
    assert unif == [14560] * 8

    asymptotic = gkl.compute_inkling2_global_budgets(gvs, available_seq_len=131072, target_avg_budget=14560)
    assert asymptotic == [12561, 14829, 17417, 18218, 16433, 13757, 11977, 11288]
    assert sum(asymptotic) == 8 * 14560

    bpt = gkl.inkling2_global_kv_bytes_per_token(n_global_visits=8, n_kv_heads=8, head_dim=128, quantize_bits=4)
    assert bpt == 9216
    assert round((14560 * bpt) / (1024.0**2), 3) == 127.969

    # Dynamic water-filling across chunked 256-token prefill to L=16,384 lifts L23 from 11,288 -> 11,799 (0 stranded slots!)
    sizes = [0] * 8
    for end in range(256, 16384 + 1, 256):
        sizes = [s + 256 for s in sizes]
        eff = gkl.waterfill_active_global_budgets(sizes, asymptotic, min_slots=70)
        if end <= 14336:
            assert eff == sizes
        sizes = [min(s, b) for s, b in zip(sizes, eff)]
    assert sum(sizes) == 8 * 14560
    assert sizes[7] == 11799
    for _ in range(16384 + 256, 32768 + 1, 256):
        sizes = [s + 256 for s in sizes]
        eff = gkl.waterfill_active_global_budgets(sizes, asymptotic, min_slots=70)
        sizes = [min(s, b) for s, b in zip(sizes, eff)]
    assert sizes == asymptotic


def test_gptq_experts_batch_beats_rtn_on_correlated_hessian() -> None:
    rng = np.random.default_rng(77)
    n_exp, d_out, d_in = 8, 64, 128
    U = rng.standard_normal((512, 16)).astype(np.float32)
    V = rng.standard_normal((16, d_in)).astype(np.float32)
    X = U @ V + 0.15 * rng.standard_normal((512, d_in)).astype(np.float32)
    H = (X.T @ X) / 512.0
    W = rng.standard_normal((n_exp, d_out, d_in)).astype(np.float32) * 0.08
    e_diag = np.broadcast_to(np.diag(H)[None, :], (n_exp, d_in)).copy()

    res_gptq = gqm.gptq_quantize_experts_batch_np(W, bits=2, H_layer=H, expert_diag=e_diag, group_size=64)
    res_rtn = gqm.gptq_quantize_experts_batch_np(W, bits=2, H_layer=None, expert_diag=e_diag, group_size=64)

    def _deq(res: dict[str, np.ndarray]) -> np.ndarray:
        q = gqm.unpack_uint_mlx_any_np(res["weight_uint32"], 2, d_in).astype(np.float32)
        sc = np.repeat(res["scales_f32"], 64, axis=2)
        bi = np.repeat(res["biases_f32"], 64, axis=2)
        return q * sc + bi

    err_gptq = float(np.mean([np.sum(((W[e] - _deq(res_gptq)[e]) @ H) * (W[e] - _deq(res_gptq)[e])) for e in range(n_exp)]))
    err_rtn = float(np.mean([np.sum(((W[e] - _deq(res_rtn)[e]) @ H) * (W[e] - _deq(res_rtn)[e])) for e in range(n_exp)]))
    assert err_gptq < err_rtn



def test_cli_default_calib_json_resolves_from_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Installed console script `gt-mlx-inkling` resolves bundled package calibration JSON via importlib.resources."""
    from importlib import resources as _ilr
    from mlx_gtkv.inkling2 import cli as ink_cli

    monkeypatch.chdir(tmp_path)
    expected_pkg = Path(str(_ilr.files("mlx_gtkv.inkling2").joinpath("data/calibration_loop_torque.json"))).resolve()
    assert expected_pkg.is_file()
    resolved = ink_cli._default_calib_json().resolve()
    assert resolved == expected_pkg, f"Expected bundled package resource {expected_pkg}, got {resolved}"
    assert resolved.read_bytes() == (DATA_DIR / "calibration_loop_torque.json").read_bytes()
    assert (DATA_DIR / "dataset_provenance.json").is_file()

    # Verify the importlib.resources path is actually used (not bypassed by checkout fallback)
    called: list[str] = []
    real_files = _ilr.files

    def _spy_files(pkg: str):
        called.append(pkg)
        return real_files(pkg)

    monkeypatch.setattr(_ilr, "files", _spy_files)
    assert ink_cli._default_calib_json().resolve() == expected_pkg
    assert "mlx_gtkv.inkling2" in called


def test_exporter_safety_guards_and_provenance(tmp_path: Path) -> None:
    """Exporter protects existing dirs, calib_dir, case-variant paths, and never fabricates verified SHAs."""
    from mlx_gtkv.inkling2.exporter import _detect_upstream_provenance, _validate_safe_export_dir

    parent_up = tmp_path / "inputs"
    up_dir = parent_up / "upstream"
    up_dir.mkdir(parents=True)
    (up_dir / "config.json").write_text('{"model_type": "inkling2_loop"}\n', encoding="utf-8")

    calib_dir = tmp_path / "calib_stats"
    calib_dir.mkdir()
    calib_child = calib_dir / "nested_out"

    out_dir = tmp_path / "existing_export"
    out_dir.mkdir()
    (out_dir / "keep_me.txt").write_text("user data", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _validate_safe_export_dir(out_dir, up_dir, calib_dir=calib_dir, overwrite=False)
    assert (out_dir / "keep_me.txt").read_text(encoding="utf-8") == "user data"

    # Explicit overwrite allowed on disjoint dir, but overlapping upstream_dir, calib_dir, ancestors, or descendants are rejected
    _validate_safe_export_dir(out_dir, up_dir, calib_dir=calib_dir, overwrite=True)
    for bad in (Path("/"), Path.home(), up_dir, parent_up, calib_dir, calib_child, tmp_path):
        with pytest.raises(ValueError):
            _validate_safe_export_dir(bad, up_dir, calib_dir=calib_dir, overwrite=True)
    # Case-variant spellings of home, ancestor of upstream, and descendant of calib_dir on macOS APFS
    if sys.platform == "darwin":
        home_parts = list(Path.home().resolve().parts)
        if len(home_parts) >= 2:
            home_variant = Path(home_parts[0], *(p.swapcase() for p in home_parts[1:]))
            with pytest.raises(ValueError):
                _validate_safe_export_dir(home_variant, up_dir, calib_dir=calib_dir, overwrite=True)
        with pytest.raises(ValueError):
            _validate_safe_export_dir(tmp_path / "INPUTS", up_dir, calib_dir=calib_dir, overwrite=True)
        with pytest.raises(ValueError):
            _validate_safe_export_dir(tmp_path / "CALIB_STATS" / "sub_out", up_dir, calib_dir=calib_dir, overwrite=True)

    # Local directory must never be marked verified even if a revision argument is supplied
    prov_local = _detect_upstream_provenance(up_dir, upstream_revision="main")
    assert prov_local["upstream_revision_verified"] is False
    assert prov_local["upstream_commit_sha"] == "unverified_local"
    assert prov_local["upstream_config_sha256"] is not None

    # Provenance file with non-SHA branch name must NOT be marked verified
    (up_dir / ".gt_mlx_upstream_provenance.json").write_text(
        json.dumps({"repo_id": "thinkingmachines/Inkling-2-Mini", "requested_revision": "main", "resolved_commit_sha": "main"}),
        encoding="utf-8",
    )
    prov_branch = _detect_upstream_provenance(up_dir, upstream_revision="main")
    assert prov_branch["upstream_revision_verified"] is False
    assert prov_branch["upstream_commit_sha"] == "unverified_resolved_revision"

    # Provenance file with 40-hex resolved SHA is preferred over a branch argument
    sha40 = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    (up_dir / ".gt_mlx_upstream_provenance.json").write_text(
        json.dumps({"repo_id": "thinkingmachines/Inkling-2-Mini", "requested_revision": "main", "resolved_commit_sha": sha40}),
        encoding="utf-8",
    )
    prov_sha = _detect_upstream_provenance(up_dir, upstream_revision="main")
    assert prov_sha["upstream_revision_verified"] is True
    assert prov_sha["upstream_commit_sha"] == sha40


def test_gtkv_default_budget_and_small_waterfill_floor() -> None:
    """Default sizing helper targets 128 MiB (14,560 slots/pass) and small budgets respect total_cap."""
    assert gkl.inkling2_max_global_slots_for_mib() == 14560
    small_cur = [69] * 8
    small_tgt = [64] * 8
    wf_small = gkl.waterfill_active_global_budgets(small_cur, small_tgt, min_slots=70)
    assert sum(wf_small) <= sum(small_tgt)
    assert all(b <= 64 for b in wf_small)

def test_locked_telemetry_byte_parity_zero_leakage_and_observatory_js() -> None:
    audit_path = DATA_DIR / "wave15_audit_summary.json"
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    mods = audit["campaign_a"]["models"]

    assert int(mods["GT_MLX_2bit_DropIn"]["disk_safetensors_bytes"]) <= int(mods["VI_Uniform_2bit"]["disk_safetensors_bytes"])
    assert int(mods["GT_MLX_3bit_DropIn"]["disk_safetensors_bytes"]) <= int(mods["VI_Uniform_3bit"]["disk_safetensors_bytes"])
    assert int(audit["dataset_provenance"]["calib_eval_exact_hash_overlap"]) == 0
    assert int(audit["dataset_provenance"]["calib_eval_64char_substring_overlap"]) == 0

    assert OBS_HTML.is_file()
    html_txt = OBS_HTML.read_text(encoding="utf-8")
    assert "http://" not in html_txt and "https://" not in html_txt
    assert 'id="rotorSinkTestBtn"' in html_txt
    if shutil.which("node"):
        m_script = re.findall(r"<script>(.*?)</script>", html_txt, flags=re.DOTALL)
        assert m_script
        js_code = m_script[-1].replace(
            'const WAVE15_DATA = JSON.parse(document.getElementById("wave15Payload").textContent);',
            "const WAVE15_DATA = null;",
        )
        proc = subprocess.run(
            ["node", "-e", js_code + "\nconst r = runRotorSinkVerification(); console.log(JSON.stringify(r));"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        js_res = json.loads(proc.stdout.strip().splitlines()[-1])
        assert js_res["passed"] is True
        assert js_res["maxOrthoErr"] < 1e-12
        assert js_res["maxDotErr"] < 1e-12
        assert js_res["maxAttnOutWithSinkErr"] < 1e-12
        assert js_res["sinkMassDiff"] < 1e-12


def test_release_charts_svg_xml_zero_overlap_and_300dpi_png() -> None:
    expected = [
        "chart1_pareto_memory_vs_accuracy",
        "chart2_paired_benchmarks_and_kl",
        "chart3_loop_torque_bit_allocation",
        "chart4_gtkv_128k_long_context",
    ]
    if not all((ASSETS_DIR / f"{name}.svg").is_file() for name in expected):
        pytest.skip("Release charts not yet generated.")

    from PIL import Image

    for name in expected:
        svg_p = ASSETS_DIR / f"{name}.svg"
        png_p = ASSETS_DIR / f"{name}.png"
        assert svg_p.is_file() and png_p.is_file()
        svg_txt = svg_p.read_text(encoding="utf-8")
        ET.fromstring(svg_txt)
        overlaps = _audit_svg_zero_text_overlap(svg_txt)
        assert not overlaps, f"Text bbox overlap in {name}.svg: {overlaps}"

        with Image.open(png_p) as im:
            assert im.width >= 3000 and im.height >= 1800
            dpi = im.info.get("dpi", (0, 0))
            assert round(dpi[0]) >= 299 and round(dpi[1]) >= 299, f"Expected 300 DPI in {name}.png, got {dpi}"


def _metal_available() -> bool:
    if os.environ.get("GT_MLX_SKIP_METAL") == "1" or os.environ.get("WAVE15_SKIP_METAL") == "1":
        return False
    try:
        import mlx.core as mx
        from mlx_gtkv._compat import ensure_mlx_lm_compat

        ensure_mlx_lm_compat()
        import mlx_vlm  # noqa: F401

        return bool(mx.metal.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _metal_available(), reason="MLX Metal GPU + mlx_vlm required for toy inkling2_loop GPU test")
def test_toy_inkling2_loop_gt_mlx_and_gt_kv_metal() -> None:
    import mlx.core as mx
    from mlx_gtkv.cache import MLXQuantizedRollingKVCache
    from mlx_gtkv.rotor import measure_so4_smoothing_stats
    from mlx_vlm.models.cache import AttentionSinkKVCache
    from mlx_vlm.models.inkling2.config import LoopConfig, TextConfig
    from mlx_vlm.models.inkling2.language import LanguageModel

    mx.set_memory_limit(16 * (1024**3))
    mx.set_cache_limit(512 * (1024**2))
    mx.random.seed(202615)
    rng = np.random.default_rng(202615)

    for b in (2, 3, 4, 6, 8):
        q = rng.integers(0, 1 << b, size=(2, 16, 128), dtype=np.uint8)
        pk = gqm.pack_uint_mlx_any_np(q, b)
        sc = mx.ones((2, 16, 2), dtype=mx.bfloat16) * 0.25
        bi = mx.full((2, 16, 2), -1.0, dtype=mx.bfloat16)
        deq = np.asarray(mx.dequantize(mx.array(pk), sc, bi, group_size=64, bits=b, mode="affine", dtype=mx.float32))
        assert float(np.max(np.abs(deq - (q.astype(np.float32) * 0.25 - 1.0)))) < 1e-6

    cfg = TextConfig(
        model_type="inkling2_loop_text",
        hidden_size=256,
        num_hidden_layers=4,
        vocab_size=256,
        unpadded_vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=128,
        sliding_window_size=32,
        local_layer_ids=[0, 2],
        rel_extent=32,
        d_rel=16,
        n_layers_per_attn_res_block=1,
        n_routed_experts=16,
        num_experts_per_tok=4,
        intermediate_size=128,
        loop_config=LoopConfig(core_start=1, core_end=3, num_passes=3, gate_rank=16),
    )
    lm = LanguageModel(cfg)
    for layer in lm.model.layers:
        layer.self_attn.sink_proj.weight = mx.random.normal(layer.self_attn.sink_proj.weight.shape) * 0.25
        layer.self_attn.rel_proj = mx.random.normal(layer.self_attn.rel_proj.shape) * 0.1
        layer.mlp.gate_weight = mx.random.normal(layer.mlp.gate_weight.shape) * 0.1
        if hasattr(layer, "controllers"):
            for ctrl in layer.controllers.values():
                ctrl.down_weight = mx.random.normal(ctrl.down_weight.shape) * 0.05
                ctrl.forget_weight = mx.random.normal(ctrl.forget_weight.shape) * 0.05
                ctrl.gain_weight = mx.random.normal(ctrl.gain_weight.shape) * 0.05
    lm.model.message_queries = mx.random.normal(lm.model.message_queries.shape) * 0.1
    mx.eval(lm.parameters())

    inp = mx.array(rng.integers(0, 256, size=(1, 48), dtype=np.int32))
    gkl.patch_inkling2_gtkv_attention(lm)
    try:
        out_ref = lm(inp, cache=lm.make_cache()).logits
        c_so4, _, _ = gkl.make_inkling2_gtkv_cache(lm, policy="GTKV_16Bit_SO4_Parity", max_global_slots=128)
        out_so4 = lm(inp, cache=c_so4).logits
        mx.eval(out_ref, out_so4)
        assert float(mx.max(mx.abs(out_ref - out_so4)).item()) < 1e-5

        for pol in ("GTKV_4Bit_SO4_LoopWorkbench", "GTKV_4Bit_SO4_Uniform"):
            c_4b, gvs_4b, meta_4b = gkl.make_inkling2_gtkv_cache(lm, policy=pol, max_global_slots=40)  # type: ignore[arg-type]
            g_set = {g.visit_idx for g in gvs_4b}
            assert g_set == {1, 3, 5, 7}
            for v in range(8):
                if v in g_set:
                    assert isinstance(c_4b[v][0], MLXQuantizedRollingKVCache)
                else:
                    assert isinstance(c_4b[v][0], AttentionSinkKVCache)
            long_inp = mx.array(rng.integers(0, 256, size=(1, 96), dtype=np.int32))
            gen_ids, stats = gkl.generate_inkling2_greedy(
                lm,
                long_inp,
                c_4b,
                gvs_4b,
                policy=pol,  # type: ignore[arg-type]
                target_budgets=meta_4b["global_budgets"],
                max_tokens=10,
                eos_token_id=None,
                chunk_size=32,
                keep_tail=12,
                decode_compact_headroom=4,
            )
            assert len(gen_ids) == 10
            assert stats["n_compactions"] >= 1
            assert stats["decode_compactions"] >= 1
            assert sum(stats["global_sizes"]) <= sum(meta_4b["global_budgets"])
            alloc_slots = sum(int(c_4b[gv.visit_idx][0].keys[0].shape[2]) for gv in gvs_4b)
            assert alloc_slots <= sum(meta_4b["global_budgets"])
            assert stats["global_kv_bytes"] == gkl.global_kv_nbytes(c_4b, gvs_4b)

        # Boundary allocation check: starting at max_size - 1 (63) and decoding past cap with default keep_tail=64
        c_bnd, gvs_bnd, meta_bnd = gkl.make_inkling2_gtkv_cache(lm, policy="GTKV_4Bit_SO4_Uniform", max_global_slots=64)
        gen_bnd, stats_bnd = gkl.generate_inkling2_greedy(
            lm,
            mx.array(rng.integers(0, 256, size=(1, 63), dtype=np.int32)),
            c_bnd,
            gvs_bnd,
            policy="GTKV_4Bit_SO4_Uniform",
            target_budgets=meta_bnd["global_budgets"],
            max_tokens=8,
            eos_token_id=None,
            chunk_size=63,
            keep_tail=64,
        )
        assert len(gen_bnd) == 8
        assert sum(stats_bnd["global_sizes"]) <= sum(meta_bnd["global_budgets"])
        alloc_bnd = sum(int(c_bnd[gv.visit_idx][0].keys[0].shape[2]) for gv in gvs_bnd)
        assert alloc_bnd <= sum(meta_bnd["global_budgets"])

        # Focused 96-token query with small 64-slot budget and default keep_tail=64 (obs capture & compaction must agree)
        for pol_small in ("GTKV_4Bit_SO4_Uniform", "GTKV_4Bit_SO4_LoopWorkbench"):
            c_sm, gvs_sm, meta_sm = gkl.make_inkling2_gtkv_cache(lm, policy=pol_small, max_global_slots=64)  # type: ignore[arg-type]
            gen_sm, stats_sm = gkl.generate_inkling2_greedy(
                lm,
                mx.array(rng.integers(0, 256, size=(1, 96), dtype=np.int32)),
                c_sm,
                gvs_sm,
                policy=pol_small,  # type: ignore[arg-type]
                target_budgets=meta_sm["global_budgets"],
                max_tokens=6,
                eos_token_id=None,
                chunk_size=96,
                keep_tail=64,
            )
            assert len(gen_sm) == 6
            assert sum(stats_sm["global_sizes"]) <= sum(meta_sm["global_budgets"])
            alloc_sm = sum(int(c_sm[gv.visit_idx][0].keys[0].shape[2]) for gv in gvs_sm)
            assert alloc_sm <= sum(meta_sm["global_budgets"])

        # Singleton final prefill chunk (63 + 1 = 64) with max_tokens=1 through public generate_inkling2_greedy
        # under BOTH LoopWorkbench and 16-bit parity must NEVER overshoot allocated buffer slots
        for pol_sg in ("GTKV_4Bit_SO4_LoopWorkbench", "GTKV_16Bit_SO4_Parity"):
            c_sg, gvs_sg, meta_sg = gkl.make_inkling2_gtkv_cache(lm, policy=pol_sg, max_global_slots=64)  # type: ignore[arg-type]
            gen_sg, stats_sg = gkl.generate_inkling2_greedy(
                lm,
                mx.array(rng.integers(0, 256, size=(1, 64), dtype=np.int32)),
                c_sg,
                gvs_sg,
                policy=pol_sg,  # type: ignore[arg-type]
                target_budgets=meta_sg["global_budgets"],
                max_tokens=1,
                eos_token_id=None,
                chunk_size=63,
                keep_tail=64,
            )
            assert len(gen_sg) == 1
            mx.eval(*[c_sg[gv.visit_idx][0].active_kv() for gv in gvs_sg])
            assert stats_sg["global_sizes"] == [64] * len(gvs_sg)
            alloc_sg = [
                int(c_sg[gv.visit_idx][0].keys[0].shape[2])
                if not isinstance(c_sg[gv.visit_idx][0].keys, mx.array)
                else int(c_sg[gv.visit_idx][0].keys.shape[2])
                for gv in gvs_sg
            ]
            assert sum(alloc_sg) == sum(meta_sg["global_budgets"])

        # Reusing a cache at a reduced budget with max_tokens=1 must trim leftover allocated padding
        c_ru, gvs_ru, _ = gkl.make_inkling2_gtkv_cache(lm, policy="GTKV_4Bit_SO4_LoopWorkbench", max_global_slots=64)
        gkl.generate_inkling2_greedy(
            lm,
            mx.array(rng.integers(0, 256, size=(1, 1), dtype=np.int32)),
            c_ru,
            gvs_ru,
            policy="GTKV_4Bit_SO4_LoopWorkbench",
            target_budgets=[64] * len(gvs_ru),
            max_tokens=1,
            eos_token_id=None,
            chunk_size=1,
        )
        gkl.generate_inkling2_greedy(
            lm,
            mx.array(rng.integers(0, 256, size=(1, 1), dtype=np.int32)),
            c_ru,
            gvs_ru,
            policy="GTKV_4Bit_SO4_LoopWorkbench",
            target_budgets=[32] * len(gvs_ru),
            max_tokens=1,
            eos_token_id=None,
            chunk_size=1,
        )
        assert sum(int(c_ru[gv.visit_idx][0].keys[0].shape[2]) for gv in gvs_ru) <= 32 * len(gvs_ru)

        # Asymmetric 8-pass LoopWorkbench 128 MiB (14,560 avg slots/pass, bf16) 14,559 -> 14,560 physical buffer cap check
        wb_budgets = [12561, 14829, 17417, 18218, 16433, 13757, 11977, 11288]  # exact Wave 15 128 MiB budgets (sum == 116480)
        wb_kvs = [
            MLXQuantizedRollingKVCache(max_size=b_i, bits=4, group_size=64, use_so4_rotor=True) for b_i in wb_budgets
        ]
        k_pre = mx.zeros((1, 8, 14559, 128), dtype=mx.bfloat16)
        v_pre = mx.zeros((1, 8, 14559, 128), dtype=mx.bfloat16)
        k_one = mx.zeros((1, 8, 1, 128), dtype=mx.bfloat16)
        v_one = mx.zeros((1, 8, 1, 128), dtype=mx.bfloat16)
        for kv_i in wb_kvs:
            kv_i.update_and_fetch(k_pre, v_pre)
        gkl._assign_step_alloc_caps(wb_kvs, wb_budgets, incoming_tokens=1, min_slots=70)
        for kv_i in wb_kvs:
            kv_i.update_and_fetch(k_one, v_one)
        mx.eval(*[kv_i.active_kv() for kv_i in wb_kvs])
        assert [kv_i.size() for kv_i in wb_kvs] == [14560] * 8
        assert [int(kv_i.keys[0].shape[2]) for kv_i in wb_kvs] == [14560] * 8
        assert sum(kv_i.nbytes for kv_i in wb_kvs) == 134_184_960 <= 128 * (1024**2)

        # Verify decode works cleanly even on mlx-vlm builds whose quantized_scaled_dot_product_attention lacks `sinks=`
        import mlx_vlm.models.base as _vlm_base

        orig_qsdpa = _vlm_base.quantized_scaled_dot_product_attention

        def _legacy_qsdpa_no_sinks(queries, keys, values, scale, mask=None, group_size=64, bits=4):
            raise AssertionError("Should fall back to sink-augmented FlashAttention when `sinks` is absent!")

        gkl.unpatch_inkling2_gtkv_attention(lm)
        _vlm_base.quantized_scaled_dot_product_attention = _legacy_qsdpa_no_sinks
        try:
            gkl.patch_inkling2_gtkv_attention(lm)
            c_leg, gvs_leg, meta_leg = gkl.make_inkling2_gtkv_cache(
                lm, policy="GTKV_4Bit_SO4_Uniform", max_global_slots=40
            )
            gen_leg, stats_leg = gkl.generate_inkling2_greedy(
                lm,
                mx.array(rng.integers(0, 256, size=(1, 48), dtype=np.int32)),
                c_leg,
                gvs_leg,
                policy="GTKV_4Bit_SO4_Uniform",
                target_budgets=meta_leg["global_budgets"],
                max_tokens=4,
                eos_token_id=None,
                chunk_size=32,
                keep_tail=12,
            )
            assert len(gen_leg) == 4
            assert sum(stats_leg["global_sizes"]) <= sum(meta_leg["global_budgets"])
        finally:
            gkl.unpatch_inkling2_gtkv_attention(lm)
            _vlm_base.quantized_scaled_dot_product_attention = orig_qsdpa
            gkl.patch_inkling2_gtkv_attention(lm)

        k_sp = mx.random.normal((1, 2, 64, 128), dtype=mx.bfloat16) * 0.4
        sp = np.zeros(128, dtype=np.float32)
        sp[5] = 12.0
        sp[70] = -10.0
        sm = measure_so4_smoothing_stats(k_sp + mx.array(sp, dtype=mx.bfloat16)[None, None, None, :], group_size=64, bits=4)
        assert sm["quant_mse_so4"] < sm["quant_mse_raw"]

        specs = []
        for li in range(4):
            src_fmt = "mxfp8" if li == 3 else "nvfp4"
            allowed = (2, 3, 4, 6) if src_fmt == "mxfp8" else (2, 3, 4)
            for proj, sh in (("gate_proj", (16, 128, 256)), ("up_proj", (16, 128, 256)), ("down_proj", (16, 256, 128))):
                specs.append(
                    gqm.TensorBudgetSpec(
                        module_path=f"model.layers.{li}.mlp.switch_mlp.{proj}",
                        category="moe",
                        layer_idx=li,
                        proj_name=proj,
                        shape=sh,
                        source_format=src_fmt,
                        allowed_bits=allowed,
                        importance=3.0 if (1 <= li <= 2 and proj == "down_proj") else 1.0,
                        n_experts=16,
                        expert_importance=tuple(float(10.0 if e < 4 else 1.0) for e in range(16)),
                    )
                )
        cap = sum(gqm.affine_quantized_bytes(sp.shape, 3, group_size=64) for sp in specs)
        plan = gqm.allocate_gt_mlx_budget(specs, max_total_bytes=cap, header_reserve_bytes=0)
        lm_q, _ = gqm.quantize_inkling2_model_in_memory(lm, dropin_plan=plan)
        c_q = lm_q.make_cache()
        y1 = lm_q(inp[:, :24], cache=c_q).logits
        y2 = lm_q(inp[:, 24:25], cache=c_q).logits
        mx.eval(y1, y2)
        assert not bool(mx.any(mx.isnan(y1)).item()) and not bool(mx.any(y2 != y2).item())
    finally:
        gkl.unpatch_inkling2_gtkv_attention(lm)

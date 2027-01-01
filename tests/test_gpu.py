"""Comprehensive Vulkan 1.4 GPU tests for `zexpr.Expr`, `zexpr.Select`, and `zexpr.PropExpr`.

Verifies:
- All formats (`u8`, `u10`, `u16`, `u32`, `f16`, `f32`) + mixed-format multi-clip expressions
- Exact `zexpr` corner semantics: IEEE f16 RTE ties, int-store NaN->peak / ties-to-even,
  x86 `min`/`max` NaN & `-0.0`, `sqrt(neg/NaN)==0`, `rsqrt(0)` finite, `exp(NaN)` clamp,
  non-const `pow`, unfused `mod`, float bitwise out-of-range/NaN->INT_MIN, `opt=1` wrapping i32
- All transcendentals (`exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tan`, `atan`, `asin`, `acos`, `atan2`, `pow`)
- Spatial stencils (`box3x3`, `sobel`, `median3x3`, `morpho`, `wide_reach` with `width < 65` runtime mirror clamp, `kirsch`)
- Dynamic gathers (`rotate`), host per-frame hoisting (`mandelbrot`), uniform chroma fill
- Frame props (`clip.Prop` + missing->NaN), dynamic `_Range` built-ins (incl. `opt=1` i32), >32 clips overflow table
- Zero-copy `""` plane passthrough, `Select` & `PropExpr` GPU + cross-residency
- Error guards: mixed CPU+GPU rejection, variable-format/res GPU clip refusal, complexity limit
- Random typed DAG fuzzer (40 expressions across all formats & ops)
- Refcounted LRU pipeline cache eviction (>256 unique shaders with live filters) + `VS_VULKAN_VALIDATION=1` clean run
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs


@pytest.fixture(scope="module", autouse=True)
def _require_vulkan(core: vs.Core):
    if "vnode[]:all" not in core.zexpr.Expr.signature:
        pytest.skip("zexpr built without Vulkan GPU support")
    try:
        probe = core.std.BlankClip(format=vs.GRAY8, width=16, height=16, length=1)
        _ = probe.std.GPUUpload().std.GPUDownload().get_frame(0)
    except vs.Error as e:
        pytest.skip(f"Vulkan GPU unavailable: {e}")


def _make_clip(core: vs.Core, arr: np.ndarray, fmt: int) -> vs.VideoNode:
    h, w = arr.shape
    b = core.std.BlankClip(format=fmt, width=w, height=h, length=1)
    fr = b.get_frame(0).copy()
    np.asarray(fr[0])[:] = arr
    return b.std.ModifyFrame(b, lambda n, f: fr)


def _make_noise_clip(core: vs.Core, fmt: int, w: int = 96, h: int = 64, length: int = 3, seed: int = 1) -> vs.VideoNode:
    b = core.std.BlankClip(format=fmt, width=w, height=h, length=length)
    probe = b.get_frame(0)
    vf = probe.format
    frames = []
    for n in range(length):
        rng = np.random.default_rng(seed + n * 17)
        planes = []
        for p in range(vf.num_planes):
            sh = np.asarray(probe[p]).shape
            dt = np.asarray(probe[p]).dtype
            if vf.sample_type == vs.FLOAT:
                v = rng.uniform(-1.5, 2.5, sh).astype(np.float32).astype(dt)
            elif vf.bits_per_sample == 32:
                v = rng.integers(-100000, 100000, sh, dtype=np.int32).view(np.uint32)
            else:
                v = rng.integers(0, 1 << vf.bits_per_sample, sh, dtype=dt)
            planes.append(v)
        frames.append(planes)
    del probe

    def fill(n, f):
        out = f.copy()
        for p, v in enumerate(frames[n]):
            np.asarray(out[p])[:] = v
        return out

    return b.std.ModifyFrame(b, fill)


def _eval_pair(core: vs.Core, clips: list[vs.VideoNode], exprs: list[str], frame_n: int = 0, **kw):
    cpu_f = core.zexpr.Expr(clips, exprs, **kw).get_frame(frame_n)
    gclips = [c.std.GPUUpload() for c in clips]
    gpu_f = core.zexpr.Expr(gclips, exprs, **kw).std.GPUDownload().get_frame(frame_n)
    return [np.asarray(cpu_f[p]).copy() for p in range(cpu_f.format.num_planes)], [
        np.asarray(gpu_f[p]).copy() for p in range(gpu_f.format.num_planes)
    ]


def _assert_close_f32(cpu: np.ndarray, gpu: np.ndarray, max_ulp: int = 8, max_abs: float = 1e-5):
    assert cpu.shape == gpu.shape
    c_nan = np.isnan(cpu)
    g_nan = np.isnan(gpu)
    assert np.array_equal(c_nan, g_nan), f"NaN mismatch: {np.sum(c_nan != g_nan)}"
    c_inf = np.isinf(cpu)
    g_inf = np.isinf(gpu)
    assert np.array_equal(c_inf, g_inf), f"Inf mismatch: {np.sum(c_inf != g_inf)}"
    if np.any(c_inf):
        assert np.array_equal(np.sign(cpu[c_inf]), np.sign(gpu[c_inf]))
    fin = np.isfinite(cpu)
    if not np.any(fin):
        return
    cu = cpu[fin].view(np.int32).astype(np.int64)
    gu = gpu[fin].view(np.int32).astype(np.int64)
    # Ordered float-to-int ULP distance
    cu_ord = np.where(cu < 0, np.int64(0x80000000) - cu, cu)
    gu_ord = np.where(gu < 0, np.int64(0x80000000) - gu, gu)
    ulp = np.abs(cu_ord - gu_ord)
    adiff = np.abs(cpu[fin] - gpu[fin])
    bad = (ulp > max_ulp) & (adiff > max_abs)
    assert not np.any(bad), f"max_ulp={ulp.max()}, max_abs={adiff.max()}, bad_count={int(bad.sum())}"


def test_gpu_all_formats_and_mixed_inputs(core: vs.Core):
    for fmt in (vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAY32, vs.GRAYH, vs.GRAYS, vs.YUV420P16, vs.YUV420PH, vs.YUV420PS):
        w, h = (78, 54) if fmt in (vs.YUV420P16, vs.YUV420PH, vs.YUV420PS) else (77, 53)
        c0 = _make_noise_clip(core, fmt, w, h, length=1, seed=10)
        c1 = _make_noise_clip(core, fmt, w, h, length=1, seed=20)
        cp, gp = _eval_pair(core, [c0, c1], ["x y + 2 * x y - min"])
        for a, b in zip(cp, gp):
            if fmt in (vs.GRAYH, vs.YUV420PH):
                assert np.array_equal(a.view(np.uint16), b.view(np.uint16))
            elif fmt in (vs.GRAYS, vs.YUV420PS):
                _assert_close_f32(a, b, max_ulp=1, max_abs=0.0)
            else:
                assert np.array_equal(a, b)

    # Mixed input formats -> f16 output
    u8 = _make_noise_clip(core, vs.GRAY8, 64, 48, length=1, seed=1)
    u16 = _make_noise_clip(core, vs.GRAY16, 64, 48, length=1, seed=2)
    f16 = _make_noise_clip(core, vs.GRAYH, 64, 48, length=1, seed=3)
    f32 = _make_noise_clip(core, vs.GRAYS, 64, 48, length=1, seed=4)
    cp, gp = _eval_pair(core, [u8, u16, f16, f32], ["x 255 / y 65535 / + z + a +"], format=vs.GRAYH)
    assert np.array_equal(cp[0].view(np.uint16), gp[0].view(np.uint16))


def test_gpu_exact_corner_semantics(core: vs.Core):
    # 1. f16 IEEE RTE ties, subnormals, overflow, -0.0, NaN
    rng = np.random.default_rng(7)
    vals = rng.uniform(-2.0, 2.0, (64, 64)).astype(np.float32)
    specials = np.array(
        [
            1.0 + 2.0**-11,  # exact half-ULP tie -> even (0x3c00)
            1.0 + 3.0 * 2.0**-11,  # exact half-ULP tie -> even (0x3c02)
            1.0 + 2.0**-10 - 2.0**-20,
            2.0**-24,  # smallest subnormal f16
            2.0**-25,  # tie to 0
            2.0**-25 * 1.0001,  # rounds up to smallest subnormal
            65504.0,  # max f16
            65519.9,  # rounds to 65504.0
            65520.0,  # tie overflows to +inf
            -0.0,
            0.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=np.float32,
    )
    vals[0, : len(specials)] = specials
    src = _make_clip(core, vals, vs.GRAYS)
    cp, gp = _eval_pair(core, [src], ["x"], format=vs.GRAYH)
    assert np.array_equal(np.isnan(cp[0]), np.isnan(gp[0]))
    non_nan = ~np.isnan(cp[0])
    assert np.array_equal(cp[0][non_nan].view(np.uint16), gp[0][non_nan].view(np.uint16))

    # 2. Integer stores: ties-to-even, NaN -> peak, +inf -> peak, -inf -> 0
    ties = np.array(
        [
            [0.0, 0.5, 1.5, 2.5, 3.5, 254.5, 255.5, -0.5],
            [65534.5, 65535.5, 1000.5, 1001.5, float("nan"), float("inf"), float("-inf"), -100.0],
        ],
        dtype=np.float32,
    )
    src_t = _make_clip(core, ties, vs.GRAYS)
    for fmt in (vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAY32):
        cp, gp = _eval_pair(core, [src_t], ["x"], format=fmt)
        assert np.array_equal(cp[0], gp[0]), f"mismatch for fmt={fmt}: cpu={cp[0]} gpu={gp[0]}"

    # 3. min/max NaN & -0.0, select NaN, sqrt(neg/NaN), rsqrt(0), exp(NaN), mod, float bitops out-of-range
    a = np.array([[float("nan"), 1.0, float("nan"), -0.0, -4.0, 0.0, 1e20, -1e20]], dtype=np.float32)
    b = np.array([[2.0, float("nan"), float("nan"), 0.0, 3.0, 2.5, 7.0, 0xFF]], dtype=np.float32)
    sa, sb = _make_clip(core, a, vs.GRAYS), _make_clip(core, b, vs.GRAYS)
    for ex in (
        "x y min",
        "x y max",
        "x 1 2 ?",
        "x sqrt",
        "x exp",
        "x y copysign",
        "x y bitand",
        "x y bitor",
        "x y bitxor",
        "x bitnot",
        "x not",
        "x sgn",
    ):
        cp, gp = _eval_pair(core, [sa, sb], [ex])
        # Compare finite/inf bit-for-bit (including -0.0 vs +0.0) and NaN presence (canonical NaN payloads differ across CPU/GPU).
        c_arr, g_arr = cp[0], gp[0]
        assert np.array_equal(np.isnan(c_arr), np.isnan(g_arr)), f"op '{ex}' NaN mismatch"
        non_nan = ~np.isnan(c_arr)
        assert np.array_equal(c_arr[non_nan].view(np.uint32), g_arr[non_nan].view(np.uint32)), f"op '{ex}': cpu={c_arr} gpu={g_arr}"

    # mod unfused (check normal magnitudes + NaN/div-by-zero; 1e20 % 255 amplifies 2.5-ULP Vulkan FDiv).
    ma = np.array([[float("nan"), -0.0, -4.0, 0.0, 17.5, -17.5, 1000.25, 5.0]], dtype=np.float32)
    mb = np.array([[2.0, 0.0, 3.0, 2.5, 4.0, 4.0, 7.5, 0.0]], dtype=np.float32)
    cp, gp = _eval_pair(core, [_make_clip(core, ma, vs.GRAYS), _make_clip(core, mb, vs.GRAYS)], ["x y %"])
    _assert_close_f32(cp[0], gp[0], max_ulp=1, max_abs=0.0)

    # rsqrt involves Vulkan FDiv (2.5 ULP spec bound): check finite NaN/0 clamping + <= 2 ULP.
    cp, gp = _eval_pair(core, [sa, sb], ["x rsqrt"])
    _assert_close_f32(cp[0], gp[0], max_ulp=2, max_abs=0.0)

    # 4. Bitwise f32 abs preserves subnormals (even when shaderDenormPreserveFloat32 is false).
    sub = np.array([[-1e-40, 1e-40, -1e-44, 1e-44, -0.0, 0.0, -3.5, float("nan")]], dtype=np.float32)
    cp, gp = _eval_pair(core, [_make_clip(core, sub, vs.GRAYS)], ["x abs"])
    assert np.array_equal(np.isnan(cp[0]), np.isnan(gp[0]))
    non_nan = ~np.isnan(cp[0])
    assert np.array_equal(cp[0][non_nan].view(np.uint32), gp[0][non_nan].view(np.uint32))

    # 5. Unvalidated out-of-range 9..15-bit samples (e.g. GRAY10 holding 65535) must not overflow i32 narrowing.
    oor10 = np.full((16, 16), 65535, dtype=np.uint16)
    c_oor10 = _make_clip(core, oor10, vs.GRAY10)
    for dst_fmt in (vs.GRAYS, vs.GRAY16):
        cp, gp = _eval_pair(core, [c_oor10], ["x dup *"], format=dst_fmt)
        assert np.array_equal(cp[0], gp[0]), f"GRAY10 OOR overflow for dst_fmt={dst_fmt}"


def test_gpu_opt1_integer_wrapping(core: vs.Core):
    for fmt in (vs.GRAY8, vs.GRAY16, vs.GRAY32):
        c0 = _make_noise_clip(core, fmt, 64, 48, length=1, seed=31)
        c1 = _make_noise_clip(core, fmt, 64, 48, length=1, seed=32)
        for ex in (
            "x y + 100000 * x y - bitxor x bitnot bitand",
            "x y < x y = or x y > xor x neg y abs min max",
            "x 3 / y 7 % +",
            "x y > x 12345 * y -77 + ?",
        ):
            cp, gp = _eval_pair(core, [c0, c1], [ex], opt=1)
            if "/" in ex or "%" in ex:
                if fmt == vs.GRAY32:
                    assert np.max(np.abs(cp[0].view(np.int32).astype(np.int64) - gp[0].view(np.int32).astype(np.int64))) <= 1
                else:
                    assert np.max(np.abs(cp[0].astype(np.int32) - gp[0].astype(np.int32))) <= 1
            else:
                assert np.array_equal(cp[0], gp[0]), f"opt=1 mismatch fmt={fmt} expr={ex}"

    # Regression test: opt=1 integer abs of negated/shifted comparison to float output (NVIDIA SAbs miscompile).
    c8_0 = _make_noise_clip(core, vs.GRAY8, 64, 48, length=1, seed=33)
    c8_1 = _make_noise_clip(core, vs.GRAY8, 64, 48, length=1, seed=34)
    for ex in ("x y > neg abs", "x y = 1 - abs"):
        for dst_fmt in (vs.GRAYS, vs.GRAYH, vs.GRAY16):
            cp, gp = _eval_pair(core, [c8_0, c8_1], [ex], format=dst_fmt, opt=1)
            assert np.array_equal(cp[0], gp[0]), f"opt=1 cmp abs mismatch expr={ex} dst={dst_fmt}"


def test_gpu_transcendentals_parity(core: vs.Core):
    x_pos = np.geomspace(1e-6, 100.0, 4096, dtype=np.float32).reshape(64, 64)
    x_unit = np.linspace(-0.999, 0.999, 4096, dtype=np.float32).reshape(64, 64)
    x_trig = np.linspace(-1e4, 1e4, 4096, dtype=np.float32).reshape(64, 64)
    x_exp = np.linspace(-100.0, 100.0, 4096, dtype=np.float32).reshape(64, 64)
    y_exp = np.linspace(-3.0, 3.0, 4096, dtype=np.float32).reshape(64, 64)

    checks = [
        ("x sqrt", [x_pos], 2),
        ("x rsqrt", [x_pos], 4),
        ("x exp", [x_exp], 4),
        ("x exp2", [x_exp], 4),
        ("x log", [x_pos], 6),
        ("x log2", [x_pos], 6),
        ("x sin", [x_trig], 4),
        ("x cos", [x_trig], 4),
        ("x tan", [x_trig], 16),
        ("x atan", [x_trig], 6),
        ("x asin", [x_unit], 6),
        ("x acos", [x_unit], 6),
        ("x y atan2", [x_trig, y_exp], 8),
        # pow(x, y) amplifies log2 division's 2.5 ULP by |y * log2(x)| (~64 ULP at 1e-6^-3 = 1e18).
        ("x y pow", [x_pos, y_exp], 96),
        ("x y pow", [x_unit, y_exp], 96),  # negative bases with non-const exponent
    ]
    for ex, arrs, ulp in checks:
        clips = [_make_clip(core, a, vs.GRAYS) for a in arrs]
        cp, gp = _eval_pair(core, clips, [ex])
        _assert_close_f32(cp[0], gp[0], max_ulp=ulp, max_abs=1e-5)

    # Exact contracts without a 1e-5 absolute floor:
    # - log2 exact at powers of two (2^-20..2^20)
    # - log/log2 accurate near 1.0 (no cancellation drift)
    # - exp2 exact at integers (-126..127)
    # - dynamic (inf, 0) pow -> 1.0
    p2 = np.array([[2.0**k for k in range(-20, 21)]], dtype=np.float32)
    cp_p2, gp_p2 = _eval_pair(core, [_make_clip(core, p2, vs.GRAYS)], ["x log2"])
    assert np.array_equal(cp_p2[0], gp_p2[0]), f"log2 power-of-2 mismatch: cpu={cp_p2[0]} gpu={gp_p2[0]}"

    near1 = np.array([[1.0 - 2.0**-24, 1.0 + 2.0**-23, 1.0 - 1e-6, 1.0 + 1e-6, 1.0 - 1e-4, 1.0 + 1e-4]], dtype=np.float32)
    for ex in ("x log2", "x log"):
        cp_n1, gp_n1 = _eval_pair(core, [_make_clip(core, near1, vs.GRAYS)], [ex])
        _assert_close_f32(cp_n1[0], gp_n1[0], max_ulp=6, max_abs=0.0)

    ints = np.arange(-126, 128, dtype=np.float32).reshape(1, -1)
    cp_e2, gp_e2 = _eval_pair(core, [_make_clip(core, ints, vs.GRAYS)], ["x exp2"])
    assert np.array_equal(cp_e2[0], gp_e2[0]), f"exp2 integer mismatch"

    inf_a = np.array([[float("inf"), float("inf"), float("nan"), 0.0]], dtype=np.float32)
    zero_b = np.array([[0.0, 2.0, 0.0, 0.0]], dtype=np.float32)
    cp_ip, gp_ip = _eval_pair(core, [_make_clip(core, inf_a, vs.GRAYS), _make_clip(core, zero_b, vs.GRAYS)], ["x y pow"])
    _assert_close_f32(cp_ip[0], gp_ip[0], max_ulp=4, max_abs=0.0)

    # f16 subnormal input -> f32 output preserves denormals on scalar/spatial OpFConvert loads
    f16_sub = np.array([[2.0**-24, -2.0**-24, 2.0**-15, -2.0**-15, 0.0, -0.0, 1.0, -1.0]], dtype=np.float16)
    for ex in ("x", "x[0,0]"):
        cp_h, gp_h = _eval_pair(core, [_make_clip(core, f16_sub, vs.GRAYH)], [ex], format=vs.GRAYS)
        assert np.array_equal(cp_h[0].view(np.uint32), gp_h[0].view(np.uint32)), f"f16->f32 subnormal mismatch ({ex})"


def test_gpu_spatial_dynamic_hoisting_and_workloads(core: vs.Core):
    c16 = _make_noise_clip(core, vs.YUV420P16, 96, 64, length=3, seed=50)
    # Small width < 65 tests runtime [-dim, dim] mirror clamp!
    c_narrow = _make_noise_clip(core, vs.GRAY16, 32, 24, length=1, seed=51)

    spatial_exprs = [
        ("x[-1,-1] x[0,-1] + x[1,-1] + x[-1,0] + x + x[1,0] + x[-1,1] + x[0,1] + x[1,1] + 9 /", 0, 1),
        ("x[-1,-1] x[1,-1] - 2 x[-1,0] * + 2 x[1,0] * - x[-1,1] + x[1,1] - abs x[-1,-1] 2 x[0,-1] * + x[1,-1] + x[-1,1] - 2 x[0,1] * - x[1,1] - abs +", 0, 0),
        ("x[-1,-1] x[0,-1] x[1,-1] x[-1,0] x x[1,0] x[-1,1] x[0,1] x[1,1] sort9 drop4 swap4 drop4", 1, 0),
        ("x[-65,0] x[65,0] max x min", 1, 0),
    ]
    for ex, bmode, tol in spatial_exprs:
        cp, gp = _eval_pair(core, [c16], [ex], boundary=bmode)
        for a, b in zip(cp, gp):
            assert np.max(np.abs(a.astype(np.int32) - b.astype(np.int32))) <= tol

    # Narrow clip mirror clamp (width=32, offset=±65)
    cp, gp = _eval_pair(core, [c_narrow], ["x[-65,0]:m x[65,0]:m + x[0,-40]:m + x[0,40]:m + 4 /"], boundary=1)
    assert np.max(np.abs(cp[0].astype(np.int32) - gp[0].astype(np.int32))) <= 1

    # Two dense mirror stencils on tiny planes: smem clip selection must match plane dimensions
    # and never alias across different plane sizes in the pipeline cache.
    x_taps = " ".join(f"x[{dx},0]" for dx in range(-8, 9)) + " +" * 16
    y_taps = " ".join(f"y[{dx},{dy}]" for dy in range(-1, 3) for dx in range(-1, 3)) + " +" * 15
    dual_stencil = f"{x_taps} {y_taps} +"
    for tw, th in ((64, 48), (9, 9), (8, 8), (7, 5), (4, 4)):
        sx = _make_noise_clip(core, vs.GRAYS, tw, th, length=1, seed=60 + tw)
        sy = _make_noise_clip(core, vs.GRAYS, tw, th, length=1, seed=70 + th)
        cp, gp = _eval_pair(core, [sx, sy], [dual_stencil], boundary=1)
        _assert_close_f32(cp[0], gp[0], max_ulp=1, max_abs=0.0)

    # Kirsch 5x5 + Mandelbrot (host hoisting + uniform chroma fill) + Rotate (dynamic src0[])
    bench_dir = Path(__file__).resolve().parent.parent / "bench"
    for bname, tol in (("kirsch", 1), ("mandelbrot", 1), ("rotate", 2)):
        captured: dict = {}

        def _cap(_g, expr, **kw):
            captured["expr"] = expr
            captured["kw"] = kw

        src_txt = (bench_dir / f"{bname}.py").read_text().replace("from common import run_case", "")
        exec(src_txt, {"run_case": _cap})
        expr_spec = captured["expr"]
        expr_list = expr_spec["p16"] if isinstance(expr_spec, dict) else [expr_spec]
        kw = {k: v for k, v in captured["kw"].items() if k in ("boundary", "opt")}
        cp, gp = _eval_pair(core, [c16], expr_list, frame_n=2, **kw)
        for a, b in zip(cp, gp):
            diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
            assert diff.max() <= tol, f"{bname}: max_diff={diff.max()}"


def test_gpu_props_dynamic_range_overflow_and_copy(core: vs.Core):
    # 1. Props (int, float, data, missing -> NaN) + dynamic `_Range` flipping across frames (incl. opt=1!)
    base = _make_noise_clip(core, vs.YUV420P16, 64, 48, length=2, seed=70)

    def set_props(n, f):
        out = f.copy()
        out.props["Gain"] = 2.5 if n == 0 else 0.5
        out.props["Tag"] = b"\x0a"
        out.props["_Range"] = 0 if n == 0 else 1  # flip full <-> limited between frames!
        return out

    c = base.std.ModifyFrame(base, set_props)
    for opt in (0, 1):
        expr = "x x.Gain * plane_max + x.Tag + x.Missing 0 = 10 20 ? +" if opt == 0 else "x plane_max + plane_min -"
        for fn in (0, 1):
            cp, gp = _eval_pair(core, [c], [expr], frame_n=fn, opt=opt)
            for a, b in zip(cp, gp):
                assert np.array_equal(a, b), f"opt={opt} fn={fn} mismatch"

    # 2. >32 clips (40 clips -> exercises BDA overflow TableStruct HostScratch path!)
    clips40 = [_make_noise_clip(core, vs.GRAY16, 32, 32, length=1, seed=100 + i) for i in range(40)]
    sum_expr = " ".join(f"src{i}" for i in range(40)) + " +" * 39 + " 40 /"
    cp, gp = _eval_pair(core, clips40, [sum_expr])
    assert np.max(np.abs(cp[0].astype(np.int32) - gp[0].astype(np.int32))) <= 1

    # 3. Empty-string `""` zero-copy plane passthrough + format-override undefined plane zero-fill
    cp, gp = _eval_pair(core, [base], ["x 100 +", "", "x 200 -"])
    assert np.array_equal(cp[0], gp[0])
    assert np.array_equal(cp[1], gp[1])
    assert np.array_equal(cp[2], gp[2])

    g_ov = core.zexpr.Expr([base.std.GPUUpload()], ["x 256 /", ""], format=vs.YUV420P8).std.GPUDownload().get_frame(0)
    assert np.all(np.asarray(g_ov[1]) == 0) and np.all(np.asarray(g_ov[2]) == 0)


def test_gpu_scale_operators(core: vs.Core):
    """GPU vs CPU parity for scale_delta/scale_value/scale_mask incl. chroma bias toggle, opt=1, float _Range, k=3."""

    def with_range(clip: vs.VideoNode, fn) -> vs.VideoNode:
        def apply(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
            out = f.copy()
            r = fn(n)
            if r is not None:
                out.props["_Range"] = r
            return out

        return clip.std.ModifyFrame(clip, apply)

    # 1. Chroma bias flip (`scale_value:8` limited bare 8, and `scale_value:8f` bias=-128 on full) on YUV444P16 GPU (opt=0 & opt=1)!
    y16 = with_range(
        core.std.BlankClip(format=vs.YUV444P16, width=32, height=16, length=3, color=[1000, 2000, 3000]),
        lambda n: [0, 1, 0][n],
    )
    for opt in (0, 1):
        for fn, exp_y, exp_uv in ((0, 25600, 25600), (1, 25137, 24576), (2, 25600, 25600)):
            cp, gp = _eval_pair(core, [y16], ["100 scale_value:8"], frame_n=fn, opt=opt)
            for a, b in zip(cp, gp):
                assert np.array_equal(a, b), f"chroma bias flip mismatch on frame {fn} opt={opt}"
            assert int(gp[0][0, 0]) == exp_y
            assert int(gp[1][0, 0]) == exp_uv
            assert int(gp[2][0, 0]) == exp_uv
        cp_8f, gp_8f = _eval_pair(core, [y16], ["100 scale_value:8f"], frame_n=1, opt=opt)
        assert np.array_equal(cp_8f[0], gp_8f[0]) and np.array_equal(cp_8f[1], gp_8f[1])
        assert int(gp_8f[0][0, 0]) == 25700 and int(gp_8f[1][0, 0]) == 25572

    # 2. `opt=1` scale_delta:x:10 (GRAY8) and scale_delta:8 (GRAY10) flipping limited <-> full on GPU!
    g8 = with_range(_make_noise_clip(core, vs.GRAY8, 32, 16, length=2, seed=801), lambda n: n)
    g10 = with_range(_make_noise_clip(core, vs.GRAY10, 32, 16, length=2, seed=802), lambda n: n)
    for opt in (0, 1):
        for fn in (0, 1):
            cp, gp = _eval_pair(core, [g8], ["x scale_delta:x:10"], format=vs.GRAYS, frame_n=fn, opt=opt)
            _assert_close_f32(cp[0], gp[0], max_ulp=1)
            cp10, gp10 = _eval_pair(core, [g10], ["50 scale_delta:8"], format=vs.GRAYS, frame_n=fn, opt=opt)
            _assert_close_f32(cp10[0], gp10[0], max_ulp=1)
            cp_id, gp_id = _eval_pair(core, [g8], ["x scale_value:x:x"], frame_n=fn, opt=opt)
            assert np.array_equal(cp_id[0], gp_id[0])

    # 3. Float clips carrying raw `_Range=0` vs `_Range=1` on GPU (YUV420PS & YUV444PH), plus float -> int dst & clip -> fixed.
    for fmt in (vs.YUV420PS, vs.YUV444PH):
        cf = with_range(_make_noise_clip(core, fmt, 32, 16, length=2, seed=810), lambda n: n)
        for expr in ("x 10 scale_delta:8 +", "100 scale_value:8", "32 scale_mask:8"):
            for fn in (0, 1):
                cp, gp = _eval_pair(core, [cf], [expr], frame_n=fn)
                for a, b in zip(cp, gp):
                    _assert_close_f32(a.astype(np.float32), b.astype(np.float32), max_ulp=2, max_abs=1e-3 if fmt == vs.YUV444PH else 1e-6)

    yps_3 = with_range(_make_noise_clip(core, vs.YUV420PS, 32, 16, length=3, seed=815), lambda n: [0, 1, None][n])
    for fn in (0, 1, 2):
        for expr in ("x scale_value:x:dst", "10 scale_delta:8:dst", "0.05 scale_delta:32:dst"):
            cp, gp = _eval_pair(core, [yps_3], [expr], format=vs.YUV420P16, frame_n=fn)
            for a, b in zip(cp, gp):
                assert np.max(np.abs(a.astype(np.int32) - b.astype(np.int32))) <= 1, f"float->int dst mismatch {expr} fn={fn}"
    for fn in (0, 1):
        cp, gp = _eval_pair(core, [yps_3], ["0.05 scale_delta:x:8"], format=vs.YUV420PS, frame_n=fn)
        for a, b in zip(cp, gp):
            _assert_close_f32(a, b, max_ulp=1)

    # 4. Multi-clip normalized blend + YUV444P8/RGB24 missing `_Range` + 3 distinct `_Range` clips.
    c8 = with_range(_make_noise_clip(core, vs.YUV420P8, 32, 16, length=2, seed=820), lambda n: n)
    c16 = with_range(_make_noise_clip(core, vs.YUV420P16, 32, 16, length=2, seed=821), lambda n: 1 - n)
    for fn in (0, 1):
        cp, gp = _eval_pair(
            core,
            [c8, c16],
            ["x scale_value:x:32 y scale_value:y:32 0.5 lerp scale_value:32:dst"],
            format=vs.YUV420P10,
            frame_n=fn,
        )
        for a, b in zip(cp, gp):
            assert np.max(np.abs(a.astype(np.int32) - b.astype(np.int32))) <= 1

    yuv8 = core.std.BlankClip(format=vs.YUV444P8, width=16, height=8, length=1, color=[16, 128, 235])
    rgb24 = core.std.BlankClip(format=vs.RGB24, width=16, height=8, length=1, color=[0, 0, 0])
    cp, gp = _eval_pair(core, [yuv8, rgb24], ["x scale_value:x:y"])
    for a, b in zip(cp, gp):
        assert np.array_equal(a, b)
    assert int(gp[0][0, 0]) == 0 and int(gp[2][0, 0]) == 255

    g16 = core.std.BlankClip(format=vs.GRAY16, width=16, height=8, length=4)
    cx = with_range(g16, lambda n: n & 1)
    cy = with_range(g16, lambda n: (n >> 1) & 1)
    cz = with_range(g16, lambda n: (n & 1) ^ ((n >> 1) & 1))
    for fn in range(4):
        cp, gp = _eval_pair(core, [cx, cy, cz], ["10 scale_delta:8:x 10 scale_delta:8:y + 10 scale_delta:8:z +"], frame_n=fn)
        assert np.array_equal(cp[0], gp[0])

    # 5. Fractional, negative and out-of-range results + OOR 10-bit identity + per-pixel scaling on GPU.
    g10_201 = with_range(core.std.BlankClip(format=vs.GRAY10, width=16, height=8, length=2, color=[201]), lambda n: n)
    for fn in (0, 1):
        for expr in (
            "x 50 scale_delta:8 >",
            "x -10 scale_delta:8 +",
            "-5 scale_value:8",
            "300 scale_value:8",
            "2.0 scale_mask:32",
        ):
            cp, gp = _eval_pair(core, [g10_201], [expr], format=vs.GRAYS, frame_n=fn)
            _assert_close_f32(cp[0], gp[0], max_ulp=2)
    _, gp_neg = _eval_pair(core, [g10_201], ["-5 scale_value:8"], format=vs.GRAYS, frame_n=1)
    _, gp_hi = _eval_pair(core, [g10_201], ["300 scale_value:8"], format=vs.GRAYS, frame_n=1)
    assert abs(float(gp_neg[0][0, 0]) + 21 * 1023 / 219) < 1e-3 and abs(float(gp_hi[0][0, 0]) - 284 * 1023 / 219) < 1e-3
    _, gp_lim = _eval_pair(core, [g10_201], ["x 50 scale_delta:8 >"], frame_n=0)
    _, gp_full = _eval_pair(core, [g10_201], ["x 50 scale_delta:8 >"], frame_n=1)
    assert int(gp_lim[0][0, 0]) == 1 and int(gp_full[0][0, 0]) == 1

    # OOR 10-bit pixel (2000 in uint16) unchanged by identity scale ops on GPU (opt=0 & opt=1):
    def write_oor10(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        out = f.copy()
        arr = np.asarray(out[0])
        arr[:, :8] = 2000
        arr[:, 8:] = 500
        return out

    g10_oor = core.std.BlankClip(format=vs.GRAY10, width=16, height=8, length=1).std.SetFrameProp("_Range", intval=0)
    g10_oor = g10_oor.std.ModifyFrame(g10_oor, write_oor10)
    for opt in (0, 1):
        cp, gp = _eval_pair(core, [g10_oor], ["x scale_value:x:x"], format=vs.GRAYS, opt=opt)
        assert np.array_equal(cp[0], gp[0]) and np.all(gp[0][:, :8] == 2000.0) and np.all(gp[0][:, 8:] == 500.0)

    # Non-constant per-pixel scaling & reverse `clip -> fixed` on GPU:
    g16_noise = with_range(_make_noise_clip(core, vs.GRAY16, 33, 15, length=2, seed=830), lambda n: n)
    for fn in (0, 1):
        for expr in ("x 100 - scale_delta:x:16", "x 0.5 + scale_mask:x:x"):
            cp, gp = _eval_pair(core, [g8], [expr], format=vs.GRAYS, frame_n=fn)
            assert np.array_equal(cp[0], gp[0]), f"GPU per-pixel mismatch {expr!r} fn={fn}"
        for expr in ("x 2 * scale_value:x:10", "x scale_value:x:8", "x scale_mask:x:8"):
            cp, gp = _eval_pair(core, [g16_noise], [expr], format=vs.GRAYS, frame_n=fn)
            _assert_close_f32(cp[0], gp[0], max_ulp=1)

    # 6. CPU vs GPU `opt=1` exact i32 parity for integer-output scale_* (incl. >2^24 exact arithmetic,
    #    8->16 exact-int dynamic scale_value chroma, scale_mask, and NaN passthrough).
    for fn in (0, 1):
        cp_i, gp_i = _eval_pair(
            core,
            [g16_noise],
            ["10 scale_delta:8 100000 * 1 +"],
            format=vs.GRAY32,
            frame_n=fn,
            opt=1,
        )
        assert np.array_equal(cp_i[0], gp_i[0]), f"opt=1 >2^24 scale_delta mismatch fn={fn}"
        exp_v = (2560 if fn == 0 else 2570) * 100000 + 1
        assert int(gp_i[0][0, 0]) == exp_v

        cp_nan, gp_nan = _eval_pair(core, [g16_noise], ["0 0 / scale_delta:8:16"], format=vs.GRAYS, frame_n=fn, opt=1)
        assert np.all(np.isnan(cp_nan[0])) and np.all(np.isnan(gp_nan[0]))

        for expr in ("x scale_value:x:y y - abs", "x scale_mask:x:y y - abs"):
            cp_m, gp_m = _eval_pair(core, [c8, c16], [expr], format=vs.YUV420P16, frame_n=fn, opt=1)
            for a, b in zip(cp_m, gp_m):
                assert np.array_equal(a, b), f"opt=1 mixed 8/16 mismatch {expr!r} fn={fn}"

        cp_8_16, gp_8_16 = _eval_pair(core, [c8], ["x scale_value:x:dst"], format=vs.YUV420P16, frame_n=fn, opt=1)
        for a, b in zip(cp_8_16, gp_8_16):
            assert np.array_equal(a, b), f"opt=1 8->16 chroma mismatch fn={fn}"


def test_gpu_scale_explicit_round_clamp_matches_old_result(core: vs.Core):
    """`<scale_op> round 0 peak clip` on GPU equals the former built-in rounding and clamping."""
    for full in (0, 1):
        c10 = core.std.BlankClip(format=vs.GRAY10, width=16, height=8, length=1).std.SetFrameProp("_Range", intval=full)
        c16 = _make_noise_clip(core, vs.GRAY16, 33, 15, length=1, seed=840).std.SetFrameProp("_Range", intval=full)
        for opt in (0, 1):
            for expr, old in (
                ("50 scale_delta:8", (200.0, 201.0)[full]),
                ("-10 scale_delta:8", 0.0),
                ("-5 scale_value:8", 0.0),
                ("300 scale_value:8", 1023.0),
                ("-1 scale_mask:8", 0.0),
                ("2.0 scale_mask:32", 1023.0),
            ):
                cp, gp = _eval_pair(core, [c10], [f"{expr} round 0 range_max clip"], format=vs.GRAYS, opt=opt)
                assert np.all(cp[0] == old) and np.all(gp[0] == old), f"{expr!r} full={full} opt={opt}"
            for expr in ("x 2 * scale_value:x:10", "x 30000 - scale_delta:x:10", "x 2 * scale_mask:x:10"):
                cp, gp = _eval_pair(core, [c16], [f"{expr} round 0 1023 clip"], format=vs.GRAYS, opt=opt)
                assert np.array_equal(cp[0], gp[0]), f"{expr!r} full={full} opt={opt}"
                assert np.all(gp[0] == np.rint(gp[0]))
                assert gp[0].min() == 0.0 if "delta" in expr else gp[0].max() == 1023.0


def test_gpu_residency_and_error_guards(core: vs.Core):
    c_cpu = core.std.BlankClip(format=vs.YUV420P16, width=64, height=64, length=2, color=[1000, 2000, 3000])
    c_gpu = c_cpu.std.GPUUpload()

    # Expr mixed CPU+GPU refused
    with pytest.raises(vs.Error, match="mix CPU and GPU"):
        core.zexpr.Expr([c_gpu, c_cpu], ["x y +"])

    # Variable-resolution GPU clip refused with R82 message
    c_gpu2 = core.std.BlankClip(format=vs.YUV420P16, width=96, height=64, length=1).std.GPUUpload()
    var_gpu = core.std.Splice([c_gpu, c_gpu2], mismatch=True)
    with pytest.raises(vs.Error, match="constant format and dimensions"):
        core.zexpr.Expr([var_gpu], ["x"])

    # Select: mixed clip_src refused, cross-residency prop_src allowed
    with pytest.raises(vs.Error, match="mix CPU and GPU"):
        core.zexpr.Select([c_gpu, c_cpu], [c_cpu], ["0"])
    c_sel = core.zexpr.Select([c_gpu, c_gpu], [c_cpu], ["1"])
    assert int(np.asarray(c_sel.std.GPUDownload().get_frame(0)[0])[0, 0]) == 1000

    # PropExpr: clips[1..] exempt from residency match
    c_p = c_cpu.std.SetFrameProp("k", intval=7)
    pe = core.zexpr.PropExpr([c_gpu, c_p], out="y.k 3 *")
    f_pe = pe.std.GPUDownload().get_frame(0)
    assert f_pe.props["out"] == 21

    # Complexity limit refuses huge sortN median and very deep chains cleanly without crashing
    huge = " ".join(f"x[{i},0]" for i in range(400)) + " sort400 drop200 swap199 drop199"
    with pytest.raises(vs.Error, match="GPUDownload"):
        core.zexpr.Expr([c_gpu], [huge])

    deep_chain = "x " + "X * Y + " * 10000
    with pytest.raises(vs.Error, match="GPUDownload"):
        core.zexpr.Expr([c_gpu], [deep_chain])

    # >16-bit integer built-in diagnostics match CPU and name the offending built-in
    c32_gpu = core.std.BlankClip(format=vs.GRAY32, width=32, height=32, length=1).std.GPUUpload()
    with pytest.raises(vs.Error, match="built-in 'range_max' is unsupported on >16-bit integer clips"):
        core.zexpr.Expr([c32_gpu], ["range_max"])
    with pytest.raises(vs.Error, match="built-in 'scale_delta' is unsupported on >16-bit integer clips"):
        core.zexpr.Expr([c32_gpu], ["x scale_delta:8"])


def test_gpu_random_exact_fuzzer(core: vs.Core):
    """Bit-exact (zero tolerance) random DAG fuzzer covering exact integer & float ops."""
    fmts = [vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAY32, vs.GRAYH, vs.GRAYS]
    dims = [(48, 32), (13, 11), (7, 5), (65, 19)]
    atoms = ["x", "y", "X", "Y", "N", "width", "height", "x[-1,0]:c", "y[0,1]:m", "1.75", "-3", "0.5"]
    unaries = ["abs", "sgn", "trunc", "floor", "ceil", "round", "not", "bitnot"]
    binaries = ["+", "-", "*", "min", "max", "copysign", "<", "<=", ">", ">=", "=", "and", "or", "xor", "bitand", "bitor", "bitxor"]

    rng = random.Random(202601)
    for i in range(120):
        f0 = rng.choice(fmts)
        f1 = rng.choice(fmts)
        fd = rng.choice(fmts)
        w, h = rng.choice(dims)
        opt = i & 1
        bmode = (i >> 1) & 1
        toks = []
        depth = 0
        for _ in range(12):
            k = rng.randrange(10)
            if depth == 0 or (depth < 3 and k < 4):
                toks.append(rng.choice(atoms))
                depth += 1
            elif k < 6:
                toks.append(rng.choice(unaries))
            elif depth >= 2 and k < 9:
                toks.append(rng.choice(binaries))
                depth -= 1
            elif depth >= 3:
                toks.append("?")
                depth -= 2
            else:
                toks.append(rng.choice(atoms))
                depth += 1
        while depth > 1:
            toks.append("+")
            depth -= 1
        expr = " ".join(toks)
        c0 = _make_noise_clip(core, f0, w, h, length=1, seed=200 + i)
        c1 = _make_noise_clip(core, f1, w, h, length=1, seed=400 + i)
        cp, gp = _eval_pair(core, [c0, c1], [expr], format=fd, opt=opt, boundary=bmode)
        a, b = cp[0], gp[0]
        if fd in (vs.GRAYS, vs.GRAYH):
            assert np.array_equal(a, b, equal_nan=True), f"exact fuzz #{i} ({expr}) fmt={fd} opt={opt}"
        else:
            assert np.array_equal(a, b), f"exact fuzz #{i} ({expr}) fmt={fd} opt={opt}"


def test_gpu_random_approx_fuzzer(core: vs.Core):
    """Random DAG fuzzer covering division and transcendental ops with ULP bounds."""
    fmts = [vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAY32, vs.GRAYH, vs.GRAYS]
    atoms = ["x", "y", "X", "Y", "N", "width", "height", "x[-1,0]:c", "y[0,1]:m", "1.75", "-3", "0.5"]
    unaries = ["neg", "abs", "sqrt", "rsqrt", "sgn", "trunc", "floor", "ceil", "round", "not", "exp", "exp2", "log", "log2", "sin", "cos", "atan"]
    binaries = ["+", "-", "*", "/", "%", "min", "max", "copysign", "<", "<=", ">", ">=", "=", "and", "or", "xor"]

    rng = random.Random(202602)
    for i in range(40):
        f0 = rng.choice(fmts)
        f1 = rng.choice(fmts)
        fd = rng.choice(fmts)
        opt = i & 1
        toks = []
        depth = 0
        for _ in range(12):
            k = rng.randrange(10)
            if depth == 0 or (depth < 3 and k < 4):
                toks.append(rng.choice(atoms))
                depth += 1
            elif k < 6:
                toks.append(rng.choice(unaries))
            elif depth >= 2 and k < 9:
                toks.append(rng.choice(binaries))
                depth -= 1
            elif depth >= 3:
                toks.append("?")
                depth -= 2
            else:
                toks.append(rng.choice(atoms))
                depth += 1
        while depth > 1:
            toks.append("+")
            depth -= 1
        expr = " ".join(toks)
        c0 = _make_noise_clip(core, f0, 48, 32, length=1, seed=600 + i)
        c1 = _make_noise_clip(core, f1, 48, 32, length=1, seed=700 + i)
        cp, gp = _eval_pair(core, [c0, c1], [expr], format=fd, opt=opt)
        a, b = cp[0], gp[0]
        if fd == vs.GRAYS:
            _assert_close_f32(a, b, max_ulp=64, max_abs=1e-4)
        elif fd == vs.GRAYH:
            af, bf = a.astype(np.float32), b.astype(np.float32)
            _assert_close_f32(af, bf, max_ulp=64, max_abs=2e-3)
        elif fd == vs.GRAY32:
            diff = np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))
            assert (diff > 2).mean() < 0.01, f"approx fuzz #{i} ({expr}) GRAY32 bad={(diff>2).mean()}"
        else:
            diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
            assert (diff > 1).mean() < 0.01, f"approx fuzz #{i} ({expr}) int bad={(diff>1).mean()}"


def test_gpu_cache_eviction_and_vulkan_validation_layers_clean(zexpr_lib: Path):
    # Run in a subprocess with VS_VULKAN_VALIDATION=1 exercising pipeline cache hits,
    # >256-entry LRU eviction while live filters exist, overflow table, Select, PropExpr, and teardown.
    script = f"""
import vapoursynth as vs
core = vs.core
core.std.LoadPlugin(r"{zexpr_lib}")
c = core.std.BlankClip(format=vs.YUV420P16, width=64, height=64, length=2, color=[1000, 2000, 3000]).std.GPUUpload()
# 1. Constant-slotted cache hits (same pipeline, different constants)
live = [core.zexpr.Expr([c], [f"x {{i}} +"]) for i in range(16)]
# 2. Force >256 unique topologies to exercise refcounted LRU eviction while `live` stays alive
for i in range(270):
    ops = " ".join(["dup + 0.5 *" if ((i >> b) & 1) else "1 +" for b in range(9)])
    tmp = core.zexpr.Expr([c], [f"x {{ops}}"])
    if i in (0, 269):
        _ = tmp.std.GPUDownload().get_frame(0)
# 3. Execute live filters AFTER eviction to prove refcount protected their VkPipelines!
for flt in live:
    _ = flt.std.GPUDownload().get_frame(0)
# 4. Spatial + overflow table (>32 clips) + scale operators + Select + PropExpr
sc = core.zexpr.Expr([c], ["x 10 scale_delta:8 + 100 scale_value:8 + 32 scale_mask:8 -"])
_ = sc.std.GPUDownload().get_frame(0)
clips40 = [c] * 40
s40 = core.zexpr.Expr(clips40, [" ".join(f"src{{i}}" for i in range(40)) + " +" * 39])
_ = s40.std.GPUDownload().get_frame(0)
sel = core.zexpr.Select([c, live[0]], [c], ["0"])
pe = core.zexpr.PropExpr([sel], test="N 1 +")
_ = pe.std.GPUDownload().get_frame(0)
# 5. Drop all live filters so VkCtx destroys & persists VkPipelineCache blob, then recreate in FrameEval
del live, tmp, s40, sel, pe
fe = core.std.FrameEval(c, lambda n: core.zexpr.Expr([c], [f"x {{n}} +"]))
for i in range(2):
    _ = fe.std.GPUDownload().get_frame(i)
print("VALIDATION_OK")
"""
    env = os.environ.copy()
    env["VS_VULKAN_VALIDATION"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=180)
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, f"Validation subprocess failed:\n{combined}"
    assert "VALIDATION_OK" in proc.stdout
    for bad in ("Vulkan error:", "Vulkan warning:", "VUID-"):
        assert bad not in combined, f"Vulkan validation reported {bad}:\n{combined}"

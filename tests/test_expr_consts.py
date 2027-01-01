"""Tests for per-clip, per-frame built-in constants (7 ExprToken names) and variable-format/res Expr."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
import vapoursynth as vs

from helpers import assert_same_clip, make_clip, plane_array

ALL_SEVEN = ("range_min", "range_max", "range_size", "mask_max", "neutral", "plane_min", "plane_max")
FORMAT_ONLY_FIVE = ("range_min", "range_max", "range_size", "mask_max", "neutral")


def jetpack_value(kind: str, vf: vs.VideoFormat, plane: int, is_full: bool) -> int | float:
    """Independent oracle matching vs-jetpack `af85c5f4` `ExprToken.get_value`."""
    is_chroma = vf.color_family == vs.YUV and plane > 0
    if vf.sample_type == vs.FLOAT:
        if kind in ("range_min", "plane_min"):
            return -0.5 if is_chroma else 0.0
        if kind in ("range_max", "plane_max"):
            return 0.5 if is_chroma else 1.0
        if kind in ("range_size", "mask_max"):
            return 1.0
        if kind == "neutral":
            return 0.0
        raise ValueError(kind)

    b = vf.bits_per_sample
    peak = (1 << b) - 1
    shift8 = b - 8
    if kind == "range_min":
        return 0
    if kind in ("range_max", "mask_max"):
        return peak
    if kind == "range_size":
        return 1 << b
    if kind == "neutral":
        return 1 << (b - 1)
    if kind == "plane_min":
        return 0 if is_full else (16 << shift8)
    if kind == "plane_max":
        return peak if is_full else ((240 if is_chroma else 235) << shift8)
    raise ValueError(kind)


def lit_str(val: int | float, is_float_target: bool) -> str:
    """D1 literal spelling: float targets always carry a decimal point; integer targets are integers."""
    if is_float_target:
        s = repr(float(val))
        return s if ("." in s or "e" in s or "E" in s) else f"{s}.0"
    return str(int(val))


def _with_props(core: vs.Core, clip: vs.VideoNode, fn) -> vs.VideoNode:
    def apply(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        out = f.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            for k, v in fn(n).items():
                out.props[k] = v
        return out

    return clip.std.ModifyFrame(clip, apply)


def test_expr_phase_a_all_formats_and_opt1_exact(core: vs.Core) -> None:
    """Built-in constants in Expr match their literal twins bit-for-bit across formats, planes, and opt=0/1."""
    formats = (
        vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAYH, vs.GRAYS,
        vs.RGB24, vs.RGB48, vs.RGBH, vs.RGBS,
        vs.YUV420P8, vs.YUV420P10, vs.YUV420P16, vs.YUV420PH, vs.YUV420PS,
        vs.YUV444P8, vs.YUV444PS,
    )
    for fmt in formats:
        src = make_clip(core, width=32, height=8, fmt=fmt, length=1, seed=int(fmt) & 0xFFFF)
        vf = src.format
        is_flt = vf.sample_type == vs.FLOAT
        kinds = ALL_SEVEN if is_flt else FORMAT_ONLY_FIVE

        for opt in (0, 1):
            for kind in kinds:
                lit_exprs = [
                    f"x {lit_str(jetpack_value(kind, vf, p, True), is_flt)} +"
                    for p in range(vf.num_planes)
                ]
                got_bare = core.zexpr.Expr([src], [f"x {kind} +"], opt=opt)
                got_scoped = core.zexpr.Expr([src], [f"x x:{kind} +"], opt=opt)
                got_dst = core.zexpr.Expr([src], [f"x dst:{kind} +"], opt=opt)
                ref = core.zexpr.Expr([src], lit_exprs, opt=opt)
                assert_same_clip(got_bare, ref)
                assert_same_clip(got_scoped, ref)
                assert_same_clip(got_dst, ref)

    # D1 explicit opt=1 typing test: float targets stay f32 even for 0.0 / 1.0, while integer targets stay i32.
    g8 = core.std.BlankClip(width=16, height=2, format=vs.GRAY8, length=1)
    gs = core.std.BlankClip(width=16, height=2, format=vs.GRAYS, length=1)
    assert_same_clip(
        core.zexpr.Expr([gs], ["X 1000000000 * range_max * 3 *"], opt=1),
        core.zexpr.Expr([gs], ["X 1000000000 * 1.0 * 3 *"], opt=1),
    )
    # Confirm float did NOT wrap like integer `1`!
    got_f = plane_array(core.zexpr.Expr([gs], ["X 1000000000 * range_max * 3 *"], opt=1).get_frame(0), 0)
    assert got_f[0, 1] == np.float32(3_000_000_000.0)
    assert_same_clip(
        core.zexpr.Expr([gs], ["X 1000000000 * 3 * range_min +"], opt=1),
        core.zexpr.Expr([gs], ["X 1000000000 * 3 * 0.0 +"], opt=1),
    )
    assert_same_clip(
        core.zexpr.Expr([g8], ["X 1000000000 * range_max * 3 *"], opt=1),
        core.zexpr.Expr([g8], ["X 1000000000 * 255 * 3 *"], opt=1),
    )

    # Multi-clip & dst format= targeting, plus lerp literal equivalence & variable non-collision (`neutral!`/`neutral@`).
    c8 = make_clip(core, width=32, height=8, fmt=vs.GRAY8, length=1, seed=101)
    c16 = make_clip(core, width=32, height=8, fmt=vs.GRAY16, length=1, seed=102)
    cf = make_clip(core, width=32, height=8, fmt=vs.GRAYS, length=1, seed=103)
    assert_same_clip(
        core.zexpr.Expr([c8, c16], ["x range_max / y src1:range_max / + 0.5 * dst:range_max *"], format=vs.GRAY10),
        core.zexpr.Expr([c8, c16], ["x 255 / y 65535 / + 0.5 * 1023 *"], format=vs.GRAY10),
    )
    assert_same_clip(
        core.zexpr.Expr([c8, cf], ["x y:range_max * dst:mask_max *"], format=vs.GRAYS),
        core.zexpr.Expr([c8, cf], ["x 1.0 * 1.0 *"], format=vs.GRAYS),
    )
    assert_same_clip(
        core.zexpr.Expr([c8, c16], ["x y 0.25 lerp"]),
        core.zexpr.Expr([c8, c16], ["x y x:range_max 255 / 0.25 * lerp"]),
    )
    assert_same_clip(
        core.zexpr.Expr([c8], ["x neutral! neutral@ 1 +"]),
        core.zexpr.Expr([c8], ["x 1 +"]),
    )


def test_expr_phase_a_lut_sharing_and_isolation(core: vs.Core) -> None:
    """Costly u16 gamma shares one dimension-free LUT across Y/U/V; float YUV isolates Y vs U/V keys."""
    c16 = make_clip(core, width=32, height=16, fmt=vs.YUV420P16, length=1, seed=201)
    assert_same_clip(
        core.zexpr.Expr([c16], ["x range_max / 2.2 pow range_max *"]),
        core.zexpr.Expr([c16], ["x 65535 / 2.2 pow 65535 *"]),
    )

    cf = make_clip(core, width=16, height=8, fmt=vs.YUV444PS, length=1, seed=202)
    assert_same_clip(
        core.zexpr.Expr([cf], ["x range_min +"]),
        core.zexpr.Expr([cf], ["x 0.0 +", "x -0.5 +", "x -0.5 +"]),
    )


def test_expr_phase_a_rejections_c4(core: vs.Core) -> None:
    """C4: 32-bit int rejects all 7 built-ins; invalid/out-of-scope built-in tokens rejected."""
    g32 = core.std.BlankClip(width=8, height=4, format=vs.GRAY32, length=1)
    for kind in ALL_SEVEN:
        with pytest.raises(vs.Error, match=kind):
            core.zexpr.Expr([g32], [f"x {kind} +"])

    g8 = core.std.BlankClip(width=8, height=4, format=vs.GRAY8, length=1)
    # Invalid/out-of-scope built-in tokens and OOB clips.
    for bad in ("y:neutral", "range_half", "x:range_half", "x:bits", "x:width", "foo:neutral", "dst:"):
        with pytest.raises(vs.Error):
            core.zexpr.Expr([g8], [bad])


def test_expr_phase_b_range_variants(core: vs.Core) -> None:
    """Phase B: Precompiled 2^k (1 <= k <= 2) _Range variants in Expr, incl. E2 float->int dst, D7 k=2, D3 LUT."""
    # 1. Single-clip _Range switching (0, 1, missing, invalid -1, 2, float 1.0) across GRAY8/10/16, YUV420P8/16, RGB24.
    prop_seq = [
        {"_Range": 0},
        {"_Range": 1},
        {},
        {"_Range": -1},
        {"_Range": 2},
        {"_Range": 1.0},
    ]
    for fmt in (vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.YUV420P8, vs.YUV420P16, vs.RGB24):
        base = make_clip(core, width=32, height=8, fmt=fmt, length=len(prop_seq), seed=(int(fmt) & 0xFFFF) + 77)
        src = _with_props(core, base, lambda n: prop_seq[n])
        vf = src.format
        default_full = vf.color_family == vs.RGB
        expected_full = [False, True, default_full, default_full, default_full, default_full]

        for opt in (0, 1):
            out = core.zexpr.Expr([src], ["x plane_min - plane_max plane_min - / range_max *"], opt=opt)
            for n, is_full in enumerate(expected_full):
                lit_exprs = [
                    f"x {jetpack_value('plane_min', vf, p, is_full)} - "
                    f"{jetpack_value('plane_max', vf, p, is_full)} {jetpack_value('plane_min', vf, p, is_full)} - / "
                    f"{jetpack_value('range_max', vf, p, is_full)} *"
                    for p in range(vf.num_planes)
                ]
                ref = core.zexpr.Expr([base[n : n + 1]], lit_exprs, opt=opt)
                assert_same_clip(out[n : n + 1], ref)

    # 2. Float clip carrying `_Range = 0` is still full range!
    gs_base = make_clip(core, width=16, height=4, fmt=vs.GRAYS, length=2, seed=305)
    gs_rng = _with_props(core, gs_base, lambda n: {"_Range": 0 if n == 0 else 1})
    assert_same_clip(
        core.zexpr.Expr([gs_rng], ["x plane_min + plane_max *"]),
        core.zexpr.Expr([gs_base], ["x 0.0 + 1.0 *"]),
    )

    # 3. E2 critical check: float clip 0 + integer `format=` dst with `dst:plane_min`/`dst:plane_max`!
    # Clip 0 is float, so clip 0's shared bit MUST read `_Range` using `dst`'s integer format (not float!).
    yps = make_clip(core, width=16, height=8, fmt=vs.YUV420PS, length=3, seed=306)
    yps_rng = _with_props(core, yps, lambda n: [{"_Range": 0}, {"_Range": 1}, {}][n])
    out_f2i = core.zexpr.Expr([yps_rng], ["x dst:plane_max dst:plane_min - * dst:plane_min +"], format=vs.YUV420P16)
    out_vf = out_f2i.format
    for n, is_full in enumerate((False, True, False)):
        lit_exprs = [
            f"x {jetpack_value('plane_max', out_vf, p, is_full)} {jetpack_value('plane_min', out_vf, p, is_full)} - * "
            f"{jetpack_value('plane_min', out_vf, p, is_full)} +"
            for p in range(3)
        ]
        assert_same_clip(out_f2i[n : n + 1], core.zexpr.Expr([yps[n : n + 1]], lit_exprs, format=vs.YUV420P16))

    # Reverse `format=`: integer clip 0 + float dst (`x:plane_max` switches, `dst:plane_max` stays 1.0).
    g8_base = make_clip(core, width=16, height=4, fmt=vs.GRAY8, length=2, seed=307)
    g8_rng = _with_props(core, g8_base, lambda n: {"_Range": n})
    out_i2f = core.zexpr.Expr([g8_rng], ["x x:plane_max / dst:plane_max *"], format=vs.GRAYS)
    assert_same_clip(out_i2f[0:1], core.zexpr.Expr([g8_base[0:1]], ["x 235 / 1.0 *"], format=vs.GRAYS))
    assert_same_clip(out_i2f[1:2], core.zexpr.Expr([g8_base[1:2]], ["x 255 / 1.0 *"], format=vs.GRAYS))

    # 4. D7 check: `x:plane_min` + `y:plane_min` + `dst:plane_max` uses k = 2 (clip 0 and dst share 1 bit!),
    # exercising all 4 (x_full, y_full) combinations in one clip.
    cx_base = make_clip(core, width=16, height=4, fmt=vs.GRAY8, length=4, seed=308)
    cy_base = make_clip(core, width=16, height=4, fmt=vs.GRAY8, length=4, seed=309)
    cx = _with_props(core, cx_base, lambda n: {"_Range": n & 1})
    cy = _with_props(core, cy_base, lambda n: {"_Range": (n >> 1) & 1})
    out_k2 = core.zexpr.Expr([cx, cy], ["x x:plane_min - y y:plane_min - + 0.5 * dst:plane_max min"])
    for n in range(4):
        xf = bool(n & 1)
        yf = bool((n >> 1) & 1)
        ref = core.zexpr.Expr(
            [cx_base[n : n + 1], cy_base[n : n + 1]],
            [f"x {0 if xf else 16} - y {0 if yf else 16} - + 0.5 * {255 if xf else 235} min"],
        )
        assert_same_clip(out_k2[n : n + 1], ref)

    # 5. D3 LUT sharing: YUV420P16 explicit limited ([4096, 60160, 65535] Y; [4096, 61440, 65535] U/V) vs full.
    y16_base = make_clip(core, width=32, height=16, fmt=vs.YUV420P16, length=2, seed=310)
    y16_rng = _with_props(core, y16_base, lambda n: {"_Range": n})
    out_lut = core.zexpr.Expr([y16_rng], ["x plane_min - plane_max plane_min - / 2.2 pow range_max *"])
    assert_same_clip(
        out_lut[0:1],
        core.zexpr.Expr(
            [y16_base[0:1]],
            [
                "x 4096 - 60160 4096 - / 2.2 pow 65535 *",
                "x 4096 - 61440 4096 - / 2.2 pow 65535 *",
                "x 4096 - 61440 4096 - / 2.2 pow 65535 *",
            ],
        ),
    )
    assert_same_clip(
        out_lut[1:2],
        core.zexpr.Expr([y16_base[1:2]], ["x 0 - 65535 0 - / 2.2 pow 65535 *"]),
    )

    # 6. C12 note: R74+ VapourSynth remaps `_ColorRange` writes (1=limited, 0=full) onto `_Range` (0=limited, 1=full).
    g8_cr = _with_props(core, g8_base, lambda n: {"_ColorRange": 1 if n == 0 else 0})
    out_cr = core.zexpr.Expr([g8_cr], ["plane_max"])
    assert np.all(plane_array(out_cr.get_frame(0), 0) == 235)
    assert np.all(plane_array(out_cr.get_frame(1), 0) == 255)


def test_select_builtins_phase_a(core: vs.Core) -> None:
    """Select: C2 rejects dst:plane_min/max; chroma-aware dst:range_min; per-frame _Range on prop_src; F5 GRAY24."""
    c0_yuv = core.std.BlankClip(width=16, height=8, format=vs.YUV420PS, color=[0.1, -0.1, 0.2], length=2)
    c1_yuv = core.std.BlankClip(width=16, height=8, format=vs.YUV420PS, color=[0.8, 0.3, -0.3], length=2)
    p_gray = core.std.BlankClip(width=8, height=4, format=vs.GRAYS, length=2)

    # C2: dst:plane_min and dst:plane_max rejected in Create.
    for bad in ("dst:plane_min", "dst:plane_max"):
        with pytest.raises(vs.Error):
            core.zexpr.Select([c0_yuv, c1_yuv], [p_gray], [bad])

    # GRAYS prop_src vs YUV420PS clip_src: x:range_min is 0.0 everywhere, dst:range_min is -0.5 on U/V.
    sel_x = core.zexpr.Select([c0_yuv, c1_yuv], [p_gray], ["x:range_min 0 <"])
    sel_dst = core.zexpr.Select([c0_yuv, c1_yuv], [p_gray], ["dst:range_min 0 <"])
    fx = sel_x.get_frame(0)
    fd = sel_dst.get_frame(0)
    assert np.allclose(plane_array(fx, 0), 0.1)
    assert np.allclose(plane_array(fx, 1), -0.1)
    assert np.allclose(plane_array(fx, 2), 0.2)
    assert np.allclose(plane_array(fd, 0), 0.1)  # Y: dst:range_min == 0.0 -> clip 0
    assert np.allclose(plane_array(fd, 1), 0.3)  # U: dst:range_min == -0.5 < 0 -> clip 1
    assert np.allclose(plane_array(fd, 2), -0.3)  # V: dst:range_min == -0.5 < 0 -> clip 1

    # D11: Per-frame `_Range` switching on integer prop_src works in Phase A!
    g0 = core.std.BlankClip(width=8, height=4, format=vs.GRAY8, color=[10], length=3)
    g1 = core.std.BlankClip(width=8, height=4, format=vs.GRAY8, color=[200], length=3)
    p_rng = _with_props(core, g0, lambda n: {"_Range": [0, 1, 0][n]})
    sel_rng = core.zexpr.Select([g0, g1], [p_rng], ["plane_max 255 ="])
    assert [int(plane_array(sel_rng.get_frame(n), 0)[0, 0]) for n in range(3)] == [10, 200, 10]

    # F5: GRAY24 keeps working for ordinary props & unrelated clips, while built-ins targeting GRAY24 reject.
    fmt24 = core.query_video_format(vs.GRAY, vs.INTEGER, 24, 0, 0)
    g24 = core.std.BlankClip(width=8, height=4, format=fmt24.id, length=1)
    p24 = _with_props(core, g24, lambda n: {"Pick": 1})
    assert core.zexpr.Select([g24, g24], [p24], ["x.Pick"]).get_frame(0).format.bits_per_sample == 24
    with pytest.raises(vs.Error):
        core.zexpr.Select([g0, g1], [g24], ["range_max"])
    # Unrelated GRAY24 in prop_src[1] must NOT block x:range_max targeting GRAY8 prop_src[0].
    sel_mix = core.zexpr.Select([g0, g1], [g0, g24], ["x:range_max 255 ="])
    assert int(plane_array(sel_mix.get_frame(0), 0)[0, 0]) == 200


def test_prop_expr_builtins_phase_a(core: vs.Core) -> None:
    """PropExpr: multi-clip, per-frame _Range switching, variable-format, F1 lerp contract, and F5 GRAY24."""
    g8 = core.std.BlankClip(width=8, height=4, format=vs.GRAY8, length=4)
    g16 = core.std.BlankClip(width=8, height=4, format=vs.GRAY16, length=4)
    gs = core.std.BlankClip(width=8, height=4, format=vs.GRAYS, length=4)

    # Multi-clip + per-frame _Range switching (incl. invalid -1, 2, float 1.0 falling back to limited default).
    g8_rng = _with_props(
        core,
        g8,
        lambda n: [
            {"_Range": 0},
            {"_Range": 1},
            {"_Range": -1},
            {"_Range": 1.0},
        ][n],
    )
    out = core.zexpr.PropExpr(
        [g8_rng, g16],
        PMin="plane_min",
        PMax="plane_max",
        XMax="x:range_max",
        YMax="y:range_max",
        DNeu="dst:neutral",
    )
    expected_pmin = [16, 0, 16, 16]
    expected_pmax = [235, 255, 235, 235]
    for n in range(4):
        pr = out.get_frame(n).props
        assert pr["PMin"] == expected_pmin[n]
        assert pr["PMax"] == expected_pmax[n]
        assert pr["XMax"] == 255
        assert pr["YMax"] == 65535
        assert pr["DNeu"] == 128

    # RGB24 carrying explicit _Range = 0 (limited) vs missing (full default).
    rgb = core.std.BlankClip(width=8, height=4, format=vs.RGB24, length=2)
    rgb_r = _with_props(core, rgb, lambda n: {"_Range": 0} if n == 0 else {})
    out_rgb = core.zexpr.PropExpr([rgb_r], PMax="plane_max")
    assert out_rgb.get_frame(0).props["PMax"] == 235
    assert out_rgb.get_frame(1).props["PMax"] == 255

    # Variable-format PropExpr: spliced GRAY8 + GRAY16 + GRAYS.
    var = core.std.Splice([g8[:1], g16[:1], gs[:1]], mismatch=True)
    out_var = core.zexpr.PropExpr([var], RMax="range_max", Neu="neutral")
    assert (out_var.get_frame(0).props["RMax"], out_var.get_frame(0).props["Neu"]) == (255, 128)
    assert (out_var.get_frame(1).props["RMax"], out_var.get_frame(1).props["Neu"]) == (65535, 32768)
    assert (out_var.get_frame(2).props["RMax"], out_var.get_frame(2).props["Neu"]) == (1, 0)

    # F1 scalar-filter lerp contract: prop-slot `neutral` matches loaded prop `x.T` (-inf),
    # while compile-time literal `128` takes `a * (1 - t) + b * t` (finite -3.3909e38).
    p_lerp = _with_props(core, g8[:1], lambda n: {"A": 2.67e36, "B": 0.0, "T": 128})
    out_lerp = core.zexpr.PropExpr(
        [p_lerp],
        FromLit="x.A x.B 128 lerp",
        FromProp="x.A x.B x.T lerp",
        FromBuiltin="x.A x.B neutral lerp",
    )
    pr_l = out_lerp.get_frame(0).props
    assert math.isfinite(pr_l["FromLit"]) and pr_l["FromLit"] < -3.0e38
    assert math.isinf(pr_l["FromProp"]) and pr_l["FromProp"] < 0
    assert math.isinf(pr_l["FromBuiltin"]) and pr_l["FromBuiltin"] < 0

    # F5 GRAY24: ordinary prop expr & unrelated clip succeed; targeting GRAY24 rejects in Create or per-frame.
    fmt24 = core.query_video_format(vs.GRAY, vs.INTEGER, 24, 0, 0)
    g24 = core.std.BlankClip(width=8, height=4, format=fmt24.id, length=1)
    p24 = _with_props(core, g24, lambda n: {"Q": 3})
    assert core.zexpr.PropExpr([p24], R="x.Q 1 +").get_frame(0).props["R"] == 4
    with pytest.raises(vs.Error):
        core.zexpr.PropExpr([g24], R="range_max")
    assert core.zexpr.PropExpr([g8[:1], g24], R="x:range_max").get_frame(0).props["R"] == 255
    var24 = core.std.Splice([g8[:1], g24], mismatch=True)
    out_var24 = core.zexpr.PropExpr([var24], R="range_max")
    assert out_var24.get_frame(0).props["R"] == 255
    with pytest.raises(vs.Error, match=r"R.*range_max"):
        out_var24.get_frame(1)


def test_expr_phase_c_k3_range_dynamic(core: vs.Core) -> None:
    """Phase C: k > 2 distinct integer `_Range` clips fall through cleanly to dynamic mode."""
    for fmt in (vs.GRAY8, vs.YUV420P16):
        cx_base = make_clip(core, width=32, height=8, fmt=fmt, length=8, seed=401)
        cy_base = make_clip(core, width=32, height=8, fmt=fmt, length=8, seed=402)
        cz_base = make_clip(core, width=32, height=8, fmt=fmt, length=8, seed=403)
        cx = _with_props(core, cx_base, lambda n: {"_Range": n & 1})
        cy = _with_props(core, cy_base, lambda n: {"_Range": (n >> 1) & 1})
        cz = _with_props(core, cz_base, lambda n: {"_Range": (n >> 2) & 1})
        vf = cx_base.format

        out = core.zexpr.Expr(
            [cx, cy, cz],
            ["x x:plane_min - y y:plane_min - + z z:plane_max - + dst:neutral +"],
        )
        assert out.format.id == fmt
        for n in range(8):
            xf = bool(n & 1)
            yf = bool((n >> 1) & 1)
            zf = bool((n >> 2) & 1)
            lit_exprs = [
                f"x {jetpack_value('plane_min', vf, p, xf)} - "
                f"y {jetpack_value('plane_min', vf, p, yf)} - + "
                f"z {jetpack_value('plane_max', vf, p, zf)} - + "
                f"{jetpack_value('neutral', vf, p, xf)} +"
                for p in range(vf.num_planes)
            ]
            ref = core.zexpr.Expr(
                [cx_base[n : n + 1], cy_base[n : n + 1], cz_base[n : n + 1]],
                lit_exprs,
            )
            assert_same_clip(out[n : n + 1], ref)


def test_expr_phase_c_variable_format_and_resolution(core: vs.Core) -> None:
    """Phase C: variable-format, variable-resolution, format=, Axis 5 copy planes, F3 GRAYH scalar cache, F4 17x9."""
    # 1. Variable-format splice across YUV420P8/10/16/H/S + GRAY8 + RGB24 with opt=0 and opt=1.
    fmts = (vs.YUV420P8, vs.YUV420P10, vs.YUV420P16, vs.YUV420PH, vs.YUV420PS, vs.GRAY8, vs.RGB24)
    parts = []
    for idx, fmt in enumerate(fmts):
        c = make_clip(core, width=32, height=8, fmt=fmt, length=1, seed=500 + idx)
        parts.append(_with_props(core, c, lambda _n, i=idx: {"_Range": i & 1}))
    var_clip = core.std.Splice(parts, mismatch=True)
    assert var_clip.format.id == vs.NONE
    assert (var_clip.width, var_clip.height) == (32, 8)

    for opt in (0, 1):
        out = core.zexpr.Expr([var_clip], ["x neutral - plane_max + 0.5 *"], opt=opt)
        assert out.format.id == vs.NONE
        assert (out.width, out.height) == (32, 8)
        for idx, part in enumerate(parts):
            vf = part.format
            is_flt = vf.sample_type == vs.FLOAT
            is_full = True if is_flt else bool(idx & 1)
            lit_exprs = [
                f"x {lit_str(jetpack_value('neutral', vf, p, is_full), is_flt)} - "
                f"{lit_str(jetpack_value('plane_max', vf, p, is_full), is_flt)} + 0.5 *"
                for p in range(vf.num_planes)
            ]
            ref = core.zexpr.Expr([part], lit_exprs, opt=opt)
            got_f = out.get_frame(idx)
            ref_f = ref.get_frame(0)
            assert got_f.format.id == ref_f.format.id
            for p in range(vf.num_planes):
                assert np.array_equal(plane_array(got_f, p), plane_array(ref_f, p))

    # 2. Axis 5: Mixed 1-plane GRAY8 + 3-plane YUV420P8 with ["x neutral +", ""] (copy planes on YUV, ignored on GRAY).
    g8 = make_clip(core, width=32, height=8, fmt=vs.GRAY8, length=1, seed=520)
    y8 = make_clip(core, width=32, height=8, fmt=vs.YUV420P8, length=1, seed=521)
    mix = core.std.Splice([g8, y8], mismatch=True)
    out_mix = core.zexpr.Expr([mix], ["x neutral +", ""])
    assert np.array_equal(plane_array(out_mix.get_frame(0), 0), plane_array(core.zexpr.Expr([g8], ["x 128 +"]).get_frame(0), 0))
    fy = out_mix.get_frame(1)
    assert np.array_equal(plane_array(fy, 0), plane_array(core.zexpr.Expr([y8], ["x 128 +", ""]).get_frame(0), 0))
    assert np.array_equal(plane_array(fy, 1), plane_array(y8.get_frame(0), 1))
    assert np.array_equal(plane_array(fy, 2), plane_array(y8.get_frame(0), 2))

    # 3. Variable-format + `format=` override (incl. E2 float->int `dst:plane_max` dynamically) + advertised out_vi.
    y_p8 = _with_props(core, make_clip(core, width=32, height=8, fmt=vs.YUV420P8, length=1, seed=530), lambda _n: {"_Range": 0})
    y_ps = _with_props(core, make_clip(core, width=32, height=8, fmt=vs.YUV420PS, length=1, seed=531), lambda _n: {"_Range": 0})
    y_ps_full = _with_props(core, make_clip(core, width=32, height=8, fmt=vs.YUV420PS, length=1, seed=532), lambda _n: {"_Range": 1})
    var_y = core.std.Splice([y_p8, y_ps, y_ps_full], mismatch=True)
    out_ov = core.zexpr.Expr([var_y], ["x x:range_max / dst:plane_max dst:plane_min - * dst:plane_min +"], format=vs.YUV420P16)
    assert out_ov.format.id == vs.YUV420P16
    assert (out_ov.width, out_ov.height) == (32, 8)
    for idx, (src_c, is_full) in enumerate(((y_p8, False), (y_ps, False), (y_ps_full, True))):
        svf = src_c.format
        dvf = out_ov.format
        sflt = svf.sample_type == vs.FLOAT
        lit_exprs = [
            f"x {lit_str(jetpack_value('range_max', svf, p, is_full), sflt)} / "
            f"{jetpack_value('plane_max', dvf, p, is_full)} {jetpack_value('plane_min', dvf, p, is_full)} - * "
            f"{jetpack_value('plane_min', dvf, p, is_full)} +"
            for p in range(3)
        ]
        ref = core.zexpr.Expr([src_c], lit_exprs, format=vs.YUV420P16)
        assert_same_clip(out_ov[idx : idx + 1], ref)

    # 4. F3: Variable-format GRAY8 + GRAYH with non-LUT spatial expression (exercises cached `.scalar` on SSE2/v2,
    # L0 bypass, and JIT on AVX2/AVX-512).
    gh = make_clip(core, width=33, height=5, fmt=vs.GRAYH, length=1, seed=540)
    g8_33 = make_clip(core, width=33, height=5, fmt=vs.GRAY8, length=1, seed=541)
    var_f3 = core.std.Splice([g8_33, gh, g8_33, gh], mismatch=True)
    out_f3 = core.zexpr.Expr([var_f3], ["x[-1,0] neutral +"])
    ref_g8 = core.zexpr.Expr([g8_33], ["x[-1,0] 128 +"]).get_frame(0)
    ref_gh = core.zexpr.Expr([gh], ["x[-1,0] 0.0 +"]).get_frame(0)
    for idx in (0, 2):
        assert np.array_equal(plane_array(out_f3.get_frame(idx), 0), plane_array(ref_g8, 0))
    for idx in (1, 3):
        assert np.array_equal(plane_array(out_f3.get_frame(idx), 0), plane_array(ref_gh, 0))

    # 5. F4 + cross-clip geometry: 17x9 varformat + format=vs.YUV420P8 rejected in Create;
    # 17x9 varformat + YUV420P8 varsize rejected in Create in BOTH clip orders;
    # varformat GRAY input with format=vs.GRAY16 still accepts ["x", ""] (Axis 5).
    odd_var = core.std.Splice(
        [
            core.std.BlankClip(width=17, height=9, format=vs.GRAY8, length=1),
            core.std.BlankClip(width=17, height=9, format=vs.GRAY16, length=1),
        ],
        mismatch=True,
    )
    with pytest.raises(vs.Error, match="subsampling"):
        core.zexpr.Expr([odd_var], ["x"], format=vs.YUV420P8)

    odd_yuv_varfmt = core.std.BlankClip(width=17, height=9, format=vs.YUV444P8, varformat=True, length=1)
    even_yuv420_varsize = core.std.BlankClip(width=18, height=10, format=vs.YUV420P8, varsize=True, length=1)
    for clips in ([odd_yuv_varfmt, even_yuv420_varsize], [even_yuv420_varsize, odd_yuv_varfmt]):
        with pytest.raises(vs.Error, match="subsampling"):
            core.zexpr.Expr(clips, ["x y +"])

    vf_gray = core.std.BlankClip(width=16, height=8, format=vs.GRAY8, color=[42], varformat=True, length=1)
    out_vf_no_ov = core.zexpr.Expr([vf_gray], ["x", ""])
    out_vf_ov = core.zexpr.Expr([vf_gray], ["x", ""], format=vs.GRAY16)
    assert np.all(plane_array(out_vf_no_ov.get_frame(0), 0) == 42)
    assert out_vf_ov.format.id == vs.GRAY16
    assert np.all(plane_array(out_vf_ov.get_frame(0), 0) == 42)
    # Unused extra plane expression on varformat clip must still be syntax-checked in Create.
    with pytest.raises(vs.Error):
        core.zexpr.Expr([vf_gray], ["x", "x +"], format=vs.GRAY16)
    # Fixed GRAY input still strictly rejects >1 expression.
    with pytest.raises(vs.Error):
        core.zexpr.Expr([g8], ["x", ""], format=vs.GRAY16)

    # Opus Finding 3: variable-size clip 0 paired with a fixed-size clip 1 advertises the fixed size
    # in BOTH input orders (`[var_size, fixed]` and `[fixed, var_size]`).
    vs_gray = core.std.BlankClip(width=16, height=8, format=vs.GRAY8, color=[10], varsize=True, length=1)
    fx_gray = core.std.BlankClip(width=16, height=8, format=vs.GRAY8, color=[20], length=1)
    out_vf_order = core.zexpr.Expr([vs_gray, fx_gray], ["x y +"])
    out_fv_order = core.zexpr.Expr([fx_gray, vs_gray], ["x y +"])
    assert (out_vf_order.width, out_vf_order.height) == (16, 8)
    assert (out_fv_order.width, out_fv_order.height) == (16, 8)
    assert np.all(plane_array(out_vf_order.get_frame(0), 0) == 30)
    assert np.all(plane_array(out_fv_order.get_frame(0), 0) == 30)

    # 6. Variable-resolution multi-clip splice across SIMD boundary widths and spatial heights.
    dims = [(1, 1), (7, 2), (8, 3), (15, 5), (16, 2), (17, 3), (32, 5), (33, 2), (64, 3), (65, 5)]
    res_x = [make_clip(core, width=w, height=h, fmt=vs.GRAY8, length=1, seed=600 + i) for i, (w, h) in enumerate(dims)]
    res_y = [make_clip(core, width=w, height=h, fmt=vs.GRAY16, length=1, seed=700 + i) for i, (w, h) in enumerate(dims)]
    vx = core.std.Splice(res_x, mismatch=True)
    vy = core.std.Splice(res_y, mismatch=True)
    assert (vx.width, vx.height) == (0, 0)
    assert vx.format.id == vs.GRAY8
    out_res = core.zexpr.Expr([vx, vy], ["x[-1,0] y[1,0] 256 / + 0.5 * neutral +"])
    assert (out_res.width, out_res.height) == (0, 0)
    assert out_res.format.id == vs.GRAY8
    for i, (cx_i, cy_i) in enumerate(zip(res_x, res_y)):
        ref_i = core.zexpr.Expr([cx_i, cy_i], ["x[-1,0] y[1,0] 256 / + 0.5 * 128 +"]).get_frame(0)
        got_i = out_res.get_frame(i)
        assert (got_i.width, got_i.height) == (ref_i.width, ref_i.height)
        assert np.array_equal(plane_array(got_i, 0), plane_array(ref_i, 0))


def test_expr_phase_c_dynamic_errors_subprocess(zexpr_lib) -> None:
    """Phase C (C3 + E3): Dynamic per-frame mismatches raise vs.Error cleanly without process abort."""
    script = r"""
import sys
import vapoursynth as vs

core = vs.core
core.std.LoadPlugin(sys.argv[1])

g8_16 = core.std.BlankClip(width=16, height=8, format=vs.GRAY8, length=1)
g8_32 = core.std.BlankClip(width=32, height=8, format=vs.GRAY8, length=1)
y8_16 = core.std.BlankClip(width=16, height=8, format=vs.YUV420P8, length=1)
g32_16 = core.std.BlankClip(width=16, height=8, format=vs.GRAY32, length=1)
fmt24 = core.query_video_format(vs.GRAY, vs.INTEGER, 24, 0, 0)
g24_16 = core.std.BlankClip(width=16, height=8, format=fmt24.id, length=1)

def expect_err(clip, frame_idx, must_contain=()):
    try:
        clip.get_frame(frame_idx)
    except vs.Error as ex:
        msg = str(ex)
        for token in must_contain:
            assert token in msg, f"expected {token!r} in error {msg!r}"
        return
    raise AssertionError(f"expected vs.Error on frame {frame_idx}")

# 1. Cross-clip dimension mismatch on frame 1
c_a = core.std.Splice([g8_16, g8_32], mismatch=True)
c_b = core.std.Splice([g8_16, g8_16], mismatch=True)
out1 = core.zexpr.Expr([c_a, c_b], ["x y +"])
out1.get_frame(0)
expect_err(out1, 1, ("dimensions",))

# 2. Cross-clip plane/subsampling mismatch on frame 1
c_c = core.std.Splice([g8_16, y8_16], mismatch=True)
out2 = core.zexpr.Expr([c_c, c_b], ["x y +"])
out2.get_frame(0)
expect_err(out2, 1, ("plane count",))

# 3. Unsupported 24-bit integer frame arriving in varformat clip
c_24 = core.std.Splice([g8_16, g24_16], mismatch=True)
out3 = core.zexpr.Expr([c_24], ["x 1 +"])
out3.get_frame(0)
expect_err(out3, 1, ("24-bit",))

# 4. format= override mismatch when GRAY8 arrives on YUV420P16 override
c_ov = core.std.Splice([y8_16, g8_16], mismatch=True)
out4 = core.zexpr.Expr([c_ov], ["x"], format=vs.YUV420P16)
out4.get_frame(0)
expect_err(out4, 1, ("color family",))

# 5. E3: GRAY32 frame arriving with built-in constant names both plane and constant
c_32 = core.std.Splice([g8_16, g32_16], mismatch=True)
out5 = core.zexpr.Expr([c_32], ["x neutral +"])
out5.get_frame(0)
expect_err(out5, 1, ("plane 0", "neutral"))

print("ALL_DYNAMIC_ERRORS_CLEAN")
"""
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(zexpr_lib)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"subprocess failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ALL_DYNAMIC_ERRORS_CLEAN" in proc.stdout


def test_expr_phase_c_parallel_stress(core: vs.Core) -> None:
    """Phase C: Multi-threaded Parallel stress alternating formats and `_Range` over 120 frames."""
    base_clips = [
        make_clip(core, width=32, height=8, fmt=vs.GRAY8, length=1, seed=801),
        make_clip(core, width=32, height=8, fmt=vs.GRAY10, length=1, seed=802),
        make_clip(core, width=32, height=8, fmt=vs.GRAY16, length=1, seed=803),
        make_clip(core, width=32, height=8, fmt=vs.GRAYS, length=1, seed=804),
    ]
    # Precompute expected arrays for each (fmt_idx, is_full) pair.
    expected = {}
    for fi, bc in enumerate(base_clips):
        vf = bc.format
        is_flt = vf.sample_type == vs.FLOAT
        for rng_bit in (0, 1):
            is_full = True if is_flt else bool(rng_bit)
            lit = (
                f"x {lit_str(jetpack_value('plane_min', vf, 0, is_full), is_flt)} - "
                f"{lit_str(jetpack_value('plane_max', vf, 0, is_full), is_flt)} +"
            )
            expected[(fi, rng_bit)] = plane_array(core.zexpr.Expr([bc], [lit]).get_frame(0), 0).copy()

    seq = [
        _with_props(core, base_clips[i % 4], lambda _n, r=(i // 4) & 1: {"_Range": r})
        for i in range(120)
    ]
    var_clip = core.std.Splice(seq, mismatch=True)
    out = core.zexpr.Expr([var_clip], ["x plane_min - plane_max +"])

    for i, frame in enumerate(out.frames(backlog=16)):
        exp = expected[(i % 4, (i // 4) & 1)]
        assert np.array_equal(plane_array(frame, 0), exp), f"mismatch on parallel stress frame {i}"


def test_expr_builtins_with_props_spatial_luts_and_extra_bitdepths(core: vs.Core) -> None:
    """Built-ins combined with per-frame x.Prop, spatial/gather/wide-reach, extra bit depths, and dynamic 1D/2D LUTs."""
    # 1. Phase B _Range switching on GRAY9/12/14 and YUV420P10 + combined per-frame `x.Offset`.
    for fmt in (vs.GRAY9, vs.GRAY12, vs.GRAY14, vs.YUV420P10):
        base = make_clip(core, width=32, height=8, fmt=fmt, length=3, seed=(int(fmt) & 0xFFFF) + 33)
        offsets = (3.5, -7.25, 19.0)
        ranges = (0, 1, 0)
        src = _with_props(core, base, lambda n: {"_Range": ranges[n], "Offset": offsets[n]})
        vf = base.format
        out = core.zexpr.Expr([src], ["x x.Offset + plane_min - plane_max plane_min - / range_max *"])
        for n in range(3):
            is_full = bool(ranges[n])
            lit_exprs = [
                f"x {offsets[n]} + {jetpack_value('plane_min', vf, p, is_full)} - "
                f"{jetpack_value('plane_max', vf, p, is_full)} {jetpack_value('plane_min', vf, p, is_full)} - / "
                f"{jetpack_value('range_max', vf, p, is_full)} *"
                for p in range(vf.num_planes)
            ]
            assert_same_clip(out[n : n + 1], core.zexpr.Expr([base[n : n + 1]], lit_exprs))

    # 2. Combined built-ins + x.Prop + spatial/gather across Phase B (k=1) and Phase C (k=3 & varsize wide-reach + format=).
    g8_base = make_clip(core, width=33, height=5, fmt=vs.GRAY8, length=2, seed=901)
    g8_p = _with_props(core, g8_base, lambda n: {"_Range": n, "Shift": 5.0 if n == 0 else -4.0})
    for boundary in (0, 1):
        out_sp = core.zexpr.Expr([g8_p], ["x[-1,0] x.Shift + X 1 - Y x[] + 0.5 * plane_min max plane_max min"], boundary=boundary)
        for n in range(2):
            pmin = 0 if n == 1 else 16
            pmax = 255 if n == 1 else 235
            sh = 5.0 if n == 0 else -4.0
            ref = core.zexpr.Expr([g8_base[n : n + 1]], [f"x[-1,0] {sh} + X 1 - Y x[] + 0.5 * {pmin} max {pmax} min"], boundary=boundary)
            assert_same_clip(out_sp[n : n + 1], ref)

    # varsize wide-reach (`x[-65,0]`) + `format=` override + built-ins + x.Prop.
    vs_parts = [
        _with_props(core, make_clip(core, width=w, height=4, fmt=vs.GRAY8, length=1, seed=910 + w), lambda _n, r=idx & 1, add=float(w): {"_Range": r, "Add": add})
        for idx, w in enumerate((17, 65, 130))
    ]
    vs_clip = core.std.Splice(vs_parts, mismatch=True)
    out_vs = core.zexpr.Expr([vs_clip], ["x[-65,0] x.Add + x:plane_max / dst:plane_max *"], format=vs.GRAY16)
    assert out_vs.format.id == vs.GRAY16
    for idx, (part, w) in enumerate(zip(vs_parts, (17, 65, 130))):
        is_full = bool(idx & 1)
        x_pmax = 255 if is_full else 235
        d_pmax = 65535 if is_full else (235 << 8)
        ref = core.zexpr.Expr([part], [f"x[-65,0] {float(w)} + {x_pmax} / {d_pmax} *"], format=vs.GRAY16).get_frame(0)
        assert np.array_equal(plane_array(out_vs.get_frame(idx), 0), plane_array(ref, 0))

    # 3. Dynamic varformat/varsize clips hitting 1D u16 LUT and 2D u8 LUT paths.
    u16_parts = [
        _with_props(core, make_clip(core, width=w, height=4, fmt=vs.GRAY16, length=1, seed=920 + w), lambda _n, r=idx & 1: {"_Range": r})
        for idx, w in enumerate((17, 65))
    ]
    var_u16 = core.std.Splice(u16_parts, mismatch=True)
    out_dyn_u16 = core.zexpr.Expr([var_u16], ["x plane_min - plane_max plane_min - / 2.2 pow range_max *"])
    for idx, part in enumerate(u16_parts):
        pmin = 0 if (idx & 1) else (16 << 8)
        pmax = 65535 if (idx & 1) else (235 << 8)
        ref = core.zexpr.Expr([part], [f"x {pmin} - {pmax} {pmin} - / 2.2 pow 65535 *"]).get_frame(0)
        assert np.array_equal(plane_array(out_dyn_u16.get_frame(idx), 0), plane_array(ref, 0))

    u8_a = [make_clip(core, width=w, height=4, fmt=vs.GRAY8, length=1, seed=930 + w) for w in (17, 65)]
    u8_b = [make_clip(core, width=w, height=4, fmt=vs.GRAY8, length=1, seed=940 + w) for w in (17, 65)]
    out_dyn_2d = core.zexpr.Expr(
        [core.std.Splice(u8_a, mismatch=True), core.std.Splice(u8_b, mismatch=True)],
        ["x range_max / 2.2 pow y range_max / 1.8 pow + 0.5 * dst:range_max *"],
    )
    for idx in range(2):
        ref = core.zexpr.Expr(
            [u8_a[idx], u8_b[idx]],
            ["x 255 / 2.2 pow y 255 / 1.8 pow + 0.5 * 255 *"],
        ).get_frame(0)
        assert np.array_equal(plane_array(out_dyn_2d.get_frame(idx), 0), plane_array(ref, 0))


def _scale_ref_pair(
    mode: str,
    in_ep: tuple,
    out_ep: tuple,
    src_vfs: list[vs.VideoFormat],
    src_raw_full: list[bool],
    dst_vf: vs.VideoFormat,
    dst_raw_full: bool,
    plane: int,
) -> tuple[np.float32, np.float32]:
    """Self-contained reference for scale_delta/scale_value/scale_mask (matches f64 -> f32 spec)."""

    def ep_meta(ep):
        kind = ep[0]
        if kind == "clip":
            return src_vfs[ep[1]]
        if kind == "dst":
            return dst_vf
        return None

    def resolve_ep(ep, partner):
        kind = ep[0]
        if kind == "clip":
            vf = src_vfs[ep[1]]
            is_flt = vf.sample_type == vs.FLOAT
            is_full = True if (mode == "mask" or is_flt) else src_raw_full[ep[1]]
            return (is_flt, vf.bits_per_sample, is_full)
        if kind == "dst":
            is_flt = dst_vf.sample_type == vs.FLOAT
            is_full = True if (mode == "mask" or is_flt) else dst_raw_full
            return (is_flt, dst_vf.bits_per_sample, is_full)
        if kind == "fixed_float":
            return (True, 32, True)
        bits, rng = ep[1], ep[2]
        if mode == "mask":
            is_full = True
        elif rng == "limited":
            is_full = False
        elif rng == "full":
            is_full = True
        elif mode == "delta":
            if partner[0] == "clip":
                is_full = src_raw_full[partner[1]]
            elif partner[0] == "dst":
                is_full = dst_raw_full
            else:
                is_full = False
        else:
            is_full = False
        return (False, bits, is_full)

    is_chroma = False
    if mode == "value":
        m_in = ep_meta(in_ep)
        m_out = ep_meta(out_ep)
        if (m_in is None or m_in.color_family != vs.RGB) and (m_out is None or m_out.color_family != vs.RGB):
            ref_vf = m_out if m_out is not None else (m_in if m_in is not None else src_vfs[0])
            is_chroma = ref_vf.color_family == vs.YUV and plane > 0

    def span(ep_r):
        is_flt, bits, is_full = ep_r
        if is_flt:
            return 1.0
        if is_full:
            return float((1 << bits) - 1)
        return float((224 if is_chroma else 219) << (bits - 8))

    def zero(ep_r):
        is_flt, bits, is_full = ep_r
        if is_flt:
            return 0.0
        if is_chroma:
            return float(128 << (bits - 8))
        if not is_full:
            return float(16 << (bits - 8))
        return 0.0

    in_r = resolve_ep(in_ep, out_ep)
    out_r = resolve_ep(out_ep, in_ep)
    scale = span(out_r) / span(in_r)
    factor = np.float32(scale)
    bias = np.float32(0.0)
    if mode == "value":
        b = np.float32(zero(out_r) - zero(in_r) * scale)
        bias = np.float32(0.0) if b == 0.0 else b
    return factor, bias


def _scale_ref_eval(
    val: float,
    mode: str,
    in_ep: tuple,
    out_ep: tuple,
    src_vfs: list[vs.VideoFormat],
    src_raw_full: list[bool],
    dst_vf: vs.VideoFormat,
    dst_raw_full: bool,
    plane: int,
) -> float:
    """Full self-contained reference (f32 affine, never rounded or clamped)."""
    fac, bias = _scale_ref_pair(mode, in_ep, out_ep, src_vfs, src_raw_full, dst_vf, dst_raw_full, plane)
    res = np.float32(np.float32(val) * fac)
    return float(np.float32(res + bias)) if mode == "value" else float(res)


def test_scale_operators_float_and_int_ranges(core: vs.Core) -> None:
    """scale_delta, scale_value, scale_mask across float raw _Range, int _Range flips, chroma, opt=0/1, k=3, varformat."""
    # 1. Float clips carrying raw _Range=0 (limited), _Range=1 (full), and missing.
    for fmt in (vs.YUV420PS, vs.YUV444PH, vs.RGBS, vs.GRAYS):
        base = core.std.BlankClip(width=16, height=8, format=fmt, length=3)
        src = _with_props(core, base, lambda n: [{"_Range": 0}, {"_Range": 1}, {}][n])
        vf = src.format
        default_full = vf.color_family == vs.RGB
        raw_fulls = [False, True, default_full]

        out_d = core.zexpr.Expr([src], ["10 scale_delta:8"])
        out_v = core.zexpr.Expr([src], ["100 scale_value:8"])
        out_m = core.zexpr.Expr([src], ["32 scale_mask:8"])

        for n, rfull in enumerate(raw_fulls):
            fd = out_d.get_frame(n)
            fv = out_v.get_frame(n)
            fm = out_m.get_frame(n)
            for p in range(vf.num_planes):
                fac_d, _ = _scale_ref_pair("delta", ("fixed_int", 8, "inherit"), ("clip", 0), [vf], [rfull], vf, rfull, p)
                fac_v, bias_v = _scale_ref_pair("value", ("fixed_int", 8, "inherit"), ("clip", 0), [vf], [rfull], vf, rfull, p)
                fac_m, _ = _scale_ref_pair("mask", ("fixed_int", 8, "inherit"), ("clip", 0), [vf], [rfull], vf, rfull, p)
                exp_d = np.float32(np.float32(10.0) * fac_d)
                exp_v = np.float32(np.float32(100.0) * fac_v + bias_v)
                exp_m = np.float32(np.float32(32.0) * fac_m)
                tol = 1e-3 if vf.bits_per_sample == 16 else 1e-6
                assert abs(float(plane_array(fd, p)[0, 0]) - float(exp_d)) <= tol
                assert abs(float(plane_array(fv, p)[0, 0]) - float(exp_v)) <= tol
                assert abs(float(plane_array(fm, p)[0, 0]) - float(exp_m)) <= tol

        # Verify explicit expected float deltas on YUV420PS limited vs full (scale_delta is luma-only):
        if fmt == vs.YUV420PS:
            f0 = out_d.get_frame(0)
            f1 = out_d.get_frame(1)
            assert abs(float(plane_array(f0, 0)[0, 0]) - (10.0 / 219.0)) < 1e-7
            assert abs(float(plane_array(f0, 1)[0, 0]) - (10.0 / 219.0)) < 1e-7
            assert abs(float(plane_array(f1, 0)[0, 0]) - (10.0 / 255.0)) < 1e-7
            assert abs(float(plane_array(f1, 1)[0, 0]) - (10.0 / 255.0)) < 1e-7
            # scale_value IS chroma-aware on U/V: (100 - 128) / 224 = -0.125
            fv0 = out_v.get_frame(0)
            assert abs(float(plane_array(fv0, 0)[0, 0]) - ((100.0 - 16.0) / 219.0)) < 1e-6
            assert abs(float(plane_array(fv0, 1)[0, 0]) - ((100.0 - 128.0) / 224.0)) < 1e-6

    # 2. Real resize-converted limited YUV420P8 -> YUV420PS preserves _Range=0:
    #    luma delta matches `10 scale_delta:8` and chroma value matches `138 scale_value:8`.
    c_a = core.std.BlankClip(width=16, height=8, format=vs.YUV420P8, color=[100, 128, 128], length=1).std.SetFrameProp("_Range", intval=0)
    c_b = core.std.BlankClip(width=16, height=8, format=vs.YUV420P8, color=[110, 138, 128], length=1).std.SetFrameProp("_Range", intval=0)
    f_a = c_a.resize.Point(format=vs.YUV420PS)
    f_b = c_b.resize.Point(format=vs.YUV420PS)
    diff_chk = core.zexpr.Expr([f_b, f_a], ["x y - 10 scale_delta:8 - abs", "x 138 scale_value:8 - abs", "0"])
    df = diff_chk.get_frame(0)
    assert float(plane_array(df, 0)[0, 0]) < 1e-6
    assert float(plane_array(df, 1)[0, 0]) < 1e-6

    # 3. 16-bit chroma bias toggle + bare `8` limited (1:1 vstools) vs `8f` full.
    y16 = core.std.BlankClip(width=16, height=8, format=vs.YUV444P16, length=2)
    y16_rng = _with_props(core, y16, lambda n: {"_Range": n})
    out_sv = core.zexpr.Expr([y16_rng], ["100 scale_value:8"])
    out_sv_f = core.zexpr.Expr([y16_rng], ["100 scale_value:8f"])
    # Limited (n=0): Y = (100-16)*256+4096 = 25600, U/V = (100-128)*256+32768 = 25600
    assert int(plane_array(out_sv.get_frame(0), 0)[0, 0]) == 25600
    assert int(plane_array(out_sv.get_frame(0), 1)[0, 0]) == 25600
    # Full (n=1): bare `8` is limited (matches vstools): Y = 25137, U/V = 24576!
    assert int(plane_array(out_sv.get_frame(1), 0)[0, 0]) == 25137
    assert int(plane_array(out_sv.get_frame(1), 1)[0, 0]) == 24576
    # Explicit `8f` on full-range 16-bit: Y = 100*257 = 25700, U/V = (100-128)*257+32768 = 25572 (bias = -128!)
    assert int(plane_array(out_sv_f.get_frame(1), 0)[0, 0]) == 25700
    assert int(plane_array(out_sv_f.get_frame(1), 1)[0, 0]) == 25572

    # 4. Exact integer round-trip `x scale_value:x:32 scale_value:32:x` across 8/10/12/16-bit.
    for fmt in (vs.YUV420P8, vs.YUV420P10, vs.YUV420P12, vs.YUV420P16, vs.RGB24, vs.GRAY10):
        base = make_clip(core, width=32, height=8, fmt=fmt, length=2, seed=(int(fmt) & 0xFFFF) + 19)
        src = _with_props(core, base, lambda n: {"_Range": n})
        rt = core.zexpr.Expr([src], ["x scale_value:x:32 scale_value:32:x"])
        assert_same_clip(rt, base)

    # 5. Identity folding (`x scale_value:x:x`, `x scale_delta:x:dst` same fmt) under opt=0 and opt=1,
    #    plus `scale_delta:x:10` (on GRAY8) and `scale_delta:8` (on GRAY10) under opt=1
    #    (factor stays f32: limited 4.0 vs full 4.0117645).
    g8_base = make_clip(core, width=32, height=8, fmt=vs.GRAY8, length=2, seed=711)
    g8_rng = _with_props(core, g8_base, lambda n: {"_Range": n})
    g10_base = make_clip(core, width=32, height=8, fmt=vs.GRAY10, length=2, seed=712)
    g10_rng = _with_props(core, g10_base, lambda n: {"_Range": n})
    for opt in (0, 1):
        assert_same_clip(core.zexpr.Expr([g8_rng], ["x scale_value:x:x"], opt=opt), g8_base)
        assert_same_clip(core.zexpr.Expr([g8_rng], ["x scale_delta:x:dst"], opt=opt), g8_base)
        out_8to10 = core.zexpr.Expr([g8_rng], ["x scale_delta:x:10"], format=vs.GRAYS, opt=opt)
        ref_lim = core.zexpr.Expr([g8_base[0:1]], ["x 4.0 *"], format=vs.GRAYS, opt=opt)
        ref_full = core.zexpr.Expr([g8_base[1:2]], [f"x {repr(float(np.float32(1023.0 / 255.0)))} *"], format=vs.GRAYS, opt=opt)
        assert_same_clip(out_8to10[0:1], ref_lim)
        assert_same_clip(out_8to10[1:2], ref_full)

        out_g10 = core.zexpr.Expr([g10_rng], ["50 scale_delta:8"], format=vs.GRAYS, opt=opt)
        assert float(plane_array(out_g10.get_frame(0), 0)[0, 0]) == np.float32(200.0)
        assert float(plane_array(out_g10.get_frame(1), 0)[0, 0]) == np.float32(np.float32(50.0) * np.float32(1023.0 / 255.0))

    # 6. Multi-clip YUV444P8 + RGB24 with missing `_Range`: x defaults limited, y defaults full, RGB disables chroma.
    yuv8 = core.std.BlankClip(width=16, height=8, format=vs.YUV444P8, color=[16, 128, 235], length=1)
    rgb24 = core.std.BlankClip(width=16, height=8, format=vs.RGB24, color=[0, 0, 0], length=1)
    out_y2r = core.zexpr.Expr([yuv8, rgb24], ["x scale_value:x:y"])
    fy2r = out_y2r.get_frame(0)
    # Plane 0: (16 - 16) * (255/219) = 0; Plane 2: (235 - 16) * (255/219) = 255 (RGB disables chroma).
    assert int(plane_array(fy2r, 0)[0, 0]) == 0
    assert int(plane_array(fy2r, 2)[0, 0]) == 255

    # 7. Both-fixed endpoints default bare `8` to limited (0.05 * 219 vs `8f` 0.05 * 255).
    yuv_fixed = core.std.BlankClip(width=8, height=4, format=vs.YUV444PS, length=1)
    rgb_fixed = core.std.BlankClip(width=8, height=4, format=vs.RGBS, length=1)
    fy_fix = core.zexpr.Expr([yuv_fixed], ["0.05 scale_delta:32:8"]).get_frame(0)
    fr_fix = core.zexpr.Expr([rgb_fixed], ["0.05 scale_delta:32:8"]).get_frame(0)
    fr_fix_f = core.zexpr.Expr([rgb_fixed], ["0.05 scale_delta:32:8f"]).get_frame(0)
    assert abs(float(plane_array(fy_fix, 0)[0, 0]) - 0.05 * 219) < 1e-5
    assert abs(float(plane_array(fy_fix, 1)[0, 0]) - 0.05 * 219) < 1e-5
    assert abs(float(plane_array(fr_fix, 0)[0, 0]) - 0.05 * 219) < 1e-5
    assert abs(float(plane_array(fr_fix_f, 0)[0, 0]) - 0.05 * 255) < 1e-5

    # 8. `f` is clip 8 (never float): 9 clips where clip 8 is GRAY16.
    c_u8 = core.std.BlankClip(width=8, height=4, format=vs.GRAY8, color=[100], length=1).std.SetFrameProp("_Range", intval=0)
    c_u16 = core.std.BlankClip(width=8, height=4, format=vs.GRAY16, color=[0], length=1).std.SetFrameProp("_Range", intval=0)
    clips9 = [c_u8] * 8 + [c_u16]
    out_f8 = core.zexpr.Expr(clips9, ["x scale_value:x:f"], format=vs.GRAY16)
    assert int(plane_array(out_f8.get_frame(0), 0)[0, 0]) == 25600

    # 9. k=3 distinct `_Range` clips (CPU dynamic fallback) + variable-format splice.
    g16 = core.std.BlankClip(width=16, height=4, format=vs.GRAY16, length=8)
    cx = _with_props(core, g16, lambda n: {"_Range": n & 1})
    cy = _with_props(core, g16, lambda n: {"_Range": (n >> 1) & 1})
    cz = _with_props(core, g16, lambda n: {"_Range": (n >> 2) & 1})
    out_k3 = core.zexpr.Expr([cx, cy, cz], ["10 scale_delta:8:x 10 scale_delta:8:y + 10 scale_delta:8:z +"])
    for n in range(8):
        exp = (2570 if (n & 1) else 2560) + (2570 if ((n >> 1) & 1) else 2560) + (2570 if ((n >> 2) & 1) else 2560)
        assert int(plane_array(out_k3.get_frame(n), 0)[0, 0]) == exp

    var_parts = [
        core.std.BlankClip(width=16, height=8, format=vs.YUV420P8, length=1).std.SetFrameProp("_Range", intval=0),
        core.std.BlankClip(width=16, height=8, format=vs.YUV420P16, length=1).std.SetFrameProp("_Range", intval=1),
        core.std.BlankClip(width=16, height=8, format=vs.YUV420PS, length=1).std.SetFrameProp("_Range", intval=0),
    ]
    var_c = core.std.Splice(var_parts, mismatch=True)
    out_var = core.zexpr.Expr([var_c], ["10 scale_delta:8"])
    assert int(plane_array(out_var.get_frame(0), 0)[0, 0]) == 10
    assert int(plane_array(out_var.get_frame(1), 0)[0, 0]) == 2570
    assert abs(float(plane_array(out_var.get_frame(2), 0)[0, 0]) - (10.0 / 219.0)) < 1e-6
    assert abs(float(plane_array(out_var.get_frame(2), 1)[0, 0]) - (10.0 / 219.0)) < 1e-6


def test_scale_operators_select_prop_expr_and_errors(core: vs.Core) -> None:
    """Select, PropExpr, and syntax/bit-depth error guards for scale_* operators."""
    g0 = core.std.BlankClip(width=8, height=4, format=vs.GRAY16, color=[100], length=2)
    g1 = core.std.BlankClip(width=8, height=4, format=vs.GRAY16, color=[200], length=2)
    p_rng = _with_props(core, g0, lambda n: {"_Range": n})

    # Select: omitted <out> targets prop_src[0] (per-frame _Range works); scale_mask:8:dst accepted;
    # range-dependent dst scaling rejected.
    sel_ok = core.zexpr.Select([g0, g1], [p_rng], ["10 scale_delta:8 2565 >"])
    assert [int(plane_array(sel_ok.get_frame(n), 0)[0, 0]) for n in range(2)] == [100, 200]
    sel_mask = core.zexpr.Select([g0, g1], [p_rng], ["1 scale_mask:8:dst 256 >"])
    assert int(plane_array(sel_mask.get_frame(0), 0)[0, 0]) == 200
    for bad in ("10 scale_delta:8:dst", "10 scale_value:8:dst", "10 scale_delta:dst:8"):
        with pytest.raises(vs.Error):
            core.zexpr.Select([g0, g1], [p_rng], [bad])

    # PropExpr: plane 0 scaling on integer and float clips with per-frame _Range + variable-format splice.
    yps = core.std.BlankClip(width=8, height=4, format=vs.YUV420PS, length=2)
    yps_rng = _with_props(core, yps, lambda n: {"_Range": n})
    pe = core.zexpr.PropExpr([yps_rng], D="10 scale_delta:8", V="100 scale_value:8", M="32 scale_mask:8")
    p0 = pe.get_frame(0).props
    p1 = pe.get_frame(1).props
    assert abs(p0["D"] - 10.0 / 219.0) < 1e-6
    assert abs(p1["D"] - 10.0 / 255.0) < 1e-6
    # Bare `8` in scale_value is always limited (1:1 vstools): (100 - 16) / 219 on both limited & full float!
    assert abs(p0["V"] - (100.0 - 16.0) / 219.0) < 1e-6
    assert abs(p1["V"] - (100.0 - 16.0) / 219.0) < 1e-6
    assert abs(p0["M"] - 32.0 / 255.0) < 1e-6

    # Syntax errors and >16-bit integer rejections.
    g8 = core.std.BlankClip(width=8, height=4, format=vs.GRAY8, length=1)
    for bad in (
        "10 scale_mask:8l",
        "10 scale_mask:8f",
        "10 scale_delta:32f",
        "10 scale_delta:08",
        "10 scale_delta:7",
        "10 scale_delta:17",
        "10 scale_delta:8:16:x",
        "10 scale_delta:8:",
        "10 scale_delta:",
        "10 scale_delta:y",
    ):
        with pytest.raises(vs.Error):
            core.zexpr.Expr([g8], [bad])

    g32 = core.std.BlankClip(width=8, height=4, format=vs.GRAY32, length=1)
    for bad in ("10 scale_delta:8", "10 scale_value:8", "10 scale_mask:8"):
        with pytest.raises(vs.Error):
            core.zexpr.Expr([g32], [bad])
    fmt24 = core.query_video_format(vs.GRAY, vs.INTEGER, 24, 0, 0)
    g24 = core.std.BlankClip(width=8, height=4, format=fmt24.id, length=1)
    with pytest.raises(vs.Error):
        core.zexpr.Select([g0, g1], [g24], ["10 scale_delta:8"])
    with pytest.raises(vs.Error):
        core.zexpr.PropExpr([g24], D="10 scale_delta:8")


def test_scale_operators_never_round_or_clamp(core: vs.Core) -> None:
    """scale_* keeps fractional, negative and out-of-range results for integer and float <out>."""

    def px(clips, expr, **kw) -> float:
        return float(plane_array(core.zexpr.Expr(clips, [expr], **kw).get_frame(0), 0)[0, 0])

    def gray(fmt, color, full):
        return core.std.BlankClip(width=8, height=4, format=fmt, color=[color], length=1).std.SetFrameProp("_Range", intval=full)

    g10_201 = gray(vs.GRAY10, 201, 1)
    g10_40 = gray(vs.GRAY10, 40, 1)
    g8_11 = gray(vs.GRAY8, 11, 0)
    gs_0 = gray(vs.GRAYS, 0.0, 0)
    g16_lim = gray(vs.GRAY16, 10000, 0)
    g16_full = gray(vs.GRAY16, 10000, 1)

    for opt in (0, 1):
        assert px([g10_201], "x 50 scale_delta:8 >", opt=opt) == 1
        assert px([g10_40], "x 10 scale_delta:8 <", opt=opt) == 1
        assert px([g8_11], "x 0.05 scale_delta:32 >", opt=opt) == 1
        assert px([g8_11], "1.5 scale_delta:8", format=vs.GRAYS, opt=opt) == 1.5
        assert px([g8_11], "-2.5 scale_delta:8", format=vs.GRAYS, opt=opt) == -2.5
        assert px([g8_11], "1.5 scale_delta:8", opt=opt) == 2
        assert px([g8_11], "-5 scale_delta:8", opt=opt) == 0
        assert px([g16_lim], "x -10 scale_delta:8 +", opt=opt) == 10000 - 2560
        assert px([g16_lim], "-3 scale_delta:8", format=vs.GRAYS, opt=opt) == -768.0
        assert px([g16_full], "-3 scale_delta:8", format=vs.GRAYS, opt=opt) == -771.0
        assert px([g16_lim], "-5 scale_value:8", format=vs.GRAYS, opt=opt) == -1280.0
        assert px([g16_lim], "300 scale_value:8", format=vs.GRAYS, opt=opt) == 76800.0
        assert abs(px([g16_full], "-5 scale_value:8", format=vs.GRAYS, opt=opt) + 21 * 65535 / 219) < 0.01
        assert abs(px([g16_full], "300 scale_value:8", format=vs.GRAYS, opt=opt) - 284 * 65535 / 219) < 0.01
        for clip in (g16_lim, g16_full):
            assert px([clip], "-1 scale_mask:8", format=vs.GRAYS, opt=opt) == -257.0
            assert px([clip], "2.0 scale_mask:32", format=vs.GRAYS, opt=opt) == 131070.0
            assert px([clip], "300 scale_value:8", opt=opt) == 65535
            assert px([clip], "-5 scale_value:8", opt=opt) == 0
        assert px([g16_lim], "100 scale_value:8", opt=opt) == 25600
        assert px([g16_full], "100 scale_value:8", opt=opt) == 25137
        assert abs(px([gs_0], "-10 scale_delta:8", opt=opt) + 10.0 / 219.0) < 1e-6

    var = core.std.Splice([g8_11, gs_0], mismatch=True)
    pe = core.zexpr.PropExpr([var], V="0.05 scale_delta:32", Lo="-5 scale_value:8", Hi="300 scale_value:8")
    p0, p1 = pe.get_frame(0).props, pe.get_frame(1).props
    assert abs(p0["V"] - 0.05 * 219) < 1e-5 and abs(p1["V"] - 0.05) < 1e-6
    assert p0["Lo"] == -5 and p0["Hi"] == 300
    assert p1["Lo"] < 0.0 and p1["Hi"] > 1.0

    g10_0 = gray(vs.GRAY10, 10, 1)
    g10_1 = gray(vs.GRAY10, 20, 1)
    sel = core.zexpr.Select([g10_0, g10_1], [g10_201], ["50 scale_delta:8 200.5 > 50 scale_delta:8 200.7 < and"])
    assert int(plane_array(sel.get_frame(0), 0)[0, 0]) == 20
    sel_neg = core.zexpr.Select([g10_0, g10_1], [g10_201], ["-3 scale_delta:8 -12 <"])
    assert int(plane_array(sel_neg.get_frame(0), 0)[0, 0]) == 20


def _old_scale_result(val: float, bits: int) -> float:
    return float(min(max(round(val), 0), (1 << bits) - 1))


@pytest.mark.parametrize("opt", [0, 1])
@pytest.mark.parametrize("fmt", [vs.GRAY8, vs.GRAY10, vs.YUV420P8, vs.YUV420P10, vs.YUV420P12, vs.YUV420P16, vs.RGB24, vs.RGB48])
def test_scale_explicit_round_clamp_matches_old_result(core: vs.Core, fmt: int, opt: int) -> None:
    """`<scale_op> round 0 range_max clip` reproduces the former built-in rounding and clamping."""
    src = _with_props(core, core.std.BlankClip(width=8, height=4, format=fmt, length=2), lambda n: {"_Range": n})
    vf = src.format
    flt = {vs.GRAY: vs.GRAYS, vs.RGB: vs.RGBS, vs.YUV: vs.YUV420PS}[vf.color_family]
    int8 = ("fixed_int", 8, "inherit")
    for mode, in_ep, tok, vals in (
        ("delta", int8, "8", (-10, -3, 0, 1.5, 2.5, 10, 50, 300)),
        ("delta", ("fixed_float",), "32", (-0.1, 0.05, 0.37, 2.0)),
        ("value", int8, "8", (-5, 0, 16, 100, 235, 300)),
        ("value", ("fixed_float",), "32", (-0.9, 0.1, 0.37, 2.0)),
        ("mask", int8, "8", (-1, 1.5, 32, 300)),
        ("mask", ("fixed_float",), "32", (-0.1, 0.37, 2.0)),
    ):
        for val in vals:
            expr = f"{val} scale_{mode}:{tok} round 0 range_max clip"
            out = core.zexpr.Expr([src], [expr], format=flt, opt=opt)
            for n in (0, 1):
                fr = out.get_frame(n)
                for p in range(vf.num_planes):
                    raw = _scale_ref_eval(val, mode, in_ep, ("clip", 0), [vf], [bool(n)], vf, bool(n), p)
                    got = float(plane_array(fr, p)[0, 0])
                    assert got == _old_scale_result(raw, vf.bits_per_sample), f"{vf.name} n={n} p={p} {expr!r}: {got}"


def test_scale_explicit_round_clamp_known_old_values(core: vs.Core) -> None:
    """Literal results of the former built-in rounding and clamping, in Expr, PropExpr and Select."""
    for fmt, full, expr, old in (
        (vs.GRAY8, 0, "1.5 scale_delta:8", 2),
        (vs.GRAY8, 0, "2.5 scale_delta:8", 2),
        (vs.GRAY8, 0, "0.05 scale_delta:32", 11),
        (vs.GRAY8, 1, "0.05 scale_delta:32", 13),
        (vs.GRAY10, 1, "10 scale_delta:8", 40),
        (vs.GRAY10, 1, "50 scale_delta:8", 201),
        (vs.GRAY16, 0, "-3 scale_delta:8", 0),
        (vs.GRAY16, 0, "-5 scale_value:8", 0),
        (vs.GRAY16, 0, "300 scale_value:8", 65535),
        (vs.GRAY16, 0, "100 scale_value:8", 25600),
        (vs.GRAY16, 1, "100 scale_value:8", 25137),
        (vs.GRAY16, 1, "-1 scale_mask:8", 0),
        (vs.GRAY16, 1, "2.0 scale_mask:32", 65535),
    ):
        src = core.std.BlankClip(width=8, height=4, format=fmt, length=1).std.SetFrameProp("_Range", intval=full)
        wrapped = f"{expr} round 0 range_max clip"
        for opt in (0, 1):
            out = core.zexpr.Expr([src], [wrapped], format=vs.GRAYS, opt=opt)
            assert float(plane_array(out.get_frame(0), 0)[0, 0]) == old, f"{wrapped} opt={opt}"
        assert core.zexpr.PropExpr([src], V=wrapped).get_frame(0).props["V"] == old
        picks = [core.std.BlankClip(src, color=[c]) for c in (10, 20)]
        sel = core.zexpr.Select(picks, [src], [f"{wrapped} {old} ="])
        assert int(plane_array(sel.get_frame(0), 0)[0, 0]) == 20


def test_scale_operators_full_format_matrix_and_edge_cases(core: vs.Core) -> None:
    """Exhaustive integer matrix, OOR 10-bit identity, float->int dst, clip->fixed, per-pixel, Select chroma, dynamic GRAY32."""
    # 1. Out-of-range 10-bit storage pixel (`2000` in uint16) on identity `x scale_value:x:x` / `x scale_delta:x:x`
    #    passes through unchanged.
    g10_oor = core.std.BlankClip(width=16, height=4, format=vs.GRAY10, length=1).std.SetFrameProp("_Range", intval=0)

    def write_oor(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        out = f.copy()
        arr = np.asarray(out[0])
        arr[:, :8] = 2000
        arr[:, 8:] = 500
        return out

    g10_oor = g10_oor.std.ModifyFrame(g10_oor, write_oor)
    for opt in (0, 1):
        for expr in ("x scale_value:x:x", "x scale_delta:x:x", "x scale_mask:x:x"):
            arr = plane_array(core.zexpr.Expr([g10_oor], [expr], format=vs.GRAYS, opt=opt).get_frame(0), 0)
            assert np.all(arr[:, :8] == 2000.0), f"OOR 10-bit pixel changed for {expr} opt={opt}"
            assert np.all(arr[:, 8:] == 500.0)

    # 2. Integer format matrix across bit depths 8/9/10/12/14/16, GRAY/YUV/RGB, _Range {0, 1, None, -1, 2} & legacy _ColorRange.
    prop_cases = [
        ({"_Range": 0}, False),
        ({"_Range": 1}, True),
        ({}, None),
        ({"_Range": -1}, None),
        ({"_Range": 2}, None),
        ({"_ColorRange": 1}, False),
        ({"_ColorRange": 0}, True),
    ]
    int_fmts = (
        vs.GRAY8, vs.GRAY9, vs.GRAY10, vs.GRAY12, vs.GRAY14, vs.GRAY16,
        vs.YUV420P8, vs.YUV420P10, vs.YUV420P12, vs.YUV420P16,
        vs.RGB24, vs.RGB48,
    )
    expr_cases = [
        ("delta", ("fixed_int", 8, "inherit"), -10, "-10 scale_delta:8"),
        ("delta", ("fixed_int", 8, "inherit"), 50, "50 scale_delta:8"),
        ("delta", ("fixed_int", 8, "limited"), 50, "50 scale_delta:8l"),
        ("delta", ("fixed_int", 8, "full"), 50, "50 scale_delta:8f"),
        ("delta", ("fixed_float",), 0.37, "0.37 scale_delta:32"),
        ("value", ("fixed_int", 8, "inherit"), -5, "-5 scale_value:8"),
        ("value", ("fixed_int", 8, "inherit"), 100, "100 scale_value:8"),
        ("value", ("fixed_int", 8, "full"), 100, "100 scale_value:8f"),
        ("value", ("fixed_int", 16, "limited"), 30000, "30000 scale_value:16l"),
        ("value", ("fixed_float",), 0.37, "0.37 scale_value:32"),
        ("mask", ("fixed_int", 8, "inherit"), 300, "300 scale_mask:8"),
        ("mask", ("fixed_float",), 0.37, "0.37 scale_mask:32"),
    ]
    for fmt in int_fmts:
        base = core.std.BlankClip(width=8, height=4, format=fmt, length=len(prop_cases))
        src = _with_props(core, base, lambda n: prop_cases[n][0])
        vf = src.format
        default_full = vf.color_family == vs.RGB
        flt_fmt = vs.GRAYS if vf.color_family == vs.GRAY else (vs.RGBS if vf.color_family == vs.RGB else vs.YUV420PS)
        for mode, in_ep, val, expr in expr_cases:
            out = core.zexpr.Expr([src], [expr], format=flt_fmt)
            for n, (_, r_exp) in enumerate(prop_cases):
                rfull = default_full if r_exp is None else r_exp
                fr = out.get_frame(n)
                for p in range(vf.num_planes):
                    exp = _scale_ref_eval(val, mode, in_ep, ("clip", 0), [vf], [rfull], vf, rfull, p)
                    got = float(plane_array(fr, p)[0, 0])
                    assert abs(got - exp) <= 2 * np.spacing(np.float32(abs(exp))), f"{fmt.name} n={n} p={p} {expr!r}: got={got} exp={exp}"

    # 3. Float src0 -> integer dst (`format=vs.YUV420P16`) exercising `uses_dst_range` RangeVariants.
    yps_base = make_clip(core, width=16, height=8, fmt=vs.YUV420PS, length=3, seed=941)
    yps_rng = _with_props(core, yps_base, lambda n: [{"_Range": 0}, {"_Range": 1}, {}][n])
    out_f2i_sv = core.zexpr.Expr([yps_rng], ["x scale_value:x:dst"], format=vs.YUV420P16)
    out_f2i_sd8 = core.zexpr.Expr([yps_rng], ["10 scale_delta:8:dst"], format=vs.YUV420P16)
    out_f2i_sd32 = core.zexpr.Expr([yps_rng], ["0.05 scale_delta:32:dst"], format=vs.YUV420P16)
    dst_vf = out_f2i_sv.format
    for n, rfull in enumerate((False, True, False)):
        f_sd8 = out_f2i_sd8.get_frame(n)
        f_sd32 = out_f2i_sd32.get_frame(n)
        assert int(plane_array(f_sd8, 0)[0, 0]) == (2570 if rfull else 2560)
        assert int(plane_array(f_sd32, 0)[0, 0]) == (round(0.05 * 65535) if rfull else round(0.05 * 56064))
        assert int(plane_array(f_sd32, 1)[0, 0]) == (round(0.05 * 65535) if rfull else round(0.05 * 56064))
        # Compare `x scale_value:x:dst` pixel-for-pixel against explicit affine.
        lit_exprs = []
        for p in range(3):
            fac, bias = _scale_ref_pair("value", ("clip", 0), ("dst",), [yps_base.format], [rfull], dst_vf, rfull, p)
            lit_exprs.append(f"x {repr(float(fac))} * {repr(float(bias))} +")
        assert_same_clip(out_f2i_sv[n : n + 1], core.zexpr.Expr([yps_base[n : n + 1]], lit_exprs, format=vs.YUV420P16))

    # 4. Reverse direction `clip -> fixed`: `x scale_value:x:8`, `x scale_value:x:8f`, `x scale_delta:x:8`, `x scale_mask:x:8`, `x scale_delta:x:32`.
    y16_b = make_clip(core, width=32, height=8, fmt=vs.YUV420P16, length=2, seed=942)
    y16_r = _with_props(core, y16_b, lambda n: {"_Range": n})
    for mode, ep_spec, expr in (
        ("value", ("fixed_int", 8, "inherit"), "x scale_value:x:8"),
        ("value", ("fixed_int", 8, "full"), "x scale_value:x:8f"),
        ("delta", ("fixed_int", 8, "inherit"), "x scale_delta:x:8"),
        ("mask", ("fixed_int", 8, "inherit"), "x scale_mask:x:8"),
        ("delta", ("fixed_float",), "x scale_delta:x:32"),
        ("mask", ("fixed_float",), "x scale_mask:x:32"),
    ):
        out_rev = core.zexpr.Expr([y16_r], [expr], format=vs.YUV420PS)
        for n in (0, 1):
            rfull = bool(n)
            lit_exprs = []
            for p in range(3):
                fac, bias = _scale_ref_pair(mode, ("clip", 0), ep_spec, [y16_b.format], [rfull], y16_b.format, rfull, p)
                if mode == "value":
                    lit_exprs.append(f"x {repr(float(fac))} * {repr(float(bias))} +")
                else:
                    lit_exprs.append(f"x {repr(float(fac))} *")
            assert_same_clip(out_rev[n : n + 1], core.zexpr.Expr([y16_b[n : n + 1]], lit_exprs, format=vs.YUV420PS))

    # Reverse from float limited/full clip -> fixed 8 (`x scale_delta:x:8` reads float raw _Range!).
    out_f2i8 = core.zexpr.Expr([yps_rng[:2]], ["0.05 scale_delta:x:8"], format=vs.YUV420PS)
    assert abs(float(plane_array(out_f2i8.get_frame(0), 0)[0, 0]) - 0.05 * 219) < 1e-5
    assert abs(float(plane_array(out_f2i8.get_frame(1), 0)[0, 0]) - 0.05 * 255) < 1e-5

    # 5. Non-constant per-pixel scaling on CPU JIT and 1D LUT (not constant-folded!).
    g8_noise = make_clip(core, width=65, height=8, fmt=vs.GRAY8, length=2, seed=943)
    g8_noise_r = _with_props(core, g8_noise, lambda n: {"_Range": n})
    g16_noise = make_clip(core, width=65, height=8, fmt=vs.GRAY16, length=2, seed=944)
    g16_noise_r = _with_props(core, g16_noise, lambda n: {"_Range": n})
    out_pp1 = core.zexpr.Expr([g8_noise_r], ["x 100 - scale_delta:x:16"], format=vs.GRAYS)
    assert_same_clip(out_pp1[0:1], core.zexpr.Expr([g8_noise[0:1]], ["x 100 - 256.0 *"], format=vs.GRAYS))
    assert_same_clip(out_pp1[1:2], core.zexpr.Expr([g8_noise[1:2]], ["x 100 - 257.0 *"], format=vs.GRAYS))
    out_pp2 = core.zexpr.Expr([g16_noise_r], ["x 2 * scale_value:x:10"], format=vs.GRAYS)
    for n in (0, 1):
        fac, bias = _scale_ref_pair("value", ("clip", 0), ("fixed_int", 10, "inherit"), [g16_noise.format], [bool(n)], g16_noise.format, bool(n), 0)
        ref = core.zexpr.Expr([g16_noise[n : n + 1]], [f"x 2 * {repr(float(fac))} * {repr(float(bias))} +"], format=vs.GRAYS)
        assert_same_clip(out_pp2[n : n + 1], ref)
    out_pp3 = core.zexpr.Expr([g8_noise[:1]], ["x 0.5 + scale_mask:x:x"], format=vs.GRAYS)
    assert_same_clip(out_pp3, core.zexpr.Expr([g8_noise[:1]], ["x 0.5 +"], format=vs.GRAYS))

    # 6. Select per-plane chroma (`100 scale_value:8` on full YUV444P16: Y=25137 > 25000 -> clip 1, U/V=24576 -> clip 0)
    #    plus fixed-int and fixed-float in Select.
    c0_yuv = core.std.BlankClip(width=8, height=4, format=vs.YUV444P16, color=[10, 20, 30], length=1)
    c1_yuv = core.std.BlankClip(width=8, height=4, format=vs.YUV444P16, color=[110, 120, 130], length=1)
    p_yuv_full = c0_yuv.std.SetFrameProp("_Range", intval=1)
    sel_chr = core.zexpr.Select([c0_yuv, c1_yuv], [p_yuv_full], ["100 scale_value:8 25000 >"])
    f_sc = sel_chr.get_frame(0)
    assert int(plane_array(f_sc, 0)[0, 0]) == 110  # Y: 25137 > 25000 -> clip 1
    assert int(plane_array(f_sc, 1)[0, 0]) == 20   # U: 24576 <= 25000 -> clip 0
    assert int(plane_array(f_sc, 2)[0, 0]) == 30   # V: 24576 <= 25000 -> clip 0
    sel_fi = core.zexpr.Select([c0_yuv, c1_yuv], [p_yuv_full], ["-5 scale_delta:8:16 -1280 = 300 scale_value:8:8 300 = and"])
    assert int(plane_array(sel_fi.get_frame(0), 0)[0, 0]) == 110
    sel_ff = core.zexpr.Select(
        [c0_yuv, c1_yuv],
        [p_yuv_full],
        ["10 scale_delta:8:32 0.045 > 10 scale_delta:8:32 0.046 < and 10 scale_delta:8f:32 0.039 > and 10 scale_delta:8f:32 0.04 < and"],
    )
    assert int(plane_array(sel_ff.get_frame(0), 0)[0, 0]) == 110

    # 7. Dynamic GRAY32 frame arriving at runtime in variable-format Expr and PropExpr raises clean vs.Error naming `scale_delta`.
    g8_1 = core.std.BlankClip(width=8, height=4, format=vs.GRAY8, length=1)
    g32_1 = core.std.BlankClip(width=8, height=4, format=vs.GRAY32, length=1)
    var_32 = core.std.Splice([g8_1, g32_1], mismatch=True)
    out_v32 = core.zexpr.Expr([var_32], ["10 scale_delta:8"])
    assert int(plane_array(out_v32.get_frame(0), 0)[0, 0]) == 10
    with pytest.raises(vs.Error, match="scale_delta"):
        out_v32.get_frame(1)
    pe_v32 = core.zexpr.PropExpr([var_32], D="10 scale_delta:8")
    assert pe_v32.get_frame(0).props["D"] == 10
    with pytest.raises(vs.Error, match="scale_delta"):
        pe_v32.get_frame(1)

    # 8. Fixed-endpoint scale_* writing to GRAY32 dst.
    for opt in (0, 1):
        out_32 = core.zexpr.Expr([g8_1], ["10 scale_delta:8:16"], format=vs.GRAY32, opt=opt)
        assert int(plane_array(out_32.get_frame(0), 0)[0, 0]) == 2560
        out_32_cl = core.zexpr.Expr([g8_1], ["300 scale_value:8:8"], format=vs.GRAY32, opt=opt)
        assert int(plane_array(out_32_cl.get_frame(0), 0)[0, 0]) == 300

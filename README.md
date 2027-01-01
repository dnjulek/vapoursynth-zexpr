# vapoursynth-zexpr

A high-performance VapourSynth expression plugin written in Zig, JIT-compiled with AsmJit on CPU and compiled directly to SPIR-V 1.6 on Vulkan 1.4 GPUs.

---

## Filters

### `zexpr.Expr`

```python
zexpr.Expr(
  clips: vs.VideoNode | Sequence[vs.VideoNode],
  expr: str | list[str],
  format: int | None = None,
  opt: Literal[0, 1] = 0,
  boundary: Literal[0, 1] = 0,
) -> vs.VideoNode
```

Per-pixel RPN expression filter supporting both fixed and variable format/resolution clips: one expression per plane (the last repeats; `""` copies `src0`'s plane when sample type and bit depth match, otherwise leaving it undefined; use `"x"` to convert formats), `opt=1` keeps integer math in wrapping `i32`, and `boundary` picks clamp (`0`) or mirror (`1`) for `clip[dx,dy]`.

### `zexpr.Select`

```python
zexpr.Select(
  clip_src: vs.VideoNode | Sequence[vs.VideoNode],
  prop_src: vs.VideoNode | Sequence[vs.VideoNode],
  expr: str | list[str],
) -> vs.VideoNode
```

Per-plane clip selector: evaluates each plane's expression on `prop_src` frame properties and returns the `clip_src` frame at the rounded, clamped index.

### `zexpr.PropExpr`

```python
zexpr.PropExpr(
  clips: vs.VideoNode | Sequence[vs.VideoNode],
  dict: Callable[[], Mapping[str, str | int | float]] | None = None,
  **kwargs: str,
) -> vs.VideoNode
```

Atomic frame-property editor in `akarin` style (`dict=lambda: {...}`, exact `int`/`float` constants, `""` deletes) or `cranexpr` style (`Prop="x.A 2 *"` keyword arguments).

---

## Expression Language

### Inputs, Spatial Access, Properties, Variables & Built-ins

| Syntax | Modes | Description |
| --- | --- | --- |
| `x`, `y`, `z`, `a`..`w` | `Expr` | Shorthand clip pixel loads (`src0`..`src25`) |
| `srcN` | `Expr` | Arbitrary 0-based clip index (`0`..`65535`) |
| `clip[dx,dy]`, `:c`, `:m` | `Expr` | Static relative pixel access with default `boundary` or explicit clamp (`:c`) / mirror (`:m`) |
| `clip[]`, `clip[]:c`, `clip[]:m` | `Expr` | Dynamic absolute pixel access (`absX absY clip[]`) with clamp (`:c`, default) or mirror (`:m`) |
| `clip.Prop` | All | Frame property read (`int`, `float`, or first byte of `data`/string; missing → `NaN` in `Expr`, `0.0` in `Select`/`PropExpr`) |
| `var!` / `var@` | All | Store / load named temporary variable (must be stored before load) |
| `X`, `Y` | `Expr` | Current pixel column / row (`0`-based) |
| `N` | All | Current frame number |
| `width`, `height` | All | Current plane dimensions in `Expr`; full clip dimensions in `Select`/`PropExpr` |
| `pi` | All | `3.14159265...` (`f32`) |
| `range_min`, `range_max`, `range_size`, `mask_max`, `neutral`, `plane_min`, `plane_max` | All | Format and range built-in constants. Accept bare `<const>` (clip `0`), `<clip>:<const>` (`x`..`w`, `srcN`), or `dst:<const>`. `plane_min`/`plane_max` read each frame's `_Range` (`dst:` reads clip `0`'s props with `dst`'s format; integer clips without `_Range` default to limited range, so masks should use `mask_max` or `range_max`). In `Select`, bare and `<clip>:` constants use `prop_src`'s format (use `dst:` for `clip_src`'s format), and `dst:plane_min`/`dst:plane_max` are rejected. |
| `scale_delta:<in>[:<out>]`, `scale_value:<in>[:<out>]`, `scale_mask:<in>[:<out>]` | All | Unary bit-depth/range scaling operators (`<out>` defaults to `x`, i.e. clip `0`). Endpoints: clip (`x`..`w`, `srcN`; `f` is clip `8`), `dst`, `32` (float), or `8`..`16` (optional `l`/`f` suffix on `scale_delta`/`scale_value`). `scale_delta` and `scale_value` read per-frame `_Range`; `scale_mask` is always full range (see details below). |

### Numeric Literals

- **Decimal integers & floats**: `42`, `-7`, `0.5`, `.5`, `1e-6`, `-0` (leading-zero integers such as `023` are base-10, not octal)
- **Hexadecimal integers**: `0xFF`, `0xFFFFFFFF` (wraps `[0x80000000, 0xFFFFFFFF]` to signed `i32` under `opt=1`)
- **C99 hexadecimal floats**: `0x1.8p2`, `0x1.fffffep+30`

### Operators

| Category | Operators |
| --- | --- |
| **Arithmetic** | `+`, `-`, `*`, `/`, `%`, `pow`, `**`, `abs`, `neg`, `absdiff`, `sqrt`, `rsqrt`, `hypot`, `sgn`, `copysign`, `lerp`, `polyvalN` / `polyevalN` (`0..1024`) |
| **Clamping, Shaping & Rounding** | `min`, `max`, `minabs`, `maxabs`, `clip`, `clamp`, `difflimit`, `linstep`, `smoothstep`, `trunc`, `floor`, `ceil`, `round` |
| **Transcendentals** | `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` (inline SIMD polynomials; shared `sin`/`cos` range reduction) |
| **Comparison** | `<`, `<=`, `>`, `>=`, `=` |
| **Logic & Conditional** | `and`, `or`, `xor`, `not`, `?` (`cond true_val false_val ?`, truthy iff `> 0`) |
| **Bitwise** | `bitand`, `bitor`, `bitxor`, `bitnot` (32-bit `i32`; rounds `f32` inputs to `i32`) |
| **Stack Manipulation** | `dup`, `dupN`, `swap`, `swapN`, `drop`, `dropN` |
| **Sorting & Rank Order** | `sortN` (`1..1024`; optimal sorting networks up to `sort64`, Batcher odd-even mergesort above) |
| **Selection (`Select` / `PropExpr`)** | `argminN`, `argmaxN`, `argsortN` (`1..1024`, stable index sort) |

### Operators Beyond `akarin.Expr`

| Syntax | Semantics |
| --- | --- |
| `x neg` | Negation (`-x`) |
| `x sgn` | Sign (`-1` if `x < 0`, `1` if `x > 0`, `0` otherwise) |
| `x ceil` | Ceiling (smallest integer `>= x`) |
| `a b absdiff` | Absolute difference `\|a - b\|` (uses native `u8`/`u16` `max - min` fast path) |
| `mag sgn copysign` | Magnitude of `mag` with the sign bit of `sgn` |
| `a b hypot` | Fast Euclidean norm `sqrt(a*a + b*b)` |
| `x rsqrt` | Fast reciprocal square root `1 / sqrt(clamp(x, FLT_MIN, FLT_MAX))` |
| `a b minabs` | Smaller magnitude: `\|a\| < \|b\| ? a : b` (returns `b` on ties) |
| `a b maxabs` | Larger magnitude: `\|a\| > \|b\| ? a : b` (returns `b` on ties) |
| `d1 d2 difflimit` | Signed difference limiter `clamp(d1, min(0, d2), max(0, d2))` |
| `a b t lerp` | Linear interpolation `a * (1 - t) + b * t` (exact at `t = 0` and `t = 1`) |
| `lo hi x linstep` | Clamped linear ramp `clamp((x - lo) / (hi - lo), 0, 1)` (supports reversed `lo > hi`) |
| `lo hi x smoothstep` | Smooth Hermite ramp: `t = linstep(lo, hi, x); t * t * (3 - 2 * t)` |
| `c_N ... c_0 x polyvalN` | Polynomial `c_N*x^N + ... + c_1*x + c_0` (`0 <= N <= 1024`, highest power first; alias `polyevalN`) |
| `x exp2` | Base-2 exponential `2^x` (exact at integers, clamped like `exp`) |
| `x log2` | Base-2 logarithm `log2(x)` (exact at powers of 2, `FLT_MIN`-clamped like `log`) |
| `x tan` | Tangent `tan(x)` |
| `x atan` | Arctangent `atan(x)` in `[-pi/2, pi/2]` |
| `x asin` | Arcsine `asin(x)` in `[-pi/2, pi/2]` (`NaN` for `\|x\| > 1`) |
| `x acos` | Arccosine `acos(x)` in `[0, pi]` (`NaN` for `\|x\| > 1`) |
| `y x atan2` | Two-argument arctangent `atan2(y, x)` in `[-pi, pi]` (`0` at `(0, 0)`) |
| `v scale_delta:<in>[:<out>]` | Linear span scaling `v * (span_out / span_in)` using luma span (`219` limited) on all planes. Unqualified `8`..`16` inherits the paired clip's raw `_Range`. |
| `v scale_value:<in>[:<out>]` | Offset-aware affine scaling `(v - zero_in) * (span_out / span_in) + zero_out` (uses chroma span/offset on YUV U/V). Unqualified `8`..`16` defaults to limited (`8f`..`16f` for full). |
| `v scale_mask:<in>[:<out>]` | Full-range mask scaling `v * (peak_full_out / peak_full_in)` (always full range, rejects `l`/`f`). |

The `scale_*` operators never round or clamp their result, including for integer `<out>`: negative and fractional deltas are kept, and values outside the format's range pass through. Integer output clips still round half-to-even and clamp when the final pixel is stored. Use `round` or `clip` in the expression when you need `vstools`-style integer thresholds. Under `opt=1`, a result is `i32` only when its input, factor and bias are exact integers in both ranges (products of 16-bit results can then wrap), and `f32` otherwise. In `Select`, `x` refers to `prop_src[0]` and range-dependent `dst` scaling is rejected; in `PropExpr`, evaluation is always plane `0`.

---

## GPU Support (Vulkan 1.4)

With VapourSynth R82+ (API 4.3), `zexpr.Expr`, `zexpr.Select`, and `zexpr.PropExpr` accept GPU-resident clips directly (`vnode:all`) and return GPU-resident clips without host round-trips on Windows, Linux, and Apple Silicon macOS (Intel macOS is CPU-only to match VapourSynth R82's `VS_NO_GPU_SUPPORT`; CPU-only builds are also available anywhere via `-Dvulkan=false`):

- **`zexpr.Expr` (GPU):** compiles expressions directly to SPIR-V 1.6 in pure Zig (no GLSL/shaderc runtime dependency), hoisting pixel-invariant subexpressions to host evaluation once per frame and caching pipelines across constant-only changes. Requires constant format and dimensions on GPU clips (insert `std.GPUDownload` for variable clips or expressions exceeding GPU complexity limits), and rejects mixing CPU and GPU clips in `clips`.
- **`zexpr.Select` & `zexpr.PropExpr` (GPU):** zero-shader pass-through; `prop_src` in `Select` and `clips[1..]` in `PropExpr` may have different residency from the output clip.
- **GPU float nuances vs CPU:** on drivers where `shaderDenormPreserveFloat32` is unsupported, `f32` subnormals may flush to zero in arithmetic/comparisons (use `abs` safely; `f16` denormals are preserved when the device advertises `shaderDenormPreserveFloat16`); on NVIDIA drivers, negating a comparison result (`x 0 > neg`) may yield `+0.0` instead of `-0.0` in float outputs.

---

## Installation & Usage

Install from PyPI (autoloads into VapourSynth R82+):

```sh
pip install vapoursynth-zexpr
```

Or build from source with Zig 0.17.1:

```sh
zig build -Doptimize=ReleaseFast
```

Usage in VapourSynth:

```python
import vapoursynth as vs

core = vs.core

# Bit-depth-agnostic gamma curve (works on 8/10/16-bit, float, and variable-format clips)
out = core.zexpr.Expr([clip], ["x range_max / 2.2 pow range_max *"])

# Per-frame _Range-aware scaling to a 16-bit output using built-in constants and dst:
norm = core.zexpr.Expr(
    [clip],
    ["plane_min plane_max x linstep dst:plane_max dst:plane_min - * dst:plane_min +"],
    format=vs.YUV420P16,
)

# Per-frame _Range-aware threshold & pixel rescaling (works on 8..16-bit and float clips)
diff_mask = core.zexpr.Expr([clip_a, clip_b], ["x y - abs 10 scale_delta:8 > mask_max 0 ?"])
rescaled = core.zexpr.Expr([clip], ["x scale_value:x:dst"], format=vs.YUV420P16)

# Multi-clip blend across different bit depths
# (bare `range_max` is shorthand for `x:range_max`, i.e. clip 0; `y:` targets clip 1; `dst:` targets the output)
blend = core.zexpr.Expr(
    [clip8, clip16],
    ["x range_max / y y:range_max / 0.5 lerp dst:range_max *"],
    format=vs.GRAY10,
)

# 3x3 median (native u8/u16 SIMD interior fast path)
med = core.zexpr.Expr([clip], [
    "x[-1,-1] x[0,-1] x[1,-1] x[-1,0] x x[1,0] x[-1,1] x[0,1] x[1,1] sort9 drop4 swap4 drop4"
])

# Exact 32-bit integer arithmetic
u32_out = core.zexpr.Expr([clip32], ["x 0x00FF00FF bitxor 1 +"], opt=1)
```
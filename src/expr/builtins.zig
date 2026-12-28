//! Per-clip, per-frame, per-plane, and output (`dst`) built-in constants and scaling specs.
//!
//! Supported scalar built-ins (7):
//! - Format-only (5): `range_min`, `range_max`, `range_size`, `mask_max`, `neutral`
//! - `_Range`-dependent on integer targets only (2): `plane_min`, `plane_max`
//!
//! Supported scaling operators (3):
//! - `scale_delta:<in>[:<out>]` — linear span scaling (`span_out / span_in`), luma-only (matches `vstools.scale_delta`)
//! - `scale_value:<in>[:<out>]` — offset-aware affine scaling `(v - zero_in) * (span_out / span_in) + zero_out`, chroma-aware on YUV U/V
//! - `scale_mask:<in>[:<out>]`  — full-range scaling (`peak_full_out / peak_full_in`)
//!
//! Rules:
//! - Scalar targets: `<clip>:<const>` (`x`..`w`, `srcN`), `dst:<const>`, or bare `<const>` (= `x:<const>`).
//! - Integer `8..16`-bit scalar targets produce exact `i32` (`i32_val != null`, emitting `.const_i32` under `opt=1`).
//! - Float (`f16`/`f32`) scalar targets and ALL scale factors/biases always leave `i32_val = null` (f32).
//! - Integer `<out>` scale endpoints round half-to-even and clamp to `[0, (1 << out_bits) - 1]` (matching `vstools`);
//!   float `<out>` stays unrounded and unclamped f32.
//! - Unqualified fixed integer endpoints (`8`..`16`):
//!   - `scale_delta` inherits the paired clip's raw `_Range` (even when that clip is float), defaulting limited if both endpoints are fixed.
//!   - `scale_value` defaults bare `8`..`16` to limited (use `8f`..`16f` for full), matching `vstools.scale_value`.
//!   - `scale_mask` is always full range and rejects `l`/`f` suffixes.
//! - Integer targets outside `8..16`-bit (`17..32`-bit) are rejected with `error.UnsupportedIntBitDepthConstant`.

const std = @import("std");
const ast = @import("ast.zig");

pub const BuiltinTarget = union(enum) {
    clip: ast.ClipId,
    dst,

    pub fn eql(a: BuiltinTarget, b: BuiltinTarget) bool {
        return switch (a) {
            .clip => |ca| switch (b) {
                .clip => |cb| ca == cb,
                .dst => false,
            },
            .dst => b == .dst,
        };
    }

    pub fn hashInto(self: BuiltinTarget, h: *std.hash.Wyhash) void {
        switch (self) {
            .clip => |cid| {
                const tag: u8 = 0;
                h.update(std.mem.asBytes(&tag));
                h.update(std.mem.asBytes(&cid));
            },
            .dst => {
                const tag: u8 = 1;
                h.update(std.mem.asBytes(&tag));
            },
        }
    }
};

pub const BuiltinKind = enum(u8) {
    range_min,
    range_max,
    range_size,
    mask_max,
    neutral,
    plane_min,
    plane_max,
};

pub const ScaleMode = enum(u8) {
    delta,
    value,
    mask,
};

pub const RangeOverride = enum(u8) {
    inherit,
    limited,
    full,
};

pub const ScaleEndpoint = union(enum) {
    clip: ast.ClipId,
    dst,
    fixed_int: struct {
        bits: u8,
        range: RangeOverride,
    },
    fixed_float,

    pub fn eql(a: ScaleEndpoint, b: ScaleEndpoint) bool {
        if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
        return switch (a) {
            .clip => |ca| ca == b.clip,
            .dst, .fixed_float => true,
            .fixed_int => |fa| fa.bits == b.fixed_int.bits and fa.range == b.fixed_int.range,
        };
    }

    pub fn hashInto(self: ScaleEndpoint, h: *std.hash.Wyhash) void {
        const tag: u8 = @backingInt(std.meta.activeTag(self));
        h.update(std.mem.asBytes(&tag));
        switch (self) {
            .clip => |cid| h.update(std.mem.asBytes(&cid)),
            .dst, .fixed_float => {},
            .fixed_int => |fi| {
                h.update(std.mem.asBytes(&fi.bits));
                const r: u8 = @backingInt(fi.range);
                h.update(std.mem.asBytes(&r));
            },
        }
    }
};

pub const ScaleSpec = struct {
    mode: ScaleMode,
    in_ep: ScaleEndpoint,
    out_ep: ScaleEndpoint,

    pub fn eql(a: ScaleSpec, b: ScaleSpec) bool {
        return a.mode == b.mode and a.in_ep.eql(b.in_ep) and a.out_ep.eql(b.out_ep);
    }

    pub fn hashInto(self: ScaleSpec, h: *std.hash.Wyhash) void {
        const m: u8 = @backingInt(self.mode);
        h.update(std.mem.asBytes(&m));
        self.in_ep.hashInto(h);
        self.out_ep.hashInto(h);
    }
};

pub const ScaleComponent = enum(u8) {
    factor,
    bias,
    out_peak,
};

pub const ScalarSpec = struct {
    target: BuiltinTarget,
    kind: BuiltinKind,

    pub fn eql(a: ScalarSpec, b: ScalarSpec) bool {
        return a.kind == b.kind and a.target.eql(b.target);
    }

    pub fn hashInto(self: ScalarSpec, h: *std.hash.Wyhash) void {
        const k: u8 = @backingInt(self.kind);
        h.update(std.mem.asBytes(&k));
        self.target.hashInto(h);
    }
};

pub const BuiltinSpec = union(enum) {
    scalar: ScalarSpec,
    scale: struct {
        spec: ScaleSpec,
        component: ScaleComponent,
    },

    pub fn eql(a: BuiltinSpec, b: BuiltinSpec) bool {
        if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
        return switch (a) {
            .scalar => |sa| sa.eql(b.scalar),
            .scale => |sa| sa.component == b.scale.component and sa.spec.eql(b.scale.spec),
        };
    }

    pub fn hashInto(self: BuiltinSpec, h: *std.hash.Wyhash) void {
        const tag: u8 = @backingInt(std.meta.activeTag(self));
        h.update(std.mem.asBytes(&tag));
        switch (self) {
            .scalar => |sc| sc.hashInto(h),
            .scale => |s| {
                const c: u8 = @backingInt(s.component);
                h.update(std.mem.asBytes(&c));
                s.spec.hashInto(h);
            },
        }
    }

    /// Human-readable name for diagnostics (never allocates).
    pub fn formatName(self: BuiltinSpec) []const u8 {
        return switch (self) {
            .scalar => |sc| kindName(sc.kind),
            .scale => |s| scaleModeName(s.spec.mode),
        };
    }
};

pub const BuiltinVal = struct {
    f32_bits: u32,
    i32_val: ?i32,

    pub fn f32Val(self: BuiltinVal) f32 {
        return @bitCast(self.f32_bits);
    }

    /// Explicit field-by-field equality (never compare raw struct bytes because `?i32` has padding).
    pub fn eql(a: BuiltinVal, b: BuiltinVal) bool {
        return a.f32_bits == b.f32_bits and a.i32_val == b.i32_val;
    }

    /// Explicit field-by-field hash (avoids hashing undefined padding bytes in `?i32`).
    pub fn hashInto(self: BuiltinVal, h: *std.hash.Wyhash) void {
        h.update(std.mem.asBytes(&self.f32_bits));
        const has_i32: u8 = @intFromBool(self.i32_val != null);
        h.update(std.mem.asBytes(&has_i32));
        const iv: i32 = self.i32_val orelse 0;
        h.update(std.mem.asBytes(&iv));
    }
};

pub const ColorFamily = enum(u8) {
    gray = 1,
    rgb = 2,
    yuv = 3,
};

/// Format and range metadata for a single clip/plane target, decoupled from `ast.SampleFormat`
/// so `Select` and `PropExpr` can inspect any valid VapourSynth format including 17..31-bit clips.
pub const ClipMeta = struct {
    is_float: bool,
    bits_per_sample: u8,
    color_family: ColorFamily,
    plane_idx: u8,
    /// Effective range for scalar `plane_min`/`plane_max` (always `true` for float).
    is_full_range: bool,
    /// Raw `_Range` flag (`_Range` -> `_ColorRange` -> family default), without forcing float to full.
    raw_is_full_range: bool,
};

/// Context passed to `parser.parse` via `ParseOptions.builtin_ctx` for compile-time resolution.
pub const ResolveContext = struct {
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
    opt_int: bool,
};

pub const ResolveError = error{
    UnsupportedIntBitDepthConstant,
};

pub const RangeClipList = struct {
    ids: [2]ast.ClipId = .{ 0, 0 },
    len: u8 = 0,

    pub fn slice(self: *const RangeClipList) []const ast.ClipId {
        return self.ids[0..self.len];
    }

    pub fn add(self: *RangeClipList, cid: ast.ClipId) void {
        for (self.ids[0..self.len]) |existing| {
            if (existing == cid) return;
        }
        std.debug.assert(self.len < 2);
        self.ids[self.len] = cid;
        self.len += 1;
    }
};

pub const ScalePair = struct {
    factor: f32,
    bias: f32,
};

pub const ScaleAnalysis = struct {
    is_always_identity: bool,
    factor_invariant: bool,
    bias_invariant: bool,
    bias_always_zero: bool,
    /// Value resolved using the provided `src_metas`/`dst_meta` (valid whenever invariant, or for static CPU compile).
    sample_pair: ScalePair,
    /// All reachable `(factor, bias)` pairs across limited/full `_Range` states of referenced endpoints.
    states: [4]ScalePair,
    state_count: u8,
    factor_range_clips: RangeClipList,
    bias_range_clips: RangeClipList,
    /// True if toggling `dst_meta.raw_is_full_range` independently changes either factor or bias.
    depends_on_dst_range: bool,
};

pub fn matchKind(s: []const u8) ?BuiltinKind {
    const map = std.StaticStringMap(BuiltinKind).initComptime(.{
        .{ "range_min", BuiltinKind.range_min },
        .{ "range_max", BuiltinKind.range_max },
        .{ "range_size", BuiltinKind.range_size },
        .{ "mask_max", BuiltinKind.mask_max },
        .{ "neutral", BuiltinKind.neutral },
        .{ "plane_min", BuiltinKind.plane_min },
        .{ "plane_max", BuiltinKind.plane_max },
    });
    return map.get(s);
}

pub fn kindName(kind: BuiltinKind) []const u8 {
    return switch (kind) {
        .range_min => "range_min",
        .range_max => "range_max",
        .range_size => "range_size",
        .mask_max => "mask_max",
        .neutral => "neutral",
        .plane_min => "plane_min",
        .plane_max => "plane_max",
    };
}

pub fn scaleModeName(mode: ScaleMode) []const u8 {
    return switch (mode) {
        .delta => "scale_delta",
        .value => "scale_value",
        .mask => "scale_mask",
    };
}

pub fn isRangeKind(kind: BuiltinKind) bool {
    return kind == .plane_min or kind == .plane_max;
}

/// Pure host-free raw `_Range` resolver (does NOT force float clips to full):
/// 1. Exact `_Range` integer: `0` = limited (`false`), `1` = full (`true`); other values treated as missing.
/// 2. Pre-R74 legacy `_ColorRange` fallback: `1` = limited (`false`), `0` = full (`true`); other values ignored.
/// 3. Missing default: RGB = full (`true`), YUV/GRAY = limited (`false`).
pub fn resolveRawRangeFlag(
    opt_range: ?i64,
    opt_legacy_color_range: ?i64,
    color_family: ColorFamily,
) bool {
    if (opt_range) |r| {
        if (r == 0) return false;
        if (r == 1) return true;
    }
    if (opt_legacy_color_range) |cr| {
        if (cr == 1) return false;
        if (cr == 0) return true;
    }
    return color_family == .rgb;
}

/// Effective `_Range` resolver for scalar `plane_min`/`plane_max` (float formats are always full range).
pub fn resolveRangeFlag(
    opt_range: ?i64,
    opt_legacy_color_range: ?i64,
    is_float: bool,
    color_family: ColorFamily,
) bool {
    if (is_float) return true;
    return resolveRawRangeFlag(opt_range, opt_legacy_color_range, color_family);
}

/// Resolve a scalar built-in constant directly from its target's `ClipMeta`.
pub fn resolveMeta(kind: BuiltinKind, meta: ClipMeta) ResolveError!BuiltinVal {
    const is_chroma = meta.color_family == .yuv and meta.plane_idx > 0;
    if (meta.is_float) {
        const f: f32 = switch (kind) {
            .range_min, .plane_min => if (is_chroma) -0.5 else 0.0,
            .range_max, .plane_max => if (is_chroma) 0.5 else 1.0,
            .range_size, .mask_max => 1.0,
            .neutral => 0.0,
        };
        // Float targets always leave `i32_val = null` so `opt=1` emits `.const_f32` even for `0.0`/`1.0`.
        return .{ .f32_bits = @bitCast(f), .i32_val = null };
    }

    // Value-range constants support 8..16-bit integer targets only.
    if (meta.bits_per_sample < 8 or meta.bits_per_sample > 16) {
        return error.UnsupportedIntBitDepthConstant;
    }

    const b: u5 = @intCast(meta.bits_per_sample);
    const shift8: u5 = @intCast(meta.bits_per_sample - 8);
    const peak: i32 = (@as(i32, 1) << b) - 1;

    const iv: i32 = switch (kind) {
        .range_min => 0,
        .range_max => peak,
        .range_size => @as(i32, 1) << b,
        .mask_max => peak,
        .neutral => @as(i32, 1) << @intCast(meta.bits_per_sample - 1),
        .plane_min => if (meta.is_full_range) 0 else @as(i32, 16) << shift8,
        .plane_max => if (meta.is_full_range) peak else (if (is_chroma) @as(i32, 240) else @as(i32, 235)) << shift8,
    };
    const fv: f32 = @floatFromInt(iv);
    return .{ .f32_bits = @bitCast(fv), .i32_val = iv };
}

const ResolvedEndpoint = struct {
    is_float: bool,
    bits: u8,
    is_full: bool,
};

const RawOverrides = struct {
    clip_ids: [2]ast.ClipId = .{ 0, 0 },
    clip_full: [2]bool = .{ false, false },
    clip_len: u8 = 0,
    dst_override: ?bool = null,

    fn rawForClip(self: RawOverrides, cid: ast.ClipId, src_metas: []const ClipMeta) bool {
        for (0..self.clip_len) |i| {
            if (self.clip_ids[i] == cid) return self.clip_full[i];
        }
        return src_metas[cid].raw_is_full_range;
    }

    fn rawForDst(self: RawOverrides, dst_meta: ClipMeta) bool {
        return self.dst_override orelse dst_meta.raw_is_full_range;
    }
};

fn validateScaleEndpoint(ep: ScaleEndpoint, src_metas: []const ClipMeta, dst_meta: ClipMeta) ResolveError!void {
    const m: ClipMeta = switch (ep) {
        .clip => |cid| src_metas[cid],
        .dst => dst_meta,
        .fixed_int, .fixed_float => return,
    };
    if (!m.is_float and (m.bits_per_sample < 8 or m.bits_per_sample > 16)) {
        return error.UnsupportedIntBitDepthConstant;
    }
}

fn resolveScaleEndpoint(
    ep: ScaleEndpoint,
    partner: ScaleEndpoint,
    mode: ScaleMode,
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
    ov: RawOverrides,
) ResolvedEndpoint {
    return switch (ep) {
        .clip => |cid| blk: {
            const m = src_metas[cid];
            const is_full = if (mode == .mask or m.is_float) true else ov.rawForClip(cid, src_metas);
            break :blk .{ .is_float = m.is_float, .bits = m.bits_per_sample, .is_full = is_full };
        },
        .dst => blk: {
            const is_full = if (mode == .mask or dst_meta.is_float) true else ov.rawForDst(dst_meta);
            break :blk .{ .is_float = dst_meta.is_float, .bits = dst_meta.bits_per_sample, .is_full = is_full };
        },
        .fixed_float => .{ .is_float = true, .bits = 32, .is_full = true },
        .fixed_int => |fi| blk: {
            const is_full = if (mode == .mask) true else switch (fi.range) {
                .limited => false,
                .full => true,
                // Matches vstools: `scale_delta` inherits the paired clip's raw `_Range`,
                // whereas `scale_value` treats unqualified `8`..`16` as limited.
                .inherit => if (mode == .delta) switch (partner) {
                    .clip => |oc| ov.rawForClip(oc, src_metas),
                    .dst => ov.rawForDst(dst_meta),
                    .fixed_int, .fixed_float => false,
                } else false,
            };
            break :blk .{ .is_float = false, .bits = fi.bits, .is_full = is_full };
        },
    };
}

/// Returns the full-range integer peak `(1 << out_bits) - 1` when `out_ep` is an integer endpoint,
/// or `null` when `out_ep` is float (no rounding or clamping).
pub fn scaleOutPeak(out_ep: ScaleEndpoint, src_metas: []const ClipMeta, dst_meta: ClipMeta) ?f32 {
    const bits: u8 = switch (out_ep) {
        .clip => |cid| if (src_metas[cid].is_float) return null else src_metas[cid].bits_per_sample,
        .dst => if (dst_meta.is_float) return null else dst_meta.bits_per_sample,
        .fixed_int => |fi| fi.bits,
        .fixed_float => return null,
    };
    if (bits < 8 or bits > 16) return null;
    return @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);
}

fn scaleIsChroma(spec: ScaleSpec, src_metas: []const ClipMeta, dst_meta: ClipMeta) bool {
    // Only `scale_value` is chroma-aware (`scale_delta` and `scale_mask` are luma-only, matching `vstools`).
    if (spec.mode != .value) return false;
    // RGB on either endpoint (or clip 0 when both are fixed) disables chroma scaling.
    switch (spec.in_ep) {
        .clip => |c| if (src_metas[c].color_family == .rgb) return false,
        .dst => if (dst_meta.color_family == .rgb) return false,
        .fixed_int, .fixed_float => {},
    }
    switch (spec.out_ep) {
        .clip => |c| if (src_metas[c].color_family == .rgb) return false,
        .dst => if (dst_meta.color_family == .rgb) return false,
        .fixed_int, .fixed_float => {},
    }
    const ref: ClipMeta = switch (spec.out_ep) {
        .clip => |c| src_metas[c],
        .dst => dst_meta,
        .fixed_int, .fixed_float => switch (spec.in_ep) {
            .clip => |c| src_metas[c],
            .dst => dst_meta,
            .fixed_int, .fixed_float => src_metas[0],
        },
    };
    return ref.color_family == .yuv and ref.plane_idx > 0;
}

fn endpointSpanF64(ep: ResolvedEndpoint, is_chroma: bool) f64 {
    if (ep.is_float) return 1.0;
    if (ep.is_full) {
        return @floatFromInt((@as(u32, 1) << @intCast(ep.bits)) - 1);
    }
    const base: u32 = if (is_chroma) 224 else 219;
    return @floatFromInt(base << @intCast(ep.bits - 8));
}

fn endpointZeroF64(ep: ResolvedEndpoint, is_chroma: bool) f64 {
    if (ep.is_float) return 0.0;
    if (is_chroma) return @floatFromInt(@as(u32, 128) << @intCast(ep.bits - 8));
    if (!ep.is_full) return @floatFromInt(@as(u32, 16) << @intCast(ep.bits - 8));
    return 0.0;
}

fn resolveScalePairWithOverrides(
    spec: ScaleSpec,
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
    ov: RawOverrides,
) ResolveError!ScalePair {
    try validateScaleEndpoint(spec.in_ep, src_metas, dst_meta);
    try validateScaleEndpoint(spec.out_ep, src_metas, dst_meta);

    const is_chroma = scaleIsChroma(spec, src_metas, dst_meta);
    const in_r = resolveScaleEndpoint(spec.in_ep, spec.out_ep, spec.mode, src_metas, dst_meta, ov);
    const out_r = resolveScaleEndpoint(spec.out_ep, spec.in_ep, spec.mode, src_metas, dst_meta, ov);

    const span_in = endpointSpanF64(in_r, is_chroma);
    const span_out = endpointSpanF64(out_r, is_chroma);
    const scale_f64 = span_out / span_in;
    const factor: f32 = @floatCast(scale_f64);

    var bias: f32 = 0.0;
    if (spec.mode == .value) {
        const zero_in = endpointZeroF64(in_r, is_chroma);
        const zero_out = endpointZeroF64(out_r, is_chroma);
        const b: f32 = @floatCast(zero_out - zero_in * scale_f64);
        bias = if (b == 0.0) 0.0 else b;
    }
    return .{ .factor = factor, .bias = bias };
}

pub fn resolveScalePair(
    spec: ScaleSpec,
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
) ResolveError!ScalePair {
    return resolveScalePairWithOverrides(spec, src_metas, dst_meta, .{});
}

/// Exhaustively evaluate `spec` across all `2^m` (m <= 2) limited/full combinations of its
/// referenced clip/dst endpoints to determine invariance, exact identity, always-zero bias,
/// and the minimal set of `_Range`-dependent clip IDs.
pub fn analyzeScale(
    spec: ScaleSpec,
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
) ResolveError!ScaleAnalysis {
    const sample = try resolveScalePair(spec, src_metas, dst_meta);

    const one_bits: u32 = @bitCast(@as(f32, 1.0));
    if (spec.mode == .mask) {
        const f_bits: u32 = @bitCast(sample.factor);
        const b_bits: u32 = @bitCast(sample.bias);
        return .{
            .is_always_identity = (f_bits == one_bits and b_bits == 0),
            .factor_invariant = true,
            .bias_invariant = true,
            .bias_always_zero = (b_bits == 0),
            .sample_pair = sample,
            .states = .{ sample, sample, sample, sample },
            .state_count = 1,
            .factor_range_clips = .{},
            .bias_range_clips = .{},
            .depends_on_dst_range = false,
        };
    }

    // Collect distinct raw-range variables (at most 2: in_ep and out_ep).
    // In `Expr`, `dst` always shares clip 0's color family and frame properties, so both map to clip ID 0.
    var cand_ids: [2]ast.ClipId = .{ 0, 0 };
    var cand_has_dst: [2]bool = .{ false, false };
    var cand_len: u8 = 0;

    const addCand = struct {
        fn run(
            ep: ScaleEndpoint,
            ids: *[2]ast.ClipId,
            has_dst: *[2]bool,
            len: *u8,
        ) void {
            const cid: ast.ClipId = switch (ep) {
                .clip => |c| c,
                .dst => 0,
                .fixed_int, .fixed_float => return,
            };
            const is_dst = ep == .dst;
            for (0..len.*) |i| {
                if (ids[i] == cid) {
                    if (is_dst) has_dst[i] = true;
                    return;
                }
            }
            ids[len.*] = cid;
            has_dst[len.*] = is_dst;
            len.* += 1;
        }
    }.run;

    addCand(spec.in_ep, &cand_ids, &cand_has_dst, &cand_len);
    addCand(spec.out_ep, &cand_ids, &cand_has_dst, &cand_len);

    const n_states: usize = @as(usize, 1) << @intCast(cand_len);
    var pairs: [4]ScalePair = undefined;
    for (0..n_states) |mask| {
        var ov: RawOverrides = .{};
        for (0..cand_len) |bi| {
            const full = ((mask >> @intCast(bi)) & 1) != 0;
            ov.clip_ids[ov.clip_len] = cand_ids[bi];
            ov.clip_full[ov.clip_len] = full;
            ov.clip_len += 1;
            if (cand_has_dst[bi]) ov.dst_override = full;
        }
        pairs[mask] = try resolveScalePairWithOverrides(spec, src_metas, dst_meta, ov);
    }

    const f0: u32 = @bitCast(pairs[0].factor);
    const b0: u32 = @bitCast(pairs[0].bias);
    var factor_invariant = true;
    var bias_invariant = true;
    var bias_always_zero = (b0 == 0);
    var always_identity = (f0 == one_bits and b0 == 0);

    for (1..n_states) |mask| {
        const fi: u32 = @bitCast(pairs[mask].factor);
        const bi: u32 = @bitCast(pairs[mask].bias);
        if (fi != f0) factor_invariant = false;
        if (bi != b0) bias_invariant = false;
        if (bi != 0) bias_always_zero = false;
        if (fi != one_bits or bi != 0) always_identity = false;
    }

    var factor_clips: RangeClipList = .{};
    var bias_clips: RangeClipList = .{};
    for (0..cand_len) |bi| {
        const bit: usize = @as(usize, 1) << @intCast(bi);
        var affects_factor = false;
        var affects_bias = false;
        for (0..n_states) |mask| {
            if ((mask & bit) != 0) continue;
            const p_lo = pairs[mask];
            const p_hi = pairs[mask | bit];
            if (@as(u32, @bitCast(p_lo.factor)) != @as(u32, @bitCast(p_hi.factor))) affects_factor = true;
            if (@as(u32, @bitCast(p_lo.bias)) != @as(u32, @bitCast(p_hi.bias))) affects_bias = true;
        }
        if (affects_factor) {
            factor_clips.add(cand_ids[bi]);
        }
        if (affects_bias) {
            bias_clips.add(cand_ids[bi]);
        }
    }

    // Independent `dst` sensitivity check for `Select` (where `dst` is `clip_src`, not `prop_src[0]`).
    var depends_on_dst_range = false;
    if (spec.in_ep == .dst or spec.out_ep == .dst) {
        var non_dst_ids: [1]ast.ClipId = .{0};
        var non_dst_len: u8 = 0;
        switch (spec.in_ep) {
            .clip => |c| {
                non_dst_ids[0] = c;
                non_dst_len = 1;
            },
            else => {},
        }
        switch (spec.out_ep) {
            .clip => |c| if (non_dst_len == 0) {
                non_dst_ids[0] = c;
                non_dst_len = 1;
            },
            else => {},
        }
        const n_other: usize = @as(usize, 1) << @intCast(non_dst_len);
        for (0..n_other) |omask| {
            var ov0: RawOverrides = .{ .clip_len = non_dst_len, .dst_override = false };
            var ov1: RawOverrides = .{ .clip_len = non_dst_len, .dst_override = true };
            if (non_dst_len == 1) {
                const f = (omask & 1) != 0;
                ov0.clip_ids[0] = non_dst_ids[0];
                ov0.clip_full[0] = f;
                ov1.clip_ids[0] = non_dst_ids[0];
                ov1.clip_full[0] = f;
            }
            const r0 = try resolveScalePairWithOverrides(spec, src_metas, dst_meta, ov0);
            const r1 = try resolveScalePairWithOverrides(spec, src_metas, dst_meta, ov1);
            if (@as(u32, @bitCast(r0.factor)) != @as(u32, @bitCast(r1.factor)) or
                @as(u32, @bitCast(r0.bias)) != @as(u32, @bitCast(r1.bias)))
            {
                depends_on_dst_range = true;
                break;
            }
        }
    }

    return .{
        .is_always_identity = always_identity,
        .factor_invariant = factor_invariant,
        .bias_invariant = bias_invariant,
        .bias_always_zero = bias_always_zero,
        .sample_pair = sample,
        .states = pairs,
        .state_count = @intCast(n_states),
        .factor_range_clips = factor_clips,
        .bias_range_clips = bias_clips,
        .depends_on_dst_range = depends_on_dst_range,
    };
}

/// Returns the deduplicated clip IDs whose `_Range` frame property `spec` genuinely depends on.
/// For `.scale`, calls `analyzeScale` directly so invariant/identity specs (e.g. `x:x`) return empty.
pub fn rangeClipIds(
    spec: BuiltinSpec,
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
) ResolveError!RangeClipList {
    return switch (spec) {
        .scalar => |sc| blk: {
            var out: RangeClipList = .{};
            if (!isRangeKind(sc.kind)) break :blk out;
            switch (sc.target) {
                .dst => if (!dst_meta.is_float) out.add(0),
                .clip => |cid| if (!src_metas[cid].is_float) out.add(cid),
            }
            break :blk out;
        },
        .scale => |s| blk: {
            if (s.component == .out_peak) break :blk .{};
            const info = try analyzeScale(s.spec, src_metas, dst_meta);
            break :blk switch (s.component) {
                .factor => info.factor_range_clips,
                .bias => info.bias_range_clips,
                .out_peak => unreachable,
            };
        },
    };
}

/// True if `spec` depends on `dst`'s `_Range` independently (used to reject unsupported `dst` range in `Select`).
pub fn dependsOnDstRange(
    spec: BuiltinSpec,
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
) ResolveError!bool {
    return switch (spec) {
        .scalar => |sc| sc.target == .dst and isRangeKind(sc.kind),
        .scale => |s| if (s.component == .out_peak)
            false
        else
            (try analyzeScale(s.spec, src_metas, dst_meta)).depends_on_dst_range,
    };
}

pub fn resolveOne(spec: BuiltinSpec, src_metas: []const ClipMeta, dst_meta: ClipMeta) ResolveError!BuiltinVal {
    return switch (spec) {
        .scalar => |sc| blk: {
            const meta = switch (sc.target) {
                .clip => |cid| src_metas[cid],
                .dst => dst_meta,
            };
            break :blk resolveMeta(sc.kind, meta);
        },
        .scale => |s| blk: {
            if (s.component == .out_peak) {
                try validateScaleEndpoint(s.spec.out_ep, src_metas, dst_meta);
                const val: f32 = scaleOutPeak(s.spec.out_ep, src_metas, dst_meta) orelse 0.0;
                break :blk .{ .f32_bits = @bitCast(val), .i32_val = null };
            }
            const pair = try resolveScalePair(s.spec, src_metas, dst_meta);
            const val = switch (s.component) {
                .factor => pair.factor,
                .bias => pair.bias,
                .out_peak => unreachable,
            };
            // Scale factors and biases are always f32 (`i32_val = null`), even under `opt=1`.
            break :blk .{ .f32_bits = @bitCast(val), .i32_val = null };
        },
    };
}

pub fn resolveAll(
    specs: []const BuiltinSpec,
    src_metas: []const ClipMeta,
    dst_meta: ClipMeta,
    out: []BuiltinVal,
) ResolveError!void {
    std.debug.assert(specs.len == out.len);
    for (specs, 0..) |spec, i| {
        out[i] = try resolveOne(spec, src_metas, dst_meta);
    }
}

test "resolveRangeFlag and resolveRawRangeFlag handle _Range, invalid values, legacy _ColorRange, float, and defaults" {
    // Float is always full in resolveRangeFlag, but raw preserves _Range.
    try std.testing.expect(resolveRangeFlag(0, 1, true, .yuv));
    try std.testing.expect(resolveRangeFlag(null, null, true, .gray));
    try std.testing.expect(!resolveRawRangeFlag(0, 1, .yuv));
    try std.testing.expect(!resolveRawRangeFlag(null, null, .gray));
    try std.testing.expect(resolveRawRangeFlag(null, null, .rgb));
    try std.testing.expect(resolveRawRangeFlag(1, 1, .yuv));

    // Exact _Range = 0 (limited) / 1 (full) wins over _ColorRange and family default.
    try std.testing.expect(!resolveRangeFlag(0, null, false, .rgb));
    try std.testing.expect(!resolveRangeFlag(0, 0, false, .rgb));
    try std.testing.expect(resolveRangeFlag(1, null, false, .yuv));
    try std.testing.expect(resolveRangeFlag(1, 1, false, .gray));

    // Invalid _Range values (-1, 2) fall back to _ColorRange / family default.
    try std.testing.expect(resolveRangeFlag(-1, null, false, .rgb));
    try std.testing.expect(!resolveRangeFlag(2, null, false, .yuv));
    try std.testing.expect(resolveRangeFlag(2, 0, false, .yuv));
    try std.testing.expect(!resolveRangeFlag(-1, 1, false, .rgb));

    // Legacy _ColorRange fallback (pre-R74): 1 = limited, 0 = full; invalid ignored.
    try std.testing.expect(!resolveRangeFlag(null, 1, false, .rgb));
    try std.testing.expect(resolveRangeFlag(null, 0, false, .yuv));
    try std.testing.expect(!resolveRangeFlag(null, 99, false, .yuv));
    try std.testing.expect(resolveRangeFlag(null, -2, false, .rgb));
}

test "resolveMeta matches vsexprtools ExprToken across integer, float, luma/chroma, limited/full" {
    const y8_lim: ClipMeta = .{ .is_float = false, .bits_per_sample = 8, .color_family = .yuv, .plane_idx = 0, .is_full_range = false, .raw_is_full_range = false };
    const uv8_lim: ClipMeta = .{ .is_float = false, .bits_per_sample = 8, .color_family = .yuv, .plane_idx = 1, .is_full_range = false, .raw_is_full_range = false };
    try std.testing.expectEqual(@as(?i32, 0), (try resolveMeta(.range_min, y8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 255), (try resolveMeta(.range_max, y8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 256), (try resolveMeta(.range_size, y8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 255), (try resolveMeta(.mask_max, y8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 128), (try resolveMeta(.neutral, y8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 16), (try resolveMeta(.plane_min, y8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 235), (try resolveMeta(.plane_max, y8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 16), (try resolveMeta(.plane_min, uv8_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 240), (try resolveMeta(.plane_max, uv8_lim)).i32_val);

    const y10_lim: ClipMeta = .{ .is_float = false, .bits_per_sample = 10, .color_family = .yuv, .plane_idx = 0, .is_full_range = false, .raw_is_full_range = false };
    const uv16_lim: ClipMeta = .{ .is_float = false, .bits_per_sample = 16, .color_family = .yuv, .plane_idx = 2, .is_full_range = false, .raw_is_full_range = false };
    const y16_full: ClipMeta = .{ .is_float = false, .bits_per_sample = 16, .color_family = .yuv, .plane_idx = 0, .is_full_range = true, .raw_is_full_range = true };
    try std.testing.expectEqual(@as(?i32, 64), (try resolveMeta(.plane_min, y10_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 940), (try resolveMeta(.plane_max, y10_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 512), (try resolveMeta(.neutral, y10_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 1024), (try resolveMeta(.range_size, y10_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 4096), (try resolveMeta(.plane_min, uv16_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 61440), (try resolveMeta(.plane_max, uv16_lim)).i32_val);
    try std.testing.expectEqual(@as(?i32, 0), (try resolveMeta(.plane_min, y16_full)).i32_val);
    try std.testing.expectEqual(@as(?i32, 65535), (try resolveMeta(.plane_max, y16_full)).i32_val);

    const fy: ClipMeta = .{ .is_float = true, .bits_per_sample = 32, .color_family = .yuv, .plane_idx = 0, .is_full_range = true, .raw_is_full_range = false };
    const fuv: ClipMeta = .{ .is_float = true, .bits_per_sample = 16, .color_family = .yuv, .plane_idx = 1, .is_full_range = true, .raw_is_full_range = false };
    const frgb: ClipMeta = .{ .is_float = true, .bits_per_sample = 32, .color_family = .rgb, .plane_idx = 1, .is_full_range = true, .raw_is_full_range = true };
    for ([_]BuiltinKind{ .range_min, .range_max, .range_size, .mask_max, .neutral, .plane_min, .plane_max }) |k| {
        try std.testing.expectEqual(@as(?i32, null), (try resolveMeta(k, fy)).i32_val);
        try std.testing.expectEqual(@as(?i32, null), (try resolveMeta(k, fuv)).i32_val);
        try std.testing.expectEqual(@as(?i32, null), (try resolveMeta(k, frgb)).i32_val);
    }
    try std.testing.expectEqual(@as(f32, 0.0), (try resolveMeta(.range_min, fy)).f32Val());
    try std.testing.expectEqual(@as(f32, 1.0), (try resolveMeta(.range_max, fy)).f32Val());
    try std.testing.expectEqual(@as(f32, -0.5), (try resolveMeta(.range_min, fuv)).f32Val());
    try std.testing.expectEqual(@as(f32, 0.5), (try resolveMeta(.range_max, fuv)).f32Val());
    try std.testing.expectEqual(@as(f32, 0.0), (try resolveMeta(.range_min, frgb)).f32Val());
    try std.testing.expectEqual(@as(f32, 1.0), (try resolveMeta(.range_max, frgb)).f32Val());

    const u24_meta: ClipMeta = .{ .is_float = false, .bits_per_sample = 24, .color_family = .gray, .plane_idx = 0, .is_full_range = false, .raw_is_full_range = false };
    const u32_meta: ClipMeta = .{ .is_float = false, .bits_per_sample = 32, .color_family = .gray, .plane_idx = 0, .is_full_range = false, .raw_is_full_range = false };
    for ([_]BuiltinKind{ .range_min, .range_max, .range_size, .mask_max, .neutral, .plane_min, .plane_max }) |k| {
        try std.testing.expectError(error.UnsupportedIntBitDepthConstant, resolveMeta(k, u24_meta));
        try std.testing.expectError(error.UnsupportedIntBitDepthConstant, resolveMeta(k, u32_meta));
    }
}

test "scale resolution, raw float _Range inheritance, chroma bias, identity, and rangeClipIds" {
    const y16_lim: ClipMeta = .{ .is_float = false, .bits_per_sample = 16, .color_family = .yuv, .plane_idx = 0, .is_full_range = false, .raw_is_full_range = false };
    const y16_full: ClipMeta = .{ .is_float = false, .bits_per_sample = 16, .color_family = .yuv, .plane_idx = 0, .is_full_range = true, .raw_is_full_range = true };
    const uv16_lim: ClipMeta = .{ .is_float = false, .bits_per_sample = 16, .color_family = .yuv, .plane_idx = 1, .is_full_range = false, .raw_is_full_range = false };
    const uv16_full: ClipMeta = .{ .is_float = false, .bits_per_sample = 16, .color_family = .yuv, .plane_idx = 1, .is_full_range = true, .raw_is_full_range = true };
    const fy_lim: ClipMeta = .{ .is_float = true, .bits_per_sample = 32, .color_family = .yuv, .plane_idx = 0, .is_full_range = true, .raw_is_full_range = false };
    const fy_full: ClipMeta = .{ .is_float = true, .bits_per_sample = 32, .color_family = .yuv, .plane_idx = 0, .is_full_range = true, .raw_is_full_range = true };
    const fuv_lim: ClipMeta = .{ .is_float = true, .bits_per_sample = 32, .color_family = .yuv, .plane_idx = 1, .is_full_range = true, .raw_is_full_range = false };

    // 1. scale_delta:8 on 16-bit limited vs full -> 256 vs 257
    const sd8: ScaleSpec = .{ .mode = .delta, .in_ep = .{ .fixed_int = .{ .bits = 8, .range = .inherit } }, .out_ep = .{ .clip = 0 } };
    try std.testing.expectEqual(@as(f32, 256.0), (try resolveScalePair(sd8, &.{y16_lim}, y16_lim)).factor);
    try std.testing.expectEqual(@as(f32, 257.0), (try resolveScalePair(sd8, &.{y16_full}, y16_full)).factor);

    // 2. Float clips carrying raw _Range=0 vs 1 -> scale_delta is luma-only (1/219 on Y and U/V, 1/255 full);
    //    scale_value is chroma-aware on U/V (1/224, bias -128/224).
    try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 219.0)), (try resolveScalePair(sd8, &.{fy_lim}, fy_lim)).factor);
    try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 255.0)), (try resolveScalePair(sd8, &.{fy_full}, fy_full)).factor);
    try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 219.0)), (try resolveScalePair(sd8, &.{fuv_lim}, fuv_lim)).factor);
    const sv8_check: ScaleSpec = .{ .mode = .value, .in_ep = .{ .fixed_int = .{ .bits = 8, .range = .inherit } }, .out_ep = .{ .clip = 0 } };
    const p_fuv_sv = try resolveScalePair(sv8_check, &.{fuv_lim}, fuv_lim);
    try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 224.0)), p_fuv_sv.factor);
    try std.testing.expectEqual(@as(f32, @floatCast(-128.0 / 224.0)), p_fuv_sv.bias);
    // Float clip is reported as range-dependent for scale_delta:8!
    const rc_fy = try rangeClipIds(.{ .scale = .{ .spec = sd8, .component = .factor } }, &.{fy_lim}, fy_lim);
    try std.testing.expectEqual(@as(u8, 1), rc_fy.len);
    try std.testing.expectEqual(@as(ast.ClipId, 0), rc_fy.ids[0]);

    // 3. scale_value:8 treats bare `8` as limited (matching vstools), so on 16-bit full luma it maps 16..235 -> 0..65535
    //    (bias != 0 on full), and on 16-bit chroma limited bias=0 vs full bias=32768 - 128*(65535/224).
    //    Explicit `8f` inherits nothing (full -> full) and has chroma bias = -128 on full!
    const sv8: ScaleSpec = .{ .mode = .value, .in_ep = .{ .fixed_int = .{ .bits = 8, .range = .inherit } }, .out_ep = .{ .clip = 0 } };
    const p_uv_lim = try resolveScalePair(sv8, &.{uv16_lim}, uv16_lim);
    const p_uv_full = try resolveScalePair(sv8, &.{uv16_full}, uv16_full);
    try std.testing.expectEqual(@as(f32, 256.0), p_uv_lim.factor);
    try std.testing.expectEqual(@as(f32, 0.0), p_uv_lim.bias);
    try std.testing.expectEqual(@as(f32, @floatCast(65535.0 / 224.0)), p_uv_full.factor);
    try std.testing.expectEqual(@as(f32, @floatCast(32768.0 - 128.0 * (65535.0 / 224.0))), p_uv_full.bias);
    const a_uv = try analyzeScale(sv8, &.{uv16_lim}, uv16_lim);
    try std.testing.expect(!a_uv.bias_always_zero);
    try std.testing.expect(!a_uv.bias_invariant);
    try std.testing.expectEqual(@as(u8, 1), a_uv.bias_range_clips.len);

    // Explicit `scale_value:8f` on 16-bit chroma has bias = -128 on full!
    const sv8f: ScaleSpec = .{ .mode = .value, .in_ep = .{ .fixed_int = .{ .bits = 8, .range = .full } }, .out_ep = .{ .clip = 0 } };
    const p_uv_8f_full = try resolveScalePair(sv8f, &.{uv16_full}, uv16_full);
    try std.testing.expectEqual(@as(f32, 257.0), p_uv_8f_full.factor);
    try std.testing.expectEqual(@as(f32, -128.0), p_uv_8f_full.bias);

    // On luma, `scale_value:8` has bias=0 (limited) vs bias=-16*(65535/219) (full), so bias is NOT always zero.
    const a_y = try analyzeScale(sv8, &.{y16_lim}, y16_lim);
    try std.testing.expect(!a_y.bias_always_zero);
    try std.testing.expectEqual(@as(u8, 1), a_y.bias_range_clips.len);

    // 4. x:x and same-format x:dst are always identity with zero range deps.
    const sv_xx: ScaleSpec = .{ .mode = .value, .in_ep = .{ .clip = 0 }, .out_ep = .{ .clip = 0 } };
    const a_xx = try analyzeScale(sv_xx, &.{y16_lim}, y16_lim);
    try std.testing.expect(a_xx.is_always_identity);
    try std.testing.expectEqual(@as(u8, 0), a_xx.factor_range_clips.len);
    const rc_xx = try rangeClipIds(.{ .scale = .{ .spec = sv_xx, .component = .factor } }, &.{y16_lim}, y16_lim);
    try std.testing.expectEqual(@as(u8, 0), rc_xx.len);

    const sv_xdst: ScaleSpec = .{ .mode = .value, .in_ep = .{ .clip = 0 }, .out_ep = .dst };
    const a_xdst = try analyzeScale(sv_xdst, &.{y16_lim}, y16_lim);
    try std.testing.expect(a_xdst.is_always_identity);
    try std.testing.expectEqual(@as(u8, 0), a_xdst.factor_range_clips.len);

    // 5. resolveOne for scale always returns i32_val == null even when factor is exact integer 256.0.
    const bv = try resolveOne(.{ .scale = .{ .spec = sd8, .component = .factor } }, &.{y16_lim}, y16_lim);
    try std.testing.expectEqual(@as(?i32, null), bv.i32_val);
    try std.testing.expectEqual(@as(f32, 256.0), bv.f32Val());
}

test "BuiltinVal field-by-field hash and equality distinguish i32_val presence" {
    const as_int: BuiltinVal = .{ .f32_bits = @bitCast(@as(f32, 1.0)), .i32_val = 1 };
    const as_flt: BuiltinVal = .{ .f32_bits = @bitCast(@as(f32, 1.0)), .i32_val = null };
    try std.testing.expect(!as_int.eql(as_flt));
    var h1 = std.hash.Wyhash.init(0);
    var h2 = std.hash.Wyhash.init(0);
    as_int.hashInto(&h1);
    as_flt.hashInto(&h2);
    try std.testing.expect(h1.final() != h2.final());
}

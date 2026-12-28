//! Iterative flat-DAG analysis: clip/coord/prop/spatial usage, compile-time reach,
//! LUT eligibility, `opt=1` value typing (Y15), use counts, and `i16` range analysis (Y1).

const std = @import("std");
const ast = @import("ast.zig");
const interp = @import("interp.zig");

pub const LutKind = enum(u8) {
    none,
    lut1d_u8,
    lut1d_u16,
    lut2d_u8,
};

pub const ValueType = enum(u8) {
    f32,
    i32,
};

pub const U8Plan = struct {
    eligible: bool = false,
};

pub const U16Plan = struct {
    eligible: bool = false,
};

pub const FinalScaleOp = enum {
    none,
    mul,
    div,
};

pub const Int16Plan = struct {
    eligible: bool = false,
    /// Optional final right shift `k` when the root is `expr / 2^k` (`0` = no shift).
    final_div_shift: u5 = 0,
    /// Optional final float32 multiply/divide applied after widening the `i16` subtree result
    /// to `f32` (used for spatial / multi-clip linear convolutions like `box3x3` `... 9 /`).
    final_scale_op: FinalScaleOp = .none,
    final_scale_c: f32 = 1.0,
    /// Subtree root evaluated in `i16` before applying `final_div_shift` or `final_scale_op`
    /// (equals `prog.root` when neither is set).
    eval_root: ast.NodeIdx = ast.invalid_node,
};

pub const Int32Plan = struct {
    eligible: bool = false,
    /// Optional final right shift `k` when the root is `expr / 2^k` (`0` = no shift).
    final_div_shift: u5 = 0,
    /// Optional final float32 multiply/divide applied after converting the exact `i32` subtree
    /// result to `f32` (used for `u9..u16` spatial / multi-clip linear convolutions like `box3x3`).
    final_scale_op: FinalScaleOp = .none,
    final_scale_c: f32 = 1.0,
    /// Subtree root evaluated in exact `i32` (within `[-2^24, +2^24]`) before applying
    /// `final_div_shift` or `final_scale_op`.
    eval_root: ast.NodeIdx = ast.invalid_node,
};

pub const Analysis = struct {
    used_clips: std.ArrayList(ast.ClipId) = .empty,
    use_counts: std.ArrayList(u32) = .empty,
    value_types: std.ArrayList(ValueType) = .empty,
    uses_x: bool = false,
    uses_y: bool = false,
    uses_n: bool = false,
    uses_width: bool = false,
    uses_height: bool = false,
    uses_props: bool = false,
    uses_rel_access: bool = false,
    uses_abs_access: bool = false,
    uses_f16: bool = false,
    /// Compile-time clamped horizontal/vertical spatial reach (pixels).
    max_left: i32 = 0,
    max_right: i32 = 0,
    max_up: i32 = 0,
    max_down: i32 = 0,
    live_node_count: u32 = 0,
    expr_cost: u32 = 0,
    lut_kind: LutKind = .none,
    lut_clips: [2]ast.ClipId = .{ 0, 0 },
    /// Pure-point LUT fallback used if JIT fails with `ExecMemDenied` (M1), avoiding per-pixel scalar interpreter.
    fallback_lut_kind: LutKind = .none,
    fallback_lut_clips: [2]ast.ClipId = .{ 0, 0 },
    u8_plan: U8Plan = .{},
    u16_plan: U16Plan = .{},
    int16_plan: Int16Plan = .{},
    int32_plan: Int32Plan = .{},

    pub fn deinit(self: *Analysis, allocator: std.mem.Allocator) void {
        self.used_clips.deinit(allocator);
        self.use_counts.deinit(allocator);
        self.value_types.deinit(allocator);
        self.* = .{};
    }
};

fn addUsedClip(allocator: std.mem.Allocator, list: *std.ArrayList(ast.ClipId), clip: ast.ClipId) std.mem.Allocator.Error!void {
    for (list.items) |c| {
        if (c == clip) return;
    }
    try list.append(allocator, clip);
}

pub const TargetHints = struct {
    has_fast_u8_lut: bool = false,
    f32_lanes: u32 = 8,
};

pub fn analyze(
    allocator: std.mem.Allocator,
    prog: *const ast.Program,
    src_fmts: []const ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
    plane_width: i32,
    plane_height: i32,
    hints: TargetHints,
) std.mem.Allocator.Error!Analysis {
    var res: Analysis = .{};
    errdefer res.deinit(allocator);

    const n_nodes = prog.nodes.items.len;
    try res.use_counts.resize(allocator, n_nodes);
    @memset(res.use_counts.items, 0);
    try res.value_types.resize(allocator, n_nodes);

    if (dst_fmt.is_float and dst_fmt.bits_per_sample == 16) {
        res.uses_f16 = true;
    }

    // Mark live nodes iteratively from root so dead nodes do not disqualify LUT/i16/F16.
    const live = try allocator.alloc(bool, n_nodes);
    defer allocator.free(live);
    @memset(live, false);

    if (prog.root < n_nodes) {
        live[prog.root] = true;
        var i: usize = n_nodes;
        while (i > 0) {
            i -= 1;
            if (!live[i]) continue;
            switch (prog.nodes.items[i]) {
                .load_abs => |la| {
                    live[la.x] = true;
                    live[la.y] = true;
                    res.use_counts.items[la.x] += 1;
                    res.use_counts.items[la.y] += 1;
                },
                .unary => |u| {
                    live[u.a] = true;
                    res.use_counts.items[u.a] += 1;
                },
                .binary => |b| {
                    live[b.a] = true;
                    live[b.b] = true;
                    res.use_counts.items[b.a] += 1;
                    res.use_counts.items[b.b] += 1;
                },
                .ternary => |t| {
                    live[t.a] = true;
                    live[t.b] = true;
                    live[t.c] = true;
                    res.use_counts.items[t.a] += 1;
                    res.use_counts.items[t.b] += 1;
                    res.use_counts.items[t.c] += 1;
                },
                .arg_extrema => |ae| {
                    for (prog.extra_args.items[ae.args_start..][0..ae.count]) |arg| {
                        live[arg] = true;
                        res.use_counts.items[arg] += 1;
                    }
                },
                .arg_sort_elem => |as| {
                    const spec = prog.arg_sorts.items[as.sort_id];
                    for (prog.extra_args.items[spec.args_start..][0..spec.count]) |arg| {
                        live[arg] = true;
                        res.use_counts.items[arg] += 1;
                    }
                },
                else => {},
            }
        }
    }

    // Forward pass over live nodes: collect usage, reach, and `opt=1` value types (Y15).
    for (prog.nodes.items, 0..) |node, idx| {
        if (!live[idx]) {
            res.value_types.items[idx] = .f32;
            continue;
        }
        switch (node) {
            .const_f32 => res.value_types.items[idx] = .f32,
            .const_i32 => res.value_types.items[idx] = if (prog.opt_int) .i32 else .f32,
            .load_clip => |clip| {
                try addUsedClip(allocator, &res.used_clips, clip);
                const fmt = src_fmts[clip];
                if (fmt.is_float and fmt.bits_per_sample == 16) res.uses_f16 = true;
                res.value_types.items[idx] = if (prog.opt_int and !fmt.is_float) .i32 else .f32;
            },
            .load_rel => |rel| {
                res.uses_rel_access = true;
                try addUsedClip(allocator, &res.used_clips, rel.clip);
                const fmt = src_fmts[rel.clip];
                if (fmt.is_float and fmt.bits_per_sample == 16) res.uses_f16 = true;
                res.value_types.items[idx] = if (prog.opt_int and !fmt.is_float) .i32 else .f32;

                // V1: clamp relative offsets to [-W, W] / [-H, H] in both clamp and mirror modes.
                const eff_dx = interp.clampRelOffset(rel.dx, plane_width);
                const eff_dy = interp.clampRelOffset(rel.dy, plane_height);
                if (eff_dx < 0) res.max_left = @max(res.max_left, -eff_dx);
                if (eff_dx > 0) res.max_right = @max(res.max_right, eff_dx);
                if (eff_dy < 0) res.max_up = @max(res.max_up, -eff_dy);
                if (eff_dy > 0) res.max_down = @max(res.max_down, eff_dy);
            },
            .load_abs => |la| {
                res.uses_abs_access = true;
                try addUsedClip(allocator, &res.used_clips, la.clip);
                const fmt = src_fmts[la.clip];
                if (fmt.is_float and fmt.bits_per_sample == 16) res.uses_f16 = true;
                res.value_types.items[idx] = if (prog.opt_int and !fmt.is_float) .i32 else .f32;
            },
            .load_prop => {
                res.uses_props = true;
                res.value_types.items[idx] = .f32;
            },
            .load_builtin => |lb| {
                res.uses_props = true;
                res.value_types.items[idx] = if (prog.opt_int and lb.is_i32) .i32 else .f32;
            },
            .coord_x => {
                res.uses_x = true;
                res.value_types.items[idx] = if (prog.opt_int) .i32 else .f32;
            },
            .coord_y => {
                res.uses_y = true;
                res.value_types.items[idx] = if (prog.opt_int) .i32 else .f32;
            },
            .frame_n => {
                res.uses_n = true;
                res.value_types.items[idx] = if (prog.opt_int) .i32 else .f32;
            },
            .plane_width => {
                res.uses_width = true;
                res.value_types.items[idx] = if (prog.opt_int) .i32 else .f32;
            },
            .plane_height => {
                res.uses_height = true;
                res.value_types.items[idx] = if (prog.opt_int) .i32 else .f32;
            },
            .unary => |u| {
                const ta = res.value_types.items[u.a];
                // V7: under `opt=1`, `not`, `bitnot`, and `to_i32` always yield `i32` even for float operands.
                const always_i32 = prog.opt_int and switch (u.op) {
                    .not, .bitnot, .to_i32 => true,
                    else => false,
                };
                const stays_i32 = prog.opt_int and ta == .i32 and switch (u.op) {
                    .neg, .abs, .sgn => true,
                    else => false,
                };
                res.value_types.items[idx] = if (always_i32 or stays_i32) .i32 else .f32;
            },
            .binary => |b| {
                const ta = res.value_types.items[b.a];
                const tb = res.value_types.items[b.b];
                // V7: under `opt=1`, comparisons, logic, and bitwise ops always yield `i32`.
                const always_i32 = prog.opt_int and switch (b.op) {
                    .lt, .le, .gt, .ge, .eq, .and_op, .or_op, .xor_op, .bitand, .bitor, .bitxor => true,
                    else => false,
                };
                const stays_i32 = prog.opt_int and ta == .i32 and tb == .i32 and switch (b.op) {
                    .add, .sub, .mul, .min, .max => true,
                    else => false,
                };
                res.value_types.items[idx] = if (always_i32 or stays_i32) .i32 else .f32;
            },
            .ternary => |t| {
                const tb = res.value_types.items[t.b];
                const tc = res.value_types.items[t.c];
                const stays_i32 = prog.opt_int and t.op == .select and tb == .i32 and tc == .i32;
                res.value_types.items[idx] = if (stays_i32) .i32 else .f32;
            },
            .arg_extrema, .arg_sort_elem => res.value_types.items[idx] = .f32,
        }
    }

    // Count live nodes and estimate SIMD compute cost for LUT vs SIMD cost-gating.
    var live_nodes: u32 = 0;
    var cost: u32 = 0;
    for (prog.nodes.items, 0..) |node, idx| {
        if (!live[idx]) continue;
        live_nodes += 1;
        cost += switch (node) {
            .unary => |u| switch (u.op) {
                .sin, .cos, .tan, .atan, .asin, .acos => @as(u32, 24),
                .exp, .log => 18,
                .exp2, .log2 => 16,
                .sqrt => 5,
                .rsqrt => 4,
                .to_f32, .to_i32 => 0,
                else => 1,
            },
            .binary => |b| switch (b.op) {
                .pow, .atan2 => @as(u32, 32),
                .div, .mod => 6,
                .copysign => 2,
                else => 1,
            },
            .ternary => 2,
            else => 0,
        };
    }
    res.live_node_count = live_nodes;
    res.expr_cost = cost;

    // Native u8 interior fast-path eligibility (16/32/64 px/iter, zero unpack/pack).
    res.u8_plan = try analyzeU8(allocator, prog, live, src_fmts, dst_fmt, &res);

    // Native u16 interior fast-path eligibility (8/16/32 px/iter, zero unpack/pack).
    res.u16_plan = try analyzeU16(allocator, prog, live, src_fmts, dst_fmt, &res);

    // i16 interior fast-path eligibility (Y1): all referenced clips + dst are u8,
    // interval arithmetic proves every intermediate fits in i16, and optional final `/ 2^k`
    // satisfies `fits_i16(hi + 2^(k-1))`.
    res.int16_plan = try analyzeInt16(allocator, prog, src_fmts, dst_fmt, &res);

    // Exact i32 interior fast-path eligibility for u9..u16 clips: every intermediate fits in
    // exact f32 integer range `[-2^24, +2^24]`, eliminating per-tap `vcvtdq2ps` and store `vcvtps2dq`.
    res.int32_plan = try analyzeInt32(allocator, prog, src_fmts, dst_fmt, &res);

    // Cost-gated LUT eligibility (B4): pure point expression on 1 integer clip (u8 or u16) or 2 u8 clips.
    // Avoid sending trivial expressions to L2-hitting 64KB/128KB LUTs or scalar non-u8 LUTs when SIMD is faster.
    const is_pure_point = !res.uses_x and !res.uses_y and !res.uses_n and
        !res.uses_width and !res.uses_height and !res.uses_props and
        !res.uses_rel_access and !res.uses_abs_access;

    if (is_pure_point) {
        const is_narrow_simd = hints.f32_lanes > 0 and hints.f32_lanes <= 4;
        const scalar_lut_min_cost: u32 = if (is_narrow_simd) 16 else 24;
        if (res.used_clips.items.len == 1) {
            const c0 = res.used_clips.items[0];
            const fmt0 = src_fmts[c0];
            if (!fmt0.is_float) {
                if (fmt0.bits_per_sample <= 8) {
                    res.fallback_lut_clips[0] = c0;
                    res.fallback_lut_kind = .lut1d_u8;

                    // 256-byte 1D u8->u8 LUT uses AVX2 vpshufb / AVX-512 VBMI vpermb / NEON tbl when
                    // `has_fast_u8_lut` is true; otherwise (non-u8 dst, or CPU lacking SIMD u8 LUT such
                    // as AVX-512 without VBMI or SSE2-only) it uses a packed or scalar LUT.
                    // Always evaluate u8/i16 fast-path skips in both branches (M1) so cheap u8/i16 plans
                    // never regress onto the scalar table!
                    const has_simd_u8_lut = hints.has_fast_u8_lut and !dst_fmt.is_float and dst_fmt.bits_per_sample == 8;
                    const u8_limit: u32 = if (has_simd_u8_lut) 12 else 24;
                    const i16_limit: u32 = if (has_simd_u8_lut) 10 else 24;
                    const skip_for_u8 = res.u8_plan.eligible and cost <= u8_limit;
                    const skip_for_i16 = res.int16_plan.eligible and cost <= i16_limit;
                    // Packed non-u8 LUTs (512B u8->u16, 1KB u8->f32) win at cost >= 16 on 4-lane CPUs
                    // and at cost >= 24 on 8/16-lane AVX2/AVX-512 (V13, K3).
                    const skip_scalar_lut = !has_simd_u8_lut and cost < scalar_lut_min_cost;
                    if (!skip_for_u8 and !skip_for_i16 and !skip_scalar_lut) {
                        res.lut_clips[0] = c0;
                        res.lut_kind = .lut1d_u8;
                    }
                } else if (fmt0.bits_per_sample <= 16) {
                    res.fallback_lut_clips[0] = c0;
                    res.fallback_lut_kind = .lut1d_u16;
                    // 128 KB 1D u16 LUT (64 KB for u8 dst): 8/16-lane AVX2/AVX-512 f32 SIMD beats it for
                    // exp/log/prefilter/sqrt/div/poly8 (cost < 24), while 4-lane CPUs (NEON / SSE2) run
                    // f32 SIMD at half width so our 8x u64-packed LUT wins from cost >= 16.
                    if (cost >= scalar_lut_min_cost) {
                        res.lut_clips[0] = c0;
                        res.lut_kind = .lut1d_u16;
                    }
                }
            } else if (fmt0.bits_per_sample == 16) {
                // 16-bit half-float (`f16`) has 65,536 raw bit patterns: 128 KB (`f16`/`u16` dst) or
                // 64 KB (`u8` dst) fits in Apple Silicon's 128 KB L1D and reuses `lut1d_u16`.
                res.fallback_lut_clips[0] = c0;
                res.fallback_lut_kind = .lut1d_u16;
                if (cost >= scalar_lut_min_cost) {
                    res.lut_clips[0] = c0;
                    res.lut_kind = .lut1d_u16;
                }
            }
        } else if (res.used_clips.items.len == 2) {
            const c0 = res.used_clips.items[0];
            const c1 = res.used_clips.items[1];
            if (!src_fmts[c0].is_float and src_fmts[c0].bits_per_sample <= 8 and
                !src_fmts[c1].is_float and src_fmts[c1].bits_per_sample <= 8)
            {
                res.fallback_lut_clips = .{ c0, c1 };
                res.fallback_lut_kind = .lut2d_u8;
                // 64 KB 2D u8x8 LUT (128 KB for u16 dst): wins from cost >= 16 on 4-lane CPUs
                // (2.2x-5.8x on exp/finesharp/pow) and from cost >= 24 on 8/16-lane AVX2/AVX-512.
                if (!res.u8_plan.eligible and !res.int16_plan.eligible and cost >= scalar_lut_min_cost) {
                    res.lut_clips = .{ c0, c1 };
                    res.lut_kind = .lut2d_u8;
                }
            }
        }
    }

    return res;
}

fn analyzeU8(
    allocator: std.mem.Allocator,
    prog: *const ast.Program,
    live: []const bool,
    src_fmts: []const ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
    info: *const Analysis,
) std.mem.Allocator.Error!U8Plan {
    if (dst_fmt.is_float or dst_fmt.bits_per_sample != 8) return .{};
    if (info.uses_x or info.uses_y or info.uses_n or info.uses_width or info.uses_height or info.uses_props or info.uses_abs_access) {
        return .{};
    }
    for (info.used_clips.items) |clip| {
        const fmt = src_fmts[clip];
        if (fmt.is_float or fmt.bits_per_sample != 8) return .{};
    }
    if (prog.root >= prog.nodes.items.len) return .{};

    // Track `abs(a - b)` patterns and saturating `sub` (root or inside `max(sub, C>=0)`) /
    // saturating `add` (root or inside `min(add, C<=255)`) so `vpaddusb`/`vpsubusb` are bit-exact.
    const sub_used_only_by_abs = try allocator.alloc(bool, prog.nodes.items.len);
    defer allocator.free(sub_used_only_by_abs);
    @memset(sub_used_only_by_abs, false);

    const sat_ok = try allocator.alloc(bool, prog.nodes.items.len);
    defer allocator.free(sat_ok);
    @memset(sat_ok, false);
    if (prog.nodes.items[prog.root] == .binary and
        (prog.nodes.items[prog.root].binary.op == .add or prog.nodes.items[prog.root].binary.op == .sub))
    {
        sat_ok[prog.root] = true;
    }

    for (prog.nodes.items, 0..) |node, idx| {
        if (!live[idx]) continue;
        if (node == .unary and node.unary.op == .abs) {
            const child = prog.nodes.items[node.unary.a];
            if (child == .binary and child.binary.op == .sub and info.use_counts.items[node.unary.a] == 1) {
                sub_used_only_by_abs[node.unary.a] = true;
            }
        } else if (node == .binary) {
            const bin = node.binary;
            if (bin.op == .max) {
                // `max(a - b, other)` with exact `other >= 0` -> `max(subs_u8(a, b), other)` is exact.
                // Mark at most one child per `max` so the other child is verified >= 0 in exact arithmetic.
                for ([_][2]ast.NodeIdx{ .{ bin.a, bin.b }, .{ bin.b, bin.a } }) |pair| {
                    const sub_i = pair[0];
                    const other_i = pair[1];
                    if (prog.nodes.items[sub_i] == .binary and prog.nodes.items[sub_i].binary.op == .sub and
                        info.use_counts.items[sub_i] == 1 and !sat_ok[other_i])
                    {
                        sat_ok[sub_i] = true;
                        break;
                    }
                }
            } else if (bin.op == .min) {
                // `min(a + b, other)` with exact `other <= 255` -> `min(adds_u8(a, b), other)` is exact.
                // Mark at most one child per `min` so the other child is verified <= 255 in exact arithmetic.
                for ([_][2]ast.NodeIdx{ .{ bin.a, bin.b }, .{ bin.b, bin.a } }) |pair| {
                    const add_i = pair[0];
                    const other_i = pair[1];
                    if (prog.nodes.items[add_i] == .binary and prog.nodes.items[add_i].binary.op == .add and
                        info.use_counts.items[add_i] == 1 and !sat_ok[other_i])
                    {
                        sat_ok[add_i] = true;
                        break;
                    }
                }
            }
        }
    }

    const intervals = try allocator.alloc(Interval, prog.nodes.items.len);
    defer allocator.free(intervals);

    for (prog.nodes.items, 0..) |node, idx| {
        if (!live[idx]) continue;
        if (sub_used_only_by_abs[idx]) {
            // Checked via parent `abs(a - b)` using `max_u8(a, b) - min_u8(a, b)`.
            intervals[idx] = .{ .lo = 0, .hi = 255 };
            continue;
        }
        const iv: Interval = switch (node) {
            .const_f32 => |v| blk: {
                if (!std.math.isFinite(v) or @trunc(v) != v) return .{};
                if (v < 0.0 or v > 255.0) return .{};
                const iv_i64: i64 = @intFromFloat(v);
                break :blk .{ .lo = iv_i64, .hi = iv_i64 };
            },
            .const_i32 => |v| blk: {
                if (v < 0 or v > 255) return .{};
                break :blk .{ .lo = v, .hi = v };
            },
            .load_clip, .load_rel => .{ .lo = 0, .hi = 255 },
            .unary => |u| blk: {
                if (u.op == .abs and sub_used_only_by_abs[u.a]) {
                    const sb = prog.nodes.items[u.a].binary;
                    const a = intervals[sb.a];
                    const b = intervals[sb.b];
                    const diff_lo = a.lo - b.hi;
                    const diff_hi = a.hi - b.lo;
                    const abs_hi = @max(@abs(diff_lo), @abs(diff_hi));
                    break :blk .{ .lo = 0, .hi = @intCast(abs_hi) };
                }
                return .{};
            },
            .binary => |b| blk: {
                const a = intervals[b.a];
                const rhs = intervals[b.b];
                break :blk switch (b.op) {
                    .min => .{ .lo = @min(a.lo, rhs.lo), .hi = @min(a.hi, rhs.hi) },
                    .max => .{ .lo = @max(a.lo, rhs.lo), .hi = @max(a.hi, rhs.hi) },
                    .add => if (sat_ok[idx])
                        .{ .lo = @min(a.lo + rhs.lo, 255), .hi = @min(a.hi + rhs.hi, 255) }
                    else
                        .{ .lo = a.lo + rhs.lo, .hi = a.hi + rhs.hi },
                    .sub => if (sat_ok[idx])
                        .{ .lo = @max(a.lo - rhs.hi, 0), .hi = @max(a.hi - rhs.lo, 0) }
                    else
                        .{ .lo = a.lo - rhs.hi, .hi = a.hi - rhs.lo },
                    .bitand => .{ .lo = 0, .hi = @min(a.hi, rhs.hi) },
                    .bitor => .{ .lo = @max(a.lo, rhs.lo), .hi = 255 },
                    .bitxor => .{ .lo = 0, .hi = 255 },
                    else => return .{},
                };
            },
            else => return .{},
        };
        if (iv.lo < 0 or iv.hi > 255) return .{};
        intervals[idx] = iv;
    }

    return .{ .eligible = true };
}

fn analyzeU16(
    allocator: std.mem.Allocator,
    prog: *const ast.Program,
    live: []const bool,
    src_fmts: []const ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
    info: *const Analysis,
) std.mem.Allocator.Error!U16Plan {
    if (dst_fmt.is_float or dst_fmt.bits_per_sample < 9 or dst_fmt.bits_per_sample > 16) return .{};
    if (info.uses_x or info.uses_y or info.uses_n or info.uses_width or info.uses_height or info.uses_props or info.uses_abs_access) {
        return .{};
    }
    for (info.used_clips.items) |clip| {
        const fmt = src_fmts[clip];
        if (fmt.is_float or fmt.bits_per_sample < 9 or fmt.bits_per_sample > 16) return .{};
    }
    if (prog.root >= prog.nodes.items.len) return .{};

    // Track `abs(a - b)` patterns and saturating `sub` (root or inside `max(sub, C>=0)`) /
    // saturating `add` (root or inside `min(add, C<=65535)`) so `vpaddusw`/`vpsubusw` are bit-exact.
    const sub_used_only_by_abs = try allocator.alloc(bool, prog.nodes.items.len);
    defer allocator.free(sub_used_only_by_abs);
    @memset(sub_used_only_by_abs, false);

    const sat_ok = try allocator.alloc(bool, prog.nodes.items.len);
    defer allocator.free(sat_ok);
    @memset(sat_ok, false);
    if (prog.nodes.items[prog.root] == .binary and
        (prog.nodes.items[prog.root].binary.op == .add or prog.nodes.items[prog.root].binary.op == .sub))
    {
        sat_ok[prog.root] = true;
    }

    for (prog.nodes.items, 0..) |node, idx| {
        if (!live[idx]) continue;
        if (node == .unary and node.unary.op == .abs) {
            const child = prog.nodes.items[node.unary.a];
            if (child == .binary and child.binary.op == .sub and info.use_counts.items[node.unary.a] == 1) {
                sub_used_only_by_abs[node.unary.a] = true;
            }
        } else if (node == .binary) {
            const bin = node.binary;
            if (bin.op == .max) {
                // `max(a - b, other)` with exact `other >= 0` -> `max(subs_u16(a, b), other)` is exact.
                for ([_][2]ast.NodeIdx{ .{ bin.a, bin.b }, .{ bin.b, bin.a } }) |pair| {
                    const sub_i = pair[0];
                    const other_i = pair[1];
                    if (prog.nodes.items[sub_i] == .binary and prog.nodes.items[sub_i].binary.op == .sub and
                        info.use_counts.items[sub_i] == 1 and !sat_ok[other_i])
                    {
                        sat_ok[sub_i] = true;
                        break;
                    }
                }
            } else if (bin.op == .min) {
                // `min(a + b, other)` with exact `other <= 65535` -> `min(adds_u16(a, b), other)` is exact.
                for ([_][2]ast.NodeIdx{ .{ bin.a, bin.b }, .{ bin.b, bin.a } }) |pair| {
                    const add_i = pair[0];
                    const other_i = pair[1];
                    if (prog.nodes.items[add_i] == .binary and prog.nodes.items[add_i].binary.op == .add and
                        info.use_counts.items[add_i] == 1 and !sat_ok[other_i])
                    {
                        sat_ok[add_i] = true;
                        break;
                    }
                }
            }
        }
    }

    const intervals = try allocator.alloc(Interval, prog.nodes.items.len);
    defer allocator.free(intervals);

    for (prog.nodes.items, 0..) |node, idx| {
        if (!live[idx]) continue;
        if (sub_used_only_by_abs[idx]) {
            intervals[idx] = .{ .lo = 0, .hi = 65535 };
            continue;
        }
        const iv: Interval = switch (node) {
            .const_f32 => |v| blk: {
                if (!std.math.isFinite(v) or @trunc(v) != v) return .{};
                if (v < 0.0 or v > 65535.0) return .{};
                const iv_i64: i64 = @intFromFloat(v);
                break :blk .{ .lo = iv_i64, .hi = iv_i64 };
            },
            .const_i32 => |v| blk: {
                if (v < 0 or v > 65535) return .{};
                break :blk .{ .lo = v, .hi = v };
            },
            // Always use full raw u16 container domain [0, 65535] so unvalidated u10/u12 samples never wrap.
            .load_clip, .load_rel => .{ .lo = 0, .hi = 65535 },
            .unary => |u| blk: {
                if (u.op == .abs and sub_used_only_by_abs[u.a]) {
                    const sb = prog.nodes.items[u.a].binary;
                    const a = intervals[sb.a];
                    const b = intervals[sb.b];
                    const diff_lo = a.lo - b.hi;
                    const diff_hi = a.hi - b.lo;
                    const abs_hi = @max(@abs(diff_lo), @abs(diff_hi));
                    break :blk .{ .lo = 0, .hi = @intCast(abs_hi) };
                }
                return .{};
            },
            .binary => |b| blk: {
                const a = intervals[b.a];
                const rhs = intervals[b.b];
                break :blk switch (b.op) {
                    .min => .{ .lo = @min(a.lo, rhs.lo), .hi = @min(a.hi, rhs.hi) },
                    .max => .{ .lo = @max(a.lo, rhs.lo), .hi = @max(a.hi, rhs.hi) },
                    .add => if (sat_ok[idx])
                        .{ .lo = @min(a.lo + rhs.lo, 65535), .hi = @min(a.hi + rhs.hi, 65535) }
                    else
                        .{ .lo = a.lo + rhs.lo, .hi = a.hi + rhs.hi },
                    .sub => if (sat_ok[idx])
                        .{ .lo = @max(a.lo - rhs.hi, 0), .hi = @max(a.hi - rhs.lo, 0) }
                    else
                        .{ .lo = a.lo - rhs.hi, .hi = a.hi - rhs.lo },
                    .bitand => .{ .lo = 0, .hi = @min(a.hi, rhs.hi) },
                    .bitor => .{ .lo = @max(a.lo, rhs.lo), .hi = 65535 },
                    .bitxor => .{ .lo = 0, .hi = 65535 },
                    else => return .{},
                };
            },
            else => return .{},
        };
        if (iv.lo < 0 or iv.hi > 65535) return .{};
        intervals[idx] = iv;
    }

    return .{ .eligible = true };
}

const Interval = struct {
    lo: i64,
    hi: i64,

    fn fitsRange(self: Interval, min_bound: i64, max_bound: i64) bool {
        return self.lo >= min_bound and self.hi <= max_bound;
    }
};

fn powerOfTwoShift(f: f32) ?u5 {
    if (!std.math.isFinite(f) or f < 2.0 or f > 16384.0) return null;
    const u: u32 = @intFromFloat(f);
    if (@as(f32, @floatFromInt(u)) != f) return null;
    if (!std.math.isPowerOfTwo(u)) return null;
    return @intCast(@ctz(u));
}

fn checkIntRangeSubtree(
    allocator: std.mem.Allocator,
    prog: *const ast.Program,
    check_root: ast.NodeIdx,
    final_shift: u5,
    sample_max: i64,
    min_bound: i64,
    max_bound: i64,
    bias_max: i64,
) std.mem.Allocator.Error!bool {
    // Compute liveness anchored at `check_root` so a fractional reciprocal constant
    // (e.g. `0.25` from `/ 4 -> * 0.25`) used only by `prog.root` is not checked as integer.
    const sub_live = try allocator.alloc(bool, prog.nodes.items.len);
    defer allocator.free(sub_live);
    @memset(sub_live, false);
    sub_live[check_root] = true;
    var si: usize = check_root + 1;
    while (si > 0) {
        si -= 1;
        if (!sub_live[si]) continue;
        switch (prog.nodes.items[si]) {
            .unary => |u| sub_live[u.a] = true,
            .binary => |b| {
                sub_live[b.a] = true;
                sub_live[b.b] = true;
            },
            .ternary => |t| {
                sub_live[t.a] = true;
                sub_live[t.b] = true;
                sub_live[t.c] = true;
            },
            .load_abs => |la| {
                sub_live[la.x] = true;
                sub_live[la.y] = true;
            },
            else => {},
        }
    }

    const intervals = try allocator.alloc(Interval, prog.nodes.items.len);
    defer allocator.free(intervals);

    const min_f: f32 = @floatFromInt(min_bound);
    const max_f: f32 = @floatFromInt(max_bound);

    for (prog.nodes.items[0 .. check_root + 1], 0..) |node, idx| {
        if (!sub_live[idx]) continue;

        const iv: Interval = switch (node) {
            .const_f32 => |v| blk: {
                if (!std.math.isFinite(v) or @trunc(v) != v) return false;
                if (v < min_f or v > max_f) return false;
                const iv_i64: i64 = @intFromFloat(v);
                break :blk .{ .lo = iv_i64, .hi = iv_i64 };
            },
            .const_i32 => |v| .{ .lo = v, .hi = v },
            .load_clip, .load_rel => .{ .lo = 0, .hi = sample_max },
            .unary => |u| blk: {
                const a = intervals[u.a];
                break :blk switch (u.op) {
                    .neg => .{ .lo = -a.hi, .hi = -a.lo },
                    .abs => blk2: {
                        const abs_lo: i64 = if (a.lo < 0) -a.lo else a.lo;
                        const abs_hi: i64 = if (a.hi < 0) -a.hi else a.hi;
                        break :blk2 .{
                            .lo = if (a.lo <= 0 and a.hi >= 0) 0 else @min(abs_lo, abs_hi),
                            .hi = @max(abs_lo, abs_hi),
                        };
                    },
                    .not => .{ .lo = 0, .hi = 1 },
                    else => return false,
                };
            },
            .binary => |b| blk: {
                const a = intervals[b.a];
                const rhs = intervals[b.b];
                break :blk switch (b.op) {
                    .add => .{ .lo = a.lo + rhs.lo, .hi = a.hi + rhs.hi },
                    .sub => .{ .lo = a.lo - rhs.hi, .hi = a.hi - rhs.lo },
                    .mul => blk2: {
                        const p0 = a.lo * rhs.lo;
                        const p1 = a.lo * rhs.hi;
                        const p2 = a.hi * rhs.lo;
                        const p3 = a.hi * rhs.hi;
                        break :blk2 .{
                            .lo = @min(@min(p0, p1), @min(p2, p3)),
                            .hi = @max(@max(p0, p1), @max(p2, p3)),
                        };
                    },
                    .min => .{ .lo = @min(a.lo, rhs.lo), .hi = @min(a.hi, rhs.hi) },
                    .max => .{ .lo = @max(a.lo, rhs.lo), .hi = @max(a.hi, rhs.hi) },
                    .lt, .le, .gt, .ge, .eq, .and_op, .or_op, .xor_op => .{ .lo = 0, .hi = 1 },
                    else => return false,
                };
            },
            .ternary => |t| blk: {
                const a = intervals[t.a];
                const b = intervals[t.b];
                const c_iv = intervals[t.c];
                if (t.op == .select) {
                    break :blk .{ .lo = @min(b.lo, c_iv.lo), .hi = @max(b.hi, c_iv.hi) };
                }
                const p0 = a.lo * b.lo;
                const p1 = a.lo * b.hi;
                const p2 = a.hi * b.lo;
                const p3 = a.hi * b.hi;
                const prod: Interval = .{
                    .lo = @min(@min(p0, p1), @min(p2, p3)),
                    .hi = @max(@max(p0, p1), @max(p2, p3)),
                };
                if (!prod.fitsRange(min_bound, max_bound)) return false;
                break :blk switch (t.op) {
                    .fmadd => .{ .lo = prod.lo + c_iv.lo, .hi = prod.hi + c_iv.hi },
                    .fmsub => .{ .lo = prod.lo - c_iv.hi, .hi = prod.hi - c_iv.lo },
                    .fnmadd => .{ .lo = c_iv.lo - prod.hi, .hi = c_iv.hi - prod.lo },
                    .fnmsub => .{ .lo = -prod.hi - c_iv.hi, .hi = -prod.lo - c_iv.lo },
                    .select, .linstep => unreachable,
                };
            },
            else => return false,
        };

        if (!iv.fitsRange(min_bound, max_bound)) return false;
        intervals[idx] = iv;
    }

    // Y1 guard: rounding bias added before `>> k` is in `[2^(k-1)-1, 2^(k-1)] >= 0`,
    // so only `hi + 2^(k-1)` can overflow the integer lane width.
    if (final_shift != 0) {
        const root_iv = intervals[check_root];
        const half: i64 = @as(i64, 1) << (final_shift - 1);
        if (root_iv.hi + half > bias_max) return false;
    }

    return true;
}

const RootScaleCandidate = struct {
    eval_root: ast.NodeIdx,
    op: FinalScaleOp,
    c: f32,
};

fn detectPurePow2Root(prog: *const ast.Program) struct { eval_root: ast.NodeIdx, shift: u5 } {
    const root_node = prog.nodes.items[prog.root];
    if (root_node == .binary) {
        const b = root_node.binary;
        if (b.op == .div and prog.nodes.items[b.b] == .const_f32) {
            if (powerOfTwoShift(prog.nodes.items[b.b].const_f32)) |k| {
                return .{ .eval_root = b.a, .shift = k };
            }
        } else if (b.op == .mul and prog.nodes.items[b.b] == .const_f32) {
            if (powerOfTwoShift(1.0 / prog.nodes.items[b.b].const_f32)) |k| {
                return .{ .eval_root = b.a, .shift = k };
            }
        } else if (b.op == .mul and prog.nodes.items[b.a] == .const_f32) {
            if (powerOfTwoShift(1.0 / prog.nodes.items[b.a].const_f32)) |k| {
                return .{ .eval_root = b.b, .shift = k };
            }
        }
    }
    return .{ .eval_root = prog.root, .shift = 0 };
}

fn detectFinalScaleRoot(prog: *const ast.Program) ?RootScaleCandidate {
    const root_node = prog.nodes.items[prog.root];
    if (root_node != .binary) return null;
    const b = root_node.binary;
    if (b.op == .div and prog.nodes.items[b.b] == .const_f32) {
        const c = prog.nodes.items[b.b].const_f32;
        if (std.math.isFinite(c) and c != 0.0) return .{ .eval_root = b.a, .op = .div, .c = c };
    } else if (b.op == .mul and prog.nodes.items[b.b] == .const_f32) {
        const c = prog.nodes.items[b.b].const_f32;
        if (std.math.isFinite(c)) return .{ .eval_root = b.a, .op = .mul, .c = c };
    } else if (b.op == .mul and prog.nodes.items[b.a] == .const_f32) {
        const c = prog.nodes.items[b.a].const_f32;
        if (std.math.isFinite(c)) return .{ .eval_root = b.b, .op = .mul, .c = c };
    }
    return null;
}

fn analyzeInt16(
    allocator: std.mem.Allocator,
    prog: *const ast.Program,
    src_fmts: []const ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
    info: *const Analysis,
) std.mem.Allocator.Error!Int16Plan {
    if (prog.opt_int) return .{};
    if (dst_fmt.is_float or dst_fmt.bits_per_sample != 8) return .{};
    if (info.uses_x or info.uses_y or info.uses_n or info.uses_width or info.uses_height or info.uses_props or info.uses_abs_access) {
        return .{};
    }
    for (info.used_clips.items) |clip| {
        const fmt = src_fmts[clip];
        if (fmt.is_float or fmt.bits_per_sample != 8) return .{};
    }
    if (prog.root >= prog.nodes.items.len) return .{};

    const min_i16: i64 = std.math.minInt(i16);
    const max_i16: i64 = std.math.maxInt(i16);

    // Try pure `i16` (including exact `/ 2^k` / `* 2^-k`) first so integer multiplications like
    // `... 255 *` stay on pure 2x-unrolled `i16` instead of widening to `f32`.
    const pure = detectPurePow2Root(prog);
    if (try checkIntRangeSubtree(allocator, prog, pure.eval_root, pure.shift, 255, min_i16, max_i16, max_i16)) {
        return .{
            .eligible = true,
            .final_div_shift = pure.shift,
            .eval_root = pure.eval_root,
        };
    }

    // Fallback for spatial / multi-clip linear convolutions with arbitrary float final scale (e.g. `box3x3` `... 9 /`).
    if (info.uses_rel_access or info.used_clips.items.len >= 2) {
        if (detectFinalScaleRoot(prog)) |cand| {
            if (try checkIntRangeSubtree(allocator, prog, cand.eval_root, 0, 255, min_i16, max_i16, max_i16)) {
                return .{
                    .eligible = true,
                    .final_scale_op = cand.op,
                    .final_scale_c = cand.c,
                    .eval_root = cand.eval_root,
                };
            }
        }
    }

    return .{};
}

fn analyzeInt32(
    allocator: std.mem.Allocator,
    prog: *const ast.Program,
    src_fmts: []const ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
    info: *const Analysis,
) std.mem.Allocator.Error!Int32Plan {
    if (prog.opt_int) return .{};
    if (dst_fmt.is_float or dst_fmt.bits_per_sample < 9 or dst_fmt.bits_per_sample > 16) return .{};
    if (info.uses_x or info.uses_y or info.uses_n or info.uses_width or info.uses_height or info.uses_props or info.uses_abs_access) {
        return .{};
    }
    for (info.used_clips.items) |clip| {
        const fmt = src_fmts[clip];
        if (fmt.is_float or fmt.bits_per_sample < 9 or fmt.bits_per_sample > 16) return .{};
    }
    if (prog.root >= prog.nodes.items.len) return .{};

    // Every integer in `[-2^24, +2^24]` is exactly representable in IEEE-754 `f32`,
    // making exact `i32` evaluation bit-identical to `f32` while skipping `vcvtdq2ps` / `vcvtps2dq`.
    const max_exact_f32: i64 = 1 << 24;
    const min_exact_f32: i64 = -max_exact_f32;
    const max_i32: i64 = std.math.maxInt(i32);

    // Always use full raw u16 container domain [0, 65535] so unvalidated u10/u12 samples never overflow.
    const pure = detectPurePow2Root(prog);
    if (try checkIntRangeSubtree(allocator, prog, pure.eval_root, pure.shift, 65535, min_exact_f32, max_exact_f32, max_i32)) {
        return .{
            .eligible = true,
            .final_div_shift = pure.shift,
            .eval_root = pure.eval_root,
        };
    }

    if (info.uses_rel_access or info.used_clips.items.len >= 2) {
        if (detectFinalScaleRoot(prog)) |cand| {
            if (try checkIntRangeSubtree(allocator, prog, cand.eval_root, 0, 65535, min_exact_f32, max_exact_f32, max_i32)) {
                return .{
                    .eligible = true,
                    .final_scale_op = cand.op,
                    .final_scale_c = cand.c,
                    .eval_root = cand.eval_root,
                };
            }
        }
    }

    return .{};
}

test "analysis detects LUT, spatial reach, opt=1 types, and Y1 i16 rounding-bias overflow guard" {
    const parser = @import("parser.zig");
    const allocator = std.testing.allocator;
    const fmt8: ast.SampleFormat = .{ .is_float = false, .bits_per_sample = 8 };
    const fmts = [_]ast.SampleFormat{ fmt8, fmt8 };

    // Y1 regression: `x 128 * 127 + 2 /` has hi = 255*128 + 127 = 32767, so hi + 1 = 32768 overflows i16!
    {
        var p = try parser.parse(allocator, "x 128 * 127 + 2 /", .{ .num_clips = 1 });
        defer p.deinit(allocator);
        var a = try analyze(allocator, &p, fmts[0..1], fmt8, 64, 64, .{ .has_fast_u8_lut = true });
        defer a.deinit(allocator);
        try std.testing.expectEqual(LutKind.lut1d_u8, a.lut_kind);
        try std.testing.expect(!a.u8_plan.eligible);
        try std.testing.expect(!a.int16_plan.eligible);
    }
    // Native u8 path detects `sort9` / `255 x -` / `x y - abs` and skips slow 2D LUT for `x y + 2 /`.
    {
        var p = try parser.parse(allocator, "x y - abs", .{ .num_clips = 2 });
        defer p.deinit(allocator);
        var a = try analyze(allocator, &p, &fmts, fmt8, 64, 64, .{ .has_fast_u8_lut = true });
        defer a.deinit(allocator);
        try std.testing.expect(a.u8_plan.eligible);
        try std.testing.expectEqual(LutKind.none, a.lut_kind);
    }
    {
        var p = try parser.parse(allocator, "x y + 2 /", .{ .num_clips = 2 });
        defer p.deinit(allocator);
        var a = try analyze(allocator, &p, &fmts, fmt8, 64, 64, .{ .has_fast_u8_lut = true });
        defer a.deinit(allocator);
        try std.testing.expect(a.int16_plan.eligible);
        try std.testing.expectEqual(LutKind.none, a.lut_kind);
    }

    // Safe i16 blur: `x[-1,0] x + x[1,0] + x[0,-1] + 4 /` (hi = 1020, 1020 + 2 <= 32767 -> eligible!).
    {
        var p = try parser.parse(allocator, "x[-1,0] x + x[1,0] + x[0,-1] + 4 /", .{ .num_clips = 1 });
        defer p.deinit(allocator);
        var a = try analyze(allocator, &p, fmts[0..1], fmt8, 64, 64, .{ .has_fast_u8_lut = true });
        defer a.deinit(allocator);
        try std.testing.expectEqual(LutKind.none, a.lut_kind);
        try std.testing.expect(a.int16_plan.eligible);
        try std.testing.expectEqual(@as(u5, 2), a.int16_plan.final_div_shift);
        try std.testing.expectEqual(@as(i32, 1), a.max_left);
        try std.testing.expectEqual(@as(i32, 1), a.max_right);
        try std.testing.expectEqual(@as(i32, 1), a.max_up);
        try std.testing.expectEqual(@as(i32, 0), a.max_down);
    }
}

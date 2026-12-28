//! Canonical GPU SSA IR, host per-frame subexpression hoisting, and pipeline cache key.
//!
//! Transforms a lowered and optimized `ast.Program` into a canonical `GpuPlan`:
//! - Hoists every pixel-invariant subgraph (depending only on constants, `N`, `width`, `height`,
//!   frame properties, and dynamic `_Range` built-ins) to host evaluation once per frame.
//! - Replaces non-trivial scalar constants with typed `load_uniform` slots after `optimize.zig`,
//!   so expressions differing only in constant values share the same compiled `VkPipeline`.
//! - Remaps referenced input clips to dense local indices `0..used_clips.len - 1`.
//! - Computes live node count and peak SSA live-value pressure for shader complexity limits.

const std = @import("std");
const ast = @import("../expr/ast.zig");
const analysis_mod = @import("../expr/analysis.zig");
const interp = @import("../expr/interp.zig");

/// Fixed reference profile shared by GPU DAG optimization, host uniform evaluation, and tests.
pub const gpu_profile: interp.TargetProfile = .{
    .use_fma = true,
    .isa_family = .x86,
};

pub const GpuNode = union(enum) {
    load_uniform: struct {
        slot: u32,
        ty: analysis_mod.ValueType,
    },
    const_f32: f32,
    const_i32: i32,
    load_clip: u16,
    load_rel: struct {
        clip: u16,
        dx: i32,
        dy: i32,
        mode: ast.BoundaryMode,
    },
    load_abs: struct {
        clip: u16,
        x: u32,
        y: u32,
        mode: ast.BoundaryMode,
    },
    coord_x,
    coord_y,
    unary: struct {
        op: ast.UnaryOp,
        a: u32,
    },
    binary: struct {
        op: ast.BinaryOp,
        a: u32,
        b: u32,
    },
    ternary: struct {
        op: ast.TernaryOp,
        a: u32,
        b: u32,
        c: u32,
    },

    pub fn eql(a: GpuNode, b: GpuNode) bool {
        if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
        return switch (a) {
            .load_uniform => |ua| ua.slot == b.load_uniform.slot and ua.ty == b.load_uniform.ty,
            .const_f32 => |fa| @as(u32, @bitCast(fa)) == @as(u32, @bitCast(b.const_f32)),
            .const_i32 => |ia| ia == b.const_i32,
            .load_clip => |ca| ca == b.load_clip,
            .load_rel => |ra| ra.clip == b.load_rel.clip and ra.dx == b.load_rel.dx and ra.dy == b.load_rel.dy and ra.mode == b.load_rel.mode,
            .load_abs => |la| la.clip == b.load_abs.clip and la.x == b.load_abs.x and la.y == b.load_abs.y and la.mode == b.load_abs.mode,
            .coord_x, .coord_y => true,
            .unary => |ua| ua.op == b.unary.op and ua.a == b.unary.a,
            .binary => |ba| ba.op == b.binary.op and ba.a == b.binary.a and ba.b == b.binary.b,
            .ternary => |ta| ta.op == b.ternary.op and ta.a == b.ternary.a and ta.b == b.ternary.b and ta.c == b.ternary.c,
        };
    }

    pub fn hashInto(self: GpuNode, h: *std.hash.Wyhash) void {
        const tag: u8 = @backingInt(std.meta.activeTag(self));
        h.update(std.mem.asBytes(&tag));
        switch (self) {
            .load_uniform => |u| {
                h.update(std.mem.asBytes(&u.slot));
                const ty: u8 = @backingInt(u.ty);
                h.update(std.mem.asBytes(&ty));
            },
            .const_f32 => |f| {
                const bits: u32 = @bitCast(f);
                h.update(std.mem.asBytes(&bits));
            },
            .const_i32 => |i| h.update(std.mem.asBytes(&i)),
            .load_clip => |c| h.update(std.mem.asBytes(&c)),
            .load_rel => |r| {
                h.update(std.mem.asBytes(&r.clip));
                h.update(std.mem.asBytes(&r.dx));
                h.update(std.mem.asBytes(&r.dy));
                const m: u8 = @backingInt(r.mode);
                h.update(std.mem.asBytes(&m));
            },
            .load_abs => |la| {
                h.update(std.mem.asBytes(&la.clip));
                h.update(std.mem.asBytes(&la.x));
                h.update(std.mem.asBytes(&la.y));
                const m: u8 = @backingInt(la.mode);
                h.update(std.mem.asBytes(&m));
            },
            .coord_x, .coord_y => {},
            .unary => |u| {
                const op: u8 = @backingInt(u.op);
                h.update(std.mem.asBytes(&op));
                h.update(std.mem.asBytes(&u.a));
            },
            .binary => |b| {
                const op: u8 = @backingInt(b.op);
                h.update(std.mem.asBytes(&op));
                h.update(std.mem.asBytes(&b.a));
                h.update(std.mem.asBytes(&b.b));
            },
            .ternary => |t| {
                const op: u8 = @backingInt(t.op);
                h.update(std.mem.asBytes(&op));
                h.update(std.mem.asBytes(&t.a));
                h.update(std.mem.asBytes(&t.b));
                h.update(std.mem.asBytes(&t.c));
            },
        }
    }
};

pub const HostOp = union(enum) {
    const_f32: f32,
    const_i32: i32,
    load_prop: u32,
    load_builtin: struct {
        builtin_idx: u32,
        is_i32: bool,
    },
    frame_n,
    plane_width,
    plane_height,
    unary: struct {
        op: ast.UnaryOp,
        a: u32,
    },
    binary: struct {
        op: ast.BinaryOp,
        a: u32,
        b: u32,
    },
    ternary: struct {
        op: ast.TernaryOp,
        a: u32,
        b: u32,
        c: u32,
    },
};

pub const UniformSource = union(enum) {
    const_word: u32,
    host_op: u32,
};

pub const UniformSlot = struct {
    ty: analysis_mod.ValueType,
    source: UniformSource,
};

pub const ShaderKey = struct {
    nodes: []GpuNode,
    value_types: []analysis_mod.ValueType,
    root: u32,
    src_fmts: []ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
    opt_int: bool,
    num_uniforms: u32,
    vec_width: u8 = 1,
    smem_clip: ?u16 = null,

    pub fn deinit(self: *ShaderKey, allocator: std.mem.Allocator) void {
        allocator.free(self.nodes);
        allocator.free(self.value_types);
        allocator.free(self.src_fmts);
        self.* = undefined;
    }

    pub fn clone(self: *const ShaderKey, allocator: std.mem.Allocator) std.mem.Allocator.Error!ShaderKey {
        const nodes = try allocator.dupe(GpuNode, self.nodes);
        errdefer allocator.free(nodes);
        const value_types = try allocator.dupe(analysis_mod.ValueType, self.value_types);
        errdefer allocator.free(value_types);
        const src_fmts = try allocator.dupe(ast.SampleFormat, self.src_fmts);
        errdefer allocator.free(src_fmts);
        return .{
            .nodes = nodes,
            .value_types = value_types,
            .root = self.root,
            .src_fmts = src_fmts,
            .dst_fmt = self.dst_fmt,
            .opt_int = self.opt_int,
            .num_uniforms = self.num_uniforms,
            .vec_width = self.vec_width,
            .smem_clip = self.smem_clip,
        };
    }

    pub fn hash(self: *const ShaderKey) u64 {
        var h = std.hash.Wyhash.init(0x9e37_79b9_7f4a_7c15);
        h.update(std.mem.asBytes(&self.root));
        h.update(std.mem.asBytes(&self.num_uniforms));
        const flags: [4]u8 = .{
            @intFromBool(self.dst_fmt.is_float),
            self.dst_fmt.bits_per_sample,
            @intFromBool(self.opt_int),
            self.vec_width,
        };
        h.update(&flags);
        const smem_tag: u32 = if (self.smem_clip) |c| @as(u32, c) + 1 else 0;
        h.update(std.mem.asBytes(&smem_tag));
        const n_srcs: u32 = @intCast(self.src_fmts.len);
        h.update(std.mem.asBytes(&n_srcs));
        for (self.src_fmts) |sf| {
            const b: [2]u8 = .{ @intFromBool(sf.is_float), sf.bits_per_sample };
            h.update(&b);
        }
        const n_nodes: u32 = @intCast(self.nodes.len);
        h.update(std.mem.asBytes(&n_nodes));
        for (self.nodes, self.value_types) |node, vt| {
            node.hashInto(&h);
            const v: u8 = @backingInt(vt);
            h.update(std.mem.asBytes(&v));
        }
        return h.final();
    }

    pub fn eql(a: *const ShaderKey, b: *const ShaderKey) bool {
        if (a.root != b.root or
            a.num_uniforms != b.num_uniforms or
            a.opt_int != b.opt_int or
            a.vec_width != b.vec_width or
            a.smem_clip != b.smem_clip or
            a.dst_fmt.is_float != b.dst_fmt.is_float or
            a.dst_fmt.bits_per_sample != b.dst_fmt.bits_per_sample or
            a.src_fmts.len != b.src_fmts.len or
            a.nodes.len != b.nodes.len)
        {
            return false;
        }
        for (a.src_fmts, b.src_fmts) |sa, sb| {
            if (sa.is_float != sb.is_float or sa.bits_per_sample != sb.bits_per_sample) return false;
        }
        for (a.nodes, b.nodes, a.value_types, b.value_types) |na, nb, va, vb| {
            if (va != vb or !na.eql(nb)) return false;
        }
        return true;
    }
};

pub const GpuPlan = struct {
    key: ShaderKey,
    /// Dense local clip index -> original `ast.ClipId` in `Expr.clips`.
    used_clips: []ast.ClipId,
    /// Per-slot uniform metadata (static const words + dynamic host-evaluated ops).
    uniforms: []UniformSlot,
    /// Static initial values for all uniform slots (dynamic slots overwritten per frame).
    base_uniform_words: []u32,
    /// Minimal host DAG evaluated once per frame when `has_dynamic_uniforms` is true.
    host_ops: []HostOp,
    has_dynamic_uniforms: bool,
    uses_rel_access: bool,
    uses_abs_access: bool,
    /// Maximum simultaneously live SSA values across topological order.
    peak_live_values: u32,

    pub fn deinit(self: *GpuPlan, allocator: std.mem.Allocator) void {
        self.key.deinit(allocator);
        allocator.free(self.used_clips);
        allocator.free(self.uniforms);
        allocator.free(self.base_uniform_words);
        allocator.free(self.host_ops);
        self.* = undefined;
    }

    /// Evaluate dynamic per-frame uniform slots on the host into `out_words` (length == `uniforms.len`).
    pub fn evalHostUniforms(
        self: *const GpuPlan,
        allocator: std.mem.Allocator,
        out_words: []u32,
        width: i32,
        height: i32,
        frame_n: i32,
        props: []const f32,
        builtin_vals: []const interp.EvalVal,
    ) std.mem.Allocator.Error!void {
        @memcpy(out_words, self.base_uniform_words);
        if (!self.has_dynamic_uniforms) return;

        var stack_vals: [128]interp.EvalVal = undefined;
        var heap_vals: ?[]interp.EvalVal = null;
        defer if (heap_vals) |h| allocator.free(h);
        const vals = if (self.host_ops.len <= stack_vals.len)
            stack_vals[0..self.host_ops.len]
        else blk: {
            heap_vals = try allocator.alloc(interp.EvalVal, self.host_ops.len);
            break :blk heap_vals.?;
        };

        const opt_int = self.key.opt_int;
        for (self.host_ops, 0..) |op, i| {
            vals[i] = switch (op) {
                .const_f32 => |v| .{ .f = v },
                .const_i32 => |v| .{ .i = v },
                .load_prop => |pid| .{ .f = if (pid < props.len) props[pid] else std.math.nan(f32) },
                .load_builtin => |lb| blk: {
                    const v = if (lb.builtin_idx < builtin_vals.len) builtin_vals[lb.builtin_idx] else interp.EvalVal{ .f = 0.0 };
                    break :blk if (opt_int and lb.is_i32)
                        .{ .i = if (v == .i) v.i else @intFromFloat(v.f) }
                    else
                        .{ .f = v.asF32() };
                },
                .frame_n => if (opt_int) .{ .i = frame_n } else .{ .f = @floatFromInt(frame_n) },
                .plane_width => if (opt_int) .{ .i = width } else .{ .f = @floatFromInt(width) },
                .plane_height => if (opt_int) .{ .i = height } else .{ .f = @floatFromInt(height) },
                .unary => |u| interp.evalUnaryVal(gpu_profile, u.op, vals[u.a], opt_int),
                .binary => |b| interp.evalBinaryVal(gpu_profile, b.op, vals[b.a], vals[b.b], opt_int),
                .ternary => |t| interp.evalTernaryVal(gpu_profile, t.op, vals[t.a], vals[t.b], vals[t.c], opt_int),
            };
        }

        for (self.uniforms, 0..) |u, slot| {
            switch (u.source) {
                .const_word => {},
                .host_op => |hidx| {
                    out_words[slot] = switch (u.ty) {
                        .f32 => @bitCast(vals[hidx].asF32()),
                        .i32 => @bitCast(vals[hidx].i),
                    };
                },
            }
        }
    }
};

fn isTrivialInlineF32(v: f32) bool {
    const bits: u32 = @bitCast(v);
    return bits == @as(u32, @bitCast(@as(f32, 0.0))) or
        bits == @as(u32, @bitCast(@as(f32, 1.0))) or
        bits == @as(u32, @bitCast(@as(f32, -1.0))) or
        bits == @as(u32, @bitCast(@as(f32, 2.0))) or
        bits == @as(u32, @bitCast(@as(f32, 0.5)));
}

fn isTrivialInlineI32(v: i32) bool {
    return v == 0 or v == 1 or v == -1;
}

const max_exact_f32_int: i64 = 16_777_216; // 2^24: every integer in [-2^24, 2^24] is exact in f32

const ExactRange = struct {
    lo: i64,
    hi: i64,
};

fn narrowExactIntSubgraphs(
    allocator: std.mem.Allocator,
    nodes: []GpuNode,
    types: []analysis_mod.ValueType,
    root: u32,
    src_fmts: []const ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
) std.mem.Allocator.Error!void {
    const n = nodes.len;
    const ranges = try allocator.alloc(?ExactRange, n);
    defer allocator.free(ranges);
    @memset(ranges, null);

    // Pass 1: forward exact integer range propagation (never NaN, never Inf, never -0.0).
    // Use the full u8/u16 container bound (255 / 65535) so unvalidated out-of-range 9..15-bit
    // samples can never overflow i32.
    for (nodes, 0..) |node, i| {
        ranges[i] = switch (node) {
            .load_clip => |ci| blk: {
                const sf = src_fmts[ci];
                break :blk if (!sf.is_float and sf.bits_per_sample <= 16)
                    .{ .lo = 0, .hi = if (sf.bits_per_sample <= 8) 255 else 65535 }
                else
                    null;
            },
            .load_rel => |r| blk: {
                const sf = src_fmts[r.clip];
                break :blk if (!sf.is_float and sf.bits_per_sample <= 16)
                    .{ .lo = 0, .hi = if (sf.bits_per_sample <= 8) 255 else 65535 }
                else
                    null;
            },
            .load_abs => |la| blk: {
                const sf = src_fmts[la.clip];
                break :blk if (!sf.is_float and sf.bits_per_sample <= 16)
                    .{ .lo = 0, .hi = if (sf.bits_per_sample <= 8) 255 else 65535 }
                else
                    null;
            },
            .const_f32 => |v| blk: {
                const bits: u32 = @bitCast(v);
                if (bits == 0x8000_0000) break :blk null; // preserve -0.0
                if (!std.math.isFinite(v) or @trunc(v) != v) break :blk null;
                if (v < -@as(f32, @floatFromInt(max_exact_f32_int)) or v > @as(f32, @floatFromInt(max_exact_f32_int))) break :blk null;
                const iv: i64 = @intFromFloat(v);
                break :blk .{ .lo = iv, .hi = iv };
            },
            .const_i32 => |v| if (v >= -max_exact_f32_int and v <= max_exact_f32_int)
                .{ .lo = v, .hi = v }
            else
                null,
            .unary => |u| switch (u.op) {
                .abs => if (ranges[u.a]) |ra| blk: {
                    const m: i64 = @intCast(@max(@abs(ra.lo), @abs(ra.hi)));
                    break :blk if (m <= max_exact_f32_int) .{ .lo = 0, .hi = m } else null;
                } else null,
                else => null,
            },
            .binary => |b| blk: {
                const ra = ranges[b.a] orelse break :blk null;
                const rb = ranges[b.b] orelse break :blk null;
                break :blk switch (b.op) {
                    .min => .{ .lo = @min(ra.lo, rb.lo), .hi = @min(ra.hi, rb.hi) },
                    .max => .{ .lo = @max(ra.lo, rb.lo), .hi = @max(ra.hi, rb.hi) },
                    .add => b2: {
                        const lo = ra.lo + rb.lo;
                        const hi = ra.hi + rb.hi;
                        break :b2 if (lo >= -max_exact_f32_int and hi <= max_exact_f32_int) .{ .lo = lo, .hi = hi } else null;
                    },
                    .sub => b2: {
                        const lo = ra.lo - rb.hi;
                        const hi = ra.hi - rb.lo;
                        break :b2 if (lo >= -max_exact_f32_int and hi <= max_exact_f32_int) .{ .lo = lo, .hi = hi } else null;
                    },
                    // Require non-negative operands for mul so `(-1) * 0` can never diverge on -0.0.
                    .mul => b2: {
                        if (ra.lo < 0 or rb.lo < 0) break :b2 null;
                        const hi = std.math.mul(i64, ra.hi, rb.hi) catch break :b2 null;
                        break :b2 if (hi <= max_exact_f32_int) .{ .lo = ra.lo * rb.lo, .hi = hi } else null;
                    },
                    else => null,
                };
            },
            .ternary => |t| switch (t.op) {
                .select => blk: {
                    const rb = ranges[t.b] orelse break :blk null;
                    const rc = ranges[t.c] orelse break :blk null;
                    break :blk .{ .lo = @min(rb.lo, rc.lo), .hi = @max(rb.hi, rc.hi) };
                },
                else => null,
            },
            else => null,
        };
    }

    // Pass 2: mark integer-beneficial roots and propagate backward to their value inputs.
    const want_i32 = try allocator.alloc(bool, n);
    defer allocator.free(want_i32);
    @memset(want_i32, false);

    for (nodes, 0..) |node, i| {
        if (ranges[i] == null) continue;
        const beneficial = switch (node) {
            .unary, .binary, .ternary => true,
            else => i == root and !dst_fmt.is_float,
        };
        if (beneficial) want_i32[i] = true;
    }

    {
        var i: usize = n;
        while (i > 0) {
            i -= 1;
            if (!want_i32[i]) continue;
            switch (nodes[i]) {
                .unary => |u| want_i32[u.a] = true,
                .binary => |b| {
                    want_i32[b.a] = true;
                    want_i32[b.b] = true;
                },
                .ternary => |t| {
                    want_i32[t.b] = true;
                    want_i32[t.c] = true;
                },
                else => {},
            }
        }
    }

    // Keep all direct/relative loads of a clip uniform in type for vec4 & smem_tile.
    const clip_wants_i32 = try allocator.alloc(bool, src_fmts.len);
    defer allocator.free(clip_wants_i32);
    @memset(clip_wants_i32, false);
    for (nodes, 0..) |node, i| {
        if (!want_i32[i]) continue;
        switch (node) {
            .load_clip => |ci| clip_wants_i32[ci] = true,
            .load_rel => |r| clip_wants_i32[r.clip] = true,
            else => {},
        }
    }
    for (nodes, 0..) |node, i| {
        if (ranges[i] == null) continue;
        switch (node) {
            .load_clip => |ci| if (clip_wants_i32[ci]) {
                want_i32[i] = true;
            },
            .load_rel => |r| if (clip_wants_i32[r.clip]) {
                want_i32[i] = true;
            },
            else => {},
        }
    }

    // Pass 3: apply narrowed i32 types.
    for (nodes, 0..) |*node, i| {
        if (!want_i32[i]) continue;
        types[i] = .i32;
        switch (node.*) {
            .const_f32 => |fv| {
                const iv: i32 = @intFromFloat(fv);
                node.* = .{ .const_i32 = iv };
            },
            else => {},
        }
    }
}

/// Build a canonical `GpuPlan` from a lowered and optimized `ast.Program`.
pub fn buildPlan(
    allocator: std.mem.Allocator,
    prog: *const ast.Program,
    info: *const analysis_mod.Analysis,
    src_fmts: []const ast.SampleFormat,
    dst_fmt: ast.SampleFormat,
) std.mem.Allocator.Error!GpuPlan {
    const n_nodes = prog.nodes.items.len;
    std.debug.assert(prog.root < n_nodes);

    // 1. Mark live nodes reachable from `prog.root`.
    const live = try allocator.alloc(bool, n_nodes);
    defer allocator.free(live);
    @memset(live, false);
    live[prog.root] = true;
    {
        var i: usize = n_nodes;
        while (i > 0) {
            i -= 1;
            if (!live[i]) continue;
            switch (prog.nodes.items[i]) {
                .load_abs => |la| {
                    live[la.x] = true;
                    live[la.y] = true;
                },
                .unary => |u| live[u.a] = true,
                .binary => |b| {
                    live[b.a] = true;
                    live[b.b] = true;
                },
                .ternary => |t| {
                    live[t.a] = true;
                    live[t.b] = true;
                    live[t.c] = true;
                },
                else => {},
            }
        }
    }

    // 2. Classify each live node as pixel-invariant (`is_uniform`) or pixel-varying.
    const is_uniform = try allocator.alloc(bool, n_nodes);
    defer allocator.free(is_uniform);
    @memset(is_uniform, false);
    for (prog.nodes.items, 0..) |node, i| {
        if (!live[i]) continue;
        is_uniform[i] = switch (node) {
            .const_f32, .const_i32, .load_prop, .load_builtin, .frame_n, .plane_width, .plane_height => true,
            .load_clip, .load_rel, .load_abs, .coord_x, .coord_y, .arg_extrema, .arg_sort_elem => false,
            .unary => |u| is_uniform[u.a],
            .binary => |b| is_uniform[b.a] and is_uniform[b.b],
            .ternary => |t| is_uniform[t.a] and is_uniform[t.b] and is_uniform[t.c],
        };
    }

    // 3. Mark GPU-boundary nodes and host-hoisted subgraphs iteratively (no recursion).
    const gpu_needed = try allocator.alloc(bool, n_nodes);
    defer allocator.free(gpu_needed);
    @memset(gpu_needed, false);

    const host_needed = try allocator.alloc(bool, n_nodes);
    defer allocator.free(host_needed);
    @memset(host_needed, false);

    gpu_needed[prog.root] = true;
    {
        var i: usize = n_nodes;
        while (i > 0) {
            i -= 1;
            if (!gpu_needed[i]) continue;
            if (is_uniform[i]) {
                switch (prog.nodes.items[i]) {
                    .const_f32, .const_i32 => {},
                    else => host_needed[i] = true,
                }
                continue;
            }
            switch (prog.nodes.items[i]) {
                .load_abs => |la| {
                    gpu_needed[la.x] = true;
                    gpu_needed[la.y] = true;
                },
                .unary => |u| gpu_needed[u.a] = true,
                .binary => |b| {
                    gpu_needed[b.a] = true;
                    gpu_needed[b.b] = true;
                },
                .ternary => |t| {
                    gpu_needed[t.a] = true;
                    gpu_needed[t.b] = true;
                    gpu_needed[t.c] = true;
                },
                else => {},
            }
        }
    }
    {
        var i: usize = n_nodes;
        while (i > 0) {
            i -= 1;
            if (!host_needed[i]) continue;
            switch (prog.nodes.items[i]) {
                .unary => |u| host_needed[u.a] = true,
                .binary => |b| {
                    host_needed[b.a] = true;
                    host_needed[b.b] = true;
                },
                .ternary => |t| {
                    host_needed[t.a] = true;
                    host_needed[t.b] = true;
                    host_needed[t.c] = true;
                },
                else => {},
            }
        }
    }

    // 4. Emit host-evaluated ops in a single topological forward pass.
    const host_map = try allocator.alloc(u32, n_nodes);
    defer allocator.free(host_map);
    @memset(host_map, ast.invalid_node);

    var host_ops: std.ArrayList(HostOp) = .empty;
    errdefer host_ops.deinit(allocator);

    for (prog.nodes.items, 0..) |node, i| {
        if (!host_needed[i]) continue;
        const op: HostOp = switch (node) {
            .const_f32 => |v| .{ .const_f32 = v },
            .const_i32 => |v| .{ .const_i32 = v },
            .load_prop => |pid| .{ .load_prop = pid },
            .load_builtin => |lb| .{ .load_builtin = .{ .builtin_idx = lb.builtin_idx, .is_i32 = lb.is_i32 } },
            .frame_n => .frame_n,
            .plane_width => .plane_width,
            .plane_height => .plane_height,
            .unary => |u| .{ .unary = .{ .op = u.op, .a = host_map[u.a] } },
            .binary => |b| .{ .binary = .{ .op = b.op, .a = host_map[b.a], .b = host_map[b.b] } },
            .ternary => |t| .{ .ternary = .{ .op = t.op, .a = host_map[t.a], .b = host_map[t.b], .c = host_map[t.c] } },
            else => unreachable,
        };
        const out_id: u32 = @intCast(host_ops.items.len);
        try host_ops.append(allocator, op);
        host_map[i] = out_id;
    }

    // 5. Build dense local clip map, uniforms, and canonical GPU nodes in one forward pass.
    var uniforms: std.ArrayList(UniformSlot) = .empty;
    errdefer uniforms.deinit(allocator);

    var base_words: std.ArrayList(u32) = .empty;
    errdefer base_words.deinit(allocator);

    var has_dynamic_uniforms = false;

    var used_clips_list: std.ArrayList(ast.ClipId) = .empty;
    errdefer used_clips_list.deinit(allocator);
    var used_fmts_list: std.ArrayList(ast.SampleFormat) = .empty;
    errdefer used_fmts_list.deinit(allocator);

    const remapClip = struct {
        fn run(
            alloc: std.mem.Allocator,
            clips: *std.ArrayList(ast.ClipId),
            fmts: *std.ArrayList(ast.SampleFormat),
            all_fmts: []const ast.SampleFormat,
            orig: ast.ClipId,
        ) std.mem.Allocator.Error!u16 {
            for (clips.items, 0..) |c, ci| {
                if (c == orig) return @intCast(ci);
            }
            const id: u16 = @intCast(clips.items.len);
            try clips.append(alloc, orig);
            try fmts.append(alloc, all_fmts[orig]);
            return id;
        }
    }.run;

    var gpu_nodes: std.ArrayList(GpuNode) = .empty;
    errdefer gpu_nodes.deinit(allocator);
    var gpu_types: std.ArrayList(analysis_mod.ValueType) = .empty;
    errdefer gpu_types.deinit(allocator);

    const gpu_map = try allocator.alloc(u32, n_nodes);
    defer allocator.free(gpu_map);
    @memset(gpu_map, ast.invalid_node);

    var uses_rel = false;
    var uses_abs = false;

    for (prog.nodes.items, 0..) |node, i| {
        if (!gpu_needed[i]) continue;
        const ty = info.value_types.items[i];

        const gnode: GpuNode = if (is_uniform[i]) blk: {
            switch (node) {
                .const_f32 => |v| if (isTrivialInlineF32(v)) break :blk .{ .const_f32 = v },
                .const_i32 => |v| {
                    if (ty == .i32 and isTrivialInlineI32(v)) break :blk .{ .const_i32 = v };
                    if (ty == .f32 and isTrivialInlineF32(@floatFromInt(v))) break :blk .{ .const_f32 = @floatFromInt(v) };
                },
                else => {},
            }
            const slot: u32 = @intCast(uniforms.items.len);
            switch (node) {
                .const_f32 => |v| {
                    const bits: u32 = @bitCast(v);
                    try uniforms.append(allocator, .{ .ty = .f32, .source = .{ .const_word = bits } });
                    try base_words.append(allocator, bits);
                },
                .const_i32 => |v| {
                    const bits: u32 = switch (ty) {
                        .i32 => @bitCast(v),
                        .f32 => @bitCast(@as(f32, @floatFromInt(v))),
                    };
                    try uniforms.append(allocator, .{ .ty = ty, .source = .{ .const_word = bits } });
                    try base_words.append(allocator, bits);
                },
                else => {
                    has_dynamic_uniforms = true;
                    try uniforms.append(allocator, .{ .ty = ty, .source = .{ .host_op = host_map[i] } });
                    try base_words.append(allocator, 0);
                },
            }
            break :blk .{ .load_uniform = .{ .slot = slot, .ty = ty } };
        } else switch (node) {
            .load_clip => |cid| .{ .load_clip = try remapClip(allocator, &used_clips_list, &used_fmts_list, src_fmts, cid) },
            .load_rel => |r| blk: {
                uses_rel = true;
                break :blk .{ .load_rel = .{
                    .clip = try remapClip(allocator, &used_clips_list, &used_fmts_list, src_fmts, r.clip),
                    .dx = r.dx,
                    .dy = r.dy,
                    .mode = r.mode,
                } };
            },
            .load_abs => |la| blk: {
                uses_abs = true;
                break :blk .{ .load_abs = .{
                    .clip = try remapClip(allocator, &used_clips_list, &used_fmts_list, src_fmts, la.clip),
                    .x = gpu_map[la.x],
                    .y = gpu_map[la.y],
                    .mode = la.mode,
                } };
            },
            .coord_x => .coord_x,
            .coord_y => .coord_y,
            .unary => |u| .{ .unary = .{ .op = u.op, .a = gpu_map[u.a] } },
            .binary => |b| .{ .binary = .{ .op = b.op, .a = gpu_map[b.a], .b = gpu_map[b.b] } },
            .ternary => |t| .{ .ternary = .{ .op = t.op, .a = gpu_map[t.a], .b = gpu_map[t.b], .c = gpu_map[t.c] } },
            else => unreachable,
        };

        const out_id: u32 = @intCast(gpu_nodes.items.len);
        try gpu_nodes.append(allocator, gnode);
        try gpu_types.append(allocator, ty);
        gpu_map[i] = out_id;
    }

    const gpu_root = gpu_map[prog.root];

    // 5b. For `opt=0`, keep subgraphs proven to be exact integers in [-2^24, 2^24] (never NaN or
    // `-0.0`, e.g. `u8`/`u16` `min`/`max`/`sortN`/stencil arithmetic) in `i32` so the GPU uses
    // single-instruction `SMin`/`SMax` (`IMNMX`) and skips redundant int<->float conversions.
    if (!prog.opt_int) {
        try narrowExactIntSubgraphs(allocator, gpu_nodes.items, gpu_types.items, gpu_root, used_fmts_list.items, dst_fmt);
    }

    // 6. Compute peak live SSA value count across topological order.
    const rem_uses = try allocator.alloc(u32, gpu_nodes.items.len);
    defer allocator.free(rem_uses);
    @memset(rem_uses, 0);
    for (gpu_nodes.items) |gn| {
        switch (gn) {
            .load_abs => |la| {
                rem_uses[la.x] += 1;
                rem_uses[la.y] += 1;
            },
            .unary => |u| rem_uses[u.a] += 1,
            .binary => |b| {
                rem_uses[b.a] += 1;
                rem_uses[b.b] += 1;
            },
            .ternary => |t| {
                rem_uses[t.a] += 1;
                rem_uses[t.b] += 1;
                rem_uses[t.c] += 1;
            },
            else => {},
        }
    }
    var cur_live: u32 = 0;
    var peak_live: u32 = 0;
    for (gpu_nodes.items, 0..) |gn, i| {
        if (rem_uses[i] > 0 or i == gpu_root) {
            cur_live += 1;
            if (cur_live > peak_live) peak_live = cur_live;
        }
        switch (gn) {
            .load_abs => |la| {
                rem_uses[la.x] -= 1;
                if (rem_uses[la.x] == 0) cur_live -= 1;
                rem_uses[la.y] -= 1;
                if (rem_uses[la.y] == 0) cur_live -= 1;
            },
            .unary => |u| {
                rem_uses[u.a] -= 1;
                if (rem_uses[u.a] == 0) cur_live -= 1;
            },
            .binary => |b| {
                rem_uses[b.a] -= 1;
                if (rem_uses[b.a] == 0) cur_live -= 1;
                rem_uses[b.b] -= 1;
                if (rem_uses[b.b] == 0) cur_live -= 1;
            },
            .ternary => |t| {
                rem_uses[t.a] -= 1;
                if (rem_uses[t.a] == 0) cur_live -= 1;
                rem_uses[t.b] -= 1;
                if (rem_uses[t.b] == 0) cur_live -= 1;
                rem_uses[t.c] -= 1;
                if (rem_uses[t.c] == 0) cur_live -= 1;
            },
            else => {},
        }
    }

    const owned_nodes = try gpu_nodes.toOwnedSlice(allocator);
    errdefer allocator.free(owned_nodes);
    const owned_types = try gpu_types.toOwnedSlice(allocator);
    errdefer allocator.free(owned_types);
    const owned_fmts = try used_fmts_list.toOwnedSlice(allocator);
    errdefer allocator.free(owned_fmts);
    const owned_clips = try used_clips_list.toOwnedSlice(allocator);
    errdefer allocator.free(owned_clips);
    const owned_uniforms = try uniforms.toOwnedSlice(allocator);
    errdefer allocator.free(owned_uniforms);
    const owned_words = try base_words.toOwnedSlice(allocator);
    errdefer allocator.free(owned_words);
    const owned_host_ops = try host_ops.toOwnedSlice(allocator);

    return .{
        .key = .{
            .nodes = owned_nodes,
            .value_types = owned_types,
            .root = gpu_root,
            .src_fmts = owned_fmts,
            .dst_fmt = dst_fmt,
            .opt_int = prog.opt_int,
            .num_uniforms = @intCast(owned_uniforms.len),
        },
        .used_clips = owned_clips,
        .uniforms = owned_uniforms,
        .base_uniform_words = owned_words,
        .host_ops = owned_host_ops,
        .has_dynamic_uniforms = has_dynamic_uniforms,
        .uses_rel_access = uses_rel,
        .uses_abs_access = uses_abs,
        .peak_live_values = peak_live,
    };
}

test "GpuPlan hoists per-frame subexpressions and canonicalizes constants" {
    const parser = @import("../expr/parser.zig");
    const lower_mod = @import("../expr/lower.zig");
    const optimize_mod = @import("../expr/optimize.zig");
    const alloc = std.testing.allocator;
    const fmts = [_]ast.SampleFormat{.{ .is_float = false, .bits_per_sample = 16 }};

    // 1. Mandelbrot-style `1.01 N pow` hoists to host evaluation.
    var p1 = try parser.parse(alloc, "x 1.01 N pow +", .{ .mode = .expr, .num_clips = 1 });
    defer p1.deinit(alloc);
    try lower_mod.lower(alloc, &p1, gpu_profile);
    try optimize_mod.optimize(alloc, &p1, gpu_profile, .{ .enable_value_changing = true, .enable_fma = true });
    var a1 = try analysis_mod.analyze(alloc, &p1, &fmts, fmts[0], 64, 64, .{});
    defer a1.deinit(alloc);
    var g1 = try buildPlan(alloc, &p1, &a1, &fmts, fmts[0]);
    defer g1.deinit(alloc);

    try std.testing.expect(g1.has_dynamic_uniforms);
    try std.testing.expectEqual(1, g1.uniforms.len);
    var words: [1]u32 = undefined;
    try g1.evalHostUniforms(alloc, &words, 64, 64, 10, &.{}, &.{});
    const hoisted_val: f32 = @bitCast(words[0]);
    const expected = interp.exp2Approx(gpu_profile, interp.log2Approx(gpu_profile, 1.01) * 10.0);
    try std.testing.expectEqual(expected, hoisted_val);

    // 2. Two expressions differing only in constants produce identical ShaderKeys.
    var pa = try parser.parse(alloc, "x 65535 / 2.2 pow 65535 *", .{ .mode = .expr, .num_clips = 1 });
    defer pa.deinit(alloc);
    try lower_mod.lower(alloc, &pa, gpu_profile);
    try optimize_mod.optimize(alloc, &pa, gpu_profile, .{ .enable_value_changing = true, .enable_fma = true });
    var aa = try analysis_mod.analyze(alloc, &pa, &fmts, fmts[0], 64, 64, .{});
    defer aa.deinit(alloc);
    var ga = try buildPlan(alloc, &pa, &aa, &fmts, fmts[0]);
    defer ga.deinit(alloc);

    var pb = try parser.parse(alloc, "x 65535 / 1.8 pow 65535 *", .{ .mode = .expr, .num_clips = 1 });
    defer pb.deinit(alloc);
    try lower_mod.lower(alloc, &pb, gpu_profile);
    try optimize_mod.optimize(alloc, &pb, gpu_profile, .{ .enable_value_changing = true, .enable_fma = true });
    var ab = try analysis_mod.analyze(alloc, &pb, &fmts, fmts[0], 64, 64, .{});
    defer ab.deinit(alloc);
    var gb = try buildPlan(alloc, &pb, &ab, &fmts, fmts[0]);
    defer gb.deinit(alloc);

    try std.testing.expectEqual(ga.key.hash(), gb.key.hash());
    try std.testing.expect(ga.key.eql(&gb.key));

    // 3. opt=0 u16 median3x3 narrows completely to i32 (1-instruction SMin/SMax), while `x neg` stays f32.
    var pm = try parser.parse(
        alloc,
        "x[-1,-1] x[0,-1] x[1,-1] x[-1,0] x x[1,0] x[-1,1] x[0,1] x[1,1] sort9 drop4 swap4 drop4",
        .{ .mode = .expr, .num_clips = 1 },
    );
    defer pm.deinit(alloc);
    try lower_mod.lower(alloc, &pm, gpu_profile);
    try optimize_mod.optimize(alloc, &pm, gpu_profile, .{ .enable_value_changing = true, .enable_fma = true });
    var am = try analysis_mod.analyze(alloc, &pm, &fmts, fmts[0], 64, 64, .{});
    defer am.deinit(alloc);
    var gm = try buildPlan(alloc, &pm, &am, &fmts, fmts[0]);
    defer gm.deinit(alloc);
    for (gm.key.value_types) |vt| {
        try std.testing.expectEqual(analysis_mod.ValueType.i32, vt);
    }

    var pn = try parser.parse(alloc, "x neg", .{ .mode = .expr, .num_clips = 1 });
    defer pn.deinit(alloc);
    try lower_mod.lower(alloc, &pn, gpu_profile);
    try optimize_mod.optimize(alloc, &pn, gpu_profile, .{ .enable_value_changing = true, .enable_fma = true });
    var an = try analysis_mod.analyze(alloc, &pn, &fmts, .{ .is_float = true, .bits_per_sample = 32 }, 64, 64, .{});
    defer an.deinit(alloc);
    var gn = try buildPlan(alloc, &pn, &an, &fmts, .{ .is_float = true, .bits_per_sample = 32 });
    defer gn.deinit(alloc);
    try std.testing.expectEqual(analysis_mod.ValueType.f32, gn.key.value_types[gn.key.root]);
}

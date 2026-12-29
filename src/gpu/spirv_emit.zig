//! Direct Zig -> SPIR-V 1.6 compute shader binary emitter for `zexpr`.
//!
//! Lowers a canonical `gpu_ir.ShaderKey` directly into a SPIR-V 1.6 `[]u32` word stream:
//! - Uses `PhysicalStorageBuffer64` BDA pointers without requiring optional `shaderInt64`.
//! - Supports `f16` on every Vulkan 1.4 device (1-instruction `RoundingModeRTE 16` + `OpFConvert`
//!   when the device advertises `shaderFloat16` + `shaderRoundingModeRTEFloat16`, or exact
//!   branchless bitwise IEEE-754 RTE otherwise).
//! - Emits `SignedZeroInfNanPreserve 32` (when supported) and `NoContraction` on every non-FMA
//!   float add/sub/mul so `zexpr` NaN, signed-zero, and modulo semantics hold.
//! - Supports 1 px/thread (`32x8`), coalesced 4 px/thread (`vec_width=4` for pointwise 8/16-bit),
//!   and cooperative `Workgroup` shared-memory halo tiles (`smem_clip` for 5x5+ dense stencils).

const std = @import("std");
const ast = @import("../expr/ast.zig");
const analysis_mod = @import("../expr/analysis.zig");
const interp = @import("../expr/interp.zig");
const gpu_ir = @import("gpu_ir.zig");

/// Maximum push constant block size guaranteed across all Vulkan 1.4 devices.
pub const max_push_bytes: u32 = 128;

pub const EmitOptions = struct {
    wg_x: u32 = 32,
    wg_y: u32 = 8,
    signed_zero_inf_nan_preserve_f32: bool = true,
    shader_float_16: bool = false,
    hw_f16_rte: bool = false,
    denorm_preserve_f16: bool = false,
};

pub const SmemTileSpec = struct {
    clip: u16,
    mode: ast.BoundaryMode,
    left: i32,
    right: i32,
    up: i32,
    down: i32,
    is_i32: bool,
    tile_w: u32,
    tile_h: u32,
    tile_stride: u32,
    tile_elems: u32,
    n_taps: usize,
};

/// Build a cooperative `Workgroup` shared-memory halo tile spec for a specific `clip` if eligible.
pub fn buildSmemTileSpec(
    key: *const gpu_ir.ShaderKey,
    ci: u16,
    wg_x: u32,
    wg_y: u32,
    plane_w: i32,
    plane_h: i32,
) ?SmemTileSpec {
    if (ci >= key.src_fmts.len) return null;

    var mode_opt: ?ast.BoundaryMode = null;
    var mixed_mode = false;
    var has_i32 = false;
    var has_f32 = false;
    var max_l: i32 = 0;
    var max_r: i32 = 0;
    var max_u: i32 = 0;
    var max_d: i32 = 0;
    var taps: [64][2]i32 = undefined;
    var n_taps: usize = 0;

    for (key.nodes, key.value_types) |node, vt| {
        const tap: ?struct { dx: i32, dy: i32, m: ?ast.BoundaryMode } = switch (node) {
            .load_clip => |c| if (c == ci) .{ .dx = 0, .dy = 0, .m = null } else null,
            .load_rel => |r| if (r.clip == ci) .{ .dx = r.dx, .dy = r.dy, .m = r.mode } else null,
            else => null,
        };
        if (tap) |t| {
            if (vt == .i32) has_i32 = true else has_f32 = true;
            if (t.m) |m| {
                if (mode_opt) |prev| {
                    if (prev != m) mixed_mode = true;
                } else mode_opt = m;
            }
            if (t.dx < 0) max_l = @max(max_l, -t.dx);
            if (t.dx > 0) max_r = @max(max_r, t.dx);
            if (t.dy < 0) max_u = @max(max_u, -t.dy);
            if (t.dy > 0) max_d = @max(max_d, t.dy);
            var dup = false;
            for (taps[0..n_taps]) |prev| {
                if (prev[0] == t.dx and prev[1] == t.dy) {
                    dup = true;
                    break;
                }
            }
            if (!dup and n_taps < taps.len) {
                taps[n_taps] = .{ t.dx, t.dy };
                n_taps += 1;
            }
        }
    }

    if (mixed_mode or mode_opt == null) return null;
    if (has_i32 and has_f32) return null;
    // 3x3 stencils (<= 9 taps) are faster via L1 cache; smem halo tiling wins on 5x5+ (>= 13 taps).
    if (n_taps < 13) return null;
    if (max_l > 8 or max_r > 8 or max_u > 8 or max_d > 8) return null;
    // Require plane dimensions > max reach so runtime offset clamp is the identity.
    if (plane_w <= @max(max_l, max_r) or plane_h <= @max(max_u, max_d)) return null;

    const tile_w: u32 = wg_x + @as(u32, @intCast(max_l + max_r));
    const tile_h: u32 = wg_y + @as(u32, @intCast(max_u + max_d));
    const tile_stride: u32 = tile_w | 1; // odd stride avoids 32-bank conflicts
    const tile_elems: u32 = tile_stride * tile_h;
    if (tile_elems * 4 > 12288) return null;

    return .{
        .clip = ci,
        .mode = mode_opt.?,
        .left = max_l,
        .right = max_r,
        .up = max_u,
        .down = max_d,
        .is_i32 = has_i32,
        .tile_w = tile_w,
        .tile_h = tile_h,
        .tile_stride = tile_stride,
        .tile_elems = tile_elems,
        .n_taps = n_taps,
    };
}

/// Detect whether `key` benefits from a cooperative `Workgroup` shared-memory halo tile on a
/// single dense spatial clip (5x5+ stencils such as `kirsch` with >= 13 taps).
pub fn detectSmemTile(key: *const gpu_ir.ShaderKey, wg_x: u32, wg_y: u32, plane_w: i32, plane_h: i32) ?SmemTileSpec {
    var best: ?SmemTileSpec = null;
    for (0..key.src_fmts.len) |ci_usize| {
        const spec = buildSmemTileSpec(key, @intCast(ci_usize), wg_x, wg_y, plane_w, plane_h) orelse continue;
        if (best == null or spec.n_taps > best.?.n_taps) {
            best = spec;
        }
    }
    return best;
}

/// Choose coalesced vectorization width (`1`, `2`, or `4` px/thread) for pointwise kernels.
pub fn chooseVecWidth(plan: *const gpu_ir.GpuPlan) u8 {
    if (plan.uses_rel_access or plan.uses_abs_access) return 1;
    if (plan.peak_live_values > 48 or plan.key.nodes.len > 180) return 1;

    var trans_weight: usize = 0;
    for (plan.key.nodes) |node| {
        switch (node) {
            .unary => |u| switch (u.op) {
                .exp, .exp2, .log, .log2, .sin, .cos, .tan, .atan, .asin, .acos => trans_weight += 2,
                else => {},
            },
            .binary => |b| switch (b.op) {
                .pow => trans_weight += 1,
                .atan2 => trans_weight += 2,
                else => {},
            },
            else => {},
        }
    }

    const dst = plan.key.dst_fmt;
    if (dst.bytesPerSample() <= 2) {
        if (dst.is_float) {
            if (plan.key.nodes.len <= 160 and trans_weight == 0) return 4;
            if (plan.key.nodes.len <= 180 and trans_weight <= 12) return 2;
            return 1;
        }
        const max_v4: usize = if (trans_weight == 0) 160 else 96;
        if (plan.key.nodes.len <= max_v4 and trans_weight <= 8) return 4;
        if (trans_weight <= 12) return 2;
        return 1;
    }
    // 4-byte outputs (f32 / i32): vec2 gives coalesced 64-bit LDG.64/STG.64 with low register pressure.
    if (plan.key.nodes.len <= 96 and plan.peak_live_values <= 36 and trans_weight <= 8) return 2;
    return 1;
}

/// Describes how clip pointers/strides and uniform words are laid out in push constants or an
/// overflow `PhysicalStorageBuffer` table buffer for a given `(num_clips, num_uniforms)`.
pub const AbiLayout = struct {
    inline_payload: bool,
    push_bytes: u32,
    table_bytes: u32,
    clips_base_offset: u32,
    uniforms_base_offset: u32,

    pub fn compute(num_clips: usize, num_uniforms: usize) AbiLayout {
        const inline_clips_off: u32 = 24;
        const inline_unif_off: u32 = inline_clips_off + @as(u32, @intCast(num_clips)) * 16;
        const inline_total: u32 = inline_unif_off + @as(u32, @intCast(num_uniforms)) * 4;
        if (inline_total <= max_push_bytes) {
            return .{
                .inline_payload = true,
                .push_bytes = std.mem.alignForward(u32, inline_total, 8),
                .table_bytes = 0,
                .clips_base_offset = inline_clips_off,
                .uniforms_base_offset = inline_unif_off,
            };
        }
        const table_unif_off: u32 = @as(u32, @intCast(num_clips)) * 16;
        const table_total: u32 = @max(16, std.mem.alignForward(u32, table_unif_off + @as(u32, @intCast(num_uniforms)) * 4, 16));
        return .{
            .inline_payload = false,
            .push_bytes = 32,
            .table_bytes = table_total,
            .clips_base_offset = 0,
            .uniforms_base_offset = table_unif_off,
        };
    }

    pub fn clipPtrOffset(self: AbiLayout, c: usize) u32 {
        return self.clips_base_offset + @as(u32, @intCast(c)) * 16;
    }

    pub fn clipStrideOffset(self: AbiLayout, c: usize) u32 {
        return self.clipPtrOffset(c) + 8;
    }

    pub fn uniformOffset(self: AbiLayout, u: usize) u32 {
        return self.uniforms_base_offset + @as(u32, @intCast(u)) * 4;
    }
};

const Op = struct {
    const ext_inst_import: u16 = 11;
    const ext_inst: u16 = 12;
    const memory_model: u16 = 14;
    const entry_point: u16 = 15;
    const execution_mode: u16 = 16;
    const capability: u16 = 17;
    const type_void: u16 = 19;
    const type_bool: u16 = 20;
    const type_int: u16 = 21;
    const type_float: u16 = 22;
    const type_vector: u16 = 23;
    const type_array: u16 = 28;
    const type_runtime_array: u16 = 29;
    const type_struct: u16 = 30;
    const type_pointer: u16 = 32;
    const type_function: u16 = 33;
    const constant: u16 = 43;
    const function: u16 = 54;
    const function_end: u16 = 56;
    const variable: u16 = 59;
    const load: u16 = 61;
    const store: u16 = 62;
    const access_chain: u16 = 65;
    const decorate: u16 = 71;
    const member_decorate: u16 = 72;
    const composite_construct: u16 = 80;
    const composite_extract: u16 = 81;
    const convert_f_to_s: u16 = 110;
    const convert_s_to_f: u16 = 111;
    const convert_u_to_f: u16 = 112;
    const u_convert: u16 = 113;
    const f_convert: u16 = 115;
    const bitcast: u16 = 124;
    const s_negate: u16 = 126;
    const f_negate: u16 = 127;
    const i_add: u16 = 128;
    const f_add: u16 = 129;
    const i_sub: u16 = 130;
    const f_sub: u16 = 131;
    const i_mul: u16 = 132;
    const f_mul: u16 = 133;
    const u_div: u16 = 134;
    const f_div: u16 = 136;
    const u_mod: u16 = 137;
    const logical_not_equal: u16 = 165;
    const logical_or: u16 = 166;
    const logical_and: u16 = 167;
    const select: u16 = 169;
    const i_equal: u16 = 170;
    const i_not_equal: u16 = 171;
    const u_greater_than: u16 = 172;
    const s_greater_than: u16 = 173;
    const u_greater_than_equal: u16 = 174;
    const s_greater_than_equal: u16 = 175;
    const u_less_than: u16 = 176;
    const s_less_than: u16 = 177;
    const s_less_than_equal: u16 = 179;
    const f_ord_equal: u16 = 180;
    const f_ord_less_than: u16 = 184;
    const f_ord_greater_than: u16 = 186;
    const f_ord_less_than_equal: u16 = 188;
    const f_ord_greater_than_equal: u16 = 190;
    const shift_right_logical: u16 = 194;
    const shift_right_arithmetic: u16 = 195;
    const shift_left_logical: u16 = 196;
    const bitwise_or: u16 = 197;
    const bitwise_xor: u16 = 198;
    const bitwise_and: u16 = 199;
    const bit_not: u16 = 200;
    const control_barrier: u16 = 224;
    const selection_merge: u16 = 247;
    const label: u16 = 248;
    const branch: u16 = 249;
    const branch_conditional: u16 = 250;
    const ret: u16 = 253;
};

const Glsl = struct {
    const round_even: u32 = 2;
    const trunc: u32 = 3;
    const f_abs: u32 = 4;
    const floor: u32 = 8;
    const ceil: u32 = 9;
    const exp2: u32 = 29;
    const log2: u32 = 30;
    const sqrt: u32 = 31;
    const s_min: u32 = 39;
    const s_max: u32 = 42;
    const s_clamp: u32 = 45;
    const fma: u32 = 50;
    const unpack_half_2x16: u32 = 62;
};

const Cap = struct {
    const shader: u32 = 1;
    const float16: u32 = 9;
    const int16: u32 = 22;
    const int8: u32 = 39;
    const storage_buffer_16bit: u32 = 4433;
    const storage_buffer_8bit: u32 = 4448;
    const denorm_preserve: u32 = 4464;
    const signed_zero_inf_nan_preserve: u32 = 4466;
    const rounding_mode_rte: u32 = 4467;
    const physical_storage_buffer_addresses: u32 = 5347;
};

const Storage = struct {
    const input: u32 = 1;
    const workgroup: u32 = 4;
    const push_constant: u32 = 9;
    const physical_storage_buffer: u32 = 5349;
};

const Decor = struct {
    const block: u32 = 2;
    const array_stride: u32 = 6;
    const built_in: u32 = 11;
    const offset: u32 = 35;
    const no_contraction: u32 = 42;
};

const BuiltIn = struct {
    const workgroup_id: u32 = 26;
    const local_invocation_id: u32 = 27;
    const global_invocation_id: u32 = 28;
    const local_invocation_index: u32 = 29;
};

const ExecMode = struct {
    const local_size: u32 = 17;
    const denorm_preserve: u32 = 4459;
    const signed_zero_inf_nan_preserve: u32 = 4461;
    const rounding_mode_rte: u32 = 4462;
};

const MemAccess = struct {
    const aligned: u32 = 0x2;
};

const BufKind = enum { u8_buf, u16_buf, i32_buf, f32_buf, u32_buf, v2u32_buf, v2i32_buf, v2f32_buf, v4i32_buf, v4f32_buf };

fn bufKindForFmt(fmt: ast.SampleFormat) BufKind {
    if (fmt.is_float) {
        return if (fmt.bits_per_sample == 16) .u16_buf else .f32_buf;
    }
    if (fmt.bits_per_sample <= 8) return .u8_buf;
    if (fmt.bits_per_sample <= 16) return .u16_buf;
    return .i32_buf;
}

fn wideBufKindForFmt(fmt: ast.SampleFormat, vec_width: u8) BufKind {
    if (vec_width == 2) {
        if (fmt.is_float) {
            return if (fmt.bits_per_sample == 16) .u32_buf else .v2f32_buf;
        }
        if (fmt.bits_per_sample <= 8) return .u16_buf;
        if (fmt.bits_per_sample <= 16) return .u32_buf;
        return .v2i32_buf;
    }
    if (fmt.is_float) {
        return if (fmt.bits_per_sample == 16) .v2u32_buf else .v4f32_buf;
    }
    if (fmt.bits_per_sample <= 8) return .u32_buf;
    if (fmt.bits_per_sample <= 16) return .v2u32_buf;
    return .v4i32_buf;
}

fn bufAlign(kind: BufKind) u32 {
    return switch (kind) {
        .u8_buf => 1,
        .u16_buf => 2,
        .i32_buf, .f32_buf, .u32_buf => 4,
        .v2u32_buf, .v2i32_buf, .v2f32_buf => 8,
        .v4i32_buf, .v4f32_buf => 16,
    };
}

const BufTypes = struct {
    elem_ty: u32 = 0,
    arr_ty: u32 = 0,
    blk_ty: u32 = 0,
    ptr_blk_ty: u32 = 0,
    ptr_elem_ty: u32 = 0,
};

const ConstKey = struct {
    ty: u32,
    bits: u32,
};

const SmemCtx = struct {
    spec: SmemTileSpec,
    smem_var: u32,
    ptr_elem_ty: u32,
    lx_i32: u32,
    ly_i32: u32,
};

const Builder = struct {
    alloc: std.mem.Allocator,
    next_id: u32 = 1,
    hw_f16_load: bool = false,
    hw_f16_rte: bool = false,

    caps: std.ArrayList(u32) = .empty,
    ext_imports: std.ArrayList(u32) = .empty,
    entry_points: std.ArrayList(u32) = .empty,
    exec_modes: std.ArrayList(u32) = .empty,
    decorations: std.ArrayList(u32) = .empty,
    types_consts: std.ArrayList(u32) = .empty,
    body: std.ArrayList(u32) = .empty,

    const_map: std.AutoHashMapUnmanaged(ConstKey, u32) = .empty,

    glsl_id: u32 = 0,
    t_void: u32 = 0,
    t_bool: u32 = 0,
    t_u8: u32 = 0,
    t_u16: u32 = 0,
    t_u32: u32 = 0,
    t_i32: u32 = 0,
    t_f16: u32 = 0,
    t_f32: u32 = 0,
    t_v2f16: u32 = 0,
    t_v2u32: u32 = 0,
    t_v2i32: u32 = 0,
    t_v2f32: u32 = 0,
    t_v3u32: u32 = 0,
    t_v4i32: u32 = 0,
    t_v4f32: u32 = 0,
    t_ptr_in_v3u32: u32 = 0,
    t_ptr_in_u32: u32 = 0,
    t_fn_void: u32 = 0,

    bufs: [10]BufTypes = @splat(.{}),

    fn deinit(self: *Builder) void {
        self.caps.deinit(self.alloc);
        self.ext_imports.deinit(self.alloc);
        self.entry_points.deinit(self.alloc);
        self.exec_modes.deinit(self.alloc);
        self.decorations.deinit(self.alloc);
        self.types_consts.deinit(self.alloc);
        self.body.deinit(self.alloc);
        self.const_map.deinit(self.alloc);
    }

    fn fresh(self: *Builder) u32 {
        const id = self.next_id;
        self.next_id += 1;
        return id;
    }

    fn emit(list: *std.ArrayList(u32), alloc: std.mem.Allocator, opcode: u16, words: []const u32) !void {
        const wc: u32 = @intCast(1 + words.len);
        try list.append(alloc, (wc << 16) | opcode);
        try list.appendSlice(alloc, words);
    }

    fn emitStr(list: *std.ArrayList(u32), alloc: std.mem.Allocator, opcode: u16, prefix: []const u32, str: []const u8, suffix: []const u32) !void {
        const str_words = (str.len + 1 + 3) / 4;
        const wc: u32 = @intCast(1 + prefix.len + str_words + suffix.len);
        try list.append(alloc, (wc << 16) | opcode);
        try list.appendSlice(alloc, prefix);
        for (0..str_words) |wi| {
            var w: u32 = 0;
            for (0..4) |bi| {
                const idx = wi * 4 + bi;
                const ch: u32 = if (idx < str.len) str[idx] else 0;
                w |= ch << @intCast(bi * 8);
            }
            try list.append(alloc, w);
        }
        try list.appendSlice(alloc, suffix);
    }

    fn addCap(self: *Builder, cap: u32) !void {
        try emit(&self.caps, self.alloc, Op.capability, &.{cap});
    }

    fn decorate(self: *Builder, target: u32, decor: u32, extra: []const u32) !void {
        var buf: [6]u32 = undefined;
        buf[0] = target;
        buf[1] = decor;
        @memcpy(buf[2..][0..extra.len], extra);
        try emit(&self.decorations, self.alloc, Op.decorate, buf[0 .. 2 + extra.len]);
    }

    fn memberDecorate(self: *Builder, target: u32, member: u32, decor: u32, extra: []const u32) !void {
        var buf: [6]u32 = undefined;
        buf[0] = target;
        buf[1] = member;
        buf[2] = decor;
        @memcpy(buf[3..][0..extra.len], extra);
        try emit(&self.decorations, self.alloc, Op.member_decorate, buf[0 .. 3 + extra.len]);
    }

    fn constU32(self: *Builder, v: u32) !u32 {
        const key: ConstKey = .{ .ty = self.t_u32, .bits = v };
        if (self.const_map.get(key)) |id| return id;
        const id = self.fresh();
        try emit(&self.types_consts, self.alloc, Op.constant, &.{ self.t_u32, id, v });
        try self.const_map.put(self.alloc, key, id);
        return id;
    }

    fn constI32(self: *Builder, v: i32) !u32 {
        const bits: u32 = @bitCast(v);
        const key: ConstKey = .{ .ty = self.t_i32, .bits = bits };
        if (self.const_map.get(key)) |id| return id;
        const id = self.fresh();
        try emit(&self.types_consts, self.alloc, Op.constant, &.{ self.t_i32, id, bits });
        try self.const_map.put(self.alloc, key, id);
        return id;
    }

    fn constF32(self: *Builder, v: f32) !u32 {
        const bits: u32 = @bitCast(v);
        const key: ConstKey = .{ .ty = self.t_f32, .bits = bits };
        if (self.const_map.get(key)) |id| return id;
        const id = self.fresh();
        try emit(&self.types_consts, self.alloc, Op.constant, &.{ self.t_f32, id, bits });
        try self.const_map.put(self.alloc, key, id);
        return id;
    }

    fn initBufTypes(self: *Builder, kind: BufKind) !BufTypes {
        const slot = &self.bufs[@backingInt(kind)];
        if (slot.blk_ty != 0) return slot.*;

        const elem_ty = switch (kind) {
            .u8_buf => blk: {
                if (self.t_u8 == 0) {
                    try self.addCap(Cap.int8);
                    try self.addCap(Cap.storage_buffer_8bit);
                    self.t_u8 = self.fresh();
                    try emit(&self.types_consts, self.alloc, Op.type_int, &.{ self.t_u8, 8, 0 });
                }
                break :blk self.t_u8;
            },
            .u16_buf => blk: {
                if (self.t_u16 == 0) {
                    try self.addCap(Cap.int16);
                    try self.addCap(Cap.storage_buffer_16bit);
                    self.t_u16 = self.fresh();
                    try emit(&self.types_consts, self.alloc, Op.type_int, &.{ self.t_u16, 16, 0 });
                }
                break :blk self.t_u16;
            },
            .i32_buf => self.t_i32,
            .f32_buf => self.t_f32,
            .u32_buf => self.t_u32,
            .v2u32_buf => blk: {
                if (self.t_v2u32 == 0) {
                    self.t_v2u32 = self.fresh();
                    try emit(&self.types_consts, self.alloc, Op.type_vector, &.{ self.t_v2u32, self.t_u32, 2 });
                }
                break :blk self.t_v2u32;
            },
            .v2i32_buf => blk: {
                if (self.t_v2i32 == 0) {
                    self.t_v2i32 = self.fresh();
                    try emit(&self.types_consts, self.alloc, Op.type_vector, &.{ self.t_v2i32, self.t_i32, 2 });
                }
                break :blk self.t_v2i32;
            },
            .v2f32_buf => self.t_v2f32,
            .v4i32_buf => blk: {
                if (self.t_v4i32 == 0) {
                    self.t_v4i32 = self.fresh();
                    try emit(&self.types_consts, self.alloc, Op.type_vector, &.{ self.t_v4i32, self.t_i32, 4 });
                }
                break :blk self.t_v4i32;
            },
            .v4f32_buf => blk: {
                if (self.t_v4f32 == 0) {
                    self.t_v4f32 = self.fresh();
                    try emit(&self.types_consts, self.alloc, Op.type_vector, &.{ self.t_v4f32, self.t_f32, 4 });
                }
                break :blk self.t_v4f32;
            },
        };

        const arr_ty = self.fresh();
        try emit(&self.types_consts, self.alloc, Op.type_runtime_array, &.{ arr_ty, elem_ty });
        try self.decorate(arr_ty, Decor.array_stride, &.{bufAlign(kind)});

        const blk_ty = self.fresh();
        try emit(&self.types_consts, self.alloc, Op.type_struct, &.{ blk_ty, arr_ty });
        try self.decorate(blk_ty, Decor.block, &.{});
        try self.memberDecorate(blk_ty, 0, Decor.offset, &.{0});

        const ptr_blk_ty = self.fresh();
        try emit(&self.types_consts, self.alloc, Op.type_pointer, &.{ ptr_blk_ty, Storage.physical_storage_buffer, blk_ty });

        const ptr_elem_ty = self.fresh();
        try emit(&self.types_consts, self.alloc, Op.type_pointer, &.{ ptr_elem_ty, Storage.physical_storage_buffer, elem_ty });

        slot.* = .{
            .elem_ty = elem_ty,
            .arr_ty = arr_ty,
            .blk_ty = blk_ty,
            .ptr_blk_ty = ptr_blk_ty,
            .ptr_elem_ty = ptr_elem_ty,
        };
        return slot.*;
    }

    // ---- Body instruction helpers ----

    fn op1(self: *Builder, opcode: u16, res_ty: u32, a: u32) !u32 {
        const id = self.fresh();
        try emit(&self.body, self.alloc, opcode, &.{ res_ty, id, a });
        return id;
    }

    fn op2(self: *Builder, opcode: u16, res_ty: u32, a: u32, b: u32) !u32 {
        const id = self.fresh();
        try emit(&self.body, self.alloc, opcode, &.{ res_ty, id, a, b });
        return id;
    }

    fn op3(self: *Builder, opcode: u16, res_ty: u32, a: u32, b: u32, c: u32) !u32 {
        const id = self.fresh();
        try emit(&self.body, self.alloc, opcode, &.{ res_ty, id, a, b, c });
        return id;
    }

    fn glsl1(self: *Builder, ext_op: u32, res_ty: u32, a: u32) !u32 {
        const id = self.fresh();
        try emit(&self.body, self.alloc, Op.ext_inst, &.{ res_ty, id, self.glsl_id, ext_op, a });
        return id;
    }

    fn glsl2(self: *Builder, ext_op: u32, res_ty: u32, a: u32, b: u32) !u32 {
        const id = self.fresh();
        try emit(&self.body, self.alloc, Op.ext_inst, &.{ res_ty, id, self.glsl_id, ext_op, a, b });
        return id;
    }

    fn glsl3(self: *Builder, ext_op: u32, res_ty: u32, a: u32, b: u32, c: u32) !u32 {
        const id = self.fresh();
        try emit(&self.body, self.alloc, Op.ext_inst, &.{ res_ty, id, self.glsl_id, ext_op, a, b, c });
        return id;
    }

    fn fAdd(self: *Builder, a: u32, b: u32) !u32 {
        const id = try self.op2(Op.f_add, self.t_f32, a, b);
        try self.decorate(id, Decor.no_contraction, &.{});
        return id;
    }

    fn fSub(self: *Builder, a: u32, b: u32) !u32 {
        const id = try self.op2(Op.f_sub, self.t_f32, a, b);
        try self.decorate(id, Decor.no_contraction, &.{});
        return id;
    }

    fn fMul(self: *Builder, a: u32, b: u32) !u32 {
        const id = try self.op2(Op.f_mul, self.t_f32, a, b);
        try self.decorate(id, Decor.no_contraction, &.{});
        return id;
    }

    fn fDiv(self: *Builder, a: u32, b: u32) !u32 {
        return self.op2(Op.f_div, self.t_f32, a, b);
    }

    fn fNeg(self: *Builder, a: u32) !u32 {
        return self.op1(Op.f_negate, self.t_f32, a);
    }

    /// Clear the sign bit directly so subnormal f32 inputs are never flushed to zero.
    fn fAbsBitwise(self: *Builder, x: u32) !u32 {
        const bits = try self.op1(Op.bitcast, self.t_u32, x);
        const masked = try self.op2(Op.bitwise_and, self.t_u32, bits, try self.constU32(0x7FFF_FFFF));
        return self.op1(Op.bitcast, self.t_f32, masked);
    }

    fn fma(self: *Builder, a: u32, b: u32, c: u32) !u32 {
        return self.glsl3(Glsl.fma, self.t_f32, a, b, c);
    }

    fn fnma(self: *Builder, a: u32, b: u32, c: u32) !u32 {
        return self.fma(try self.fNeg(a), b, c);
    }

    fn minX86(self: *Builder, a: u32, b: u32) !u32 {
        const lt = try self.op2(Op.f_ord_less_than, self.t_bool, a, b);
        return self.op3(Op.select, self.t_f32, lt, a, b);
    }

    fn maxX86(self: *Builder, a: u32, b: u32) !u32 {
        const gt = try self.op2(Op.f_ord_greater_than, self.t_bool, a, b);
        return self.op3(Op.select, self.t_f32, gt, a, b);
    }

    fn cvtRoundF32ToI32(self: *Builder, x: u32) !u32 {
        const r = try self.glsl1(Glsl.round_even, self.t_f32, x);
        const ge_lo = try self.op2(Op.f_ord_greater_than_equal, self.t_bool, r, try self.constF32(-2147483648.0));
        const lt_hi = try self.op2(Op.f_ord_less_than, self.t_bool, r, try self.constF32(2147483648.0));
        const in_range = try self.op2(Op.logical_and, self.t_bool, ge_lo, lt_hi);
        const safe_r = try self.op3(Op.select, self.t_f32, in_range, r, try self.constF32(0.0));
        const conv = try self.op1(Op.convert_f_to_s, self.t_i32, safe_r);
        return self.op3(Op.select, self.t_i32, in_range, conv, try self.constI32(std.math.minInt(i32)));
    }

    fn sqrtRefined(self: *Builder, z: u32) !u32 {
        const s = try self.glsl1(Glsl.sqrt, self.t_f32, z);
        const is_pos = try self.op2(Op.f_ord_greater_than, self.t_bool, z, try self.constF32(0.0));
        const is_fin = try self.op2(Op.f_ord_less_than, self.t_bool, z, try self.constF32(std.math.inf(f32)));
        const do_nr = try self.op2(Op.logical_and, self.t_bool, is_pos, is_fin);
        const safe_s = try self.op3(Op.select, self.t_f32, do_nr, s, try self.constF32(1.0));
        const q = try self.fDiv(z, safe_s);
        const refined = try self.fMul(try self.constF32(0.5), try self.fAdd(s, q));
        return self.op3(Op.select, self.t_f32, do_nr, refined, s);
    }

    // ---- Exact `src/expr/interp.zig` transcendental polynomials + hardware SFU pow ----

    fn emitExp(self: *Builder, x: u32) !u32 {
        const t = try self.minX86(x, try self.constF32(interp.exp_hi_clamp));
        const xc = try self.maxX86(t, try self.constF32(interp.exp_lo_clamp));
        const ki = try self.cvtRoundF32ToI32(try self.fMul(xc, try self.constF32(interp.log2e_f32)));
        const k = try self.op1(Op.convert_s_to_f, self.t_f32, ki);
        var r = try self.fnma(k, try self.constF32(interp.ln2_hi_f32), xc);
        r = try self.fnma(k, try self.constF32(interp.ln2_lo_f32), r);

        const r2 = try self.fMul(r, r);
        const r4 = try self.fMul(r2, r2);
        const p01 = try self.fAdd(try self.constF32(1.0), r);
        const p23 = try self.fma(r, try self.constF32(1.6666667e-1), try self.constF32(0.5));
        const p45 = try self.fma(r, try self.constF32(8.3333338e-3), try self.constF32(4.1666668e-2));
        const p03 = try self.fma(p23, r2, p01);
        const p46 = try self.fma(r2, try self.constF32(1.3888889e-3), p45);
        const p = try self.fma(p46, r4, p03);

        const exp_i = try self.op2(Op.i_add, self.t_i32, ki, try self.constI32(127));
        const scale_i = try self.op2(Op.shift_left_logical, self.t_i32, exp_i, try self.constI32(23));
        const scale = try self.op1(Op.bitcast, self.t_f32, scale_i);
        return self.fMul(p, scale);
    }

    fn emitExp2(self: *Builder, x: u32) !u32 {
        const t = try self.minX86(x, try self.constF32(interp.exp2_hi_clamp));
        const xc = try self.maxX86(t, try self.constF32(interp.exp2_lo_clamp));
        const ki = try self.cvtRoundF32ToI32(xc);
        const k = try self.op1(Op.convert_s_to_f, self.t_f32, ki);
        const r = try self.fSub(xc, k);

        var p = try self.fma(r, try self.constF32(interp.exp2_c5), try self.constF32(interp.exp2_c4));
        p = try self.fma(p, r, try self.constF32(interp.exp2_c3));
        p = try self.fma(p, r, try self.constF32(interp.exp2_c2));
        p = try self.fma(p, r, try self.constF32(interp.exp2_c1));
        p = try self.fma(p, r, try self.constF32(1.0));

        const exp_i = try self.op2(Op.i_add, self.t_i32, ki, try self.constI32(127));
        const scale_i = try self.op2(Op.shift_left_logical, self.t_i32, exp_i, try self.constI32(23));
        const scale = try self.op1(Op.bitcast, self.t_f32, scale_i);
        return self.fMul(p, scale);
    }

    fn emitLogCommon(self: *Builder, x: u32, c: [4]f32) !struct { e: u32, u: u32, p: u32 } {
        const xc = try self.maxX86(x, try self.constF32(interp.flt_min_f32));
        const xi = try self.op1(Op.bitcast, self.t_i32, xc);
        const adj = try self.op2(Op.i_add, self.t_i32, xi, try self.constI32(0x004A_FB0D));
        const e_sh = try self.op2(Op.shift_right_arithmetic, self.t_i32, adj, try self.constI32(23));
        const e_i = try self.op2(Op.i_sub, self.t_i32, e_sh, try self.constI32(127));
        const e = try self.op1(Op.convert_s_to_f, self.t_f32, e_i);

        const mant = try self.op2(Op.bitwise_and, self.t_i32, adj, try self.constI32(0x007F_FFFF));
        const m_i = try self.op2(Op.i_add, self.t_i32, mant, try self.constI32(0x3F35_04F3));
        const m = try self.op1(Op.bitcast, self.t_f32, m_i);

        const u = try self.fDiv(try self.fSub(m, try self.constF32(1.0)), try self.fAdd(m, try self.constF32(1.0)));
        const u_sq = try self.fMul(u, u);
        var p = try self.fma(u_sq, try self.constF32(c[3]), try self.constF32(c[2]));
        p = try self.fma(p, u_sq, try self.constF32(c[1]));
        p = try self.fma(p, u_sq, try self.constF32(c[0]));
        return .{ .e = e, .u = u, .p = p };
    }

    fn emitLog2(self: *Builder, x: u32) !u32 {
        const r = try self.emitLogCommon(x, .{ interp.log2_u_c0, interp.log2_u_c1, interp.log2_u_c2, interp.log2_u_c3 });
        return self.fma(r.p, r.u, r.e);
    }

    fn emitLog(self: *Builder, x: u32) !u32 {
        const r = try self.emitLogCommon(x, .{ interp.log_u_c0, interp.log_u_c1, interp.log_u_c2, interp.log_u_c3 });
        const ln_m = try self.fMul(r.p, r.u);
        const lo = try self.fma(r.e, try self.constF32(interp.ln2_lo_f32), ln_m);
        return self.fma(r.e, try self.constF32(interp.ln2_hi_f32), lo);
    }

    /// Hardware SFU `pow(a, b) = exp2(clamp(log2(clamp(a, FLT_MIN, FLT_MAX)) * b))`.
    /// Standalone `exp2`/`log2`/`log` keep exact polynomials to guarantee exactness at integers /
    /// powers of two and tight relative accuracy near 1.0 across all Vulkan 1.4 drivers.
    fn emitPow(self: *Builder, a: u32, b: u32) !u32 {
        const a_lo = try self.maxX86(a, try self.constF32(interp.flt_min_f32));
        const a_c = try self.minX86(a_lo, try self.constF32(std.math.floatMax(f32)));
        const prod = try self.fMul(try self.glsl1(Glsl.log2, self.t_f32, a_c), b);
        const p_hi = try self.minX86(prod, try self.constF32(interp.exp2_hi_clamp));
        const p_c = try self.maxX86(p_hi, try self.constF32(interp.exp2_lo_clamp));
        return self.glsl1(Glsl.exp2, self.t_f32, p_c);
    }

    fn emitSinPoly(self: *Builder, r: u32, r2: u32) !u32 {
        const r4 = try self.fMul(r2, r2);
        const p01 = try self.fma(r2, try self.constF32(8.3333338e-3), try self.constF32(-1.6666667e-1));
        const p23 = try self.fma(r2, try self.constF32(2.7557319e-6), try self.constF32(-1.9841270e-4));
        const p24 = try self.fma(r4, try self.constF32(-2.5052108e-8), p23);
        const p = try self.fma(p24, r4, p01);
        return self.fma(try self.fMul(p, r2), r, r);
    }

    fn emitCosPoly(self: *Builder, r2: u32) !u32 {
        const r4 = try self.fMul(r2, r2);
        const p01 = try self.fma(r2, try self.constF32(4.1666668e-2), try self.constF32(-0.5));
        const p23 = try self.fma(r2, try self.constF32(2.4801587e-5), try self.constF32(-1.3888889e-3));
        const p24 = try self.fma(r4, try self.constF32(-2.7557319e-7), p23);
        const p = try self.fma(p24, r4, p01);
        return self.fma(p, r2, try self.constF32(1.0));
    }

    fn emitReducePi(self: *Builder, ax: u32) !struct { r: u32, r2: u32, sign_mask: u32 } {
        const ki = try self.cvtRoundF32ToI32(try self.fMul(ax, try self.constF32(interp.inv_pi_f32)));
        const k = try self.op1(Op.convert_s_to_f, self.t_f32, ki);
        var r = try self.fnma(k, try self.constF32(interp.pi1_f32), ax);
        r = try self.fnma(k, try self.constF32(interp.pi2_f32), r);
        r = try self.fnma(k, try self.constF32(interp.pi3_f32), r);
        r = try self.fnma(k, try self.constF32(interp.pi4_f32), r);
        const ki_u = try self.op1(Op.bitcast, self.t_u32, ki);
        const odd = try self.op2(Op.bitwise_and, self.t_u32, ki_u, try self.constU32(1));
        const sign_mask = try self.op2(Op.shift_left_logical, self.t_u32, odd, try self.constU32(31));
        return .{ .r = r, .r2 = try self.fMul(r, r), .sign_mask = sign_mask };
    }

    fn emitSin(self: *Builder, x: u32) !u32 {
        const xb = try self.op1(Op.bitcast, self.t_u32, x);
        const x_sign = try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x8000_0000));
        const ax_b = try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x7FFF_FFFF));
        const ax = try self.op1(Op.bitcast, self.t_f32, ax_b);
        const red = try self.emitReducePi(ax);
        const s = try self.emitSinPoly(red.r, red.r2);
        const sb = try self.op1(Op.bitcast, self.t_u32, s);
        const flipped = try self.op2(Op.bitwise_xor, self.t_u32, try self.op2(Op.bitwise_xor, self.t_u32, sb, red.sign_mask), x_sign);
        return self.op1(Op.bitcast, self.t_f32, flipped);
    }

    fn emitCos(self: *Builder, x: u32) !u32 {
        const ax = try self.glsl1(Glsl.f_abs, self.t_f32, x);
        const red = try self.emitReducePi(ax);
        const c = try self.emitCosPoly(red.r2);
        const cb = try self.op1(Op.bitcast, self.t_u32, c);
        return self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_xor, self.t_u32, cb, red.sign_mask));
    }

    fn emitTan(self: *Builder, x: u32) !u32 {
        const xb = try self.op1(Op.bitcast, self.t_u32, x);
        const x_sign = try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x8000_0000));
        const ax = try self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x7FFF_FFFF)));
        const ki = try self.cvtRoundF32ToI32(try self.fMul(ax, try self.constF32(interp.inv_half_pi_f32)));
        const k = try self.op1(Op.convert_s_to_f, self.t_f32, ki);
        var r = try self.fnma(k, try self.constF32(interp.half_pi1_f32), ax);
        r = try self.fnma(k, try self.constF32(interp.half_pi2_f32), r);
        r = try self.fnma(k, try self.constF32(interp.half_pi3_f32), r);
        r = try self.fnma(k, try self.constF32(interp.half_pi4_f32), r);
        const r2 = try self.fMul(r, r);
        const s = try self.emitSinPoly(r, r2);
        const c = try self.emitCosPoly(r2);
        const ki_u = try self.op1(Op.bitcast, self.t_u32, ki);
        const odd = try self.op2(Op.bitwise_and, self.t_u32, ki_u, try self.constU32(1));
        const is_odd = try self.op2(Op.i_not_equal, self.t_bool, odd, try self.constU32(0));
        const num = try self.op3(Op.select, self.t_f32, is_odd, c, s);
        const den = try self.op3(Op.select, self.t_f32, is_odd, s, c);
        const odd_sign = try self.op2(Op.shift_left_logical, self.t_u32, odd, try self.constU32(31));
        const q = try self.fDiv(num, den);
        const qb = try self.op1(Op.bitcast, self.t_u32, q);
        const out_b = try self.op2(Op.bitwise_xor, self.t_u32, try self.op2(Op.bitwise_xor, self.t_u32, qb, odd_sign), x_sign);
        return self.op1(Op.bitcast, self.t_f32, out_b);
    }

    fn emitAtan(self: *Builder, x: u32) !u32 {
        const xb = try self.op1(Op.bitcast, self.t_u32, x);
        const x_sign = try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x8000_0000));
        const ax = try self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x7FFF_FFFF)));
        const m_hi = try self.op2(Op.f_ord_greater_than, self.t_bool, ax, try self.constF32(interp.atan_tan_3pi8_f32));
        const m_mid = try self.op2(Op.f_ord_greater_than, self.t_bool, ax, try self.constF32(interp.atan_tan_pi8_f32));
        const mid_num = try self.op3(Op.select, self.t_f32, m_mid, try self.fSub(ax, try self.constF32(1.0)), ax);
        const num = try self.op3(Op.select, self.t_f32, m_hi, try self.constF32(-1.0), mid_num);
        const mid_den = try self.op3(Op.select, self.t_f32, m_mid, try self.fAdd(ax, try self.constF32(1.0)), try self.constF32(1.0));
        const den = try self.op3(Op.select, self.t_f32, m_hi, ax, mid_den);
        const z = try self.fDiv(num, den);
        const z2 = try self.fMul(z, z);
        var p = try self.fma(z2, try self.constF32(interp.atan_c3_f32), try self.constF32(interp.atan_c2_f32));
        p = try self.fma(p, z2, try self.constF32(interp.atan_c1_f32));
        p = try self.fma(p, z2, try self.constF32(interp.atan_c0_f32));
        const r = try self.fma(try self.fMul(p, z2), z, z);
        const mid_off = try self.op3(Op.select, self.t_f32, m_mid, try self.constF32(std.math.pi * 0.25), try self.constF32(0.0));
        const off = try self.op3(Op.select, self.t_f32, m_hi, try self.constF32(std.math.pi * 0.5), mid_off);
        const rb = try self.op1(Op.bitcast, self.t_u32, try self.fAdd(off, r));
        return self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_xor, self.t_u32, rb, x_sign));
    }

    fn emitAsin(self: *Builder, x: u32) !u32 {
        const xb = try self.op1(Op.bitcast, self.t_u32, x);
        const x_sign = try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x8000_0000));
        const ax = try self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x7FFF_FFFF)));
        const hi = try self.op2(Op.f_ord_greater_than, self.t_bool, ax, try self.constF32(0.5));
        const z = try self.op3(Op.select, self.t_f32, hi, try self.fnma(ax, try self.constF32(0.5), try self.constF32(0.5)), try self.fMul(ax, ax));
        const s = try self.sqrtRefined(z);
        var p = try self.fma(z, try self.constF32(interp.asin_c3_f32), try self.constF32(interp.asin_c2_f32));
        p = try self.fma(p, z, try self.constF32(interp.asin_c1_f32));
        p = try self.fma(p, z, try self.constF32(interp.asin_c0_f32));
        const t = try self.op3(Op.select, self.t_f32, hi, s, ax);
        const r = try self.fma(try self.fMul(t, z), p, t);
        const res = try self.op3(Op.select, self.t_f32, hi, try self.fSub(try self.constF32(std.math.pi * 0.5), try self.fAdd(r, r)), r);
        const rb = try self.op1(Op.bitcast, self.t_u32, res);
        return self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_xor, self.t_u32, rb, x_sign));
    }

    fn emitAcos(self: *Builder, x: u32) !u32 {
        const xb = try self.op1(Op.bitcast, self.t_u32, x);
        const ax = try self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x7FFF_FFFF)));
        const hi = try self.op2(Op.f_ord_greater_than, self.t_bool, ax, try self.constF32(0.5));
        const z = try self.op3(Op.select, self.t_f32, hi, try self.fnma(ax, try self.constF32(0.5), try self.constF32(0.5)), try self.fMul(ax, ax));
        const s = try self.sqrtRefined(z);
        var p = try self.fma(z, try self.constF32(interp.asin_c3_f32), try self.constF32(interp.asin_c2_f32));
        p = try self.fma(p, z, try self.constF32(interp.asin_c1_f32));
        p = try self.fma(p, z, try self.constF32(interp.asin_c0_f32));
        const t = try self.op3(Op.select, self.t_f32, hi, s, x);
        const r = try self.fma(try self.fMul(t, z), p, t);
        const r2 = try self.fAdd(r, r);
        const x_neg = try self.op2(Op.i_not_equal, self.t_bool, try self.op2(Op.bitwise_and, self.t_u32, xb, try self.constU32(0x8000_0000)), try self.constU32(0));
        const hi_val = try self.op3(Op.select, self.t_f32, x_neg, try self.fSub(try self.constF32(std.math.pi), r2), r2);
        return self.op3(Op.select, self.t_f32, hi, hi_val, try self.fSub(try self.constF32(std.math.pi * 0.5), r));
    }

    fn emitAtan2(self: *Builder, y: u32, x: u32) !u32 {
        const ax = try self.glsl1(Glsl.f_abs, self.t_f32, x);
        const ay = try self.glsl1(Glsl.f_abs, self.t_f32, y);
        const mx = try self.maxX86(ax, ay);
        const mn = try self.minX86(ax, ay);
        const mx_pos = try self.op2(Op.f_ord_greater_than, self.t_bool, mx, try self.constF32(0.0));
        const safe_mx = try self.op3(Op.select, self.t_f32, mx_pos, mx, try self.constF32(1.0));
        const ratio = try self.op3(Op.select, self.t_f32, mx_pos, try self.fDiv(mn, safe_mx), try self.constF32(0.0));
        const r2 = try self.fMul(ratio, ratio);

        var p = try self.fma(try self.constF32(0.0028236389625817537), r2, try self.constF32(-0.015956902876496315));
        p = try self.fma(p, r2, try self.constF32(0.042504988610744476));
        p = try self.fma(p, r2, try self.constF32(-0.07489009201526642));
        p = try self.fma(p, r2, try self.constF32(0.1063479334115982));
        p = try self.fma(p, r2, try self.constF32(-0.1420273631811142));
        p = try self.fma(p, r2, try self.constF32(0.19992695748806));
        p = try self.fma(p, r2, try self.constF32(-0.33333101868629456));
        var res = try self.fma(try self.fMul(p, r2), ratio, ratio);

        const ay_gt_ax = try self.op2(Op.f_ord_greater_than, self.t_bool, ay, ax);
        res = try self.op3(Op.select, self.t_f32, ay_gt_ax, try self.fSub(try self.constF32(std.math.pi * 0.5), res), res);
        const x_lt_0 = try self.op2(Op.f_ord_less_than, self.t_bool, x, try self.constF32(0.0));
        res = try self.op3(Op.select, self.t_f32, x_lt_0, try self.fSub(try self.constF32(std.math.pi), res), res);
        res = try self.op3(Op.select, self.t_f32, mx_pos, res, try self.constF32(0.0));

        const yb = try self.op1(Op.bitcast, self.t_u32, y);
        const y_sign = try self.op2(Op.bitwise_and, self.t_u32, yb, try self.constU32(0x8000_0000));
        const rb = try self.op1(Op.bitcast, self.t_u32, res);
        return self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_xor, self.t_u32, rb, y_sign));
    }

    /// Encode `f32 -> u16` IEEE-754 half bit pattern (1-insn hardware RTE when available, else exact bitwise RTE).
    fn emitF32ToF16U32(self: *Builder, x: u32) !u32 {
        if (self.hw_f16_rte) {
            const h = try self.op1(Op.f_convert, self.t_f16, x);
            const h_u16 = try self.op1(Op.bitcast, self.t_u16, h);
            return self.op1(Op.u_convert, self.t_u32, h_u16);
        }
        const bits = try self.op1(Op.bitcast, self.t_u32, x);
        const sign = try self.op2(Op.bitwise_and, self.t_u32, try self.op2(Op.shift_right_logical, self.t_u32, bits, try self.constU32(16)), try self.constU32(0x8000));
        const abs_bits = try self.op2(Op.bitwise_and, self.t_u32, bits, try self.constU32(0x7FFF_FFFF));

        const is_ovf = try self.op2(Op.u_greater_than_equal, self.t_bool, abs_bits, try self.constU32(0x4780_0000));
        const is_nan = try self.op2(Op.u_greater_than, self.t_bool, abs_bits, try self.constU32(0x7F80_0000));
        const payload = try self.op2(Op.bitwise_and, self.t_u32, try self.op2(Op.shift_right_logical, self.t_u32, abs_bits, try self.constU32(13)), try self.constU32(0x01FF));
        const nan_out = try self.op2(Op.bitwise_or, self.t_u32, try self.op2(Op.bitwise_or, self.t_u32, sign, try self.constU32(0x7E00)), payload);
        const inf_out = try self.op2(Op.bitwise_or, self.t_u32, sign, try self.constU32(0x7C00));
        const ovf_out = try self.op3(Op.select, self.t_u32, is_nan, nan_out, inf_out);

        const is_sub = try self.op2(Op.u_less_than, self.t_bool, abs_bits, try self.constU32(0x3880_0000));
        const is_tiny = try self.op2(Op.u_less_than, self.t_bool, abs_bits, try self.constU32(0x3300_0000));
        const raw_exp = try self.op2(Op.shift_right_logical, self.t_u32, abs_bits, try self.constU32(23));
        const exp_lo = try self.op3(Op.select, self.t_u32, try self.op2(Op.u_less_than, self.t_bool, raw_exp, try self.constU32(102)), try self.constU32(102), raw_exp);
        const exp_c = try self.op3(Op.select, self.t_u32, try self.op2(Op.u_greater_than, self.t_bool, exp_lo, try self.constU32(112)), try self.constU32(112), exp_lo);
        const shift = try self.op2(Op.i_sub, self.t_u32, try self.constU32(126), exp_c);
        const mant = try self.op2(Op.bitwise_or, self.t_u32, try self.op2(Op.bitwise_and, self.t_u32, abs_bits, try self.constU32(0x007F_FFFF)), try self.constU32(0x0080_0000));
        const round_bit = try self.op2(Op.shift_left_logical, self.t_u32, try self.constU32(1), try self.op2(Op.i_sub, self.t_u32, shift, try self.constU32(1)));
        const sticky_mask = try self.op2(Op.i_sub, self.t_u32, round_bit, try self.constU32(1));
        const sticky = try self.op3(Op.select, self.t_u32, try self.op2(Op.i_not_equal, self.t_bool, try self.op2(Op.bitwise_and, self.t_u32, mant, sticky_mask), try self.constU32(0)), try self.constU32(1), try self.constU32(0));
        const shifted = try self.op2(Op.shift_right_logical, self.t_u32, mant, shift);
        const has_rb = try self.op3(Op.select, self.t_u32, try self.op2(Op.i_not_equal, self.t_bool, try self.op2(Op.bitwise_and, self.t_u32, mant, round_bit), try self.constU32(0)), try self.constU32(1), try self.constU32(0));
        const lsb = try self.op2(Op.bitwise_and, self.t_u32, shifted, try self.constU32(1));
        const round_up = try self.op2(Op.bitwise_and, self.t_u32, has_rb, try self.op2(Op.bitwise_or, self.t_u32, sticky, lsb));
        const sub_non_tiny = try self.op2(Op.bitwise_or, self.t_u32, sign, try self.op2(Op.i_add, self.t_u32, shifted, round_up));
        const sub_out = try self.op3(Op.select, self.t_u32, is_tiny, sign, sub_non_tiny);

        const biased = try self.op2(Op.i_sub, self.t_u32, abs_bits, try self.constU32(0x3800_0000));
        const half_lsb = try self.op2(Op.bitwise_and, self.t_u32, try self.op2(Op.shift_right_logical, self.t_u32, biased, try self.constU32(13)), try self.constU32(1));
        const round_bias = try self.op2(Op.i_add, self.t_u32, try self.constU32(0x0FFF), half_lsb);
        const normal_out = try self.op2(Op.bitwise_or, self.t_u32, sign, try self.op2(Op.shift_right_logical, self.t_u32, try self.op2(Op.i_add, self.t_u32, biased, round_bias), try self.constU32(13)));

        const fin_out = try self.op3(Op.select, self.t_u32, is_sub, sub_out, normal_out);
        return self.op3(Op.select, self.t_u32, is_ovf, ovf_out, fin_out);
    }

    // ---- Coordinate boundary helpers ----

    fn emitClampCoord(self: *Builder, v: u32, dim: u32) !u32 {
        const hi = try self.op2(Op.i_sub, self.t_i32, dim, try self.constI32(1));
        return self.glsl3(Glsl.s_clamp, self.t_i32, v, try self.constI32(0), hi);
    }

    fn emitMirrorCoord(self: *Builder, v_in: u32, dim: u32) !u32 {
        const is_neg = try self.op2(Op.s_less_than, self.t_bool, v_in, try self.constI32(0));
        const v1 = try self.op3(Op.select, self.t_i32, is_neg, try self.op2(Op.i_sub, self.t_i32, try self.constI32(-1), v_in), v_in);
        const is_hi = try self.op2(Op.s_greater_than_equal, self.t_bool, v1, dim);
        const two_dim = try self.op2(Op.shift_left_logical, self.t_i32, dim, try self.constI32(1));
        const refl_hi = try self.op2(Op.i_sub, self.t_i32, try self.op2(Op.i_sub, self.t_i32, two_dim, try self.constI32(1)), v1);
        const v2 = try self.op3(Op.select, self.t_i32, is_hi, refl_hi, v1);
        return self.emitClampCoord(v2, dim);
    }

    fn emitRelCoord(self: *Builder, base: u32, delta: i32, dim: u32, mode: ast.BoundaryMode) !u32 {
        if (delta == 0) return base;
        if (mode == .clamp and delta >= -1_000_000_000 and delta <= 1_000_000_000) {
            const raw = try self.op2(Op.i_add, self.t_i32, base, try self.constI32(delta));
            return self.emitClampCoord(raw, dim);
        }
        const neg_dim = try self.op1(Op.s_negate, self.t_i32, dim);
        const eff_d = try self.glsl3(Glsl.s_clamp, self.t_i32, try self.constI32(delta), neg_dim, dim);
        const raw = try self.op2(Op.i_add, self.t_i32, base, eff_d);
        return switch (mode) {
            .clamp => self.emitClampCoord(raw, dim),
            .mirror => self.emitMirrorCoord(raw, dim),
        };
    }

    fn emitAbsCoord(self: *Builder, coord_id: u32, coord_ty: analysis_mod.ValueType, dim: u32, mode: ast.BoundaryMode) !u32 {
        if (coord_ty == .i32) {
            return switch (mode) {
                .clamp => self.emitClampCoord(coord_id, dim),
                .mirror => blk: {
                    const neg_dim = try self.op1(Op.s_negate, self.t_i32, dim);
                    const hi = try self.op2(Op.i_sub, self.t_i32, try self.op2(Op.shift_left_logical, self.t_i32, dim, try self.constI32(1)), try self.constI32(1));
                    const clamped = try self.glsl3(Glsl.s_clamp, self.t_i32, coord_id, neg_dim, hi);
                    break :blk self.emitMirrorCoord(clamped, dim);
                },
            };
        }
        const dim_f = try self.op1(Op.convert_s_to_f, self.t_f32, dim);
        return switch (mode) {
            .clamp => blk: {
                const hi = try self.fSub(dim_f, try self.constF32(1.0));
                const c = try self.minX86(try self.maxX86(coord_id, try self.constF32(0.0)), hi);
                break :blk self.emitClampCoord(try self.cvtRoundF32ToI32(c), dim);
            },
            .mirror => blk: {
                const lo = try self.fNeg(dim_f);
                const hi = try self.fSub(try self.fMul(try self.constF32(2.0), dim_f), try self.constF32(1.0));
                const c = try self.minX86(try self.maxX86(coord_id, lo), hi);
                break :blk self.emitMirrorCoord(try self.cvtRoundF32ToI32(c), dim);
            },
        };
    }

    fn emitSampleLoadAtIdx(self: *Builder, ptr_blk: u32, idx_u32: u32, fmt: ast.SampleFormat, out_ty: analysis_mod.ValueType) !u32 {
        const kind = bufKindForFmt(fmt);
        const bt = try self.initBufTypes(kind);
        const ep = self.fresh();
        try emit(&self.body, self.alloc, Op.access_chain, &.{ bt.ptr_elem_ty, ep, ptr_blk, try self.constI32(0), idx_u32 });
        const raw = self.fresh();
        try emit(&self.body, self.alloc, Op.load, &.{ bt.elem_ty, raw, ep, MemAccess.aligned, bufAlign(kind) });

        if (fmt.is_float) {
            if (fmt.bits_per_sample == 16) {
                if (self.hw_f16_load) {
                    const h = try self.op1(Op.bitcast, self.t_f16, raw);
                    return self.op1(Op.f_convert, self.t_f32, h);
                }
                const u32_bits = try self.op1(Op.u_convert, self.t_u32, raw);
                const pair = try self.glsl1(Glsl.unpack_half_2x16, self.t_v2f32, u32_bits);
                const f = self.fresh();
                try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_f32, f, pair, 0 });
                return f;
            }
            return raw;
        }
        if (fmt.bits_per_sample <= 16) {
            const u32_v = try self.op1(Op.u_convert, self.t_u32, raw);
            return switch (out_ty) {
                .i32 => self.op1(Op.bitcast, self.t_i32, u32_v),
                .f32 => self.op1(Op.convert_u_to_f, self.t_f32, u32_v),
            };
        }
        return switch (out_ty) {
            .i32 => raw,
            .f32 => self.op1(Op.convert_s_to_f, self.t_f32, raw),
        };
    }

    fn emitSampleLoad(self: *Builder, ptr_blk: u32, stride_u32: u32, x_i32: u32, y_i32: u32, fmt: ast.SampleFormat, out_ty: analysis_mod.ValueType) !u32 {
        const xu = try self.op1(Op.bitcast, self.t_u32, x_i32);
        const yu = try self.op1(Op.bitcast, self.t_u32, y_i32);
        const idx = try self.op2(Op.i_add, self.t_u32, try self.op2(Op.i_mul, self.t_u32, yu, stride_u32), xu);
        return self.emitSampleLoadAtIdx(ptr_blk, idx, fmt, out_ty);
    }

    /// Wide 2- or 4-pixel coalesced load (`LDG.16..128`).
    fn emitSampleLoadVecN(
        self: *Builder,
        scalar_ptr_blk: u32,
        stride_elems_u32: u32,
        gx_vn_u32: u32,
        gy_u32: u32,
        fmt: ast.SampleFormat,
        out_ty: analysis_mod.ValueType,
        vec_width: u8,
    ) ![4]u32 {
        const wkind = wideBufKindForFmt(fmt, vec_width);
        const wbt = try self.initBufTypes(wkind);
        const wptr = try self.op1(Op.bitcast, wbt.ptr_blk_ty, scalar_ptr_blk);
        const shift: u32 = if (vec_width == 4) 2 else 1;
        const stride_vn = try self.op2(Op.shift_right_logical, self.t_u32, stride_elems_u32, try self.constU32(shift));
        const idx = try self.op2(Op.i_add, self.t_u32, try self.op2(Op.i_mul, self.t_u32, gy_u32, stride_vn), gx_vn_u32);
        const ep = self.fresh();
        try emit(&self.body, self.alloc, Op.access_chain, &.{ wbt.ptr_elem_ty, ep, wptr, try self.constI32(0), idx });
        const raw = self.fresh();
        try emit(&self.body, self.alloc, Op.load, &.{ wbt.elem_ty, raw, ep, MemAccess.aligned, bufAlign(wkind) });

        var lanes: [4]u32 = .{ 0, 0, 0, 0 };
        if (vec_width == 2) {
            if (fmt.is_float) {
                if (fmt.bits_per_sample == 16) {
                    const p0 = try self.glsl1(Glsl.unpack_half_2x16, self.t_v2f32, raw);
                    for (0..2) |k| {
                        lanes[k] = self.fresh();
                        try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_f32, lanes[k], p0, @intCast(k) });
                    }
                    return lanes;
                }
                for (0..2) |k| {
                    lanes[k] = self.fresh();
                    try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_f32, lanes[k], raw, @intCast(k) });
                }
                return lanes;
            }
            if (fmt.bits_per_sample <= 8) {
                const u32_raw = try self.op1(Op.u_convert, self.t_u32, raw);
                const raw_u = [2]u32{
                    try self.op2(Op.bitwise_and, self.t_u32, u32_raw, try self.constU32(0xFF)),
                    try self.op2(Op.shift_right_logical, self.t_u32, u32_raw, try self.constU32(8)),
                };
                for (0..2) |k| {
                    lanes[k] = switch (out_ty) {
                        .i32 => try self.op1(Op.bitcast, self.t_i32, raw_u[k]),
                        .f32 => try self.op1(Op.convert_u_to_f, self.t_f32, raw_u[k]),
                    };
                }
                return lanes;
            }
            if (fmt.bits_per_sample <= 16) {
                const raw_u = [2]u32{
                    try self.op2(Op.bitwise_and, self.t_u32, raw, try self.constU32(0xFFFF)),
                    try self.op2(Op.shift_right_logical, self.t_u32, raw, try self.constU32(16)),
                };
                for (0..2) |k| {
                    lanes[k] = switch (out_ty) {
                        .i32 => try self.op1(Op.bitcast, self.t_i32, raw_u[k]),
                        .f32 => try self.op1(Op.convert_u_to_f, self.t_f32, raw_u[k]),
                    };
                }
                return lanes;
            }
            for (0..2) |k| {
                const iv = self.fresh();
                try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_i32, iv, raw, @intCast(k) });
                lanes[k] = switch (out_ty) {
                    .i32 => iv,
                    .f32 => try self.op1(Op.convert_s_to_f, self.t_f32, iv),
                };
            }
            return lanes;
        }

        if (fmt.is_float) {
            if (fmt.bits_per_sample == 16) {
                const w0 = self.fresh();
                try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_u32, w0, raw, 0 });
                const w1 = self.fresh();
                try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_u32, w1, raw, 1 });
                const p0 = try self.glsl1(Glsl.unpack_half_2x16, self.t_v2f32, w0);
                const p1 = try self.glsl1(Glsl.unpack_half_2x16, self.t_v2f32, w1);
                for (0..2) |k| {
                    lanes[k] = self.fresh();
                    try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_f32, lanes[k], p0, @intCast(k) });
                    lanes[k + 2] = self.fresh();
                    try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_f32, lanes[k + 2], p1, @intCast(k) });
                }
                return lanes;
            }
            for (0..4) |k| {
                lanes[k] = self.fresh();
                try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_f32, lanes[k], raw, @intCast(k) });
            }
            return lanes;
        }
        if (fmt.bits_per_sample <= 8) {
            const mask = try self.constU32(0xFF);
            for (0..4) |k| {
                const sh = if (k == 0) raw else try self.op2(Op.shift_right_logical, self.t_u32, raw, try self.constU32(@intCast(k * 8)));
                const u = if (k == 3) sh else try self.op2(Op.bitwise_and, self.t_u32, sh, mask);
                lanes[k] = switch (out_ty) {
                    .i32 => try self.op1(Op.bitcast, self.t_i32, u),
                    .f32 => try self.op1(Op.convert_u_to_f, self.t_f32, u),
                };
            }
            return lanes;
        }
        if (fmt.bits_per_sample <= 16) {
            const w0 = self.fresh();
            try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_u32, w0, raw, 0 });
            const w1 = self.fresh();
            try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_u32, w1, raw, 1 });
            const mask = try self.constU32(0xFFFF);
            const raw_u = [4]u32{
                try self.op2(Op.bitwise_and, self.t_u32, w0, mask),
                try self.op2(Op.shift_right_logical, self.t_u32, w0, try self.constU32(16)),
                try self.op2(Op.bitwise_and, self.t_u32, w1, mask),
                try self.op2(Op.shift_right_logical, self.t_u32, w1, try self.constU32(16)),
            };
            for (0..4) |k| {
                lanes[k] = switch (out_ty) {
                    .i32 => try self.op1(Op.bitcast, self.t_i32, raw_u[k]),
                    .f32 => try self.op1(Op.convert_u_to_f, self.t_f32, raw_u[k]),
                };
            }
            return lanes;
        }
        for (0..4) |k| {
            const iv = self.fresh();
            try emit(&self.body, self.alloc, Op.composite_extract, &.{ self.t_i32, iv, raw, @intCast(k) });
            lanes[k] = switch (out_ty) {
                .i32 => iv,
                .f32 => try self.op1(Op.convert_s_to_f, self.t_f32, iv),
            };
        }
        return lanes;
    }

    /// Encode one scalar output value to a `u32` (for 8/16-bit formats, including `f16` bits).
    fn emitEncodeSmallDstU32(self: *Builder, val_id: u32, val_ty: analysis_mod.ValueType, dst_fmt: ast.SampleFormat) !u32 {
        if (dst_fmt.is_float) {
            const fv = if (val_ty == .i32) try self.op1(Op.convert_s_to_f, self.t_f32, val_id) else val_id;
            return self.emitF32ToF16U32(fv);
        }
        const peak_i: i32 = @intCast(dst_fmt.peakInt());
        const clamped_i32 = if (val_ty == .i32)
            try self.glsl3(Glsl.s_clamp, self.t_i32, val_id, try self.constI32(0), try self.constI32(peak_i))
        else blk: {
            const peak_f = try self.constF32(dst_fmt.peakF32());
            const t = try self.minX86(val_id, peak_f);
            const c = try self.maxX86(t, try self.constF32(0.0));
            const iv = try self.cvtRoundF32ToI32(c);
            break :blk try self.glsl3(Glsl.s_clamp, self.t_i32, iv, try self.constI32(0), try self.constI32(peak_i));
        };
        return self.op1(Op.bitcast, self.t_u32, clamped_i32);
    }

    fn emitSampleStore(self: *Builder, dst_ptr_blk: u32, dst_idx_u32: u32, val_id: u32, val_ty: analysis_mod.ValueType, dst_fmt: ast.SampleFormat, opt_int: bool) !void {
        const kind = bufKindForFmt(dst_fmt);
        const bt = try self.initBufTypes(kind);
        const ep = self.fresh();
        try emit(&self.body, self.alloc, Op.access_chain, &.{ bt.ptr_elem_ty, ep, dst_ptr_blk, try self.constI32(0), dst_idx_u32 });

        const store_val: u32 = if (dst_fmt.is_float) blk: {
            const fv = if (val_ty == .i32) try self.op1(Op.convert_s_to_f, self.t_f32, val_id) else val_id;
            if (dst_fmt.bits_per_sample == 16) {
                if (self.hw_f16_rte) {
                    const h = try self.op1(Op.f_convert, self.t_f16, fv);
                    break :blk try self.op1(Op.bitcast, self.t_u16, h);
                }
                const u = try self.emitF32ToF16U32(fv);
                break :blk try self.op1(Op.u_convert, self.t_u16, u);
            }
            break :blk fv;
        } else if (dst_fmt.bits_per_sample == 32) blk: {
            if (val_ty == .i32) {
                break :blk if (opt_int) val_id else try self.glsl2(Glsl.s_max, self.t_i32, val_id, try self.constI32(0));
            }
            const peak_f = try self.constF32(dst_fmt.peakF32());
            const t = try self.minX86(val_id, peak_f);
            const c = try self.maxX86(t, try self.constF32(0.0));
            const iv = try self.cvtRoundF32ToI32(c);
            break :blk try self.glsl2(Glsl.s_max, self.t_i32, iv, try self.constI32(0));
        } else blk: {
            const u32_v = try self.emitEncodeSmallDstU32(val_id, val_ty, dst_fmt);
            break :blk try self.op1(Op.u_convert, bt.elem_ty, u32_v);
        };

        try emit(&self.body, self.alloc, Op.store, &.{ ep, store_val, MemAccess.aligned, bufAlign(kind) });
    }

    fn emitEncodeI32Dst(self: *Builder, val_id: u32, val_ty: analysis_mod.ValueType, dst_fmt: ast.SampleFormat, opt_int: bool) !u32 {
        if (val_ty == .i32) {
            return if (opt_int) val_id else self.glsl2(Glsl.s_max, self.t_i32, val_id, try self.constI32(0));
        }
        const peak_f = try self.constF32(dst_fmt.peakF32());
        const t = try self.minX86(val_id, peak_f);
        const c = try self.maxX86(t, try self.constF32(0.0));
        const iv = try self.cvtRoundF32ToI32(c);
        return self.glsl2(Glsl.s_max, self.t_i32, iv, try self.constI32(0));
    }

    fn ensureV2F16(self: *Builder) !u32 {
        if (self.t_v2f16 == 0) {
            self.t_v2f16 = self.fresh();
            try emit(&self.types_consts, self.alloc, Op.type_vector, &.{ self.t_v2f16, self.t_f16, 2 });
        }
        return self.t_v2f16;
    }

    fn emitSampleStoreVecN(
        self: *Builder,
        scalar_dst_ptr: u32,
        dst_stride_elems_u32: u32,
        gx_vn_u32: u32,
        gy_u32: u32,
        lane_vals: [4]u32,
        val_ty: analysis_mod.ValueType,
        dst_fmt: ast.SampleFormat,
        opt_int: bool,
        vec_width: u8,
    ) !void {
        const wkind = wideBufKindForFmt(dst_fmt, vec_width);
        const wbt = try self.initBufTypes(wkind);
        const wptr = try self.op1(Op.bitcast, wbt.ptr_blk_ty, scalar_dst_ptr);
        const shift: u32 = if (vec_width == 4) 2 else 1;
        const stride_vn = try self.op2(Op.shift_right_logical, self.t_u32, dst_stride_elems_u32, try self.constU32(shift));
        const idx = try self.op2(Op.i_add, self.t_u32, try self.op2(Op.i_mul, self.t_u32, gy_u32, stride_vn), gx_vn_u32);
        const ep = self.fresh();
        try emit(&self.body, self.alloc, Op.access_chain, &.{ wbt.ptr_elem_ty, ep, wptr, try self.constI32(0), idx });

        if (dst_fmt.is_float and dst_fmt.bits_per_sample == 32) {
            var fv: [4]u32 = .{ 0, 0, 0, 0 };
            for (0..vec_width) |k| {
                fv[k] = if (val_ty == .i32) try self.op1(Op.convert_s_to_f, self.t_f32, lane_vals[k]) else lane_vals[k];
            }
            const vec = self.fresh();
            if (vec_width == 2) {
                try emit(&self.body, self.alloc, Op.composite_construct, &.{ self.t_v2f32, vec, fv[0], fv[1] });
                try emit(&self.body, self.alloc, Op.store, &.{ ep, vec, MemAccess.aligned, 8 });
            } else {
                try emit(&self.body, self.alloc, Op.composite_construct, &.{ self.t_v4f32, vec, fv[0], fv[1], fv[2], fv[3] });
                try emit(&self.body, self.alloc, Op.store, &.{ ep, vec, MemAccess.aligned, 16 });
            }
            return;
        }

        if (!dst_fmt.is_float and dst_fmt.bits_per_sample == 32) {
            var iv: [4]u32 = .{ 0, 0, 0, 0 };
            for (0..vec_width) |k| {
                iv[k] = try self.emitEncodeI32Dst(lane_vals[k], val_ty, dst_fmt, opt_int);
            }
            const vec = self.fresh();
            if (vec_width == 2) {
                try emit(&self.body, self.alloc, Op.composite_construct, &.{ self.t_v2i32, vec, iv[0], iv[1] });
                try emit(&self.body, self.alloc, Op.store, &.{ ep, vec, MemAccess.aligned, 8 });
            } else {
                try emit(&self.body, self.alloc, Op.composite_construct, &.{ self.t_v4i32, vec, iv[0], iv[1], iv[2], iv[3] });
                try emit(&self.body, self.alloc, Op.store, &.{ ep, vec, MemAccess.aligned, 16 });
            }
            return;
        }

        // Fast hardware vector f32 -> f16 RTE pack for vec2 via OpFConvert %v2half + OpBitcast %u32.
        if (vec_width == 2 and dst_fmt.is_float and dst_fmt.bits_per_sample == 16 and self.hw_f16_rte) {
            const f0 = if (val_ty == .i32) try self.op1(Op.convert_s_to_f, self.t_f32, lane_vals[0]) else lane_vals[0];
            const f1 = if (val_ty == .i32) try self.op1(Op.convert_s_to_f, self.t_f32, lane_vals[1]) else lane_vals[1];
            const vf = self.fresh();
            try emit(&self.body, self.alloc, Op.composite_construct, &.{ self.t_v2f32, vf, f0, f1 });
            const vh = try self.op1(Op.f_convert, try self.ensureV2F16(), vf);
            const packed2 = try self.op1(Op.bitcast, self.t_u32, vh);
            try emit(&self.body, self.alloc, Op.store, &.{ ep, packed2, MemAccess.aligned, 4 });
            return;
        }

        var enc: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..vec_width) |k| {
            enc[k] = try self.emitEncodeSmallDstU32(lane_vals[k], val_ty, dst_fmt);
        }

        if (vec_width == 2) {
            if (dst_fmt.bytesPerSample() == 1) {
                const p01 = try self.op2(Op.bitwise_or, self.t_u32, enc[0], try self.op2(Op.shift_left_logical, self.t_u32, enc[1], try self.constU32(8)));
                const p16 = try self.op1(Op.u_convert, self.t_u16, p01);
                try emit(&self.body, self.alloc, Op.store, &.{ ep, p16, MemAccess.aligned, 2 });
            } else {
                const p01 = try self.op2(Op.bitwise_or, self.t_u32, enc[0], try self.op2(Op.shift_left_logical, self.t_u32, enc[1], try self.constU32(16)));
                try emit(&self.body, self.alloc, Op.store, &.{ ep, p01, MemAccess.aligned, 4 });
            }
            return;
        }

        if (dst_fmt.bytesPerSample() == 1) {
            const b01 = try self.op2(Op.bitwise_or, self.t_u32, enc[0], try self.op2(Op.shift_left_logical, self.t_u32, enc[1], try self.constU32(8)));
            const b23 = try self.op2(Op.bitwise_or, self.t_u32, try self.op2(Op.shift_left_logical, self.t_u32, enc[2], try self.constU32(16)), try self.op2(Op.shift_left_logical, self.t_u32, enc[3], try self.constU32(24)));
            const packed4 = try self.op2(Op.bitwise_or, self.t_u32, b01, b23);
            try emit(&self.body, self.alloc, Op.store, &.{ ep, packed4, MemAccess.aligned, 4 });
        } else {
            const lo = try self.op2(Op.bitwise_or, self.t_u32, enc[0], try self.op2(Op.shift_left_logical, self.t_u32, enc[1], try self.constU32(16)));
            const hi = try self.op2(Op.bitwise_or, self.t_u32, enc[2], try self.op2(Op.shift_left_logical, self.t_u32, enc[3], try self.constU32(16)));
            const vec = self.fresh();
            try emit(&self.body, self.alloc, Op.composite_construct, &.{ self.t_v2u32, vec, lo, hi });
            try emit(&self.body, self.alloc, Op.store, &.{ ep, vec, MemAccess.aligned, 8 });
        }
    }

    fn emitDagEval(
        self: *Builder,
        key: *const gpu_ir.ShaderKey,
        gx_i32: u32,
        gy_i32: u32,
        width_i32: u32,
        height_i32: u32,
        clip_ptrs: []const u32,
        clip_strides: []const u32,
        uniform_ids: []const u32,
        preloaded_clips: ?[]const u32,
        smem: ?SmemCtx,
    ) !u32 {
        const vals = try self.alloc.alloc(u32, key.nodes.len);
        defer self.alloc.free(vals);

        const asF32 = struct {
            fn run(bld: *Builder, id: u32, ty: analysis_mod.ValueType) !u32 {
                return if (ty == .f32) id else bld.op1(Op.convert_s_to_f, bld.t_f32, id);
            }
        }.run;

        const toBoolF32 = struct {
            fn run(bld: *Builder, id: u32) !u32 {
                return bld.op2(Op.f_ord_greater_than, bld.t_bool, id, try bld.constF32(0.0));
            }
        }.run;

        // Small per-evaluation caches to deduplicate relative coords & row-stride multiplies on 3x3+ stencils.
        const RelCoordEntry = struct { delta: i32, mode: ast.BoundaryMode, id: u32 };
        const RowOffEntry = struct { clip: u16, sy_id: u32, off_u32: u32 };
        var rel_x_cache: [16]RelCoordEntry = undefined;
        var rel_x_len: usize = 0;
        var rel_y_cache: [16]RelCoordEntry = undefined;
        var rel_y_len: usize = 0;
        var row_off_cache: [16]RowOffEntry = undefined;
        var row_off_len: usize = 0;

        for (key.nodes, key.value_types, 0..) |node, out_ty, idx| {
            vals[idx] = switch (node) {
                .load_uniform => |u| uniform_ids[u.slot],
                .const_f32 => |v| try self.constF32(v),
                .const_i32 => |v| switch (out_ty) {
                    .i32 => try self.constI32(v),
                    .f32 => try self.constF32(@floatFromInt(v)),
                },
                .coord_x => switch (out_ty) {
                    .i32 => gx_i32,
                    .f32 => try self.op1(Op.convert_s_to_f, self.t_f32, gx_i32),
                },
                .coord_y => switch (out_ty) {
                    .i32 => gy_i32,
                    .f32 => try self.op1(Op.convert_s_to_f, self.t_f32, gy_i32),
                },
                .load_clip => |ci| blk: {
                    if (preloaded_clips) |pc| break :blk pc[ci];
                    if (smem) |sm| {
                        if (sm.spec.clip == ci) {
                            const tx = try self.op2(Op.i_add, self.t_i32, sm.lx_i32, try self.constI32(sm.spec.left));
                            const ty_c = try self.op2(Op.i_add, self.t_i32, sm.ly_i32, try self.constI32(sm.spec.up));
                            const sidx = try self.op2(Op.i_add, self.t_i32, try self.op2(Op.i_mul, self.t_i32, ty_c, try self.constI32(@intCast(sm.spec.tile_stride))), tx);
                            const sp = self.fresh();
                            try emit(&self.body, self.alloc, Op.access_chain, &.{ sm.ptr_elem_ty, sp, sm.smem_var, sidx });
                            break :blk try self.op1(Op.load, if (sm.spec.is_i32) self.t_i32 else self.t_f32, sp);
                        }
                    }
                    const row_off: u32 = row_blk: {
                        for (row_off_cache[0..row_off_len]) |e| {
                            if (e.clip == ci and e.sy_id == gy_i32) break :row_blk e.off_u32;
                        }
                        const yu = try self.op1(Op.bitcast, self.t_u32, gy_i32);
                        const off = try self.op2(Op.i_mul, self.t_u32, yu, clip_strides[ci]);
                        if (row_off_len < row_off_cache.len) {
                            row_off_cache[row_off_len] = .{ .clip = ci, .sy_id = gy_i32, .off_u32 = off };
                            row_off_len += 1;
                        }
                        break :row_blk off;
                    };
                    const xu = try self.op1(Op.bitcast, self.t_u32, gx_i32);
                    const sidx = try self.op2(Op.i_add, self.t_u32, row_off, xu);
                    break :blk try self.emitSampleLoadAtIdx(clip_ptrs[ci], sidx, key.src_fmts[ci], out_ty);
                },
                .load_rel => |r| blk: {
                    if (smem) |sm| {
                        if (sm.spec.clip == r.clip) {
                            const tx = try self.op2(Op.i_add, self.t_i32, sm.lx_i32, try self.constI32(sm.spec.left + r.dx));
                            const ty_c = try self.op2(Op.i_add, self.t_i32, sm.ly_i32, try self.constI32(sm.spec.up + r.dy));
                            const sidx = try self.op2(Op.i_add, self.t_i32, try self.op2(Op.i_mul, self.t_i32, ty_c, try self.constI32(@intCast(sm.spec.tile_stride))), tx);
                            const sp = self.fresh();
                            try emit(&self.body, self.alloc, Op.access_chain, &.{ sm.ptr_elem_ty, sp, sm.smem_var, sidx });
                            break :blk try self.op1(Op.load, if (sm.spec.is_i32) self.t_i32 else self.t_f32, sp);
                        }
                    }
                    const sx: u32 = if (r.dx == 0) gx_i32 else x_blk: {
                        for (rel_x_cache[0..rel_x_len]) |e| {
                            if (e.delta == r.dx and e.mode == r.mode) break :x_blk e.id;
                        }
                        const id = try self.emitRelCoord(gx_i32, r.dx, width_i32, r.mode);
                        if (rel_x_len < rel_x_cache.len) {
                            rel_x_cache[rel_x_len] = .{ .delta = r.dx, .mode = r.mode, .id = id };
                            rel_x_len += 1;
                        }
                        break :x_blk id;
                    };
                    const sy: u32 = if (r.dy == 0) gy_i32 else y_blk: {
                        for (rel_y_cache[0..rel_y_len]) |e| {
                            if (e.delta == r.dy and e.mode == r.mode) break :y_blk e.id;
                        }
                        const id = try self.emitRelCoord(gy_i32, r.dy, height_i32, r.mode);
                        if (rel_y_len < rel_y_cache.len) {
                            rel_y_cache[rel_y_len] = .{ .delta = r.dy, .mode = r.mode, .id = id };
                            rel_y_len += 1;
                        }
                        break :y_blk id;
                    };
                    const row_off: u32 = row_blk: {
                        for (row_off_cache[0..row_off_len]) |e| {
                            if (e.clip == r.clip and e.sy_id == sy) break :row_blk e.off_u32;
                        }
                        const yu = try self.op1(Op.bitcast, self.t_u32, sy);
                        const off = try self.op2(Op.i_mul, self.t_u32, yu, clip_strides[r.clip]);
                        if (row_off_len < row_off_cache.len) {
                            row_off_cache[row_off_len] = .{ .clip = r.clip, .sy_id = sy, .off_u32 = off };
                            row_off_len += 1;
                        }
                        break :row_blk off;
                    };
                    const xu = try self.op1(Op.bitcast, self.t_u32, sx);
                    const sidx = try self.op2(Op.i_add, self.t_u32, row_off, xu);
                    break :blk try self.emitSampleLoadAtIdx(clip_ptrs[r.clip], sidx, key.src_fmts[r.clip], out_ty);
                },
                .load_abs => |la| blk: {
                    const sx = try self.emitAbsCoord(vals[la.x], key.value_types[la.x], width_i32, la.mode);
                    const sy = try self.emitAbsCoord(vals[la.y], key.value_types[la.y], height_i32, la.mode);
                    break :blk try self.emitSampleLoad(clip_ptrs[la.clip], clip_strides[la.clip], sx, sy, key.src_fmts[la.clip], out_ty);
                },
                .unary => |u| blk: {
                    const ta = key.value_types[u.a];
                    const va = vals[u.a];
                    if (out_ty == .i32) {
                        if (ta == .i32) {
                            break :blk switch (u.op) {
                                .neg => try self.op1(Op.s_negate, self.t_i32, va),
                                // `SAbs` of a negated/offset 0/1 select followed by int->float is miscompiled by NVIDIA drivers.
                                .abs => abs_blk: {
                                    const m = try self.op3(
                                        Op.select,
                                        self.t_i32,
                                        try self.op2(Op.s_less_than, self.t_bool, va, try self.constI32(0)),
                                        try self.constI32(-1),
                                        try self.constI32(0),
                                    );
                                    break :abs_blk try self.op2(Op.i_sub, self.t_i32, try self.op2(Op.bitwise_xor, self.t_i32, va, m), m);
                                },
                                .sgn => b2: {
                                    const pos = try self.op3(Op.select, self.t_i32, try self.op2(Op.s_greater_than, self.t_bool, va, try self.constI32(0)), try self.constI32(1), try self.constI32(0));
                                    const neg = try self.op3(Op.select, self.t_i32, try self.op2(Op.s_less_than, self.t_bool, va, try self.constI32(0)), try self.constI32(1), try self.constI32(0));
                                    break :b2 try self.op2(Op.i_sub, self.t_i32, pos, neg);
                                },
                                .not => try self.op3(Op.select, self.t_i32, try self.op2(Op.s_less_than_equal, self.t_bool, va, try self.constI32(0)), try self.constI32(1), try self.constI32(0)),
                                .bitnot => try self.op1(Op.bit_not, self.t_i32, va),
                                .to_i32 => va,
                                else => unreachable,
                            };
                        } else {
                            break :blk switch (u.op) {
                                .not => try self.op3(Op.select, self.t_i32, try self.op2(Op.f_ord_less_than_equal, self.t_bool, va, try self.constF32(0.0)), try self.constI32(1), try self.constI32(0)),
                                .bitnot => try self.op1(Op.bit_not, self.t_i32, try self.cvtRoundF32ToI32(va)),
                                .to_i32 => try self.op1(Op.convert_f_to_s, self.t_i32, try self.glsl1(Glsl.round_even, self.t_f32, va)),
                                else => unreachable,
                            };
                        }
                    }
                    const fa = try asF32(self, va, ta);
                    break :blk switch (u.op) {
                        .neg => try self.fNeg(fa),
                        .abs => try self.fAbsBitwise(fa),
                        .sqrt => try self.sqrtRefined(try self.maxX86(fa, try self.constF32(0.0))),
                        .rsqrt => b2: {
                            const c1 = try self.maxX86(fa, try self.constF32(interp.flt_min_f32));
                            const c2 = try self.minX86(c1, try self.constF32(interp.flt_max_f32));
                            break :b2 try self.fDiv(try self.constF32(1.0), try self.sqrtRefined(c2));
                        },
                        .sgn => b2: {
                            const pos = try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_greater_than, self.t_bool, fa, try self.constF32(0.0)), try self.constF32(1.0), try self.constF32(0.0));
                            const neg = try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_less_than, self.t_bool, fa, try self.constF32(0.0)), try self.constF32(1.0), try self.constF32(0.0));
                            break :b2 try self.fSub(pos, neg);
                        },
                        .trunc => try self.glsl1(Glsl.trunc, self.t_f32, fa),
                        .floor => try self.glsl1(Glsl.floor, self.t_f32, fa),
                        .ceil => try self.glsl1(Glsl.ceil, self.t_f32, fa),
                        .round => try self.glsl1(Glsl.round_even, self.t_f32, fa),
                        .not => try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_less_than_equal, self.t_bool, fa, try self.constF32(0.0)), try self.constF32(1.0), try self.constF32(0.0)),
                        .bitnot => try self.op1(Op.convert_s_to_f, self.t_f32, try self.op1(Op.bit_not, self.t_i32, try self.cvtRoundF32ToI32(fa))),
                        .exp => try self.emitExp(fa),
                        .exp2 => try self.emitExp2(fa),
                        .log => try self.emitLog(fa),
                        .log2 => try self.emitLog2(fa),
                        .sin => try self.emitSin(fa),
                        .cos => try self.emitCos(fa),
                        .tan => try self.emitTan(fa),
                        .atan => try self.emitAtan(fa),
                        .asin => try self.emitAsin(fa),
                        .acos => try self.emitAcos(fa),
                        .to_f32 => fa,
                        .to_i32 => try self.glsl1(Glsl.round_even, self.t_f32, fa),
                    };
                },
                .binary => |bin| blk: {
                    const ta = key.value_types[bin.a];
                    const tb = key.value_types[bin.b];
                    const va = vals[bin.a];
                    const vb = vals[bin.b];
                    if (out_ty == .i32) {
                        if (ta == .i32 and tb == .i32) {
                            break :blk switch (bin.op) {
                                .add => try self.op2(Op.i_add, self.t_i32, va, vb),
                                .sub => try self.op2(Op.i_sub, self.t_i32, va, vb),
                                .mul => try self.op2(Op.i_mul, self.t_i32, va, vb),
                                .min => try self.glsl2(Glsl.s_min, self.t_i32, va, vb),
                                .max => try self.glsl2(Glsl.s_max, self.t_i32, va, vb),
                                .lt => try self.op3(Op.select, self.t_i32, try self.op2(Op.s_less_than, self.t_bool, va, vb), try self.constI32(1), try self.constI32(0)),
                                .le => try self.op3(Op.select, self.t_i32, try self.op2(Op.s_less_than_equal, self.t_bool, va, vb), try self.constI32(1), try self.constI32(0)),
                                .gt => try self.op3(Op.select, self.t_i32, try self.op2(Op.s_greater_than, self.t_bool, va, vb), try self.constI32(1), try self.constI32(0)),
                                .ge => try self.op3(Op.select, self.t_i32, try self.op2(Op.s_greater_than_equal, self.t_bool, va, vb), try self.constI32(1), try self.constI32(0)),
                                .eq => try self.op3(Op.select, self.t_i32, try self.op2(Op.i_equal, self.t_bool, va, vb), try self.constI32(1), try self.constI32(0)),
                                .and_op => b2: {
                                    const ca = try self.op2(Op.s_greater_than, self.t_bool, va, try self.constI32(0));
                                    const cb = try self.op2(Op.s_greater_than, self.t_bool, vb, try self.constI32(0));
                                    break :b2 try self.op3(Op.select, self.t_i32, try self.op2(Op.logical_and, self.t_bool, ca, cb), try self.constI32(1), try self.constI32(0));
                                },
                                .or_op => b2: {
                                    const ca = try self.op2(Op.s_greater_than, self.t_bool, va, try self.constI32(0));
                                    const cb = try self.op2(Op.s_greater_than, self.t_bool, vb, try self.constI32(0));
                                    break :b2 try self.op3(Op.select, self.t_i32, try self.op2(Op.logical_or, self.t_bool, ca, cb), try self.constI32(1), try self.constI32(0));
                                },
                                .xor_op => b2: {
                                    const ca = try self.op2(Op.s_greater_than, self.t_bool, va, try self.constI32(0));
                                    const cb = try self.op2(Op.s_greater_than, self.t_bool, vb, try self.constI32(0));
                                    break :b2 try self.op3(Op.select, self.t_i32, try self.op2(Op.logical_not_equal, self.t_bool, ca, cb), try self.constI32(1), try self.constI32(0));
                                },
                                .bitand => try self.op2(Op.bitwise_and, self.t_i32, va, vb),
                                .bitor => try self.op2(Op.bitwise_or, self.t_i32, va, vb),
                                .bitxor => try self.op2(Op.bitwise_xor, self.t_i32, va, vb),
                                else => unreachable,
                            };
                        } else {
                            const fa = try asF32(self, va, ta);
                            const fb = try asF32(self, vb, tb);
                            break :blk switch (bin.op) {
                                .lt => try self.op3(Op.select, self.t_i32, try self.op2(Op.f_ord_less_than, self.t_bool, fa, fb), try self.constI32(1), try self.constI32(0)),
                                .le => try self.op3(Op.select, self.t_i32, try self.op2(Op.f_ord_less_than_equal, self.t_bool, fa, fb), try self.constI32(1), try self.constI32(0)),
                                .gt => try self.op3(Op.select, self.t_i32, try self.op2(Op.f_ord_greater_than, self.t_bool, fa, fb), try self.constI32(1), try self.constI32(0)),
                                .ge => try self.op3(Op.select, self.t_i32, try self.op2(Op.f_ord_greater_than_equal, self.t_bool, fa, fb), try self.constI32(1), try self.constI32(0)),
                                .eq => try self.op3(Op.select, self.t_i32, try self.op2(Op.f_ord_equal, self.t_bool, fa, fb), try self.constI32(1), try self.constI32(0)),
                                .and_op => try self.op3(Op.select, self.t_i32, try self.op2(Op.logical_and, self.t_bool, try toBoolF32(self, fa), try toBoolF32(self, fb)), try self.constI32(1), try self.constI32(0)),
                                .or_op => try self.op3(Op.select, self.t_i32, try self.op2(Op.logical_or, self.t_bool, try toBoolF32(self, fa), try toBoolF32(self, fb)), try self.constI32(1), try self.constI32(0)),
                                .xor_op => try self.op3(Op.select, self.t_i32, try self.op2(Op.logical_not_equal, self.t_bool, try toBoolF32(self, fa), try toBoolF32(self, fb)), try self.constI32(1), try self.constI32(0)),
                                .bitand => try self.op2(Op.bitwise_and, self.t_i32, try self.cvtRoundF32ToI32(fa), try self.cvtRoundF32ToI32(fb)),
                                .bitor => try self.op2(Op.bitwise_or, self.t_i32, try self.cvtRoundF32ToI32(fa), try self.cvtRoundF32ToI32(fb)),
                                .bitxor => try self.op2(Op.bitwise_xor, self.t_i32, try self.cvtRoundF32ToI32(fa), try self.cvtRoundF32ToI32(fb)),
                                else => unreachable,
                            };
                        }
                    }
                    const fa = try asF32(self, va, ta);
                    const fb = try asF32(self, vb, tb);
                    break :blk switch (bin.op) {
                        .add => try self.fAdd(fa, fb),
                        .sub => try self.fSub(fa, fb),
                        .mul => try self.fMul(fa, fb),
                        .div => try self.fDiv(fa, fb),
                        .mod => b2: {
                            const q = try self.glsl1(Glsl.trunc, self.t_f32, try self.fDiv(fa, fb));
                            break :b2 try self.fSub(fa, try self.fMul(q, fb));
                        },
                        .min => try self.minX86(fa, fb),
                        .max => try self.maxX86(fa, fb),
                        .pow => try self.emitPow(fa, fb),
                        .atan2 => try self.emitAtan2(fa, fb),
                        .copysign => b2: {
                            const ab = try self.op1(Op.bitcast, self.t_u32, fa);
                            const bb = try self.op1(Op.bitcast, self.t_u32, fb);
                            const mag = try self.op2(Op.bitwise_and, self.t_u32, ab, try self.constU32(0x7FFF_FFFF));
                            const sgn = try self.op2(Op.bitwise_and, self.t_u32, bb, try self.constU32(0x8000_0000));
                            break :b2 try self.op1(Op.bitcast, self.t_f32, try self.op2(Op.bitwise_or, self.t_u32, mag, sgn));
                        },
                        .lt => try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_less_than, self.t_bool, fa, fb), try self.constF32(1.0), try self.constF32(0.0)),
                        .le => try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_less_than_equal, self.t_bool, fa, fb), try self.constF32(1.0), try self.constF32(0.0)),
                        .gt => try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_greater_than, self.t_bool, fa, fb), try self.constF32(1.0), try self.constF32(0.0)),
                        .ge => try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_greater_than_equal, self.t_bool, fa, fb), try self.constF32(1.0), try self.constF32(0.0)),
                        .eq => try self.op3(Op.select, self.t_f32, try self.op2(Op.f_ord_equal, self.t_bool, fa, fb), try self.constF32(1.0), try self.constF32(0.0)),
                        .and_op => try self.op3(Op.select, self.t_f32, try self.op2(Op.logical_and, self.t_bool, try toBoolF32(self, fa), try toBoolF32(self, fb)), try self.constF32(1.0), try self.constF32(0.0)),
                        .or_op => try self.op3(Op.select, self.t_f32, try self.op2(Op.logical_or, self.t_bool, try toBoolF32(self, fa), try toBoolF32(self, fb)), try self.constF32(1.0), try self.constF32(0.0)),
                        .xor_op => try self.op3(Op.select, self.t_f32, try self.op2(Op.logical_not_equal, self.t_bool, try toBoolF32(self, fa), try toBoolF32(self, fb)), try self.constF32(1.0), try self.constF32(0.0)),
                        .bitand => try self.op1(Op.convert_s_to_f, self.t_f32, try self.op2(Op.bitwise_and, self.t_i32, try self.cvtRoundF32ToI32(fa), try self.cvtRoundF32ToI32(fb))),
                        .bitor => try self.op1(Op.convert_s_to_f, self.t_f32, try self.op2(Op.bitwise_or, self.t_i32, try self.cvtRoundF32ToI32(fa), try self.cvtRoundF32ToI32(fb))),
                        .bitxor => try self.op1(Op.convert_s_to_f, self.t_f32, try self.op2(Op.bitwise_xor, self.t_i32, try self.cvtRoundF32ToI32(fa), try self.cvtRoundF32ToI32(fb))),
                    };
                },
                .ternary => |t| blk: {
                    const ta = key.value_types[t.a];
                    const tb = key.value_types[t.b];
                    const tc = key.value_types[t.c];
                    const va = vals[t.a];
                    const vb = vals[t.b];
                    const vc = vals[t.c];
                    if (t.op == .select) {
                        const cond = if (ta == .i32)
                            try self.op2(Op.s_greater_than, self.t_bool, va, try self.constI32(0))
                        else
                            try toBoolF32(self, va);
                        if (out_ty == .i32) {
                            break :blk try self.op3(Op.select, self.t_i32, cond, vb, vc);
                        }
                        break :blk try self.op3(Op.select, self.t_f32, cond, try asF32(self, vb, tb), try asF32(self, vc, tc));
                    }
                    const fa = try asF32(self, va, ta);
                    const fb = try asF32(self, vb, tb);
                    const fc = try asF32(self, vc, tc);
                    break :blk switch (t.op) {
                        .fmadd => try self.fma(fa, fb, fc),
                        .fmsub => try self.fma(fa, fb, try self.fNeg(fc)),
                        .fnmadd => try self.fnma(fa, fb, fc),
                        .fnmsub => try self.fnma(fa, fb, try self.fNeg(fc)),
                        .select, .linstep => unreachable,
                    };
                },
            };
        }
        return vals[key.root];
    }
};

/// Emit a complete SPIR-V 1.6 compute module (`main`) for `key`. Caller owns returned `[]u32`.
pub fn emitSpirv(
    allocator: std.mem.Allocator,
    key: *const gpu_ir.ShaderKey,
    opts: EmitOptions,
) std.mem.Allocator.Error![]u32 {
    const use_hw_f16_rte = opts.hw_f16_rte and key.dst_fmt.is_float and key.dst_fmt.bits_per_sample == 16;
    var any_f16_src = false;
    for (key.src_fmts) |sf| {
        if (sf.is_float and sf.bits_per_sample == 16) {
            any_f16_src = true;
            break;
        }
    }
    const use_hw_f16_load = (opts.shader_float_16 or opts.hw_f16_rte) and any_f16_src;
    const use_denorm_preserve_f16 = (use_hw_f16_rte or use_hw_f16_load) and opts.denorm_preserve_f16;
    const smem_spec: ?SmemTileSpec = if (key.smem_clip) |ci|
        buildSmemTileSpec(key, ci, opts.wg_x, opts.wg_y, 65535, 65535)
    else
        null;
    const vec_w: u8 = if (smem_spec == null and (key.vec_width == 2 or key.vec_width == 4)) key.vec_width else 1;

    var b: Builder = .{
        .alloc = allocator,
        .hw_f16_load = use_hw_f16_load,
        .hw_f16_rte = use_hw_f16_rte,
    };
    defer b.deinit();

    // Capabilities & GLSL.std.450 import
    try b.addCap(Cap.shader);
    try b.addCap(Cap.physical_storage_buffer_addresses);
    if (opts.signed_zero_inf_nan_preserve_f32) {
        try b.addCap(Cap.signed_zero_inf_nan_preserve);
    }
    if (use_hw_f16_rte or use_hw_f16_load) {
        try b.addCap(Cap.float16);
    }
    if (use_hw_f16_rte) {
        try b.addCap(Cap.rounding_mode_rte);
    }
    if (use_denorm_preserve_f16) {
        try b.addCap(Cap.denorm_preserve);
    }

    b.glsl_id = b.fresh();
    try Builder.emitStr(&b.ext_imports, allocator, Op.ext_inst_import, &.{b.glsl_id}, "GLSL.std.450", &.{});

    // Core scalar/vector types
    b.t_void = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_void, &.{b.t_void});
    b.t_bool = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_bool, &.{b.t_bool});
    b.t_u32 = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_int, &.{ b.t_u32, 32, 0 });
    b.t_i32 = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_int, &.{ b.t_i32, 32, 1 });
    if (use_hw_f16_rte or use_hw_f16_load) {
        b.t_f16 = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_float, &.{ b.t_f16, 16 });
    }
    b.t_f32 = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_float, &.{ b.t_f32, 32 });
    b.t_v2f32 = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_vector, &.{ b.t_v2f32, b.t_f32, 2 });
    b.t_v3u32 = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_vector, &.{ b.t_v3u32, b.t_u32, 3 });
    b.t_ptr_in_v3u32 = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ b.t_ptr_in_v3u32, Storage.input, b.t_v3u32 });
    b.t_fn_void = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_function, &.{ b.t_fn_void, b.t_void });

    // Pre-declare BDA buffer types (scalar + wide when vec2/vec4).
    const dst_bt = try b.initBufTypes(bufKindForFmt(key.dst_fmt));
    if (vec_w > 1) _ = try b.initBufTypes(wideBufKindForFmt(key.dst_fmt, vec_w));

    const src_bts = try allocator.alloc(BufTypes, key.src_fmts.len);
    defer allocator.free(src_bts);
    for (key.src_fmts, 0..) |sf, ci| {
        src_bts[ci] = try b.initBufTypes(bufKindForFmt(sf));
        if (vec_w > 1) _ = try b.initBufTypes(wideBufKindForFmt(sf, vec_w));
    }

    const abi = AbiLayout.compute(key.src_fmts.len, key.num_uniforms);

    var table_blk_ty: u32 = 0;
    var ptr_table_blk_ty: u32 = 0;
    var table_clip_ptr_members: []u32 = &.{};
    var table_clip_stride_members: []u32 = &.{};
    var table_unif_members: []u32 = &.{};
    defer if (table_clip_ptr_members.len > 0) allocator.free(table_clip_ptr_members);
    defer if (table_clip_stride_members.len > 0) allocator.free(table_clip_stride_members);
    defer if (table_unif_members.len > 0) allocator.free(table_unif_members);

    if (!abi.inline_payload) {
        var t_fields: std.ArrayList(u32) = .empty;
        defer t_fields.deinit(allocator);
        table_clip_ptr_members = try allocator.alloc(u32, key.src_fmts.len);
        table_clip_stride_members = try allocator.alloc(u32, key.src_fmts.len);
        table_unif_members = try allocator.alloc(u32, key.num_uniforms);

        table_blk_ty = b.fresh();
        for (src_bts, 0..) |sbt, ci| {
            const m_ptr: u32 = @intCast(t_fields.items.len);
            try t_fields.append(allocator, sbt.ptr_blk_ty);
            try b.memberDecorate(table_blk_ty, m_ptr, Decor.offset, &.{abi.clipPtrOffset(ci)});
            table_clip_ptr_members[ci] = m_ptr;

            const m_str: u32 = @intCast(t_fields.items.len);
            try t_fields.append(allocator, b.t_u32);
            try b.memberDecorate(table_blk_ty, m_str, Decor.offset, &.{abi.clipStrideOffset(ci)});
            table_clip_stride_members[ci] = m_str;
        }
        for (0..key.num_uniforms) |ui| {
            const m_u: u32 = @intCast(t_fields.items.len);
            try t_fields.append(allocator, b.t_u32);
            try b.memberDecorate(table_blk_ty, m_u, Decor.offset, &.{abi.uniformOffset(ui)});
            table_unif_members[ui] = m_u;
        }

        var struct_words: std.ArrayList(u32) = .empty;
        defer struct_words.deinit(allocator);
        try struct_words.append(allocator, table_blk_ty);
        try struct_words.appendSlice(allocator, t_fields.items);
        try Builder.emit(&b.types_consts, allocator, Op.type_struct, struct_words.items);
        try b.decorate(table_blk_ty, Decor.block, &.{});

        ptr_table_blk_ty = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ ptr_table_blk_ty, Storage.physical_storage_buffer, table_blk_ty });
    }

    // PushConstant struct
    const pc_struct_ty = b.fresh();
    var pc_fields: std.ArrayList(u32) = .empty;
    defer pc_fields.deinit(allocator);

    try pc_fields.append(allocator, dst_bt.ptr_blk_ty);
    try b.memberDecorate(pc_struct_ty, 0, Decor.offset, &.{0});
    try pc_fields.append(allocator, b.t_u32);
    try b.memberDecorate(pc_struct_ty, 1, Decor.offset, &.{8});
    try pc_fields.append(allocator, b.t_u32);
    try b.memberDecorate(pc_struct_ty, 2, Decor.offset, &.{12});
    try pc_fields.append(allocator, b.t_u32);
    try b.memberDecorate(pc_struct_ty, 3, Decor.offset, &.{16});

    var pc_table_member: u32 = 0;
    var pc_clip_ptr_members: []u32 = &.{};
    var pc_clip_stride_members: []u32 = &.{};
    var pc_unif_members: []u32 = &.{};
    defer if (pc_clip_ptr_members.len > 0) allocator.free(pc_clip_ptr_members);
    defer if (pc_clip_stride_members.len > 0) allocator.free(pc_clip_stride_members);
    defer if (pc_unif_members.len > 0) allocator.free(pc_unif_members);

    if (abi.inline_payload) {
        pc_clip_ptr_members = try allocator.alloc(u32, key.src_fmts.len);
        pc_clip_stride_members = try allocator.alloc(u32, key.src_fmts.len);
        pc_unif_members = try allocator.alloc(u32, key.num_uniforms);
        for (src_bts, 0..) |sbt, ci| {
            const m_ptr: u32 = @intCast(pc_fields.items.len);
            try pc_fields.append(allocator, sbt.ptr_blk_ty);
            try b.memberDecorate(pc_struct_ty, m_ptr, Decor.offset, &.{abi.clipPtrOffset(ci)});
            pc_clip_ptr_members[ci] = m_ptr;

            const m_str: u32 = @intCast(pc_fields.items.len);
            try pc_fields.append(allocator, b.t_u32);
            try b.memberDecorate(pc_struct_ty, m_str, Decor.offset, &.{abi.clipStrideOffset(ci)});
            pc_clip_stride_members[ci] = m_str;
        }
        for (0..key.num_uniforms) |ui| {
            const m_u: u32 = @intCast(pc_fields.items.len);
            try pc_fields.append(allocator, b.t_u32);
            try b.memberDecorate(pc_struct_ty, m_u, Decor.offset, &.{abi.uniformOffset(ui)});
            pc_unif_members[ui] = m_u;
        }
    } else {
        pc_table_member = @intCast(pc_fields.items.len);
        try pc_fields.append(allocator, ptr_table_blk_ty);
        try b.memberDecorate(pc_struct_ty, pc_table_member, Decor.offset, &.{24});
    }

    {
        var struct_words: std.ArrayList(u32) = .empty;
        defer struct_words.deinit(allocator);
        try struct_words.append(allocator, pc_struct_ty);
        try struct_words.appendSlice(allocator, pc_fields.items);
        try Builder.emit(&b.types_consts, allocator, Op.type_struct, struct_words.items);
        try b.decorate(pc_struct_ty, Decor.block, &.{});
    }

    const ptr_pc_struct = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ ptr_pc_struct, Storage.push_constant, pc_struct_ty });
    const ptr_pc_u32 = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ ptr_pc_u32, Storage.push_constant, b.t_u32 });
    const ptr_pc_dst = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ ptr_pc_dst, Storage.push_constant, dst_bt.ptr_blk_ty });

    const pc_var = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.variable, &.{ ptr_pc_struct, pc_var, Storage.push_constant });

    const gid_var = b.fresh();
    try Builder.emit(&b.types_consts, allocator, Op.variable, &.{ b.t_ptr_in_v3u32, gid_var, Storage.input });
    try b.decorate(gid_var, Decor.built_in, &.{BuiltIn.global_invocation_id});

    // Optional Workgroup shared memory + LocalInvocation/Workgroup BuiltIns
    var entry_iface: std.ArrayList(u32) = .empty;
    defer entry_iface.deinit(allocator);
    try entry_iface.appendSlice(allocator, &.{ gid_var, pc_var });

    var smem_var: u32 = 0;
    var smem_ptr_elem_ty: u32 = 0;
    var wg_id_var: u32 = 0;
    var lid_var: u32 = 0;
    var lidx_var: u32 = 0;
    if (smem_spec) |sm| {
        b.t_ptr_in_u32 = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ b.t_ptr_in_u32, Storage.input, b.t_u32 });

        wg_id_var = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.variable, &.{ b.t_ptr_in_v3u32, wg_id_var, Storage.input });
        try b.decorate(wg_id_var, Decor.built_in, &.{BuiltIn.workgroup_id});

        lid_var = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.variable, &.{ b.t_ptr_in_v3u32, lid_var, Storage.input });
        try b.decorate(lid_var, Decor.built_in, &.{BuiltIn.local_invocation_id});

        lidx_var = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.variable, &.{ b.t_ptr_in_u32, lidx_var, Storage.input });
        try b.decorate(lidx_var, Decor.built_in, &.{BuiltIn.local_invocation_index});

        const elem_ty = if (sm.is_i32) b.t_i32 else b.t_f32;
        const arr_len_id = try b.constU32(sm.tile_elems);
        const arr_ty = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_array, &.{ arr_ty, elem_ty, arr_len_id });
        const ptr_arr_ty = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ ptr_arr_ty, Storage.workgroup, arr_ty });
        smem_ptr_elem_ty = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ smem_ptr_elem_ty, Storage.workgroup, elem_ty });
        smem_var = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.variable, &.{ ptr_arr_ty, smem_var, Storage.workgroup });

        try entry_iface.appendSlice(allocator, &.{ wg_id_var, lid_var, lidx_var, smem_var });
    }

    const ptr_field_storage: u32 = if (abi.inline_payload) Storage.push_constant else Storage.physical_storage_buffer;
    const ptr_field_u32 = if (abi.inline_payload) ptr_pc_u32 else blk: {
        const id = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ id, Storage.physical_storage_buffer, b.t_u32 });
        break :blk id;
    };
    const ptr_pc_table = if (!abi.inline_payload) blk: {
        const id = b.fresh();
        try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ id, Storage.push_constant, ptr_table_blk_ty });
        break :blk id;
    } else 0;

    var ptr_field_clip_ty: [8]u32 = @splat(0);
    for (key.src_fmts, src_bts) |sf, sbt| {
        const k = @backingInt(bufKindForFmt(sf));
        if (ptr_field_clip_ty[k] == 0) {
            const id = b.fresh();
            try Builder.emit(&b.types_consts, allocator, Op.type_pointer, &.{ id, ptr_field_storage, sbt.ptr_blk_ty });
            ptr_field_clip_ty[k] = id;
        }
    }

    // Entry point & execution modes
    const main_id = b.fresh();
    try Builder.emitStr(&b.entry_points, allocator, Op.entry_point, &.{ 5, main_id }, "main", entry_iface.items);
    try Builder.emit(&b.exec_modes, allocator, Op.execution_mode, &.{ main_id, ExecMode.local_size, opts.wg_x, opts.wg_y, 1 });
    if (opts.signed_zero_inf_nan_preserve_f32) {
        try Builder.emit(&b.exec_modes, allocator, Op.execution_mode, &.{ main_id, ExecMode.signed_zero_inf_nan_preserve, 32 });
    }
    if (use_hw_f16_rte) {
        try Builder.emit(&b.exec_modes, allocator, Op.execution_mode, &.{ main_id, ExecMode.rounding_mode_rte, 16 });
    }
    if (use_denorm_preserve_f16) {
        try Builder.emit(&b.exec_modes, allocator, Op.execution_mode, &.{ main_id, ExecMode.denorm_preserve, 16 });
    }

    // ---- Function body ----
    try Builder.emit(&b.body, allocator, Op.function, &.{ b.t_void, main_id, 0, b.t_fn_void });
    const entry_lbl = b.fresh();
    try Builder.emit(&b.body, allocator, Op.label, &.{entry_lbl});

    const gid_val = try b.op1(Op.load, b.t_v3u32, gid_var);
    const gx_u32 = b.fresh();
    try Builder.emit(&b.body, allocator, Op.composite_extract, &.{ b.t_u32, gx_u32, gid_val, 0 });
    const gy_u32 = b.fresh();
    try Builder.emit(&b.body, allocator, Op.composite_extract, &.{ b.t_u32, gy_u32, gid_val, 1 });

    // Load width, height, dst_ptr, dst_stride, table_ptr, clip ptrs/strides, and uniforms in prologue
    const p_w = b.fresh();
    try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_pc_u32, p_w, pc_var, try b.constI32(1) });
    const width_u32 = try b.op1(Op.load, b.t_u32, p_w);
    const p_h = b.fresh();
    try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_pc_u32, p_h, pc_var, try b.constI32(2) });
    const height_u32 = try b.op1(Op.load, b.t_u32, p_h);
    const width_i32 = try b.op1(Op.bitcast, b.t_i32, width_u32);
    const height_i32 = try b.op1(Op.bitcast, b.t_i32, height_u32);

    const p_dst = b.fresh();
    try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_pc_dst, p_dst, pc_var, try b.constI32(0) });
    const dst_ptr = try b.op1(Op.load, dst_bt.ptr_blk_ty, p_dst);
    const p_ds = b.fresh();
    try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_pc_u32, p_ds, pc_var, try b.constI32(3) });
    const dst_stride = try b.op1(Op.load, b.t_u32, p_ds);

    const table_ptr: u32 = if (!abi.inline_payload) blk: {
        const p_tbl = b.fresh();
        try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_pc_table, p_tbl, pc_var, try b.constI32(@intCast(pc_table_member)) });
        break :blk try b.op1(Op.load, ptr_table_blk_ty, p_tbl);
    } else 0;

    const clip_ptrs = try allocator.alloc(u32, key.src_fmts.len);
    defer allocator.free(clip_ptrs);
    const clip_strides = try allocator.alloc(u32, key.src_fmts.len);
    defer allocator.free(clip_strides);
    for (key.src_fmts, src_bts, 0..) |sf, sbt, ci| {
        const k = @backingInt(bufKindForFmt(sf));
        const base_obj = if (abi.inline_payload) pc_var else table_ptr;
        const m_ptr = if (abi.inline_payload) pc_clip_ptr_members[ci] else table_clip_ptr_members[ci];
        const m_str = if (abi.inline_payload) pc_clip_stride_members[ci] else table_clip_stride_members[ci];

        const p_cp = b.fresh();
        try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_field_clip_ty[k], p_cp, base_obj, try b.constI32(@intCast(m_ptr)) });
        const p_cs = b.fresh();
        try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_field_u32, p_cs, base_obj, try b.constI32(@intCast(m_str)) });
        if (abi.inline_payload) {
            clip_ptrs[ci] = try b.op1(Op.load, sbt.ptr_blk_ty, p_cp);
            clip_strides[ci] = try b.op1(Op.load, b.t_u32, p_cs);
        } else {
            const cp = b.fresh();
            try Builder.emit(&b.body, allocator, Op.load, &.{ sbt.ptr_blk_ty, cp, p_cp, MemAccess.aligned, 8 });
            clip_ptrs[ci] = cp;
            const cs = b.fresh();
            try Builder.emit(&b.body, allocator, Op.load, &.{ b.t_u32, cs, p_cs, MemAccess.aligned, 4 });
            clip_strides[ci] = cs;
        }
    }

    // Load uniforms once into typed SSA registers (shared across all 4 lanes in vec4 mode!).
    const uniform_ids = try allocator.alloc(u32, key.num_uniforms);
    defer allocator.free(uniform_ids);
    @memset(uniform_ids, 0);
    for (key.nodes) |node| {
        if (node == .load_uniform) {
            const u = node.load_uniform;
            if (uniform_ids[u.slot] == 0) {
                const base_obj = if (abi.inline_payload) pc_var else table_ptr;
                const m_u = if (abi.inline_payload) pc_unif_members[u.slot] else table_unif_members[u.slot];
                const p_u = b.fresh();
                try Builder.emit(&b.body, allocator, Op.access_chain, &.{ ptr_field_u32, p_u, base_obj, try b.constI32(@intCast(m_u)) });
                const raw_u32 = if (abi.inline_payload)
                    try b.op1(Op.load, b.t_u32, p_u)
                else b2: {
                    const ld = b.fresh();
                    try Builder.emit(&b.body, allocator, Op.load, &.{ b.t_u32, ld, p_u, MemAccess.aligned, 4 });
                    break :b2 ld;
                };
                uniform_ids[u.slot] = switch (u.ty) {
                    .f32 => try b.op1(Op.bitcast, b.t_f32, raw_u32),
                    .i32 => try b.op1(Op.bitcast, b.t_i32, raw_u32),
                };
            }
        }
    }

    // Cooperative shared-memory halo load BEFORE bounds check (all threads reach barrier!).
    var smem_ctx: ?SmemCtx = null;
    if (smem_spec) |sm| {
        const wg_val = try b.op1(Op.load, b.t_v3u32, wg_id_var);
        const wgx_u = b.fresh();
        try Builder.emit(&b.body, allocator, Op.composite_extract, &.{ b.t_u32, wgx_u, wg_val, 0 });
        const wgy_u = b.fresh();
        try Builder.emit(&b.body, allocator, Op.composite_extract, &.{ b.t_u32, wgy_u, wg_val, 1 });
        const wg_x0 = try b.op2(Op.i_mul, b.t_i32, try b.op1(Op.bitcast, b.t_i32, wgx_u), try b.constI32(@intCast(opts.wg_x)));
        const wg_y0 = try b.op2(Op.i_mul, b.t_i32, try b.op1(Op.bitcast, b.t_i32, wgy_u), try b.constI32(@intCast(opts.wg_y)));
        const origin_x = try b.op2(Op.i_sub, b.t_i32, wg_x0, try b.constI32(sm.left));
        const origin_y = try b.op2(Op.i_sub, b.t_i32, wg_y0, try b.constI32(sm.up));

        const lid_val = try b.op1(Op.load, b.t_v3u32, lid_var);
        const lx_u = b.fresh();
        try Builder.emit(&b.body, allocator, Op.composite_extract, &.{ b.t_u32, lx_u, lid_val, 0 });
        const ly_u = b.fresh();
        try Builder.emit(&b.body, allocator, Op.composite_extract, &.{ b.t_u32, ly_u, lid_val, 1 });
        const lx_i32 = try b.op1(Op.bitcast, b.t_i32, lx_u);
        const ly_i32 = try b.op1(Op.bitcast, b.t_i32, ly_u);

        const tid_u32 = try b.op1(Op.load, b.t_u32, lidx_var);
        const wg_threads: u32 = opts.wg_x * opts.wg_y;
        const total_tile = sm.tile_w * sm.tile_h;
        const n_steps = (total_tile + wg_threads - 1) / wg_threads;
        const load_ty: analysis_mod.ValueType = if (sm.is_i32) .i32 else .f32;

        for (0..n_steps) |step| {
            const idx_u = if (step == 0) tid_u32 else try b.op2(Op.i_add, b.t_u32, tid_u32, try b.constU32(@intCast(step * wg_threads)));
            const need_guard = (step + 1) * wg_threads > total_tile;
            var body_lbl: u32 = 0;
            var end_lbl: u32 = 0;
            if (need_guard) {
                const in_t = try b.op2(Op.u_less_than, b.t_bool, idx_u, try b.constU32(total_tile));
                body_lbl = b.fresh();
                end_lbl = b.fresh();
                try Builder.emit(&b.body, allocator, Op.selection_merge, &.{ end_lbl, 0 });
                try Builder.emit(&b.body, allocator, Op.branch_conditional, &.{ in_t, body_lbl, end_lbl });
                try Builder.emit(&b.body, allocator, Op.label, &.{body_lbl});
            }

            const ty_u = try b.op2(Op.u_div, b.t_u32, idx_u, try b.constU32(sm.tile_w));
            const tx_u = try b.op2(Op.u_mod, b.t_u32, idx_u, try b.constU32(sm.tile_w));
            const raw_x = try b.op2(Op.i_add, b.t_i32, origin_x, try b.op1(Op.bitcast, b.t_i32, tx_u));
            const raw_y = try b.op2(Op.i_add, b.t_i32, origin_y, try b.op1(Op.bitcast, b.t_i32, ty_u));
            const sx = switch (sm.mode) {
                .clamp => try b.emitClampCoord(raw_x, width_i32),
                .mirror => try b.emitMirrorCoord(raw_x, width_i32),
            };
            const sy = switch (sm.mode) {
                .clamp => try b.emitClampCoord(raw_y, height_i32),
                .mirror => try b.emitMirrorCoord(raw_y, height_i32),
            };
            const sample = try b.emitSampleLoad(clip_ptrs[sm.clip], clip_strides[sm.clip], sx, sy, key.src_fmts[sm.clip], load_ty);
            const sidx = try b.op2(Op.i_add, b.t_u32, try b.op2(Op.i_mul, b.t_u32, ty_u, try b.constU32(sm.tile_stride)), tx_u);
            const sp = b.fresh();
            try Builder.emit(&b.body, allocator, Op.access_chain, &.{ smem_ptr_elem_ty, sp, smem_var, sidx });
            try Builder.emit(&b.body, allocator, Op.store, &.{ sp, sample });

            if (need_guard) {
                try Builder.emit(&b.body, allocator, Op.branch, &.{end_lbl});
                try Builder.emit(&b.body, allocator, Op.label, &.{end_lbl});
            }
        }

        // Workgroup execution + memory barrier (Scope=Workgroup(2), AcquireRelease|WorkgroupMemory(0x108)).
        try Builder.emit(&b.body, allocator, Op.control_barrier, &.{
            try b.constU32(2),
            try b.constU32(2),
            try b.constU32(0x108),
        });

        smem_ctx = .{
            .spec = sm,
            .smem_var = smem_var,
            .ptr_elem_ty = smem_ptr_elem_ty,
            .lx_i32 = lx_i32,
            .ly_i32 = ly_i32,
        };
    }

    const gy_i32 = try b.op1(Op.bitcast, b.t_i32, gy_u32);

    if (vec_w > 1) {
        const shift: u32 = if (vec_w == 4) 2 else 1;
        const x0_u32 = try b.op2(Op.shift_left_logical, b.t_u32, gx_u32, try b.constU32(shift));
        const in_x = try b.op2(Op.u_less_than, b.t_bool, x0_u32, width_u32);
        const in_y = try b.op2(Op.u_less_than, b.t_bool, gy_u32, height_u32);
        const in_bounds = try b.op2(Op.logical_and, b.t_bool, in_x, in_y);

        const work_lbl = b.fresh();
        const merge_lbl = b.fresh();
        try Builder.emit(&b.body, allocator, Op.selection_merge, &.{ merge_lbl, 0 });
        try Builder.emit(&b.body, allocator, Op.branch_conditional, &.{ in_bounds, work_lbl, merge_lbl });
        try Builder.emit(&b.body, allocator, Op.label, &.{work_lbl});

        const xlast_u32 = try b.op2(Op.i_add, b.t_u32, x0_u32, try b.constU32(vec_w - 1));
        const full_vec = try b.op2(Op.u_less_than, b.t_bool, xlast_u32, width_u32);
        const fast_lbl = b.fresh();
        const tail_lbl = b.fresh();
        const inner_merge = b.fresh();
        try Builder.emit(&b.body, allocator, Op.selection_merge, &.{ inner_merge, 0 });
        try Builder.emit(&b.body, allocator, Op.branch_conditional, &.{ full_vec, fast_lbl, tail_lbl });

        // Fast 2- or 4-pixel coalesced interior branch
        try Builder.emit(&b.body, allocator, Op.label, &.{fast_lbl});
        const x0_i32 = try b.op1(Op.bitcast, b.t_i32, x0_u32);

        // Determine per-clip output type from the actual load_clip nodes.
        const clip_load_tys = try allocator.alloc(analysis_mod.ValueType, key.src_fmts.len);
        defer allocator.free(clip_load_tys);
        @memset(clip_load_tys, .f32);
        for (key.nodes, key.value_types) |node, vt| {
            if (node == .load_clip) clip_load_tys[node.load_clip] = vt;
        }
        const lane_clip_vals = try allocator.alloc([4]u32, key.src_fmts.len);
        defer allocator.free(lane_clip_vals);
        for (key.src_fmts, 0..) |sf, ci| {
            lane_clip_vals[ci] = try b.emitSampleLoadVecN(clip_ptrs[ci], clip_strides[ci], gx_u32, gy_u32, sf, clip_load_tys[ci], vec_w);
        }

        const cur_lane_clips = try allocator.alloc(u32, key.src_fmts.len);
        defer allocator.free(cur_lane_clips);
        var res_lanes: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..vec_w) |lane| {
            for (0..key.src_fmts.len) |ci| cur_lane_clips[ci] = lane_clip_vals[ci][lane];
            const lx_i = if (lane == 0) x0_i32 else try b.op2(Op.i_add, b.t_i32, x0_i32, try b.constI32(@intCast(lane)));
            res_lanes[lane] = try b.emitDagEval(key, lx_i, gy_i32, width_i32, height_i32, clip_ptrs, clip_strides, uniform_ids, cur_lane_clips, null);
        }
        try b.emitSampleStoreVecN(dst_ptr, dst_stride, gx_u32, gy_u32, res_lanes, key.value_types[key.root], key.dst_fmt, key.opt_int, vec_w);
        try Builder.emit(&b.body, allocator, Op.branch, &.{inner_merge});

        // Right-edge scalar tail (1 pixel for vec2, 1..3 pixels for vec4; branchless/unrolled avoids loop-carried reg pressure).
        try Builder.emit(&b.body, allocator, Op.label, &.{tail_lbl});
        const row_base = try b.op2(Op.i_mul, b.t_u32, gy_u32, dst_stride);
        const tail_iters: usize = if (vec_w == 2) 1 else 3;
        for (0..tail_iters) |lane| {
            const xk_u = if (lane == 0) x0_u32 else try b.op2(Op.i_add, b.t_u32, x0_u32, try b.constU32(@intCast(lane)));
            var t_body: u32 = 0;
            var t_end: u32 = 0;
            if (lane > 0) {
                const ok = try b.op2(Op.u_less_than, b.t_bool, xk_u, width_u32);
                t_body = b.fresh();
                t_end = b.fresh();
                try Builder.emit(&b.body, allocator, Op.selection_merge, &.{ t_end, 0 });
                try Builder.emit(&b.body, allocator, Op.branch_conditional, &.{ ok, t_body, t_end });
                try Builder.emit(&b.body, allocator, Op.label, &.{t_body});
            }
            const xk_i = try b.op1(Op.bitcast, b.t_i32, xk_u);
            const r_val = try b.emitDagEval(key, xk_i, gy_i32, width_i32, height_i32, clip_ptrs, clip_strides, uniform_ids, null, null);
            const didx = try b.op2(Op.i_add, b.t_u32, row_base, xk_u);
            try b.emitSampleStore(dst_ptr, didx, r_val, key.value_types[key.root], key.dst_fmt, key.opt_int);
            if (lane > 0) {
                try Builder.emit(&b.body, allocator, Op.branch, &.{t_end});
                try Builder.emit(&b.body, allocator, Op.label, &.{t_end});
            }
        }
        try Builder.emit(&b.body, allocator, Op.branch, &.{inner_merge});

        try Builder.emit(&b.body, allocator, Op.label, &.{inner_merge});
        try Builder.emit(&b.body, allocator, Op.branch, &.{merge_lbl});
        try Builder.emit(&b.body, allocator, Op.label, &.{merge_lbl});
        try Builder.emit(&b.body, allocator, Op.ret, &.{});
    } else {
        const in_x = try b.op2(Op.u_less_than, b.t_bool, gx_u32, width_u32);
        const in_y = try b.op2(Op.u_less_than, b.t_bool, gy_u32, height_u32);
        const in_bounds = try b.op2(Op.logical_and, b.t_bool, in_x, in_y);

        const work_lbl = b.fresh();
        const merge_lbl = b.fresh();
        try Builder.emit(&b.body, allocator, Op.selection_merge, &.{ merge_lbl, 0 });
        try Builder.emit(&b.body, allocator, Op.branch_conditional, &.{ in_bounds, work_lbl, merge_lbl });
        try Builder.emit(&b.body, allocator, Op.label, &.{work_lbl});

        const gx_i32 = try b.op1(Op.bitcast, b.t_i32, gx_u32);
        const root_val = try b.emitDagEval(key, gx_i32, gy_i32, width_i32, height_i32, clip_ptrs, clip_strides, uniform_ids, null, smem_ctx);
        const dst_idx = try b.op2(Op.i_add, b.t_u32, try b.op2(Op.i_mul, b.t_u32, gy_u32, dst_stride), gx_u32);
        try b.emitSampleStore(dst_ptr, dst_idx, root_val, key.value_types[key.root], key.dst_fmt, key.opt_int);

        try Builder.emit(&b.body, allocator, Op.branch, &.{merge_lbl});
        try Builder.emit(&b.body, allocator, Op.label, &.{merge_lbl});
        try Builder.emit(&b.body, allocator, Op.ret, &.{});
    }

    try Builder.emit(&b.body, allocator, Op.function_end, &.{});

    // Assemble final SPIR-V 1.6 module
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &.{
        0x0723_0203,
        0x0001_0600,
        0x0000_0000,
        b.next_id,
        0x0000_0000,
    });
    try out.appendSlice(allocator, b.caps.items);
    try out.appendSlice(allocator, b.ext_imports.items);
    try Builder.emit(&out, allocator, Op.memory_model, &.{ 5348, 1 });
    try out.appendSlice(allocator, b.entry_points.items);
    try out.appendSlice(allocator, b.exec_modes.items);
    try out.appendSlice(allocator, b.decorations.items);
    try out.appendSlice(allocator, b.types_consts.items);
    try out.appendSlice(allocator, b.body.items);

    return out.toOwnedSlice(allocator);
}

fn validateWithSpirvVal(alloc: std.mem.Allocator, spv: []const u32) !void {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const spv_bytes = std.mem.sliceAsBytes(spv);
    try tmp.dir.writeFile(io, .{ .sub_path = "shader.spv", .data = spv_bytes });

    const dir_path = try tmp.dir.realPathFileAlloc(io, "shader.spv", alloc);
    defer alloc.free(dir_path);

    const res = std.process.run(alloc, io, .{
        .argv = &.{ "spirv-val", "--target-env", "vulkan1.4", "--scalar-block-layout", dir_path },
    }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer alloc.free(res.stdout);
    defer alloc.free(res.stderr);

    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("spirv-val failed:\n{s}\n{s}\n", .{ res.stdout, res.stderr });
        return error.SpirvValidationFailed;
    }
}

test "emitSpirv passes spirv-val for scalar, vec4, smem halo tile, hw_f16_rte, and overflow table" {
    const parser = @import("../expr/parser.zig");
    const lower_mod = @import("../expr/lower.zig");
    const optimize_mod = @import("../expr/optimize.zig");
    const alloc = std.testing.allocator;

    const cases = [_]struct {
        expr: []const u8,
        nclips: u16,
        opt: bool,
        src_fmt: ast.SampleFormat,
        dst_fmt: ast.SampleFormat,
        vec_w: u8 = 1,
        smem: bool = false,
        hw_f16: bool = false,
    }{
        .{ .expr = "x 65535 / 2.2 pow 65535 *", .nclips = 1, .opt = false, .src_fmt = .{ .is_float = false, .bits_per_sample = 16 }, .dst_fmt = .{ .is_float = false, .bits_per_sample = 16 }, .vec_w = 4 },
        .{ .expr = "x abs 2.2 pow", .nclips = 1, .opt = false, .src_fmt = .{ .is_float = true, .bits_per_sample = 16 }, .dst_fmt = .{ .is_float = true, .bits_per_sample = 16 }, .vec_w = 4, .hw_f16 = true },
        .{ .expr = "x abs 2.2 pow", .nclips = 1, .opt = false, .src_fmt = .{ .is_float = true, .bits_per_sample = 16 }, .dst_fmt = .{ .is_float = true, .bits_per_sample = 16 }, .vec_w = 2, .hw_f16 = true },
        .{ .expr = "x 0.3 * y 0.7 * +", .nclips = 2, .opt = false, .src_fmt = .{ .is_float = true, .bits_per_sample = 32 }, .dst_fmt = .{ .is_float = true, .bits_per_sample = 32 }, .vec_w = 2 },
        .{ .expr = "x 0.3 * y 0.7 * +", .nclips = 2, .opt = false, .src_fmt = .{ .is_float = true, .bits_per_sample = 32 }, .dst_fmt = .{ .is_float = true, .bits_per_sample = 32 }, .vec_w = 4 },
        .{ .expr = "x y + 1 +", .nclips = 2, .opt = true, .src_fmt = .{ .is_float = false, .bits_per_sample = 32 }, .dst_fmt = .{ .is_float = false, .bits_per_sample = 32 }, .vec_w = 2 },
        .{ .expr = "x sin x cos + x tan + x atan + x asin + x acos + x exp + x exp2 + x log + x log2 + x sqrt + x rsqrt + x y atan2 + x y % + x y copysign + x sgn + x trunc + x floor + x ceil + x round +", .nclips = 2, .opt = false, .src_fmt = .{ .is_float = true, .bits_per_sample = 32 }, .dst_fmt = .{ .is_float = true, .bits_per_sample = 16 }, .hw_f16 = true },
        .{ .expr = "x y + x y - * x y min + x y max + x y bitand + x y bitor + x bitnot xor not x sgn + x abs + x neg +", .nclips = 2, .opt = true, .src_fmt = .{ .is_float = false, .bits_per_sample = 8 }, .dst_fmt = .{ .is_float = false, .bits_per_sample = 8 }, .vec_w = 4 },
        .{ .expr = "x[-2,-2]:m x[-1,-2]:m + x[0,-2]:m + x[1,-2]:m + x[2,-2]:m + x[-2,-1]:m + x[-1,-1]:m + x[0,-1]:m + x[1,-1]:m + x[2,-1]:m + x[-2,0]:m + x[-1,0]:m + x + x[1,0]:m + x[2,0]:m + 15 /", .nclips = 1, .opt = false, .src_fmt = .{ .is_float = false, .bits_per_sample = 16 }, .dst_fmt = .{ .is_float = false, .bits_per_sample = 16 }, .smem = true },
        .{ .expr = "src0 src1 + src2 + src3 + src4 + src5 + src6 + src7 + src8 + src9 +", .nclips = 10, .opt = false, .src_fmt = .{ .is_float = false, .bits_per_sample = 16 }, .dst_fmt = .{ .is_float = false, .bits_per_sample = 16 }, .vec_w = 4 },
    };

    for (cases) |c| {
        const src_fmts = try alloc.alloc(ast.SampleFormat, c.nclips);
        defer alloc.free(src_fmts);
        @memset(src_fmts, c.src_fmt);

        var prog = try parser.parse(alloc, c.expr, .{ .mode = .expr, .num_clips = c.nclips, .opt_int = c.opt });
        defer prog.deinit(alloc);
        try lower_mod.lower(alloc, &prog, gpu_ir.gpu_profile);
        try optimize_mod.optimize(alloc, &prog, gpu_ir.gpu_profile, .{ .enable_value_changing = true, .enable_fma = true });
        var info = try analysis_mod.analyze(alloc, &prog, src_fmts, c.dst_fmt, 64, 64, .{});
        defer info.deinit(alloc);
        var plan = try gpu_ir.buildPlan(alloc, &prog, &info, src_fmts, c.dst_fmt);
        defer plan.deinit(alloc);
        plan.key.vec_width = c.vec_w;
        if (c.smem) plan.key.smem_clip = detectSmemTile(&plan.key, 32, 8, 64, 64).?.clip;

        const spv = try emitSpirv(alloc, &plan.key, .{ .shader_float_16 = c.hw_f16, .hw_f16_rte = c.hw_f16, .denorm_preserve_f16 = c.hw_f16 });
        defer alloc.free(spv);
        try validateWithSpirvVal(alloc, spv);
    }
}

test "emitSpirv random typed DAG fuzz passes spirv-val" {
    const parser = @import("../expr/parser.zig");
    const lower_mod = @import("../expr/lower.zig");
    const optimize_mod = @import("../expr/optimize.zig");
    const alloc = std.testing.allocator;

    const all_fmts = [_]ast.SampleFormat{
        .{ .is_float = false, .bits_per_sample = 8 },
        .{ .is_float = false, .bits_per_sample = 10 },
        .{ .is_float = false, .bits_per_sample = 16 },
        .{ .is_float = false, .bits_per_sample = 32 },
        .{ .is_float = true, .bits_per_sample = 16 },
        .{ .is_float = true, .bits_per_sample = 32 },
    };
    const atoms = [_][]const u8{ "x", "y", "z", "X", "Y", "N", "width", "height", "x[-1,0]:c", "y[0,1]:m", "3.14", "-7", "0.5" };
    const unaries = [_][]const u8{ "neg", "abs", "sqrt", "rsqrt", "sgn", "trunc", "floor", "ceil", "round", "not", "bitnot", "exp", "exp2", "log", "log2", "sin", "cos", "tan", "atan", "asin", "acos" };
    const binaries = [_][]const u8{ "+", "-", "*", "/", "%", "min", "max", "pow", "atan2", "copysign", "<", "<=", ">", ">=", "=", "and", "or", "xor", "bitand", "bitor", "bitxor" };

    var prng = std.Random.DefaultPrng.init(0x5A17_BEEF);
    const rng = prng.random();

    for (0..30) |seed_i| {
        const src_fmts = [_]ast.SampleFormat{
            all_fmts[rng.uintLessThan(usize, all_fmts.len)],
            all_fmts[rng.uintLessThan(usize, all_fmts.len)],
            all_fmts[rng.uintLessThan(usize, all_fmts.len)],
        };
        const dst_fmt = all_fmts[rng.uintLessThan(usize, all_fmts.len)];
        const opt_int = (seed_i & 1) != 0;

        var expr_buf: std.ArrayList(u8) = .empty;
        defer expr_buf.deinit(alloc);
        var depth: usize = 0;

        for (0..18) |_| {
            const kind = rng.uintLessThan(u8, 10);
            if (depth == 0 or (depth < 4 and kind < 4)) {
                try expr_buf.appendSlice(alloc, atoms[rng.uintLessThan(usize, atoms.len)]);
                try expr_buf.append(alloc, ' ');
                depth += 1;
            } else if (kind < 6) {
                try expr_buf.appendSlice(alloc, unaries[rng.uintLessThan(usize, unaries.len)]);
                try expr_buf.append(alloc, ' ');
            } else if (depth >= 2 and kind < 9) {
                try expr_buf.appendSlice(alloc, binaries[rng.uintLessThan(usize, binaries.len)]);
                try expr_buf.append(alloc, ' ');
                depth -= 1;
            } else if (depth >= 3) {
                try expr_buf.appendSlice(alloc, "? ");
                depth -= 2;
            } else {
                try expr_buf.appendSlice(alloc, atoms[rng.uintLessThan(usize, atoms.len)]);
                try expr_buf.append(alloc, ' ');
                depth += 1;
            }
        }
        while (depth > 1) : (depth -= 1) {
            try expr_buf.appendSlice(alloc, "+ ");
        }

        var prog = try parser.parse(alloc, expr_buf.items, .{ .mode = .expr, .num_clips = 3, .opt_int = opt_int });
        defer prog.deinit(alloc);
        try lower_mod.lower(alloc, &prog, gpu_ir.gpu_profile);
        try optimize_mod.optimize(alloc, &prog, gpu_ir.gpu_profile, .{ .enable_value_changing = true, .enable_fma = true });
        var info = try analysis_mod.analyze(alloc, &prog, &src_fmts, dst_fmt, 64, 64, .{});
        defer info.deinit(alloc);
        var plan = try gpu_ir.buildPlan(alloc, &prog, &info, &src_fmts, dst_fmt);
        defer plan.deinit(alloc);

        const spv = try emitSpirv(alloc, &plan.key, .{ .hw_f16_rte = (seed_i & 2) != 0 });
        defer alloc.free(spv);
        try validateWithSpirvVal(alloc, spv);
    }
}

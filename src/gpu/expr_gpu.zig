//! Vulkan 1.4 GPU backend for `zexpr.Expr`.
//!
//! Compiles each active plane expression through `parser -> lower -> optimize -> analysis -> gpu_ir`
//! into a canonical SPIR-V 1.6 compute pipeline cached per `VSCore`, evaluates per-frame uniforms
//! (props, dynamic `_Range` built-ins, and hoisted pixel-invariant subexpressions) on the host,
//! and dispatches all active planes concurrently in a single command buffer submission.

const std = @import("std");
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;
const ast = @import("../expr/ast.zig");
const builtins = @import("../expr/builtins.zig");
const parser = @import("../expr/parser.zig");
const lower_mod = @import("../expr/lower.zig");
const optimize_mod = @import("../expr/optimize.zig");
const analysis_mod = @import("../expr/analysis.zig");
const interp = @import("../expr/interp.zig");
const common = @import("../vs/common.zig");
const gpu_ir = @import("gpu_ir.zig");
const spirv_emit = @import("spirv_emit.zig");
const vkctx = @import("vkctx.zig");
const vkutil = @import("vkutil.zig");
const pipeline_cache = @import("pipeline_cache.zig");

const allocator = std.heap.c_allocator;
const max_planes = 3;

/// Shader complexity limits preventing extreme driver compile times, heavy spilling, or TDR.
pub const max_gpu_nodes: usize = 8192;
pub const max_gpu_live_values: u32 = 384;

const GpuPlaneExec = union(enum) {
    copy,
    compute: struct {
        plan: gpu_ir.GpuPlan,
        abi: spirv_emit.AbiLayout,
        entry: *pipeline_cache.CacheEntry,
        props: []common.PropBinding,
        builtins: []builtins.BuiltinSpec,
    },

    fn deinit(self: *GpuPlaneExec, ctx: *vkctx.VkCtx) void {
        switch (self.*) {
            .copy => {},
            .compute => |*c| {
                ctx.pipeline_cache.release(c.entry);
                c.plan.deinit(allocator);
                common.freePropBindings(allocator, c.props);
                allocator.free(c.builtins);
            },
        }
        self.* = .copy;
    }
};

const GpuExprData = struct {
    ctx: *vkctx.VkCtx,
    pool: vkutil.ExecPool,
    nodes: []*vs.Node,
    clip_num_frames: []i32,
    src_fmts: []ast.SampleFormat,
    src_vfs: []vs.VideoFormat,
    out_vi: vs.VideoInfo,
    dst_fmt: ast.SampleFormat,
    planes: [max_planes]GpuPlaneExec,
    num_planes: usize,
    all_processed: bool,

    fn deinit(self: *GpuExprData, zapi: ZAPI) void {
        const safe = self.pool.drainForTeardown();
        if (safe) {
            for (self.planes[0..self.num_planes]) |*pe| pe.deinit(self.ctx);
            vkctx.release(self.ctx);
            self.pool.free();
        }
        for (self.nodes) |n| zapi.freeNode(n);
        allocator.free(self.nodes);
        allocator.free(self.clip_num_frames);
        allocator.free(self.src_fmts);
        allocator.free(self.src_vfs);
        allocator.destroy(self);
    }
};

inline fn writeLeU32(buf: []u8, off: u32, val: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], val, .little);
}

inline fn writeLeU64(buf: []u8, off: u32, val: u64) void {
    std.mem.writeInt(u64, buf[off..][0..8], val, .little);
}

fn gpuExprGetFrame(
    n: c_int,
    reason: vs.ActivationReason,
    instance_data: ?*anyopaque,
    frame_data: ?*?*anyopaque,
    frame_ctx: ?*vs.FrameContext,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
) callconv(.c) ?*const vs.Frame {
    _ = frame_data;
    const d: *const GpuExprData = @ptrCast(@alignCast(instance_data));
    const zapi = ZAPI.init(vsapi, core, frame_ctx);

    switch (reason) {
        .Initial => {
            common.requestInputs(zapi, n, d.nodes, d.clip_num_frames);
            return null;
        },
        .AllFramesReady => {
            var inputs: common.InputFrames = .{};
            defer inputs.deinit(zapi);
            if (!inputs.fetch(zapi, n, d.nodes, d.clip_num_frames)) {
                zapi.setFilterError("Expr: out of memory");
                return null;
            }
            const src_frames = inputs.frames;

            // Allocate GPU output frame (zero-copy plane aliasing for empty-string `""` planes).
            const dst: *vs.Frame = if (d.all_processed)
                d.ctx.vkapi.newGPUVideoFrame.?(&d.out_vi.format, d.out_vi.width, d.out_vi.height, src_frames[0], core) orelse {
                    zapi.setFilterError("Expr: failed to allocate GPU output frame");
                    return null;
                }
            else blk: {
                var plane_srcs: [max_planes]?*const vs.Frame = .{ null, null, null };
                const plane_indices = [max_planes]c_int{ 0, 1, 2 };
                for (0..d.num_planes) |p| {
                    if (d.planes[p] == .copy) plane_srcs[p] = src_frames[0];
                }
                break :blk zapi.vsapi.newVideoFrame2.?(
                    &d.out_vi.format,
                    d.out_vi.width,
                    d.out_vi.height,
                    &plane_srcs,
                    &plane_indices,
                    src_frames[0],
                    core,
                ) orelse {
                    zapi.setFilterError("Expr: failed to allocate GPU output frame");
                    return null;
                };
            };
            var keep_dst = false;
            defer if (!keep_dst) zapi.freeFrame(dst);

            // Fast path: all planes are zero-copy `""`.
            var any_compute = false;
            for (d.planes[0..d.num_planes]) |pe| {
                if (pe == .compute) {
                    any_compute = true;
                    break;
                }
            }
            if (!any_compute) {
                keep_dst = true;
                return dst;
            }

            var errbuf: [256]u8 = @splat(0);
            var rec = d.pool.acquire(&errbuf) catch {
                common.setFilterErrorFmt(zapi, "Expr", "gpuExecAcquire failed: {s}", .{vkutil.errText(&errbuf)});
                return null;
            };
            defer rec.abandon();

            // Register GPU producer waits only for input clips actually read by compute shaders.
            for (0..d.num_planes) |p| {
                const comp = switch (d.planes[p]) {
                    .copy => continue,
                    .compute => |*c| c,
                };
                for (comp.plan.used_clips) |orig_cid| {
                    rec.readsFrame(src_frames[orig_cid].?);
                }
                rec.writesPlane(dst, @intCast(p));
            }

            const dst_bps: u32 = d.dst_fmt.bytesPerSample();
            const wg_x: u32 = 32;
            const wg_y: u32 = 8;

            // Allocate a single combined overflow table per frame when any plane exceeds push constants.
            var total_table_bytes: u64 = 0;
            var plane_table_off: [max_planes]u64 = .{ 0, 0, 0 };
            for (0..d.num_planes) |p| {
                const comp = switch (d.planes[p]) {
                    .copy => continue,
                    .compute => |*c| c,
                };
                if (!comp.abi.inline_payload) {
                    plane_table_off[p] = total_table_bytes;
                    total_table_bytes += comp.abi.table_bytes;
                }
            }
            var shared_tbl: ?vkutil.HostScratch = null;
            if (total_table_bytes > 0) {
                const tbl = vkutil.HostScratch.create(d.ctx, total_table_bytes, &errbuf) catch {
                    common.setFilterErrorFmt(zapi, "Expr", "failed to allocate GPU uniform table: {s}", .{vkutil.errText(&errbuf)});
                    return null;
                };
                rec.usesBuffer(tbl.handle);
                shared_tbl = tbl;
            }

            for (0..d.num_planes) |p| {
                const comp = switch (d.planes[p]) {
                    .copy => continue,
                    .compute => |*c| c,
                };
                const p_i: c_int = @intCast(p);
                const pw: u32 = @intCast(zapi.vsapi.getFrameWidth.?(dst, p_i));
                const ph: u32 = @intCast(zapi.vsapi.getFrameHeight.?(dst, p_i));
                const dst_stride_bytes: u32 = @intCast(zapi.vsapi.getStride.?(dst, p_i));
                const dst_stride_elems: u32 = dst_stride_bytes / dst_bps;
                const dst_addr = vkutil.planeDeviceAddress(d.ctx, dst, p_i);

                // Read host-side frame properties and per-frame `_Range` built-ins.
                var prop_scratch: common.Scratch(f32, 32) = .{};
                defer prop_scratch.deinit();
                const prop_vals = prop_scratch.get(comp.props.len) orelse {
                    zapi.setFilterError("Expr: out of memory");
                    return null;
                };
                for (comp.props, 0..) |pb, pi| {
                    const fprops = zapi.vsapi.getFramePropertiesRO.?(src_frames[pb.clip]);
                    prop_vals[pi] = common.readFrameProp(zapi, fprops, pb.name_z.ptr, std.math.nan(f32));
                }

                var bi_scratch: common.Scratch(interp.EvalVal, 16) = .{};
                defer bi_scratch.deinit();
                const bi_vals = bi_scratch.get(comp.builtins.len) orelse {
                    zapi.setFilterError("Expr: out of memory");
                    return null;
                };
                for (comp.builtins, 0..) |spec, bi| {
                    if (!builtins.isRangeKind(spec.kind)) {
                        bi_vals[bi] = .{ .f = 0.0 };
                        continue;
                    }
                    const target_frame = switch (spec.target) {
                        .clip => |cid| src_frames[cid].?,
                        .dst => src_frames[0].?,
                    };
                    const target_vf = switch (spec.target) {
                        .clip => |cid| d.src_vfs[cid],
                        .dst => d.out_vi.format,
                    };
                    const meta = common.clipMetaFromFrame(zapi, target_frame, target_vf, @intCast(p), true).?;
                    const bv = builtins.resolveMeta(spec.kind, meta) catch unreachable;
                    bi_vals[bi] = if (comp.plan.key.opt_int and bv.i32_val != null)
                        .{ .i = bv.i32_val.? }
                    else
                        .{ .f = bv.f32Val() };
                }

                // Evaluate per-frame uniform words (static constants + host-hoisted subexpressions).
                var unif_scratch: common.Scratch(u32, 64) = .{};
                defer unif_scratch.deinit();
                const unif_words = unif_scratch.get(comp.plan.uniforms.len) orelse {
                    zapi.setFilterError("Expr: out of memory");
                    return null;
                };
                comp.plan.evalHostUniforms(
                    allocator,
                    unif_words,
                    @intCast(pw),
                    @intCast(ph),
                    @intCast(n),
                    prop_vals,
                    bi_vals,
                ) catch {
                    zapi.setFilterError("Expr: out of memory");
                    return null;
                };

                var push_buf: [spirv_emit.max_push_bytes]u8 = @splat(0);
                writeLeU64(&push_buf, 0, dst_addr);
                writeLeU32(&push_buf, 8, pw);
                writeLeU32(&push_buf, 12, ph);
                writeLeU32(&push_buf, 16, dst_stride_elems);

                const abi = comp.abi;
                if (abi.inline_payload) {
                    for (comp.plan.used_clips, 0..) |orig_cid, ci| {
                        const sf = src_frames[orig_cid].?;
                        const s_addr = vkutil.planeDeviceAddress(d.ctx, sf, p_i);
                        const s_stride_bytes: u32 = @intCast(zapi.vsapi.getStride.?(sf, p_i));
                        const s_bps: u32 = d.src_fmts[orig_cid].bytesPerSample();
                        writeLeU64(&push_buf, abi.clipPtrOffset(ci), s_addr);
                        writeLeU32(&push_buf, abi.clipStrideOffset(ci), s_stride_bytes / s_bps);
                    }
                    for (unif_words, 0..) |w, ui| {
                        writeLeU32(&push_buf, abi.uniformOffset(ui), w);
                    }
                } else {
                    const tbl = shared_tbl.?;
                    const off: usize = @intCast(plane_table_off[p]);
                    const tbl_slice = tbl.mapped[off..][0..abi.table_bytes];
                    @memset(tbl_slice, 0);
                    for (comp.plan.used_clips, 0..) |orig_cid, ci| {
                        const sf = src_frames[orig_cid].?;
                        const s_addr = vkutil.planeDeviceAddress(d.ctx, sf, p_i);
                        const s_stride_bytes: u32 = @intCast(zapi.vsapi.getStride.?(sf, p_i));
                        const s_bps: u32 = d.src_fmts[orig_cid].bytesPerSample();
                        writeLeU64(tbl_slice, abi.clipPtrOffset(ci), s_addr);
                        writeLeU32(tbl_slice, abi.clipStrideOffset(ci), s_stride_bytes / s_bps);
                    }
                    for (unif_words, 0..) |w, ui| {
                        writeLeU32(tbl_slice, abi.uniformOffset(ui), w);
                    }
                    writeLeU64(&push_buf, 24, tbl.addr + plane_table_off[p]);
                }

                d.ctx.dev.cmdBindPipeline(rec.cmd, .compute, comp.entry.pipeline);
                d.ctx.dev.cmdPushConstants(
                    rec.cmd,
                    d.ctx.pipeline_layout,
                    .{ .compute = true },
                    0,
                    abi.push_bytes,
                    @ptrCast(&push_buf),
                );
                const vec_w: u32 = comp.plan.key.vec_width;
                const gx = ((pw + vec_w - 1) / vec_w + wg_x - 1) / wg_x;
                const gy = (ph + wg_y - 1) / wg_y;
                d.ctx.dev.cmdDispatch(rec.cmd, gx, gy, 1);
            }

            _ = rec.submit(&errbuf) catch {
                common.setFilterErrorFmt(zapi, "Expr", "gpuExecSubmit failed: {s}", .{vkutil.errText(&errbuf)});
                return null;
            };
            keep_dst = true;
            return dst;
        },
        .Error => return null,
    }
}

fn gpuExprFree(instance_data: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *GpuExprData = @ptrCast(@alignCast(instance_data));
    const zapi = ZAPI.init(vsapi, core, null);
    d.deinit(zapi);
}

pub fn createGpu(
    zapi: ZAPI,
    out: ?*vs.Map,
    map_out: ZAPI.ZMap(?*vs.Map),
    nodes: []*vs.Node,
    clip_num_frames: []i32,
    out_vi: vs.VideoInfo,
    plane_exprs: [max_planes][]const u8,
    opt_int: bool,
    default_boundary: ast.BoundaryMode,
    any_var_fmt: bool,
    any_var_res: bool,
) (common.ArgError || std.mem.Allocator.Error)!void {
    if (any_var_fmt or any_var_res or !out_vi.isConstant()) {
        return common.fail(
            map_out,
            "Expr",
            "the GPU path needs a clip with constant format and dimensions; insert GPUDownload to process a variable clip on the CPU",
            .{},
        );
    }

    const core = zapi.core;
    const vkapi = zapi.vsapi.getVulkanAPI.?();
    var errbuf: [256]u8 = @splat(0);
    const ctx = vkctx.acquire(core, zapi.vsapi, vkapi, &errbuf) catch |err| {
        const detail = std.mem.sliceTo(&errbuf, 0);
        if (detail.len > 0) {
            return common.fail(map_out, "Expr", "failed to initialize Vulkan context: {s}", .{detail});
        }
        return common.fail(map_out, "Expr", "failed to initialize Vulkan context ({s})", .{@errorName(err)});
    };
    const pool = vkutil.ExecPool.init(ctx, &errbuf) catch {
        vkctx.release(ctx);
        return common.fail(map_out, "Expr", "failed to create GPU execution pool: {s}", .{vkutil.errText(&errbuf)});
    };

    const num_planes: usize = @intCast(out_vi.format.numPlanes);
    var planes: [max_planes]GpuPlaneExec = .{ .copy, .copy, .copy };
    var keep_gpu = false;
    errdefer if (!keep_gpu) {
        // Strict teardown order: release cached pipelines & VkCtx while pool keeps VkDevice alive,
        // then free the exec pool last.
        for (planes[0..num_planes]) |*pe| pe.deinit(ctx);
        vkctx.release(ctx);
        pool.free();
    };

    const src_fmts = try allocator.alloc(ast.SampleFormat, nodes.len);
    var owns_src_fmts = true;
    errdefer if (owns_src_fmts) allocator.free(src_fmts);

    const src_vfs = try allocator.alloc(vs.VideoFormat, nodes.len);
    var owns_src_vfs = true;
    errdefer if (owns_src_vfs) allocator.free(src_vfs);

    for (nodes, 0..) |node, i| {
        const vf = zapi.getVideoInfo(node).format;
        src_vfs[i] = vf;
        src_fmts[i] = common.toSampleFormat(vf).?;
    }
    const dst_fmt = common.toSampleFormat(out_vi.format).?;

    const emit_opts: spirv_emit.EmitOptions = .{
        .signed_zero_inf_nan_preserve_f32 = ctx.caps.signed_zero_inf_nan_preserve_f32,
        .hw_f16_rte = ctx.caps.hw_f16_rte,
        .denorm_preserve_f16 = ctx.caps.denorm_preserve_f16,
    };

    var all_processed = true;
    const src_metas = try allocator.alloc(builtins.ClipMeta, nodes.len);
    defer allocator.free(src_metas);

    for (0..num_planes) |p| {
        const expr_str = plane_exprs[p];
        if (expr_str.len == 0) {
            // Empty plane string: copy when format matches clip 0, otherwise zero-fill (matching R82 std.Expr).
            const src0_fmt = src_fmts[0];
            if (src0_fmt.is_float == dst_fmt.is_float and src0_fmt.bits_per_sample == dst_fmt.bits_per_sample) {
                planes[p] = .copy;
                all_processed = false;
                continue;
            }
        }
        const effective_expr = if (expr_str.len == 0) "0" else expr_str;

        for (src_vfs, 0..) |vf, i| {
            const cf = common.colorFamilyFromVs(vf.colorFamily) orelse .gray;
            src_metas[i] = common.clipMetaFromVi(vf, @intCast(p), cf == .rgb).?;
        }
        const dst_cf = common.colorFamilyFromVs(out_vi.format.colorFamily) orelse .gray;
        const dst_meta = common.clipMetaFromVi(out_vi.format, @intCast(p), dst_cf == .rgb).?;
        const resolve_ctx: builtins.ResolveContext = .{
            .src_metas = src_metas,
            .dst_meta = dst_meta,
            .opt_int = opt_int,
        };

        var prog = parser.parse(allocator, effective_expr, .{
            .mode = .expr,
            .num_clips = @intCast(nodes.len),
            .default_boundary = default_boundary,
            .opt_int = opt_int,
            .builtin_ctx = &resolve_ctx,
            .dynamic_range_builtins = true,
        }) catch |err| {
            return common.fail(map_out, "Expr", "parse error on plane {d}: {s}", .{ p, @errorName(err) });
        };
        defer prog.deinit(allocator);

        try lower_mod.lower(allocator, &prog, gpu_ir.gpu_profile);
        try optimize_mod.optimize(allocator, &prog, gpu_ir.gpu_profile, .{
            .enable_value_changing = true,
            .enable_fma = true,
        });

        const pw: i32 = if (p == 0) out_vi.width else out_vi.width >> @intCast(out_vi.format.subSamplingW);
        const ph: i32 = if (p == 0) out_vi.height else out_vi.height >> @intCast(out_vi.format.subSamplingH);
        var info = try analysis_mod.analyze(allocator, &prog, src_fmts, dst_fmt, pw, ph, .{});
        defer info.deinit(allocator);

        var plan = try gpu_ir.buildPlan(allocator, &prog, &info, src_fmts, dst_fmt);
        errdefer plan.deinit(allocator);

        if (plan.key.nodes.len > max_gpu_nodes or plan.peak_live_values > max_gpu_live_values) {
            return common.fail(
                map_out,
                "Expr",
                "plane {d} expression exceeds GPU shader complexity limits ({d} nodes, {d} live values; max {d}/{d}); insert std.GPUDownload to run on CPU",
                .{ p, plan.key.nodes.len, plan.peak_live_values, max_gpu_nodes, max_gpu_live_values },
            );
        }

        if (spirv_emit.detectSmemTile(&plan.key, emit_opts.wg_x, emit_opts.wg_y, pw, ph)) |sm| {
            plan.key.smem_clip = sm.clip;
        } else if (spirv_emit.canUseVec4(&plan)) {
            plan.key.vec_width = 4;
        }

        const entry = ctx.pipeline_cache.acquire(ctx, &plan.key, emit_opts) catch |err| {
            return common.fail(map_out, "Expr", "failed to compile GPU shader for plane {d} ({s})", .{ p, @errorName(err) });
        };
        errdefer ctx.pipeline_cache.release(entry);

        const props = try common.buildPropBindings(allocator, &prog);
        errdefer common.freePropBindings(allocator, props);

        const bi_slice = try allocator.dupe(builtins.BuiltinSpec, prog.builtins.items);
        errdefer allocator.free(bi_slice);

        const abi = spirv_emit.AbiLayout.compute(plan.used_clips.len, plan.uniforms.len);
        planes[p] = .{ .compute = .{
            .plan = plan,
            .abi = abi,
            .entry = entry,
            .props = props,
            .builtins = bi_slice,
        } };
    }

    const deps = try allocator.alloc(vs.FilterDependency, nodes.len);
    defer allocator.free(deps);
    const data = try allocator.create(GpuExprData);

    keep_gpu = true;
    owns_src_fmts = false;
    owns_src_vfs = false;

    data.* = .{
        .ctx = ctx,
        .pool = pool,
        .nodes = nodes,
        .clip_num_frames = clip_num_frames,
        .src_fmts = src_fmts,
        .src_vfs = src_vfs,
        .out_vi = out_vi,
        .dst_fmt = dst_fmt,
        .planes = planes,
        .num_planes = num_planes,
        .all_processed = all_processed,
    };
    common.fillDeps(deps, nodes, clip_num_frames, out_vi.numFrames);
    zapi.createVideoFilterEx(out, "Expr", &data.out_vi, gpuExprGetFrame, gpuExprFree, .Parallel, .{ .gpu_output = true }, deps, data);
}

//! VapourSynth plugin entry point for `zexpr`.

const std = @import("std");
const builtin = @import("builtin");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;
const zon = @import("zon");
const expr = @import("vs/expr.zig");
const select = @import("vs/select.zig");
const prop_expr = @import("vs/prop_expr.zig");

extern "c" fn _write(fd: c_int, buf: [*]const u8, count: c_uint) c_int;

fn writeStderr(bytes: []const u8) void {
    if (builtin.target.os.tag == .windows) {
        _ = _write(2, bytes.ptr, @intCast(bytes.len));
    } else {
        _ = std.c.write(2, bytes.ptr, bytes.len);
    }
}

fn pluginTeardown() callconv(.c) void {
    expr.shutdownCache();
    if (comptime zon.vulkan) {
        @import("gpu/vkctx.zig").shutdownSavedCache();
    }
}

const return_sig: [:0]const u8 = if (zon.vulkan) "clip:vnode:all;" else "clip:vnode;";

export fn VapourSynthPluginInit2(plugin: *vs.Plugin, vspapi: *const vs.PLUGINAPI) void {
    const api_ver = vspapi.getAPIVersion.?();
    if (comptime zon.vulkan) {
        // VSVULKANAPI has no internal versioning, so GPU builds require exact API 4.3 (R82+).
        if (api_ver != vs.makeVersion(4, 3)) {
            writeStderr("zexpr: requires VapourSynth API 4.3 (R82+).\n");
            return;
        }
    } else {
        // CPU-only builds only rely on the backwards-compatible VSAPI >= 4.3 contract.
        if (api_ver < vs.makeVersion(4, 3)) {
            writeStderr("zexpr: requires VapourSynth API 4.3+ (R82+).\n");
            return;
        }
    }

    expr.registerTeardownHook(&pluginTeardown);
    const reg = ZAPI.Plugin(.v4_3).init(plugin, vspapi);
    reg.config("com.julek.zexpr", "zexpr", "AsmJit & Vulkan Expr plugin", zon.version);
    reg.function(expr.filter_name, expr.params, return_sig, expr.create);
    reg.function(select.filter_name, select.params, return_sig, select.create);
    reg.function(prop_expr.filter_name, prop_expr.params, return_sig, prop_expr.create);
}

//! Thin VapourSynth R82 Vulkan execution pool, per-frame scratch, and BDA address helpers.

const std = @import("std");
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsvk = vapoursynth.vsvulkan4;
const vkctx = @import("vkctx.zig");

pub fn errText(buf: *const [256]u8) []const u8 {
    const s = std.mem.sliceTo(buf, 0);
    return if (s.len > 0) s else "unknown error";
}

pub const ExecPool = struct {
    core: *vs.Core,
    vkapi: *const vsvk.API,
    handle: *vsvk.GPUExecPool,

    pub fn init(ctx: *const vkctx.VkCtx, errbuf: *[256]u8) !ExecPool {
        @memset(errbuf, 0);
        const handle = ctx.vkapi.createGPUExecPool.?(ctx.core, .compute, errbuf, errbuf.len) orelse {
            return error.CreateExecPoolFailed;
        };
        return .{ .core = ctx.core, .vkapi = ctx.vkapi, .handle = handle };
    }

    /// Drain all submitted work before destroying filter resources.
    pub fn drainForTeardown(self: *const ExecPool) bool {
        var errbuf: [256]u8 = @splat(0);
        return self.vkapi.gpuExecPoolWaitIdle.?(self.handle, &errbuf, errbuf.len).isSafeToDestroy();
    }

    /// Call LAST in filter `free()` after all Vulkan objects and `VkCtx` refs are released.
    pub fn free(self: *const ExecPool) void {
        self.vkapi.freeGPUExecPool.?(self.handle);
    }

    pub fn acquire(self: *const ExecPool, errbuf: *[256]u8) !ExecRecording {
        @memset(errbuf, 0);
        const rec = self.vkapi.gpuExecAcquire.?(self.handle, errbuf, errbuf.len) orelse {
            return error.ExecAcquireFailed;
        };
        const raw_cmd = self.vkapi.gpuExecCommandBuffer.?(rec).?;
        return .{
            .vkapi = self.vkapi,
            .handle = rec,
            .cmd = @ptrCast(raw_cmd),
            .done = false,
        };
    }
};

pub const ExecRecording = struct {
    vkapi: *const vsvk.API,
    handle: *vsvk.GPUExecContext,
    cmd: vk.CommandBuffer,
    done: bool = false,

    pub fn readsFrame(self: *const ExecRecording, frame: *const vs.Frame) void {
        self.vkapi.gpuExecReadsFrame.?(self.handle, frame);
    }

    pub fn writesPlane(self: *const ExecRecording, frame: *vs.Frame, plane: c_int) void {
        self.vkapi.gpuExecWritesPlane.?(self.handle, frame, plane);
    }

    pub fn usesBuffer(self: *const ExecRecording, buf: *vsvk.GPUBuffer) void {
        self.vkapi.gpuExecUsesBuffer.?(self.handle, buf);
    }

    pub fn submit(self: *ExecRecording, errbuf: *[256]u8) !u64 {
        var signaled: u64 = 0;
        @memset(errbuf, 0);
        self.done = true;
        if (self.vkapi.gpuExecSubmit.?(self.handle, &signaled, errbuf, errbuf.len) != 0) {
            return error.ExecSubmitFailed;
        }
        return signaled;
    }

    pub fn abandon(self: *ExecRecording) void {
        if (!self.done) {
            self.done = true;
            self.vkapi.gpuExecAbandon.?(self.handle);
        }
    }
};

pub const HostScratch = struct {
    handle: *vsvk.GPUBuffer,
    mapped: [*]u8,
    addr: u64,

    /// Allocate a host-visible, coherent, BDA-enabled per-frame buffer (preferring device-local
    /// ReBAR / unified memory when available). Caller MUST transfer ownership to
    /// `ExecRecording.usesBuffer` (never manually destroy after that).
    pub fn create(ctx: *const vkctx.VkCtx, size: u64, errbuf: *[256]u8) !HostScratch {
        var info: vsvk.BufferInfo = .{};
        @memset(errbuf, 0);
        const usage: u32 = @bitCast(vk.BufferUsageFlags{
            .storage_buffer = true,
            .shader_device_address = true,
        });
        const req_flags: u32 = @bitCast(vk.MemoryPropertyFlags{
            .host_visible = true,
            .host_coherent = true,
        });
        const pref_flags: u32 = @bitCast(vk.MemoryPropertyFlags{
            .device_local = true,
            .host_visible = true,
            .host_coherent = true,
        });
        const handle = ctx.vkapi.createGPUBuffer.?(
            ctx.core,
            size,
            usage,
            req_flags,
            pref_flags,
            &info,
            errbuf,
            errbuf.len,
        ) orelse return error.CreateBufferFailed;
        return .{
            .handle = handle,
            .mapped = @ptrCast(info.mapped.?),
            .addr = info.address,
        };
    }
};

pub fn planeDeviceAddress(ctx: *const vkctx.VkCtx, frame: *const vs.Frame, plane: c_int) u64 {
    var pinfo: vsvk.PlaneInfo = .{};
    _ = ctx.vkapi.getGPUPlane.?(frame, plane, &pinfo);
    const buf: vk.Buffer = @fromBackingInt(@backingInt(pinfo.buffer));
    return ctx.dev.getBufferDeviceAddress(&.{ .buffer = buf });
}

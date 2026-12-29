//! Process-global, per-VSCore refcounted Vulkan 1.4 context (`VkCtx`) for `zexpr`.
//!
//! Shares the dynamically loaded `vulkan-zig` dispatch tables, queried device capabilities,
//! single empty `VkPipelineLayout` (128-byte push constants), `VkPipelineCache`, and
//! `GpuPipelineCache` across all `zexpr.Expr` GPU instances on the same `VSCore`.

const std = @import("std");
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsvk = vapoursynth.vsvulkan4;
const pipeline_cache_mod = @import("pipeline_cache.zig");
const spirv_emit = @import("spirv_emit.zig");

const allocator = std.heap.c_allocator;

pub const DeviceCaps = struct {
    signed_zero_inf_nan_preserve_f32: bool = false,
    shader_float_16: bool = false,
    hw_f16_rte: bool = false,
    denorm_preserve_f16: bool = false,
};

const max_saved_cache_bytes: usize = 8 * 1024 * 1024;

const SavedPipelineCache = struct {
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    uuid: [vk.UUID_SIZE]u8 = @splat(0),
    blob: []u8 = &.{},

    fn matches(self: *const SavedPipelineCache, vendor_id: u32, device_id: u32, uuid: [vk.UUID_SIZE]u8) bool {
        return self.blob.len > 0 and
            self.vendor_id == vendor_id and
            self.device_id == device_id and
            std.mem.eql(u8, &self.uuid, &uuid);
    }

    fn replace(self: *SavedPipelineCache, vendor_id: u32, device_id: u32, uuid: [vk.UUID_SIZE]u8, new_blob: []u8) void {
        if (self.blob.len > 0) allocator.free(self.blob);
        self.vendor_id = vendor_id;
        self.device_id = device_id;
        self.uuid = uuid;
        self.blob = new_blob;
    }

    fn deinit(self: *SavedPipelineCache) void {
        if (self.blob.len > 0) allocator.free(self.blob);
        self.* = .{};
    }
};

pub const VkCtx = struct {
    core: *vs.Core,
    vsapi: *const vs.API,
    vkapi: *const vsvk.API,
    refcount: usize = 0,

    vki: *vk.InstanceWrapper,
    inst: vk.InstanceProxy,
    vkd: *vk.DeviceWrapper,
    dev: vk.DeviceProxy,
    pdev: vk.PhysicalDevice,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    pipeline_cache_uuid: [vk.UUID_SIZE]u8 = @splat(0),

    caps: DeviceCaps = .{},
    vk_pipeline_cache: vk.PipelineCache = .null,
    pipeline_layout: vk.PipelineLayout = .null,
    pipeline_cache: pipeline_cache_mod.GpuPipelineCache = .{},

    fn create(
        core: *vs.Core,
        vsapi: *const vs.API,
        vkapi: *const vsvk.API,
        errbuf: *[256]u8,
        saved: *const SavedPipelineCache,
    ) !*VkCtx {
        var handles: vsvk.CoreHandles = .{};
        @memset(errbuf, 0);
        if (vkapi.getVulkanHandles.?(core, &handles, errbuf, errbuf.len) != 0) {
            return error.VulkanHandlesFailed;
        }

        const vk_inst: vk.Instance = @ptrCast(handles.instance.?);
        const vk_pdev: vk.PhysicalDevice = @ptrCast(handles.physicalDevice.?);
        const vk_dev: vk.Device = @ptrCast(handles.device.?);
        const get_inst_proc: vk.PfnGetInstanceProcAddr = @ptrCast(handles.getInstanceProcAddr.?);

        const vki = try allocator.create(vk.InstanceWrapper);
        errdefer allocator.destroy(vki);
        vki.* = std.mem.zeroes(vk.InstanceWrapper);
        vki.dispatch.vkGetDeviceProcAddr = @ptrCast(get_inst_proc(vk_inst, "vkGetDeviceProcAddr"));
        vki.dispatch.vkGetPhysicalDeviceFeatures2 = @ptrCast(get_inst_proc(vk_inst, "vkGetPhysicalDeviceFeatures2"));
        vki.dispatch.vkGetPhysicalDeviceProperties2 = @ptrCast(get_inst_proc(vk_inst, "vkGetPhysicalDeviceProperties2"));
        const inst = vk.InstanceProxy.init(vk_inst, vki);

        const get_dev_proc = vki.dispatch.vkGetDeviceProcAddr.?;
        const vkd = try allocator.create(vk.DeviceWrapper);
        errdefer allocator.destroy(vkd);
        vkd.* = std.mem.zeroes(vk.DeviceWrapper);
        inline for (.{
            "vkCreatePipelineCache",
            "vkDestroyPipelineCache",
            "vkGetPipelineCacheData",
            "vkCreatePipelineLayout",
            "vkDestroyPipelineLayout",
            "vkCreateComputePipelines",
            "vkDestroyPipeline",
            "vkGetBufferDeviceAddress",
            "vkCmdBindPipeline",
            "vkCmdPushConstants",
            "vkCmdDispatch",
        }) |fn_name| {
            @field(vkd.dispatch, fn_name) = @ptrCast(get_dev_proc(vk_dev, fn_name));
        }
        const dev = vk.DeviceProxy.init(vk_dev, vkd);

        // Query only the device features & properties actually consumed by codegen and cache seeding.
        var f12 = std.mem.zeroes(vk.PhysicalDeviceVulkan12Features);
        f12.s_type = .physical_device_vulkan_1_2_features;
        var f2: vk.PhysicalDeviceFeatures2 = .{ .p_next = &f12, .features = .{} };
        inst.getPhysicalDeviceFeatures2(vk_pdev, &f2);

        var p12 = std.mem.zeroes(vk.PhysicalDeviceVulkan12Properties);
        p12.s_type = .physical_device_vulkan_1_2_properties;
        var p2: vk.PhysicalDeviceProperties2 = .{ .p_next = &p12, .properties = undefined };
        inst.getPhysicalDeviceProperties2(vk_pdev, &p2);

        const caps: DeviceCaps = .{
            .signed_zero_inf_nan_preserve_f32 = p12.shader_signed_zero_inf_nan_preserve_float_32 == .true,
            .shader_float_16 = f12.shader_float_16 == .true,
            .hw_f16_rte = f12.shader_float_16 == .true and
                p12.shader_rounding_mode_rte_float_16 == .true and
                p12.rounding_mode_independence != .none,
            .denorm_preserve_f16 = p12.shader_denorm_preserve_float_16 == .true and
                p12.denorm_behavior_independence != .none,
        };

        const vendor_id = p2.properties.vendor_id;
        const device_id = p2.properties.device_id;
        const cache_uuid = p2.properties.pipeline_cache_uuid;

        const pc_info: vk.PipelineCacheCreateInfo = if (saved.matches(vendor_id, device_id, cache_uuid)) .{
            .initial_data_size = saved.blob.len,
            .p_initial_data = saved.blob.ptr,
        } else .{};
        const vk_pc = try dev.createPipelineCache(&pc_info, null);
        errdefer dev.destroyPipelineCache(vk_pc, null);

        const pc_range = vk.PushConstantRange{
            .stage_flags = .{ .compute = true },
            .offset = 0,
            .size = spirv_emit.max_push_bytes,
        };
        const layout = try dev.createPipelineLayout(&.{
            .set_layout_count = 0,
            .p_set_layouts = null,
            .push_constant_range_count = 1,
            .p_push_constant_ranges = @ptrCast(&pc_range),
        }, null);
        errdefer dev.destroyPipelineLayout(layout, null);

        const self = try allocator.create(VkCtx);
        self.* = .{
            .core = core,
            .vsapi = vsapi,
            .vkapi = vkapi,
            .refcount = 1,
            .vki = vki,
            .inst = inst,
            .vkd = vkd,
            .dev = dev,
            .pdev = vk_pdev,
            .vendor_id = vendor_id,
            .device_id = device_id,
            .pipeline_cache_uuid = cache_uuid,
            .caps = caps,
            .vk_pipeline_cache = vk_pc,
            .pipeline_layout = layout,
        };
        return self;
    }

    fn exportPipelineCacheBlob(self: *const VkCtx) ?[]u8 {
        if (self.vk_pipeline_cache == .null) return null;
        var size: usize = 0;
        _ = self.dev.getPipelineCacheData(self.vk_pipeline_cache, &size, null) catch return null;
        if (size == 0 or size > max_saved_cache_bytes) return null;
        const blob = allocator.alloc(u8, size) catch return null;
        var written = size;
        _ = self.dev.getPipelineCacheData(self.vk_pipeline_cache, &written, blob.ptr) catch {
            allocator.free(blob);
            return null;
        };
        if (written == 0) {
            allocator.free(blob);
            return null;
        }
        if (written < blob.len) {
            return allocator.realloc(blob, written) catch {
                allocator.free(blob);
                return null;
            };
        }
        return blob;
    }

    fn destroy(self: *VkCtx, save_cache: bool) void {
        self.pipeline_cache.deinit(self);
        if (self.pipeline_layout != .null) self.dev.destroyPipelineLayout(self.pipeline_layout, null);
        if (self.vk_pipeline_cache != .null) {
            if (save_cache) {
                if (self.exportPipelineCacheBlob()) |blob| {
                    lockRegistry();
                    saved_cache.replace(self.vendor_id, self.device_id, self.pipeline_cache_uuid, blob);
                    unlockRegistry();
                }
            }
            self.dev.destroyPipelineCache(self.vk_pipeline_cache, null);
        }
        allocator.destroy(self.vkd);
        allocator.destroy(self.vki);
        allocator.destroy(self);
    }

    /// Create a compute pipeline from SPIR-V 1.6 words using Vulkan 1.4 maintenance5 inline module info.
    pub fn createComputePipeline(self: *const VkCtx, spv: []const u32) !vk.Pipeline {
        const mod_info: vk.ShaderModuleCreateInfo = .{
            .code_size = spv.len * @sizeOf(u32),
            .p_code = spv.ptr,
        };
        const cp_info: vk.ComputePipelineCreateInfo = .{
            .stage = .{
                .p_next = &mod_info,
                .stage = .{ .compute = true },
                .module = .null,
                .p_name = "main",
            },
            .layout = self.pipeline_layout,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        };
        var pipe: vk.Pipeline = .null;
        _ = try self.dev.createComputePipelines(self.vk_pipeline_cache, &.{cp_info}, null, @ptrCast(&pipe));
        return pipe;
    }
};

var registry_mutex: std.Io.Mutex = .init;
var registry: std.AutoHashMapUnmanaged(*vs.Core, *VkCtx) = .empty;
var saved_cache: SavedPipelineCache = .{};

fn lockRegistry() void {
    std.Io.Threaded.mutexLockUncancelable(&registry_mutex);
}

fn unlockRegistry() void {
    std.Io.Threaded.mutexUnlock(&registry_mutex);
}

pub fn shutdownSavedCache() void {
    if (!registry_mutex.tryLock()) return;
    defer unlockRegistry();
    saved_cache.deinit();
}

pub fn acquire(core: *vs.Core, vsapi: *const vs.API, vkapi: *const vsvk.API, errbuf: *[256]u8) !*VkCtx {
    lockRegistry();
    defer unlockRegistry();

    if (registry.get(core)) |existing| {
        existing.refcount += 1;
        return existing;
    }
    const ctx = try VkCtx.create(core, vsapi, vkapi, errbuf, &saved_cache);
    errdefer ctx.destroy(false);
    try registry.put(allocator, core, ctx);
    return ctx;
}

pub fn release(ctx: *VkCtx) void {
    lockRegistry();
    var to_destroy: ?*VkCtx = null;
    if (ctx.refcount <= 1) {
        _ = registry.remove(ctx.core);
        if (registry.count() == 0) {
            registry.deinit(allocator);
            registry = .empty;
        }
        to_destroy = ctx;
    } else {
        ctx.refcount -= 1;
    }
    unlockRegistry();

    if (to_destroy) |dead| {
        dead.destroy(true);
    }
}

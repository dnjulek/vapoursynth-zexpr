//! Refcounted per-core GPU compute pipeline cache (`GpuPipelineCache`).
//!
//! Keyed by full structural equality on `gpu_ir.ShaderKey` (canonicalized post-optimize DAG with
//! constants slotted into uniforms, dense local clip formats, dst format, and `opt_int`).
//! Live filter instances hold a reference on their cache entries; LRU eviction only destroys
//! unreferenced entries (`refcount == 0`) so no pipeline in use by submitted frames is freed.

const std = @import("std");
const vk = @import("vulkan");
const gpu_ir = @import("gpu_ir.zig");
const spirv_emit = @import("spirv_emit.zig");
const vkctx = @import("vkctx.zig");

const allocator = std.heap.c_allocator;

pub const default_capacity: usize = 256;

pub const CacheEntry = struct {
    key: gpu_ir.ShaderKey,
    key_hash: u64,
    pipeline: vk.Pipeline,
    refcount: usize = 0,
    last_used: u64 = 0,
};

pub const GpuPipelineCache = struct {
    mutex: std.atomic.Mutex = .unlocked,
    entries: std.ArrayList(*CacheEntry) = .empty,
    tick: u64 = 0,

    fn lock(self: *GpuPipelineCache) void {
        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
    }

    fn unlock(self: *GpuPipelineCache) void {
        self.mutex.unlock();
    }

    /// Look up or compile and insert a `VkPipeline` for `key`. Caller holds 1 refcount until `release`.
    pub fn acquire(
        self: *GpuPipelineCache,
        ctx: *const vkctx.VkCtx,
        key: *const gpu_ir.ShaderKey,
        opts: spirv_emit.EmitOptions,
    ) !*CacheEntry {
        const h = key.hash();

        // Fast path: check under lock first.
        self.lock();
        for (self.entries.items) |entry| {
            if (entry.key_hash == h and entry.key.eql(key)) {
                entry.refcount += 1;
                self.tick += 1;
                entry.last_used = self.tick;
                self.unlock();
                return entry;
            }
        }
        self.unlock();

        // Cache miss: emit SPIR-V and invoke driver compiler outside the cache lock so
        // concurrent filter creation on distinct expressions runs in parallel.
        const spv = try spirv_emit.emitSpirv(allocator, key, opts);
        defer allocator.free(spv);
        const pipe = try ctx.createComputePipeline(spv);
        errdefer ctx.dev.destroyPipeline(pipe, null);

        var cloned_key = try key.clone(allocator);
        errdefer cloned_key.deinit(allocator);

        const new_entry = try allocator.create(CacheEntry);
        errdefer allocator.destroy(new_entry);

        var duplicate_pipe: vk.Pipeline = .null;
        var evicted_pipe: vk.Pipeline = .null;

        self.lock();
        // Double-check in case another thread compiled the same key concurrently.
        for (self.entries.items) |entry| {
            if (entry.key_hash == h and entry.key.eql(key)) {
                entry.refcount += 1;
                self.tick += 1;
                entry.last_used = self.tick;
                duplicate_pipe = pipe;
                self.unlock();
                cloned_key.deinit(allocator);
                allocator.destroy(new_entry);
                ctx.dev.destroyPipeline(duplicate_pipe, null);
                return entry;
            }
        }

        // Evict oldest unreferenced entry if over capacity.
        if (self.entries.items.len >= default_capacity) {
            var victim_idx: ?usize = null;
            var oldest: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |entry, i| {
                if (entry.refcount == 0 and entry.last_used < oldest) {
                    oldest = entry.last_used;
                    victim_idx = i;
                }
            }
            if (victim_idx) |vi| {
                const victim = self.entries.swapRemove(vi);
                evicted_pipe = victim.pipeline;
                victim.key.deinit(allocator);
                allocator.destroy(victim);
            }
        }

        self.tick += 1;
        new_entry.* = .{
            .key = cloned_key,
            .key_hash = h,
            .pipeline = pipe,
            .refcount = 1,
            .last_used = self.tick,
        };
        self.entries.append(allocator, new_entry) catch |err| {
            self.unlock();
            if (evicted_pipe != .null) ctx.dev.destroyPipeline(evicted_pipe, null);
            return err;
        };
        self.unlock();

        if (evicted_pipe != .null) {
            ctx.dev.destroyPipeline(evicted_pipe, null);
        }
        return new_entry;
    }

    /// Release a filter instance's reference. Must be called AFTER `ExecPool.drainForTeardown()`.
    pub fn release(self: *GpuPipelineCache, entry: *CacheEntry) void {
        self.lock();
        defer self.unlock();
        std.debug.assert(entry.refcount > 0);
        entry.refcount -= 1;
    }

    /// Destroy all cached pipelines on `VkCtx` teardown.
    pub fn deinit(self: *GpuPipelineCache, ctx: *const vkctx.VkCtx) void {
        self.lock();
        defer self.unlock();
        for (self.entries.items) |entry| {
            ctx.dev.destroyPipeline(entry.pipeline, null);
            entry.key.deinit(allocator);
            allocator.destroy(entry);
        }
        self.entries.deinit(allocator);
        self.entries = .empty;
    }
};

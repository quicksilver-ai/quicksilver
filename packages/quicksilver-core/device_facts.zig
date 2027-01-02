//! Single-owner runtime device facts registry and memory admission ledger (#306 Slice B).
//!
//! - Joins every opened backend handle (`Device.initWithVTable`) to its probed `quickdevice`
//!   profile via quickdevice's canonical `JoinKey` (built-in backends) or the one-GPU-per-vendor
//!   fallback (dynamic plugins until #305's ABI join key lands, B-1).
//! - Owns one `MemoryLedger` per joined device under a strict leaf mutex (`g_mu -> ledger.mu`).
//! - Never frees cached registry entries (up to `MAX_ENTRIES = 8` devices per process); test
//!   entries come from `initForTest` (compile error outside `builtin.is_test`) and take no slot.

const std = @import("std");
const builtin = @import("builtin");
const quickdevice = @import("quickdevice");
const qs_image_opts = @import("qs_image_opts");
const types = @import("types.zig");
const config = @import("config.zig");
const hal = @import("backend/backend.zig");
const cuda_api = @import("backend/cuda_api.zig");

const Error = types.Error;

pub const MAX_ENTRIES: usize = 8;

/// Minimum macOS unified-memory OS headroom reserve (`4 GiB`, `#1028`) kept unwired/unreserved
/// for macOS kernel + WindowServer + `watchdogd` on real Macs (`total >= 8 GiB`).
pub const MIN_OS_HEADROOM_BYTES: u64 = quickdevice.MIN_OS_HEADROOM_BYTES;
/// Maximum OS headroom reserve (`32 GiB`, capped at `total / 8` on smaller hosts) kept
/// unwired/unreserved for the OS and watchdog (`#1028`, `#1056` D4, `#1121` D5).
pub const MAX_OS_HEADROOM_BYTES: u64 = quickdevice.MAX_OS_HEADROOM_BYTES;
/// Minimum budget floor (`512 MiB`) so tiny synthetic test profiles keep `min(total, 512 MiB)`.
pub const MIN_BUDGET_FLOOR_BYTES: u64 = quickdevice.MIN_BUDGET_FLOOR_BYTES;
/// Backwards-compatible aliases for macOS unified-memory headroom constants.
pub const MAX_MACOS_OS_HEADROOM_BYTES: u64 = MAX_OS_HEADROOM_BYTES;
pub const MIN_MACOS_BUDGET_FLOOR_BYTES: u64 = MIN_BUDGET_FLOOR_BYTES;

/// Computes the hardware total GPU-allocation ceiling (`alloc_ceiling`, `#1028` addendum).
/// Delegates to `quickdevice.effectiveAllocCeiling` so core `MemoryLedger` and `qsrv` share one owner.
pub fn effectiveAllocCeiling(profile: *const quickdevice.DeviceProfile) u64 {
    return quickdevice.effectiveAllocCeiling(profile);
}

/// Computes the Metal wired-residency ceiling (`wired_ceiling` / `budget`, `#1028`, `#1056` D1/D4).
pub fn effectiveBudget(profile: *const quickdevice.DeviceProfile) u64 {
    return quickdevice.effectiveWiredCeiling(profile);
}

/// Computes the host-mapped backing ceiling (`host_mapped_budget`, `#1121` D5):
/// - On unified-memory devices (or synthetic profiles without `unified_memory` set): aliases
///   `effectiveBudget(profile)`.
/// - On discrete GPUs (`unified_memory == false`): uses `host_memory_bytes` minus OS headroom
///   `min(32 GiB, total / 8)` (clamped by `min(total, 512 MiB)` floor). Fails closed to `0` when
///   `host_memory_bytes == 0` so discrete GPU VRAM (`profile.total_memory_bytes`) is never
///   conflated with host RAM.
pub fn effectiveHostMappedBudget(profile: *const quickdevice.DeviceProfile, host_memory_bytes: u64) u64 {
    const is_discrete = profile.present(.unified_memory) and !profile.unified_memory;
    if (!is_discrete) return effectiveBudget(profile);
    if (host_memory_bytes == 0) return 0;
    const headroom = @min(MAX_OS_HEADROOM_BYTES, host_memory_bytes / 8);
    const floor = @min(host_memory_bytes, MIN_BUDGET_FLOOR_BYTES);
    return @max(host_memory_bytes -| headroom, floor);
}

/// Accounting domain for a `MemoryLedger` backing lease (`#1121` D5).
pub const LeaseDomain = enum {
    /// GPU-accessible memory (discrete VRAM on discrete GPUs; unified RAM on UMA).
    device,
    /// Host-mapped backing memory (e.g. mmap'd safetensors on discrete GPUs).
    /// Aliased to `device` on unified-memory devices; bounded by `host_mapped_budget`
    /// independently of VRAM on discrete GPUs.
    host_mapped,
};

pub const LedgerSnapshot = struct {
    alloc_ceiling: u64 = 0,
    effective_alloc_limit: u64 = 0,
    budget: u64 = 0,
    reserved: u64 = 0,
    host_mapped_budget: u64 = 0,
    host_mapped_reserved: u64 = 0,
    wired: u64 = 0,
    wired_unreserved: u64 = 0,
    wired_limit: u64 = 0,
    epoch: u64 = 1,
};

/// Single backing-budget admission token returned by `MemoryLedger.lease` (`#1121` D1/D2/D5).
/// Replaces both `Reservation` and `BufferCharge`. Releasing twice is a no-op; `errdefer l.release()`
/// cleans up on any partial failure.
pub const Lease = struct {
    ledger: ?*MemoryLedger = null,
    domain: LeaseDomain = .device,
    reserved: u64 = 0,

    pub fn release(self: *Lease) void {
        const l = self.ledger orelse return;
        const n = self.reserved;
        const dom = self.domain;
        self.ledger = null;
        self.reserved = 0;
        if (n > 0) l.releaseReserved(n, dom);
    }

    /// Reconciles this lease after a backend allocation returned `actual_bytes` (which may be
    /// rounded up or down relative to the pre-leased `self.reserved`). Never refuses post-alloc.
    pub fn reconcileActual(self: *Lease, actual_bytes: u64) void {
        const l = self.ledger orelse return;
        if (actual_bytes > self.reserved) {
            l.addReservedUnchecked(actual_bytes - self.reserved, self.domain);
        } else if (actual_bytes < self.reserved) {
            l.releaseReserved(self.reserved - actual_bytes, self.domain);
        }
        self.reserved = actual_bytes;
    }

    /// Draws `covered_bytes` (`alignUp(requested_len, page)`) from this lease for one
    /// `Buffer.allocCovered` allocation and returns a child `Lease` owning `actual_bytes`.
    /// If the backend rounded up past `covered_bytes`, the excess `actual_bytes - covered_bytes`
    /// is added to the ledger in every build mode (P1-4, R6); `allocCovered` never refuses
    /// an already-allocated buffer.
    pub fn draw(self: *Lease, covered_bytes: u64, actual_bytes: u64) Error!Lease {
        const l = self.ledger orelse return Error.NotAdmitted;
        if (covered_bytes > self.reserved) return Error.MemoryBudgetExceeded;
        self.reserved -= covered_bytes;
        if (actual_bytes > covered_bytes) {
            l.addReservedUnchecked(actual_bytes - covered_bytes, self.domain);
        } else if (actual_bytes < covered_bytes) {
            l.releaseReserved(covered_bytes - actual_bytes, self.domain);
        }
        return .{ .ledger = l, .domain = self.domain, .reserved = actual_bytes };
    }
};

/// Single per-device owner of both reserved backing admissions and Metal wired residency
/// (`#1056` D1/D4, `#1121` D1/D2/D5). Enforces the single total inequality
/// `reserved + wired_unreserved <= budget` alongside `wired <= wired_limit <= budget`
/// (and `host_mapped_reserved <= host_mapped_budget` on discrete GPUs) under one strict leaf
/// mutex `mu` (lock order: `MemPool.mu -> HoldContext.residency_mu -> MemoryLedger.mu`).
/// Nothing external is ever called while `mu` is held.
pub const MemoryLedger = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    /// Hard total allocation ceiling (`total_memory_bytes - os_reserve` on macOS UMA, `#1028`).
    alloc_ceiling: u64 = 0,
    /// Caller-configured allocation limit (`mlx_set_memory_limit`); internally clamped to `alloc_ceiling`.
    configured_alloc_limit: ?u64 = null,
    /// External host/server budget cap (`qsrv` `Open.memory_budget`, `#1028`); narrow-only,
    /// applied alongside `configured_alloc_limit` so `effective = min(alloc_ceiling, configured, external)`.
    external_budget: ?u64 = null,
    /// Hard wired-residency ceiling (`min(recommended_working_set_bytes, alloc_ceiling)`, `#1028`, `#1056`).
    budget: u64 = 0,
    reserved: u64 = 0,
    host_mapped_budget: u64 = 0,
    host_mapped_reserved: u64 = 0,
    discrete_domains: bool = false,
    wired: u64 = 0,
    wired_unreserved: u64 = 0,
    /// Explicit wired-residency limit set by `setWiredLimit*`; `null` means default (`budget`).
    /// Internally clamped to `budget` (`wired_ceiling`) via `effectiveWiredLimitLocked()`.
    explicit_wired_limit: ?u64 = null,
    /// Monotonic generation bumped under `mu` on headroom growth/release; read lock-free via
    /// `currentEpoch()` so refused-weight hot paths stay a single atomic load.
    epoch: std.atomic.Value(u64) = .init(1),

    pub fn init(budget_bytes: u64) MemoryLedger {
        return initWithCeilings(budget_bytes, budget_bytes, budget_bytes, false);
    }

    pub fn initWithDomains(device_budget: u64, host_mapped_budget: u64, discrete_domains: bool) MemoryLedger {
        return initWithCeilings(device_budget, device_budget, host_mapped_budget, discrete_domains);
    }

    pub fn initWithCeilings(alloc_ceiling: u64, wired_ceiling: u64, host_mapped_budget: u64, discrete_domains: bool) MemoryLedger {
        const eff_alloc = @max(alloc_ceiling, wired_ceiling);
        return .{
            .alloc_ceiling = eff_alloc,
            .configured_alloc_limit = null,
            .external_budget = null,
            .budget = wired_ceiling,
            .host_mapped_budget = if (discrete_domains) host_mapped_budget else eff_alloc,
            .discrete_domains = discrete_domains,
            .explicit_wired_limit = null,
            .epoch = .init(1),
        };
    }

    inline fn effectiveAllocLimitLocked(self: *const MemoryLedger) u64 {
        var lim = self.alloc_ceiling;
        // Match MLX v0.33.0 `MetalAllocator::set_memory_limit(0)`: 0 triggers aggressive cache
        // reclamation rather than hard-refusing every allocation, while remaining bounded by
        // hardware `alloc_ceiling` and any `external_budget`.
        if (self.configured_alloc_limit) |cl| {
            if (cl > 0) lim = @min(lim, cl);
        }
        if (self.external_budget) |eb| lim = @min(lim, eb);
        return lim;
    }

    inline fn effectiveWiredLimitLocked(self: *const MemoryLedger) u64 {
        return if (self.explicit_wired_limit) |wl| @min(self.budget, wl) else self.budget;
    }

    pub fn deinit(self: *MemoryLedger) void {
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    pub fn snapshot(self: *MemoryLedger) LedgerSnapshot {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return .{
            .alloc_ceiling = self.alloc_ceiling,
            .effective_alloc_limit = self.effectiveAllocLimitLocked(),
            .budget = self.budget,
            .reserved = self.reserved,
            .host_mapped_budget = if (self.discrete_domains) self.host_mapped_budget else self.alloc_ceiling,
            .host_mapped_reserved = if (self.discrete_domains) self.host_mapped_reserved else self.reserved,
            .wired = self.wired,
            .wired_unreserved = self.wired_unreserved,
            .wired_limit = self.effectiveWiredLimitLocked(),
            .epoch = self.epoch.load(.acquire),
        };
    }

    pub fn allocCeilingBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.alloc_ceiling;
    }

    pub fn effectiveAllocLimitBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.effectiveAllocLimitLocked();
    }

    pub fn allocHeadroom(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const used_total = self.reserved +| self.wired_unreserved;
        return self.effectiveAllocLimitLocked() -| used_total;
    }

    pub fn budgetBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.budget;
    }

    pub fn reservedBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.reserved;
    }

    pub fn hostMappedBudgetBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return if (self.discrete_domains) self.host_mapped_budget else self.alloc_ceiling;
    }

    pub fn hostMappedReservedBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return if (self.discrete_domains) self.host_mapped_reserved else self.reserved;
    }

    pub fn wiredBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.wired;
    }

    pub fn wiredLimit(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.effectiveWiredLimitLocked();
    }

    /// Remaining headroom for wiring an ALREADY-reserved allocation (`effective_wired_limit -| wired`).
    pub fn wiredLimitHeadroom(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.effectiveWiredLimitLocked() -| self.wired;
    }

    pub fn currentEpoch(self: *const MemoryLedger) u64 {
        return self.epoch.load(.acquire);
    }

    /// Remaining headroom for wiring an unreserved GPU allocation (`#1056` N3):
    /// `min(wired_limit -| wired, effective_alloc_limit -| reserved -| wired_unreserved)`.
    pub fn wiredHeadroom(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const by_limit = self.effectiveWiredLimitLocked() -| self.wired;
        const used_total = self.reserved +| self.wired_unreserved;
        const by_alloc = self.effectiveAllocLimitLocked() -| used_total;
        return @min(by_limit, by_alloc);
    }

    /// Upper bound on an unreserved wired allocation even if every currently wired unreserved
    /// allocation were evicted: `min(wired_limit -| wired_reserved_backed, effective_alloc_limit -| reserved)`.
    pub fn wiredUnreservedCap(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const wired_reserved_backed = self.wired -| self.wired_unreserved;
        const by_limit = self.effectiveWiredLimitLocked() -| wired_reserved_backed;
        const by_alloc = self.effectiveAllocLimitLocked() -| self.reserved;
        return @min(by_limit, by_alloc);
    }

    /// Hard backing admission (`#1028`, `#1056` D1, `#1121` D2/D5):
    /// - On `.device` (and `.host_mapped` on unified-memory devices): enforces
    ///   `reserved + wired_unreserved + bytes <= effective_alloc_limit`. Unknown ceiling (`0`) refuses.
    /// - On `.host_mapped` on discrete GPUs: enforces `host_mapped_reserved + bytes <= host_mapped_budget`.
    pub fn lease(self: *MemoryLedger, bytes: u64, domain: LeaseDomain) Error!Lease {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (domain == .host_mapped and self.discrete_domains) {
            if (self.host_mapped_budget == 0) return Error.MemoryBudgetExceeded;
            const next_hm = std.math.add(u64, self.host_mapped_reserved, bytes) catch return Error.MemoryBudgetExceeded;
            if (next_hm > self.host_mapped_budget) return Error.MemoryBudgetExceeded;
            self.host_mapped_reserved = next_hm;
            return .{ .ledger = self, .domain = .host_mapped, .reserved = bytes };
        }
        const alloc_lim = self.effectiveAllocLimitLocked();
        if (alloc_lim == 0) return Error.MemoryBudgetExceeded;
        const next_res = std.math.add(u64, self.reserved, bytes) catch return Error.MemoryBudgetExceeded;
        const next_total = std.math.add(u64, next_res, self.wired_unreserved) catch return Error.MemoryBudgetExceeded;
        if (next_total > alloc_lim) return Error.MemoryBudgetExceeded;
        self.reserved = next_res;
        return .{ .ledger = self, .domain = domain, .reserved = bytes };
    }

    /// Reserves `bytes` for Metal residency wiring (`HoldContext.wireSlot`):
    /// - When `reserved_backed == false`: requires `reserved + wired_unreserved + bytes <= effective_alloc_limit`
    ///   AND `wired + bytes <= effective_wired_limit`.
    /// - When `reserved_backed == true` (all buffers/wraps/shards holding a `Lease`):
    ///   requires `wired + bytes <= effective_wired_limit` (no double-count against `reserved`).
    pub fn tryReserveWired(self: *MemoryLedger, bytes: u64, reserved_backed: bool) bool {
        if (bytes == 0) return false;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.budget == 0) return false;
        const next_wired = std.math.add(u64, self.wired, bytes) catch return false;
        if (next_wired > self.effectiveWiredLimitLocked()) return false;
        if (!reserved_backed) {
            const alloc_lim = self.effectiveAllocLimitLocked();
            if (alloc_lim == 0) return false;
            const next_unres = std.math.add(u64, self.wired_unreserved, bytes) catch return false;
            const next_total = std.math.add(u64, self.reserved, next_unres) catch return false;
            if (next_total > alloc_lim) return false;
            self.wired_unreserved = next_unres;
        }
        self.wired = next_wired;
        return true;
    }

    /// Releases `bytes` from Metal wired residency and bumps `epoch` so previously denied
    /// callers re-probe headroom.
    pub fn releaseWired(self: *MemoryLedger, bytes: u64, reserved_backed: bool) void {
        if (bytes == 0) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        std.debug.assert(self.wired >= bytes);
        self.wired -|= bytes;
        if (!reserved_backed) {
            std.debug.assert(self.wired_unreserved >= bytes);
            self.wired_unreserved -|= bytes;
        }
        _ = self.epoch.fetchAdd(1, .release);
    }

    /// Updates caller-configured allocation limit (`mlx_set_memory_limit`, `#1028` addendum §2):
    /// accepts any `u64` (never errors), stores caller's value, returns previous configured value
    /// (defaulting to `alloc_ceiling`), and clamps internally to `min(alloc_ceiling, limit_bytes)`.
    pub fn setAllocLimitReturningPrevious(self: *MemoryLedger, limit_bytes: u64) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const prev_effective = self.effectiveAllocLimitLocked();
        const prev_configured = self.configured_alloc_limit orelse self.alloc_ceiling;
        self.configured_alloc_limit = limit_bytes;
        if (self.effectiveAllocLimitLocked() > prev_effective) {
            _ = self.epoch.fetchAdd(1, .release);
        }
        return prev_configured;
    }

    /// The value the caller last configured, unclamped (what MLX's `get_memory_limit` returns).
    pub fn configuredAllocLimitBytes(self: *MemoryLedger) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.configured_alloc_limit orelse self.alloc_ceiling;
    }

    /// Resets caller-configured allocation limit back to `alloc_ceiling` on `Runtime` shutdown.
    pub fn resetAllocLimitToDefault(self: *MemoryLedger) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const prev_effective = self.effectiveAllocLimitLocked();
        self.configured_alloc_limit = null;
        if (self.effectiveAllocLimitLocked() > prev_effective) {
            _ = self.epoch.fetchAdd(1, .release);
        }
    }

    /// Applies an external host/server memory budget (`qsrv` `Open.memory_budget`, `#1028`).
    /// Narrow-only: `budget_bytes == 0` clears the external cap; positive values narrow
    /// `effective_alloc_limit` to `min(alloc_ceiling, configured_alloc_limit, budget_bytes)`.
    /// Returns the resulting effective allocation limit.
    pub fn setExternalBudget(self: *MemoryLedger, budget_bytes: u64) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const prev_effective = self.effectiveAllocLimitLocked();
        self.external_budget = if (budget_bytes == 0) null else budget_bytes;
        const next_effective = self.effectiveAllocLimitLocked();
        if (next_effective > prev_effective) {
            _ = self.epoch.fetchAdd(1, .release);
        }
        return next_effective;
    }

    /// Updates `wired_limit` (must be `<= budget`); returns the previous effective `wired_limit`.
    /// Bumps `epoch` when growing so denied/unwired slots re-probe.
    pub fn setWiredLimit(self: *MemoryLedger, limit_bytes: u64) Error!u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (limit_bytes > self.budget) return Error.MemoryBudgetExceeded;
        const prev = self.effectiveWiredLimitLocked();
        self.explicit_wired_limit = limit_bytes;
        if (limit_bytes > prev) _ = self.epoch.fetchAdd(1, .release);
        return prev;
    }

    /// Updates `wired_limit` (must be `<= budget`) and returns the previous explicit limit
    /// (`0` if never explicitly set, matching MLX `mlx_set_wired_limit` parity without a
    /// duplicate shadow atomic on `Runtime`, `#1121` P3).
    pub fn setWiredLimitReturningExplicit(self: *MemoryLedger, limit_bytes: u64) Error!u64 {
        const r = try self.setWiredLimitWithRawCap(limit_bytes, self.budget);
        return r.prev;
    }

    /// Stock MLX compatible `mlx_set_wired_limit` (`#1028` addendum §2):
    /// - Refuses `limit_bytes > raw_working_set` with `Error.MemoryBudgetExceeded`.
    /// - For `wired_ceiling < limit_bytes <= raw_working_set`, accepts and returns previous
    ///   explicit limit while clamping effective residency internally to `wired_ceiling` (`self.budget`).
    pub fn setWiredLimitWithRawCap(
        self: *MemoryLedger,
        limit_bytes: u64,
        raw_working_set: u64,
    ) Error!struct { prev: u64, clamped: bool } {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const cap = @max(self.budget, raw_working_set);
        if (limit_bytes > cap) return Error.MemoryBudgetExceeded;
        const prev_effective = self.effectiveWiredLimitLocked();
        const prev_explicit = self.explicit_wired_limit orelse 0;
        self.explicit_wired_limit = limit_bytes;
        const next_effective = self.effectiveWiredLimitLocked();
        if (next_effective > prev_effective) _ = self.epoch.fetchAdd(1, .release);
        return .{ .prev = prev_explicit, .clamped = limit_bytes > self.budget };
    }

    /// Resets `wired_limit` back to full device `budget` and clears explicit-limit history
    /// (called on `Runtime` shutdown so a tight `mlx_set_wired_limit` cannot outlive its
    /// `Runtime` and the next `Runtime`'s first `mlx_set_wired_limit` sees `prev == 0`).
    pub fn resetWiredLimitToDefault(self: *MemoryLedger) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const prev_effective = self.effectiveWiredLimitLocked();
        self.explicit_wired_limit = null;
        if (self.budget > prev_effective) _ = self.epoch.fetchAdd(1, .release);
    }

    /// Adds backend rounding excess to `reserved` in all build modes (P1-4, R6).
    fn addReservedUnchecked(self: *MemoryLedger, excess: u64, domain: LeaseDomain) void {
        if (excess == 0) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (domain == .host_mapped and self.discrete_domains) {
            self.host_mapped_reserved +|= excess;
        } else {
            self.reserved +|= excess;
        }
    }

    /// Releases `bytes` from `reserved` (or `host_mapped_reserved` on discrete GPUs): asserts in
    /// debug/safe builds if `bytes > reserved` and saturates in release builds (Appendix D).
    /// Bumps `epoch` when releasing from the device domain so denied wired allocations re-probe
    /// newly freed device headroom (discrete `host_mapped` does not affect device `wired` checks).
    fn releaseReserved(self: *MemoryLedger, bytes: u64, domain: LeaseDomain) void {
        if (bytes == 0) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (domain == .host_mapped and self.discrete_domains) {
            std.debug.assert(self.host_mapped_reserved >= bytes);
            self.host_mapped_reserved -|= bytes;
        } else {
            std.debug.assert(self.reserved >= bytes);
            self.reserved -|= bytes;
            _ = self.epoch.fetchAdd(1, .release);
        }
    }
};

/// Joined runtime facts + memory ledger for one physical device.
pub const DeviceFacts = struct {
    join_key_buf: [64]u8 = @splat(0),
    join_key_len: usize = 0,
    profile: quickdevice.DeviceProfile = .{},
    ledger: MemoryLedger = .{},
    is_test: bool = false,

    pub fn joinKey(self: *const DeviceFacts) []const u8 {
        return self.join_key_buf[0..self.join_key_len];
    }

    pub fn pageSize(self: *const DeviceFacts) Error!usize {
        if (!self.profile.present(.page_size)) return Error.DeviceProfileMismatch;
        const ps = self.profile.page_size;
        if (!quickdevice.isValidPageSize(ps)) return Error.DeviceProfileMismatch;
        return std.math.cast(usize, ps) orelse Error.DeviceProfileMismatch;
    }

    pub fn maxBufferBytes(self: *const DeviceFacts) Error!u64 {
        if (!self.profile.present(.max_buffer_bytes) or self.profile.max_buffer_bytes == 0) {
            return Error.DeviceProfileMismatch;
        }
        return self.profile.max_buffer_bytes;
    }

    pub fn workingSetBytes(self: *const DeviceFacts) ?u64 {
        if (!self.profile.present(.recommended_working_set_bytes) or self.profile.recommended_working_set_bytes == 0) {
            return null;
        }
        return self.profile.recommended_working_set_bytes;
    }

    pub fn totalMemoryBytes(self: *const DeviceFacts) ?u64 {
        if (!self.profile.present(.total_memory_bytes) or self.profile.total_memory_bytes == 0) {
            return null;
        }
        return self.profile.total_memory_bytes;
    }

    /// Synchronizes `dev.info` capacity fields from the joined profile (P1-2).
    pub fn applyToDeviceInfo(self: *const DeviceFacts, info: *hal.DeviceInfo) void {
        info.max_buffer_bytes = if (self.profile.present(.max_buffer_bytes)) self.profile.max_buffer_bytes else 0;
        info.recommended_working_set_bytes = if (self.profile.present(.recommended_working_set_bytes)) self.profile.recommended_working_set_bytes else 0;
        if (self.profile.present(.total_memory_bytes)) {
            info.memory_size_bytes = self.profile.total_memory_bytes;
        }
    }
};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_entries: [MAX_ENTRIES]?*DeviceFacts = @splat(null);
var g_entry_count: usize = 0;
/// Process-wide narrow-only external budget (`qsrv` `--memory-budget-mb` / `qs_ext_set_memory_budget`, `#1028`).
/// Applied to every already-joined `DeviceFacts.ledger` and inherited by any future `DeviceFacts`
/// created in this process (0 = no external cap).
var g_process_external_budget: std.atomic.Value(u64) = .init(0);

pub fn processExternalBudget() u64 {
    return g_process_external_budget.load(.acquire);
}

/// Narrow every joined device's `MemoryLedger` and record the external budget for all future
/// devices/contexts opened in this process (`#1028`). Narrow-only (`<= alloc_ceiling`); pass `0`
/// to clear. Returns the first joined device's resulting effective allocation limit (or
/// `budget_bytes` if no device has been joined yet).
pub fn setProcessExternalBudget(budget_bytes: u64) u64 {
    g_process_external_budget.store(budget_bytes, .release);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    var first_eff: ?u64 = null;
    for (g_entries[0..g_entry_count]) |slot| {
        const ent = slot orelse continue;
        const eff = ent.ledger.setExternalBudget(budget_bytes);
        if (first_eff == null) first_eff = eff;
    }
    return first_eff orelse budget_bytes;
}

threadlocal var tl_diag_buf: [256]u8 = @splat(0);
threadlocal var tl_diag_len: usize = 0;

pub fn lastJoinError() []const u8 {
    return tl_diag_buf[0..tl_diag_len];
}

fn setJoinDiag(comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(&tl_diag_buf, fmt, args) catch tl_diag_buf[0..];
    tl_diag_len = s.len;
}

pub fn clearJoinDiag() void {
    tl_diag_len = 0;
}

fn vendorForBackend(kind: hal.BackendKind) quickdevice.Vendor {
    return switch (kind) {
        .metal => .apple,
        .cuda => .nvidia,
        .hip, .rdna4_hsa => .amd,
    };
}

fn findCachedLocked(join_key: []const u8) ?*DeviceFacts {
    for (g_entries[0..g_entry_count]) |slot| {
        const ent = slot orelse continue;
        if (quickdevice.joinKeysEqual(ent.joinKey(), join_key) or std.ascii.eqlIgnoreCase(ent.joinKey(), join_key)) {
            return ent;
        }
    }
    return null;
}

fn findCached(join_key: []const u8) ?*DeviceFacts {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    return findCachedLocked(join_key);
}

fn createFactsHeap(
    join_key: []const u8,
    profile_owned: quickdevice.DeviceProfile,
    host_memory_bytes: u64,
    is_test: bool,
) Error!*DeviceFacts {
    if (profile_owned.standalone) {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        setJoinDiag("standalone declared profile refused as a runtime Device source", .{});
        return Error.DeviceProfileMismatch;
    }
    const ent = std.heap.c_allocator.create(DeviceFacts) catch {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        return Error.OutOfMemory;
    };
    const klen = @min(join_key.len, ent.join_key_buf.len);
    const alloc_ceiling = effectiveAllocCeiling(&profile_owned);
    const wired_ceiling = effectiveBudget(&profile_owned);
    const is_discrete = profile_owned.present(.unified_memory) and !profile_owned.unified_memory;
    const hm_budget = effectiveHostMappedBudget(&profile_owned, host_memory_bytes);
    ent.* = .{
        .join_key_len = klen,
        .profile = profile_owned,
        .ledger = MemoryLedger.initWithCeilings(alloc_ceiling, wired_ceiling, hm_budget, is_discrete),
        .is_test = is_test,
    };
    const proc_budget = g_process_external_budget.load(.acquire);
    if (proc_budget > 0) {
        _ = ent.ledger.setExternalBudget(proc_budget);
    }
    @memcpy(ent.join_key_buf[0..klen], join_key[0..klen]);
    return ent;
}

fn insertOrReuseCached(
    join_key: []const u8,
    profile_owned: quickdevice.DeviceProfile,
    host_memory_bytes: u64,
) Error!*DeviceFacts {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (findCachedLocked(join_key)) |existing| {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        return existing;
    }
    if (g_entry_count >= MAX_ENTRIES) {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        setJoinDiag("device_facts registry full (max {d} devices)", .{MAX_ENTRIES});
        return Error.DeviceProfileMismatch;
    }
    const ent = try createFactsHeap(join_key, profile_owned, host_memory_bytes, false);
    g_entries[g_entry_count] = ent;
    g_entry_count += 1;
    return ent;
}

/// Queries `cuDeviceGetCount` directly from `libcuda.so.1` on Linux when available (B-1).
/// Returns `null` when not on Linux or when `libcuda.so.1` cannot be opened/initialized.
fn probeCudaDeviceCount() ?u32 {
    if (comptime builtin.os.tag != .linux) return null;
    const lib = cuda_api.open(&.{"libcuda.so.1"}) catch return null;
    defer cuda_api.close(lib);
    const CudaCountApi = struct {
        cuInit: *const fn (u32) callconv(.c) c_int,
        cuDeviceGetCount: *const fn (*c_int) callconv(.c) c_int,
    };
    const cu = cuda_api.bind(CudaCountApi, lib) catch return null;
    if (cu.cuInit(0) != 0) return null;
    var count: c_int = 0;
    if (cu.cuDeviceGetCount(&count) != 0 or count < 0) return null;
    return @intCast(count);
}

/// Pure join helper for built-in backends against a completed `HostProbe` (P1-3).
/// Returns an owned `DeviceProfile` ready for caching or test wrapping.
pub fn matchBuiltInProfile(
    allocator: std.mem.Allocator,
    host: *const quickdevice.HostProbe,
    join_key: []const u8,
    report: quickdevice.ProbeReport,
) Error!quickdevice.DeviceProfile {
    clearJoinDiag();
    if (quickdevice.parseJoinKey(join_key) == null) {
        setJoinDiag("malformed backend join key '{s}'", .{join_key});
        return Error.DeviceProfileMismatch;
    }
    const gpu = host.findGpuById(join_key) orelse {
        setJoinDiag("no probed device matches join key '{s}'", .{join_key});
        return Error.DeviceProfileMismatch;
    };
    if (gpu.profile.standalone) {
        setJoinDiag("standalone profile cannot back runtime join key '{s}'", .{join_key});
        return Error.DeviceProfileMismatch;
    }
    var cloned = gpu.profile.clone(allocator) catch return Error.OutOfMemory;
    errdefer cloned.deinit(allocator);
    quickdevice.applyProbeReport(allocator, &cloned, report, .host) catch return Error.OutOfMemory;
    return cloned;
}

/// Pure join helper for dynamically loaded backend plugins (P1-1, B-1).
/// Joins the sole probed GPU of `kind`'s vendor iff the host's raw vendor GPU count is exactly 1.
/// Refuses 0 or >= 2 GPUs with `Error.DeviceProfileMismatch` (citing the #305 ABI key when > 1).
pub fn matchPluginProfile(
    allocator: std.mem.Allocator,
    host: *const quickdevice.HostProbe,
    kind: hal.BackendKind,
    report: quickdevice.ProbeReport,
    cuda_count_override: ?u32,
) Error!struct { join_key_buf: [64]u8, join_key_len: usize, profile: quickdevice.DeviceProfile } {
    clearJoinDiag();
    const vendor = vendorForBackend(kind);
    const vendor_count: u32 = if (kind == .cuda and cuda_count_override != null)
        cuda_count_override.?
    else
        host.vendor_gpu_counts.forVendor(vendor);

    if (vendor_count == 0) {
        setJoinDiag("plugin backend '{s}' found 0 probed {s} GPUs on host", .{ @tagName(kind), vendor.asString() });
        return Error.DeviceProfileMismatch;
    }
    if (vendor_count > 1) {
        setJoinDiag(
            "host has {d} {s} GPUs; multi-GPU plugin join requires the #305 ABI join key",
            .{ vendor_count, vendor.asString() },
        );
        return Error.DeviceProfileMismatch;
    }

    var matched: ?*const quickdevice.ProbedGpu = null;
    for (host.gpus) |*g| {
        if (g.profile.vendor == vendor) {
            if (matched != null) {
                setJoinDiag(
                    "host has multiple {s} GPUs; multi-GPU plugin join requires the #305 ABI join key",
                    .{vendor.asString()},
                );
                return Error.DeviceProfileMismatch;
            }
            matched = g;
        }
    }

    var key_buf: [64]u8 = @splat(0);
    var key_len: usize = 0;
    var cloned: quickdevice.DeviceProfile = undefined;

    if (matched) |gpu| {
        if (gpu.profile.standalone) {
            setJoinDiag("standalone profile cannot back plugin backend '{s}'", .{@tagName(kind)});
            return Error.DeviceProfileMismatch;
        }
        cloned = gpu.profile.clone(allocator) catch return Error.OutOfMemory;
        key_len = @min(gpu.id.len, key_buf.len);
        @memcpy(key_buf[0..key_len], gpu.id[0..key_len]);
    } else if (kind == .cuda and cuda_count_override != null and cuda_count_override.? == 1) {
        // Headless Linux CUDA container without /sys/class/drm entries where cuDeviceGetCount == 1.
        // Build from a GPU-free host base so we never inherit another vendor's GPU capacity
        // (e.g., an AMD discrete card or unified-memory APU sitting in host.host_profile).
        if (host.host_profile.standalone) {
            setJoinDiag("standalone profile cannot back plugin backend 'cuda'", .{});
            return Error.DeviceProfileMismatch;
        }
        cloned = .{};
        errdefer cloned.deinit(allocator);
        cloned.source = .plugin;
        if (host.host_profile.present(.arch)) {
            cloned.setField(allocator, .arch, host.host_profile.arch, host.host_profile.provenance.arch) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.os)) {
            cloned.setField(allocator, .os, host.host_profile.os, host.host_profile.provenance.os) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.os_version)) {
            cloned.setField(allocator, .os_version, host.host_profile.os_version, host.host_profile.provenance.os_version) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.cpu_cores)) {
            cloned.setField(allocator, .cpu_cores, host.host_profile.cpu_cores, host.host_profile.provenance.cpu_cores) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.page_size)) {
            cloned.setField(allocator, .page_size, host.host_profile.page_size, host.host_profile.provenance.page_size) catch return Error.OutOfMemory;
        }
        cloned.setField(allocator, .vendor, .nvidia, .plugin) catch return Error.OutOfMemory;
        cloned.setField(allocator, .unified_memory, false, .plugin) catch return Error.OutOfMemory;
        const synth = "cuda:plugin-0";
        key_len = synth.len;
        @memcpy(key_buf[0..key_len], synth);
    } else {
        setJoinDiag("plugin backend '{s}' could not locate sole {s} GPU profile", .{ @tagName(kind), vendor.asString() });
        return Error.DeviceProfileMismatch;
    }
    errdefer cloned.deinit(allocator);

    quickdevice.applyProbeReport(allocator, &cloned, report, .plugin) catch return Error.OutOfMemory;
    return .{ .join_key_buf = key_buf, .join_key_len = key_len, .profile = cloned };
}

/// Builds the canonical join key for a built-in backend `DeviceInfo` using quickdevice's
/// single-owner formatters (P1-3). Returns `null` if the backend reported no joinable identity.
pub fn formatBuiltInJoinKey(buf: []u8, info: *const hal.DeviceInfo) ?[]const u8 {
    return switch (info.backend) {
        .metal => quickdevice.formatMetalJoinKey(buf, info.observation.registry_id) catch null,
        .cuda, .hip, .rdna4_hsa => quickdevice.formatPciJoinKey(buf, info.pciBusId()) catch null,
    };
}

/// Probes the host with its device files. A failure names the file and the key in the join message.
pub fn probeWithOverlays(info: *const hal.DeviceInfo, comptime what: []const u8) Error!quickdevice.probe.HostProbe {
    var failed: quickdevice.probe.FailedOverlay = .{};
    defer failed.deinit(std.heap.c_allocator);
    var vis_diag: quickdevice.VisibleDeviceDiagnostic = .{};
    return quickdevice.probeHostDevices(std.heap.c_allocator, .{
        .query_metal = (builtin.os.tag == .macos and info.backend == .metal),
        .overlays = try config.overlaySources(),
        .failed_overlay = &failed,
        .visible_devices = try config.visibleDevices(),
        .visible_diag = &vis_diag,
    }) catch |err| {
        if (vis_diag.hasMessage()) {
            setJoinDiag("quickdevice host probe failed" ++ what ++ ": {s}", .{vis_diag.message()});
        } else if (failed.err != null) {
            setJoinDiag("quickdevice host probe failed" ++ what ++ ": {f}", .{&failed});
        } else {
            setJoinDiag("quickdevice host probe failed" ++ what ++ ": {s}", .{@errorName(err)});
        }
        return Error.DeviceProfileMismatch;
    };
}

var g_test_join_override: ?*DeviceFacts = null;

/// Test-only hook redirecting `joinForDevice` to a caller-owned `DeviceFacts` so host tests
/// running `Device.initBackend(.cuda)` with `cuda.test_driver` never touch host PCI/sysfs probes.
/// Compile error outside `builtin.is_test`.
pub fn setTestJoinOverride(facts: ?*DeviceFacts) void {
    comptime {
        if (qs_image_opts.is_plugin) {
            @compileError("backend plugin dylibs must never access the host DeviceFacts registry");
        }
        if (!builtin.is_test) {
            @compileError("device_facts.setTestJoinOverride may only be called in test builds");
        }
    }
    g_test_join_override = facts;
}

/// Joins an opened `DeviceInfo` (built-in or dynamic plugin) to its cached `DeviceFacts` entry.
/// Runs `quickdevice.probeHostDevices` OUTSIDE `g_mu` on cache miss; failed probes are never cached.
pub fn joinForDevice(
    info: *const hal.DeviceInfo,
    is_dynamic_plugin: bool,
    report: quickdevice.ProbeReport,
) Error!*DeviceFacts {
    if (comptime qs_image_opts.is_plugin) {
        @compileError("backend plugin dylibs must never access the host DeviceFacts registry");
    }
    clearJoinDiag();
    if (comptime builtin.is_test) {
        if (g_test_join_override) |override| return override;
    }

    if (!is_dynamic_plugin) {
        var key_buf: [64]u8 = undefined;
        const join_key = formatBuiltInJoinKey(&key_buf, info) orelse {
            setJoinDiag("built-in {s} backend reported no hardware join key", .{@tagName(info.backend)});
            return Error.DeviceProfileMismatch;
        };
        if (findCached(join_key)) |cached| return cached;

        var host = try probeWithOverlays(info, "");
        defer host.deinit(std.heap.c_allocator);

        const matched_profile = try matchBuiltInProfile(std.heap.c_allocator, &host, join_key, report);
        return insertOrReuseCached(join_key, matched_profile, host.host_memory_bytes);
    }

    // Dynamic plugin path (P1-1, B-1): probe outside g_mu and join the sole vendor GPU.
    const cuda_cnt = if (info.backend == .cuda) probeCudaDeviceCount() else null;
    var host = try probeWithOverlays(info, " for plugin");
    defer host.deinit(std.heap.c_allocator);

    const matched = try matchPluginProfile(std.heap.c_allocator, &host, info.backend, report, cuda_cnt);
    return insertOrReuseCached(matched.join_key_buf[0..matched.join_key_len], matched.profile, host.host_memory_bytes);
}

/// Test-only `DeviceFacts` constructor taking NO slot in the process registry (compile error
/// outside `builtin.is_test`). Clones `profile`; caller frees via `deinitForTest`.
pub fn initForTest(profile: *const quickdevice.DeviceProfile) Error!*DeviceFacts {
    return initForTestWithHostMemory(profile, 0);
}

/// Test-only `DeviceFacts` constructor with explicit host RAM bytes (for testing discrete GPU
/// `LeaseDomain.host_mapped` budgets). Compile error outside `builtin.is_test`.
pub fn initForTestWithHostMemory(
    profile: *const quickdevice.DeviceProfile,
    host_memory_bytes: u64,
) Error!*DeviceFacts {
    comptime {
        if (qs_image_opts.is_plugin) {
            @compileError("backend plugin dylibs must never access the host DeviceFacts registry");
        }
        if (!builtin.is_test) {
            @compileError("device_facts.initForTest may only be called in test builds");
        }
    }
    clearJoinDiag();
    if (profile.standalone) {
        setJoinDiag("standalone declared profile refused as a runtime Device source", .{});
        return Error.DeviceProfileMismatch;
    }
    const cloned = profile.clone(std.heap.c_allocator) catch return Error.OutOfMemory;
    return createFactsHeap("test:device", cloned, host_memory_bytes, true);
}

/// Frees a test-only `DeviceFacts` created by `initForTest`.
pub fn deinitForTest(facts: *DeviceFacts) void {
    comptime {
        if (!builtin.is_test) {
            @compileError("device_facts.deinitForTest may only be called in test builds");
        }
    }
    std.debug.assert(facts.is_test);
    facts.ledger.deinit();
    facts.profile.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(facts);
}

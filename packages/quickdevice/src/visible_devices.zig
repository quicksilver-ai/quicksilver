// SPDX-License-Identifier: Apache-2.0
//! Single-owner vendor GPU visibility filter (`ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
//! `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`, #2439).
//!
//! Pure, zero-I/O, zero-`getenv`: callers read environment variables through `qsenv` and pass
//! them via `VisibleDevices`. Both `quickdevice` (`probeHostDevices` / `resolveDevice`),
//! `qsrv`, `src/device_facts.zig`, and `src/device.zig` (RDNA4 PM4/AQL ordinal encoding) use
//! this module so server and engine always agree on the exact same physical GPU.

const std = @import("std");
const devmatch = @import("devmatch.zig");
const prof = @import("profile.zig");
const probe = @import("probe.zig");

const Allocator = std.mem.Allocator;

pub const rocr_env_name: []const u8 = devmatch.rocr_env_name;
pub const hip_env_name: []const u8 = devmatch.hip_env_name;
pub const cuda_env_name: []const u8 = devmatch.cuda_env_name;
pub const cuda_device_order_env_name: []const u8 = devmatch.cuda_device_order_env_name;

/// Vendor GPU visibility variables supplied by callers (read once through `qsenv`).
/// `null` means unset (or empty in `qsenv`).
pub const VisibleDevices = struct {
    /// `ROCR_VISIBLE_DEVICES` (AMD KFD / ROCr HSA ordinal list, ascending KFD node order).
    rocr: ?[]const u8 = null,
    /// `HIP_VISIBLE_DEVICES` (AMD HIP ordinal list within `ROCR_VISIBLE_DEVICES`-visible AMD GPUs).
    hip: ?[]const u8 = null,
    /// `CUDA_VISIBLE_DEVICES` (NVIDIA CUDA ordinal list).
    cuda: ?[]const u8 = null,
    /// `CUDA_DEVICE_ORDER` (`PCI_BUS_ID` required when NVIDIA GPUs differ).
    cuda_device_order: ?[]const u8 = null,

    pub fn hasAny(self: VisibleDevices) bool {
        return self.rocr != null or self.hip != null or self.cuda != null;
    }
};

pub const VisibleDeviceError = error{
    InvalidVisibleDevice,
    OutOfMemory,
};

/// Human-readable refusal diagnostic when a vendor visibility variable cannot be resolved.
pub const VisibleDeviceDiagnostic = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn clear(self: *VisibleDeviceDiagnostic) void {
        self.len = 0;
    }

    pub fn hasMessage(self: *const VisibleDeviceDiagnostic) bool {
        return self.len > 0;
    }

    pub fn message(self: *const VisibleDeviceDiagnostic) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn setFmt(self: *VisibleDeviceDiagnostic, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch |err| switch (err) {
            error.NoSpaceLeft => self.buf[0..],
        };
        self.len = s.len;
    }
};

fn setDiag(diag: ?*VisibleDeviceDiagnostic, comptime fmt: []const u8, args: anytype) void {
    if (diag) |d| d.setFmt(fmt, args);
}

/// Returns true when a visibility-variable token is a vendor GPU/MIG UUID name (`GPU-...` or `MIG-...`).
pub fn isGpuUuidToken(tok: []const u8) bool {
    return (tok.len >= 4 and std.ascii.startsWithIgnoreCase(tok, "GPU-")) or
        (tok.len >= 4 and std.ascii.startsWithIgnoreCase(tok, "MIG-"));
}

fn isPciBusIdOrder(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, s, " \t"), "PCI_BUS_ID");
}

/// Parses a comma-separated list of non-negative GPU indices against `available_count` (`>= 1`).
/// Refuses UUID names with an explicit unsupported-UUID message (not "invalid"), refuses
/// malformed tokens, and refuses any index `>= available_count` (never returns an empty slice).
/// Preserves first-occurrence order and skips duplicate indices.
/// Single-owner message formatter for set-but-empty vendor GPU visibility variables so
/// `quickdevice`/`qsrv` and `packages/quicksilver-core/device.zig` report identical wording.
pub fn formatEmptyVisibleDeviceMsg(buf: []u8, var_name: []const u8, runtime_label: []const u8) []const u8 {
    return std.fmt.bufPrint(
        buf,
        "{s} is set but empty, so {s} sees no GPU; unset it or give a GPU index",
        .{ var_name, runtime_label },
    ) catch buf;
}

fn parseOrdinalListAlloc(
    allocator: Allocator,
    var_name: []const u8,
    raw: []const u8,
    runtime_label: []const u8,
    vendor_label: []const u8,
    available_count: usize,
    diag: ?*VisibleDeviceDiagnostic,
) VisibleDeviceError![]usize {
    std.debug.assert(available_count >= 1);
    const max_idx = available_count - 1;
    const trimmed_all = std.mem.trim(u8, raw, " \t");
    if (trimmed_all.len == 0) {
        var base_buf: [256]u8 = undefined;
        const base = formatEmptyVisibleDeviceMsg(&base_buf, var_name, runtime_label);
        setDiag(diag, "{s} (valid {s} indices: 0..{d})", .{ base, vendor_label, max_idx });
        return error.InvalidVisibleDevice;
    }

    var out: std.ArrayListUnmanaged(usize) = .empty;
    errdefer out.deinit(allocator);

    var it = std.mem.splitScalar(u8, trimmed_all, ',');
    while (it.next()) |part| {
        const tok = std.mem.trim(u8, part, " \t");
        if (tok.len == 0) {
            setDiag(
                diag,
                "{s}='{s}' has an empty entry; use numeric {s} GPU indices in 0..{d}",
                .{ var_name, raw, vendor_label, max_idx },
            );
            return error.InvalidVisibleDevice;
        }
        if (isGpuUuidToken(tok)) {
            setDiag(
                diag,
                "{s}='{s}' uses GPU UUID '{s}', which quickdevice/qsrv does not yet resolve; use a numeric {s} GPU index in 0..{d}",
                .{ var_name, raw, tok, vendor_label, max_idx },
            );
            return error.InvalidVisibleDevice;
        }
        const idx = std.fmt.parseInt(usize, tok, 10) catch {
            setDiag(
                diag,
                "{s}='{s}' entry '{s}' is not a non-negative integer GPU index (valid {s} indices: 0..{d})",
                .{ var_name, raw, tok, vendor_label, max_idx },
            );
            return error.InvalidVisibleDevice;
        };
        if (idx >= available_count) {
            setDiag(
                diag,
                "{s}='{s}' selects GPU index {d}, but only {d} {s} GPU(s) are available (valid indices: 0..{d})",
                .{ var_name, raw, idx, available_count, vendor_label, max_idx },
            );
            return error.InvalidVisibleDevice;
        }
        var dup = false;
        for (out.items) |prev| {
            if (prev == idx) {
                dup = true;
                break;
            }
        }
        if (!dup) try out.append(allocator, idx);
    }

    if (out.items.len == 0) {
        setDiag(
            diag,
            "{s}='{s}' selected no {s} GPUs (valid indices: 0..{d})",
            .{ var_name, raw, vendor_label, max_idx },
        );
        return error.InvalidVisibleDevice;
    }
    return out.toOwnedSlice(allocator);
}

fn endpointsEqual(a: []const []const u8, b: []const []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ea, eb| {
        if (!std.ascii.eqlIgnoreCase(ea, eb)) return false;
    }
    return true;
}

/// Returns true iff two probed GPUs have the same model identity, capacity, and endpoints
/// (so recipe choice and memory budget are identical regardless of card order).
pub fn gpusAreIdentical(a: *const probe.ProbedGpu, b: *const probe.ProbedGpu) bool {
    if (a.profile.vendor != b.profile.vendor) return false;
    if (!std.mem.eql(u8, a.profile.device_id, b.profile.device_id)) return false;
    if (!std.mem.eql(u8, a.profile.chip, b.profile.chip)) return false;
    if (!std.mem.eql(u8, a.profile.gpu_family, b.profile.gpu_family)) return false;
    if (a.profile.vram_gb != b.profile.vram_gb) return false;
    if (a.profile.total_memory_bytes != b.profile.total_memory_bytes) return false;
    if (a.profile.gpu_cores != b.profile.gpu_cores) return false;
    return endpointsEqual(a.endpoints, b.endpoints);
}

fn pciBusLessThan(a: probe.PciBusId, b: probe.PciBusId) bool {
    if (a.domain != b.domain) return a.domain < b.domain;
    if (a.bus != b.bus) return a.bus < b.bus;
    if (a.device != b.device) return a.device < b.device;
    return a.function < b.function;
}

fn orderVendorIndices(
    gpus: []const probe.ProbedGpu,
    indices: []usize,
    vendor: prof.Vendor,
    var_name: []const u8,
    diag: ?*VisibleDeviceDiagnostic,
) VisibleDeviceError!void {
    if (indices.len < 2) return;
    switch (vendor) {
        .amd => {
            // ROCr HSA and /dev/kfd PM4 assign GPU ordinals in ascending KFD topology node order.
            for (indices) |gi| {
                if (gpus[gi].kfd_node_index == null) {
                    setDiag(
                        diag,
                        "{s} cannot map numeric AMD GPU indices on a host with {d} AMD GPUs because at least one AMD GPU is missing its KFD node index",
                        .{ var_name, indices.len },
                    );
                    return error.InvalidVisibleDevice;
                }
            }
            const Ctx = struct { gpus: []const probe.ProbedGpu };
            std.mem.sort(usize, indices, Ctx{ .gpus = gpus }, struct {
                fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                    const ka = ctx.gpus[a].kfd_node_index.?;
                    const kb = ctx.gpus[b].kfd_node_index.?;
                    if (ka != kb) return ka < kb;
                    return a < b;
                }
            }.lessThan);
        },
        .nvidia => {
            // CUDA_DEVICE_ORDER=PCI_BUS_ID (and FASTEST_FIRST tie-breaking for identical GPUs)
            // uses ascending PCI bus ID order.
            for (indices) |gi| {
                const k = probe.parseJoinKey(gpus[gi].id) orelse {
                    setDiag(
                        diag,
                        "{s} cannot map numeric NVIDIA GPU indices on a host with {d} NVIDIA GPUs because at least one NVIDIA GPU is missing its PCI bus ID",
                        .{ var_name, indices.len },
                    );
                    return error.InvalidVisibleDevice;
                };
                if (k != .pci_bus_id) {
                    setDiag(
                        diag,
                        "{s} cannot map numeric NVIDIA GPU indices on a host with {d} NVIDIA GPUs because at least one NVIDIA GPU is missing its PCI bus ID",
                        .{ var_name, indices.len },
                    );
                    return error.InvalidVisibleDevice;
                }
            }
            const Ctx = struct { gpus: []const probe.ProbedGpu };
            std.mem.sort(usize, indices, Ctx{ .gpus = gpus }, struct {
                fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                    const pa = probe.parseJoinKey(ctx.gpus[a].id).?.pci_bus_id;
                    const pb = probe.parseJoinKey(ctx.gpus[b].id).?.pci_bus_id;
                    if (!pa.eql(pb)) return pciBusLessThan(pa, pb);
                    return a < b;
                }
            }.lessThan);
        },
        else => {},
    }
}

fn formatCardListAlloc(allocator: Allocator, gpus: []const probe.ProbedGpu, indices: []const usize) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    for (indices, 0..) |gi, pos| {
        if (pos > 0) aw.writer.writeAll(", ") catch return error.OutOfMemory;
        const g = &gpus[gi];
        if (g.profile.chip.len > 0 and !std.mem.eql(u8, g.profile.chip, g.id)) {
            aw.writer.print("{s} ({s})", .{ g.profile.chip, g.id }) catch return error.OutOfMemory;
        } else if (g.id.len > 0) {
            aw.writer.writeAll(g.id) catch return error.OutOfMemory;
        } else {
            aw.writer.writeAll(g.profile.chip) catch return error.OutOfMemory;
        }
    }
    return allocator.dupe(u8, aw.written());
}

/// Applies vendor GPU visibility variables (`ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
/// `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`) to `host` in place, updating both `host.gpus`
/// and `host.vendor_gpu_counts` (and `host.host_profile` when the first GPU changes).
///
/// Single owner called by `probeHostDevices` and `resolveDevice` (for synthetic test hosts).
pub fn applyToHostProbe(
    allocator: Allocator,
    host: *probe.HostProbe,
    vd: VisibleDevices,
    diag: ?*VisibleDeviceDiagnostic,
) VisibleDeviceError!void {
    if (diag) |d| d.clear();
    if (!vd.hasAny() or host.gpus.len == 0) return;

    var amd_phys: std.ArrayListUnmanaged(usize) = .empty;
    defer amd_phys.deinit(allocator);
    var nv_phys: std.ArrayListUnmanaged(usize) = .empty;
    defer nv_phys.deinit(allocator);

    for (host.gpus, 0..) |*g, i| {
        switch (g.profile.vendor) {
            .amd => try amd_phys.append(allocator, i),
            .nvidia => try nv_phys.append(allocator, i),
            else => {},
        }
    }

    const filter_amd = amd_phys.items.len > 0 and (vd.rocr != null or vd.hip != null);
    const filter_nv = nv_phys.items.len > 0 and vd.cuda != null;
    if (!filter_amd and !filter_nv) return;

    var selected_amd: ?[]usize = null;
    defer if (selected_amd) |s| allocator.free(s);
    if (filter_amd) {
        const amd_order_var = if (vd.rocr != null) rocr_env_name else hip_env_name;
        try orderVendorIndices(host.gpus, amd_phys.items, .amd, amd_order_var, diag);
        var current: []usize = try allocator.dupe(usize, amd_phys.items);
        errdefer allocator.free(current);

        if (vd.rocr) |raw_rocr| {
            const ords = try parseOrdinalListAlloc(allocator, rocr_env_name, raw_rocr, "ROCr", "AMD", current.len, diag);
            defer allocator.free(ords);
            const next = try allocator.alloc(usize, ords.len);
            for (ords, 0..) |ord, i| next[i] = current[ord];
            allocator.free(current);
            current = next;
        }
        if (vd.hip) |raw_hip| {
            const ords = try parseOrdinalListAlloc(allocator, hip_env_name, raw_hip, "HIP", "AMD", current.len, diag);
            defer allocator.free(ords);
            const next = try allocator.alloc(usize, ords.len);
            for (ords, 0..) |ord, i| next[i] = current[ord];
            allocator.free(current);
            current = next;
        }
        selected_amd = current;
    }

    var selected_nv: ?[]usize = null;
    defer if (selected_nv) |s| allocator.free(s);
    if (filter_nv) {
        try orderVendorIndices(host.gpus, nv_phys.items, .nvidia, cuda_env_name, diag);
        const raw_cuda = vd.cuda.?;
        const ords = try parseOrdinalListAlloc(allocator, cuda_env_name, raw_cuda, "CUDA", "NVIDIA", nv_phys.items.len, diag);
        defer allocator.free(ords);

        if (nv_phys.items.len >= 2 and !isPciBusIdOrder(vd.cuda_device_order)) {
            var all_same = true;
            const first_gpu = &host.gpus[nv_phys.items[0]];
            for (nv_phys.items[1..]) |gi| {
                if (!gpusAreIdentical(first_gpu, &host.gpus[gi])) {
                    all_same = false;
                    break;
                }
            }
            if (!all_same) {
                const cards_label = try formatCardListAlloc(allocator, host.gpus, nv_phys.items);
                defer allocator.free(cards_label);
                setDiag(
                    diag,
                    "CUDA_VISIBLE_DEVICES='{s}' on a host with different NVIDIA GPUs ({s}) requires CUDA_DEVICE_ORDER=PCI_BUS_ID (CUDA defaults to FASTEST_FIRST rather than PCI order, so numeric indices may pick a different card than qsrv's recipe)",
                    .{ raw_cuda, cards_label },
                );
                return error.InvalidVisibleDevice;
            }
        }

        const next = try allocator.alloc(usize, ords.len);
        for (ords, 0..) |ord, i| next[i] = nv_phys.items[ord];
        selected_nv = next;
    }

    // Build replacement `gpus` slice: non-filtered vendors stay in their original positions,
    // and each filtered vendor's selected GPUs are inserted in visibility order.
    var new_gpus: std.ArrayListUnmanaged(probe.ProbedGpu) = .empty;
    errdefer {
        for (new_gpus.items) |*g| g.deinit(allocator);
        new_gpus.deinit(allocator);
    }

    var emitted_amd = false;
    var emitted_nv = false;
    for (host.gpus) |*g| {
        if (filter_amd and g.profile.vendor == .amd) {
            if (!emitted_amd) {
                emitted_amd = true;
                for (selected_amd.?) |gi| {
                    try new_gpus.ensureUnusedCapacity(allocator, 1);
                    new_gpus.appendAssumeCapacity(try host.gpus[gi].clone(allocator));
                }
            }
            continue;
        }
        if (filter_nv and g.profile.vendor == .nvidia) {
            if (!emitted_nv) {
                emitted_nv = true;
                for (selected_nv.?) |gi| {
                    try new_gpus.ensureUnusedCapacity(allocator, 1);
                    new_gpus.appendAssumeCapacity(try host.gpus[gi].clone(allocator));
                }
            }
            continue;
        }
        try new_gpus.ensureUnusedCapacity(allocator, 1);
        new_gpus.appendAssumeCapacity(try g.clone(allocator));
    }

    const new_owned = try new_gpus.toOwnedSlice(allocator);
    errdefer {
        for (new_owned) |*g| g.deinit(allocator);
        if (new_owned.len > 0) allocator.free(new_owned);
    }

    const new_host_profile: ?prof.DeviceProfile = if (new_owned.len > 0)
        try new_owned[0].profile.clone(allocator)
    else
        null;

    // Commit swap safely (no fallible ops past this point).
    for (host.gpus) |*g| g.deinit(allocator);
    if (host.gpus.len > 0) allocator.free(host.gpus);
    host.gpus = new_owned;

    if (new_host_profile) |nhp| {
        host.host_profile.deinit(allocator);
        host.host_profile = nhp;
    }

    if (filter_amd) {
        host.vendor_gpu_counts.amd = @intCast(@min(selected_amd.?.len, std.math.maxInt(u32)));
    }
    if (filter_nv) {
        host.vendor_gpu_counts.nvidia = @intCast(@min(selected_nv.?.len, std.math.maxInt(u32)));
    }
}

/// Clones `src` and applies `vd`, returning an owned filtered `HostProbe` (used by `resolveDevice`
/// when testing with a `synthetic_host` so synthetic hosts run the exact same filter as live hosts).
pub fn cloneAndApply(
    allocator: Allocator,
    src: *const probe.HostProbe,
    vd: VisibleDevices,
    diag: ?*VisibleDeviceDiagnostic,
) VisibleDeviceError!probe.HostProbe {
    var out: probe.HostProbe = .{
        .host_profile = try src.host_profile.clone(allocator),
        .vendor_gpu_counts = src.vendor_gpu_counts,
        .host_memory_bytes = src.host_memory_bytes,
        .overlay_note = try prof.dupStr(allocator, src.overlay_note),
    };
    errdefer out.deinit(allocator);

    if (src.gpus.len > 0) {
        const gpus = try allocator.alloc(probe.ProbedGpu, src.gpus.len);
        var filled: usize = 0;
        errdefer {
            for (gpus[0..filled]) |*g| g.deinit(allocator);
            allocator.free(gpus);
        }
        for (src.gpus, 0..) |*g, i| {
            gpus[i] = try g.clone(allocator);
            filled = i + 1;
        }
        out.gpus = gpus;
    }

    try applyToHostProbe(allocator, &out, vd, diag);
    return out;
}

/// Result of resolving `ROCR_VISIBLE_DEVICES` + `HIP_VISIBLE_DEVICES` into runtime backend
/// ordinals for `src/device.zig` -> `hal.BackendConfig.flags`.
pub const AmdOrdinalValue = union(enum) {
    /// Neither variable was set: open default GPU.
    any,
    /// Resolved non-negative physical KFD GPU ordinal (`0..65535`).
    ordinal: u16,
    /// Non-numeric `ROCR_VISIBLE_DEVICES` token (e.g. `GPU-...` UUID); PM4 refuses/falls back to AQL.
    non_numeric,
    /// `ROCR_VISIBLE_DEVICES` is set but empty (must fail closed).
    invalid_empty_rocr,
    /// `HIP_VISIBLE_DEVICES` is set but empty (must fail closed).
    invalid_empty_hip,
    /// Invalid or out-of-range `HIP_VISIBLE_DEVICES` composition (must fail closed).
    invalid_hip,
};

pub const AmdRuntimeOrdinals = struct {
    /// Physical KFD GPU ordinal for direct `/dev/kfd` PM4 (`qs_kfd_probe_rdna`).
    kfd: AmdOrdinalValue = .any,
    /// Post-ROCr GPU agent ordinal for ROCr HSA AQL (`hsa_iterate_agents`), set ONLY when
    /// `HIP_VISIBLE_DEVICES` is active (because `libhsa-runtime64.so` does not read `HIP_VISIBLE_DEVICES`).
    aql_from_hip: ?u8 = null,
};

/// Single-owner parser for `ROCR_VISIBLE_DEVICES` + `HIP_VISIBLE_DEVICES` used by
/// `src/device.zig` when encoding RDNA4 `BackendConfig.flags`.
///
/// Composition follows ROCm rules:
/// - `ROCR_VISIBLE_DEVICES` alone: returns its first ordinal for PM4 and `aql_from_hip = null`
///   (so `libhsa-runtime64.so` filters natively and `BackendConfig.flags` stays bit-identical).
/// - `HIP_VISIBLE_DEVICES` alone: returns its first ordinal for both PM4 (`kfd`) and AQL (`aql_from_hip`).
/// - Both set: indexes `HIP_VISIBLE_DEVICES`'s first ordinal into the `ROCR_VISIBLE_DEVICES` list
///   for PM4 (`kfd`), and sets `aql_from_hip` to `HIP_VISIBLE_DEVICES`'s first ordinal (indexing the
///   ROCr-filtered agent list). Out-of-range or non-numeric `HIP_VISIBLE_DEVICES` returns `.invalid_hip`.
pub fn resolveAmdRuntimeOrdinals(rocr_raw: ?[]const u8, hip_raw: ?[]const u8) AmdRuntimeOrdinals {
    const rocr_trimmed: ?[]const u8 = if (rocr_raw) |r| blk: {
        const t = std.mem.trim(u8, r, " \t");
        if (t.len == 0) return .{ .kfd = .invalid_empty_rocr, .aql_from_hip = null };
        break :blk t;
    } else null;
    const hip_trimmed: ?[]const u8 = if (hip_raw) |h| blk: {
        const t = std.mem.trim(u8, h, " \t");
        if (t.len == 0) return .{ .kfd = .invalid_empty_hip, .aql_from_hip = null };
        break :blk t;
    } else null;

    if (hip_trimmed == null) {
        const rt = rocr_trimmed orelse return .{ .kfd = .any, .aql_from_hip = null };
        const first_tok = std.mem.trim(u8, std.mem.sliceTo(rt, ','), " \t");
        const parsed = std.fmt.parseInt(u16, first_tok, 10) catch {
            return .{ .kfd = .non_numeric, .aql_from_hip = null };
        };
        return .{ .kfd = .{ .ordinal = parsed }, .aql_from_hip = null };
    }

    const ht = hip_trimmed.?;
    const hip_first_tok = std.mem.trim(u8, std.mem.sliceTo(ht, ','), " \t");
    const hip_ord = std.fmt.parseInt(u8, hip_first_tok, 10) catch {
        return .{ .kfd = .invalid_hip, .aql_from_hip = null };
    };

    const rt = rocr_trimmed orelse {
        return .{ .kfd = .{ .ordinal = hip_ord }, .aql_from_hip = hip_ord };
    };

    // Both ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES are set: walk deduplicated ROCR list
    // (matching `parseOrdinalListAlloc`) to find entry `hip_ord`.
    var seen: [64]u16 = undefined;
    var seen_len: usize = 0;
    var rocr_it = std.mem.splitScalar(u8, rt, ',');
    var idx: usize = 0;
    while (rocr_it.next()) |part| {
        const tok = std.mem.trim(u8, part, " \t");
        const phys = std.fmt.parseInt(u16, tok, 10) catch {
            return .{ .kfd = .non_numeric, .aql_from_hip = hip_ord };
        };
        var dup = false;
        for (seen[0..seen_len]) |prev| {
            if (prev == phys) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (seen_len < seen.len) {
            seen[seen_len] = phys;
            seen_len += 1;
        }
        if (idx == hip_ord) {
            return .{ .kfd = .{ .ordinal = phys }, .aql_from_hip = hip_ord };
        }
        idx += 1;
    }
    // `hip_ord` is out of range for the ROCR_VISIBLE_DEVICES list.
    return .{ .kfd = .invalid_hip, .aql_from_hip = null };
}

test "error-path: applyToHostProbe, cloneAndApply" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runCheck(allocator: Allocator) !void {
            var p0 = try prof.testProfile(allocator, .{
                .name = "amd-r9700-rdna4",
                .vendor = .amd,
                .arch = .x86_64,
                .os = .linux,
                .chip = "AMD Radeon AI PRO R9700",
                .gpu_family = "gfx1201",
                .vram_gb = @as(u32, 32),
                .endpoints = @as([]const []const u8, &.{"rdna4"}),
            }, .host);
            defer p0.deinit(allocator);
            var p1 = try p0.clone(allocator);
            defer p1.deinit(allocator);

            var gpus = [_]probe.ProbedGpu{
                .{ .id = "0000:01:00.0", .profile = p0, .endpoints = &.{"rdna4"}, .kfd_node_index = 1 },
                .{ .id = "0000:02:00.0", .profile = p1, .endpoints = &.{"rdna4"}, .kfd_node_index = 2 },
            };
            const src: probe.HostProbe = .{
                .host_profile = p0,
                .gpus = &gpus,
                .vendor_gpu_counts = .{ .amd = 2 },
            };

            var diag: VisibleDeviceDiagnostic = .{};
            var filtered = try cloneAndApply(allocator, &src, .{ .rocr = "1" }, &diag);
            defer filtered.deinit(allocator);
            try std.testing.expectEqual(@as(usize, 1), filtered.gpus.len);
            try std.testing.expectEqual(@as(u32, 1), filtered.vendor_gpu_counts.amd);
            try std.testing.expectEqualStrings("0000:02:00.0", filtered.gpus[0].id);

            // Also call `applyToHostProbe` directly inside `qsgate.run` (EP-1).
            var direct = try cloneAndApply(allocator, &src, .{}, &diag);
            defer direct.deinit(allocator);
            try applyToHostProbe(allocator, &direct, .{ .rocr = "0" }, &diag);
            try std.testing.expectEqualStrings("0000:01:00.0", direct.gpus[0].id);

            // Propagate `error.OutOfMemory` so `qsgate.run` can count OOM injection cleanly.
            if (cloneAndApply(allocator, &src, .{ .rocr = "2" }, &diag)) |unexpected| {
                var u = unexpected;
                u.deinit(allocator);
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidVisibleDevice => {
                    try std.testing.expect(std.mem.indexOf(u8, diag.message(), rocr_env_name) != null);
                },
            }
        }
    }.runCheck, .{});
    try std.testing.expect(runs >= 2);
}

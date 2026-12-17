//! `quickdevice` — Hardware Capability Probe, `quickdevice.yaml` Schema,
//! Deterministic Recipe Target Matcher & Pinned C11 ABI for Quicksilver.
//!
//! Enables any host (Apple Silicon Metal/NAX, AMD RDNA 4 / HIP, NVIDIA CUDA, CPU)
//! to probe and/or declare its hardware profile so `quickpack` (`qpk`) recipe files
//! select optimal device configurations cleanly and deterministically.

pub const profile = @import("profile.zig");
pub const yaml = @import("yaml.zig");
pub const probe = @import("probe.zig");
pub const devmatch = @import("devmatch.zig");
pub const cuda_probe = @import("cuda_probe.zig");
pub const matcher = @import("matcher.zig");
pub const c_abi = @import("c_abi.zig");

// Top-level convenience re-exports
pub const CURRENT_SCHEMA_VERSION = profile.CURRENT_SCHEMA_VERSION;
pub const Vendor = profile.Vendor;
pub const Arch = profile.Arch;
pub const Os = profile.Os;
pub const SkuTier = profile.SkuTier;
pub const ParsedJoinKey = profile.ParsedJoinKey;
pub const parseJoinKey = profile.parseJoinKey;
pub const bytesToMemoryGb = devmatch.bytesToMemoryGb;
pub const KeyValue = profile.KeyValue;
pub const DeviceProfile = profile.DeviceProfile;
pub const slugifyAlloc = profile.slugifyAlloc;

pub const YamlError = yaml.YamlError;
pub const ProfileOverlay = yaml.ProfileOverlay;
pub const parseProfileYaml = yaml.parseProfileYaml;
pub const parseOverlayYaml = yaml.parseOverlayYaml;
pub const mergeDeclared = yaml.mergeDeclared;
pub const mergeDeclaredYaml = yaml.mergeDeclaredYaml;
pub const serializeYaml = yaml.serializeYaml;
pub const toJson = yaml.toJson;

pub const ProbeOptions = probe.ProbeOptions;
pub const ProbeHookFn = probe.ProbeHookFn;
pub const PluginError = probe.PluginError;
pub const registerProbeHook = probe.registerProbeHook;
pub const unregisterProbeHook = probe.unregisterProbeHook;
pub const clearProbeHooksForTest = probe.clearProbeHooksForTest;
pub const CatalogEntry = probe.CatalogEntry;
pub const CATALOG = &probe.CATALOG;
pub const probeHost = probe.probeHost;

pub const TargetSpec = matcher.TargetSpec;
pub const MatchResult = matcher.MatchResult;
pub const match = matcher.match;
pub const selectBestTarget = matcher.selectBestTarget;
pub const parseTargetSpecFromYaml = matcher.parseTargetSpecFromYaml;
pub const globMatchIgnoreCase = matcher.globMatchIgnoreCase;

comptime {
    c_abi.forceExports();
}

test {
    _ = profile;
    _ = yaml;
    _ = probe;
    _ = devmatch;
    _ = cuda_probe;
    _ = matcher;
    _ = c_abi;
}

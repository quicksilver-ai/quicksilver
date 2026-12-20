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
pub const matcher = @import("matcher.zig");
pub const c_abi = @import("c_abi.zig");
pub const backend_catalog = @import("backend_catalog");
pub const observe = @import("qd_observe");
pub const capability = @import("capability");
pub const QdObservation = observe.QdObservation;

// Top-level convenience re-exports
pub const CURRENT_SCHEMA_VERSION = profile.CURRENT_SCHEMA_VERSION;
pub const Vendor = profile.Vendor;
pub const Arch = profile.Arch;
pub const Os = profile.Os;
pub const KeyValue = profile.KeyValue;
pub const DeviceProfile = profile.DeviceProfile;
pub const ScalarField = profile.ScalarField;
pub const DeclareFlags = profile.DeclareFlags;
pub const DeclareError = profile.DeclareError;
pub const isUnsetString = profile.isUnsetString;
pub const isUnset = profile.isUnset;
pub const applyDeclareFlags = profile.applyDeclareFlags;
pub const testProfile = profile.testProfile;
pub const slugifyAlloc = profile.slugifyAlloc;
pub const isSafeEndpointName = profile.isSafeEndpointName;
pub const isSafeCIdent = profile.isSafeCIdent;
pub const isSafeEnvVal = profile.isSafeEnvVal;

pub const YamlError = yaml.YamlError;
pub const ProfileDiagnostic = yaml.ProfileDiagnostic;
pub const COMPLETE_PROFILE_MAX_BYTES = yaml.COMPLETE_PROFILE_MAX_BYTES;
pub const ProfileOverlay = yaml.ProfileOverlay;
pub const parseProfileYaml = yaml.parseProfileYaml;
pub const parseCompleteProfile = yaml.parseCompleteProfile;
pub const validateCompleteProfile = yaml.validateCompleteProfile;
pub const parseOverlayYaml = yaml.parseOverlayYaml;
pub const mergeDeclared = yaml.mergeDeclared;
pub const mergeDeclaredYaml = yaml.mergeDeclaredYaml;
pub const serializeYaml = yaml.serializeYaml;
pub const toJson = yaml.toJson;

pub const ProbeOptions = probe.ProbeOptions;
pub const CatalogEntry = probe.CatalogEntry;
pub const CATALOG = &probe.CATALOG;
pub const probeHost = probe.probeHost;
pub const observeHostNax = probe.observeHostNax;
pub const observeNaxFromObservation = probe.observeNaxFromObservation;

pub const TargetSpec = matcher.TargetSpec;
pub const Entry = matcher.Entry;
pub const SealedSet = matcher.SealedSet;
pub const SealConflict = matcher.SealConflict;
pub const ParsedTarget = matcher.ParsedTarget;
pub const MatchProfile = matcher.MatchProfile;
pub const MatchResult = matcher.MatchResult;
pub const match = matcher.match;
pub const matchView = matcher.matchView;
pub const parseTargetSpecFromYaml = matcher.parseTargetSpecFromYaml;
pub const seal = matcher.seal;
pub const select = matcher.select;
pub const selectWithEndpoint = matcher.selectWithEndpoint;
pub const chain = matcher.chain;
pub const chainWithEndpoint = matcher.chainWithEndpoint;
pub const resolveDeviceEndpoint = matcher.resolveDeviceEndpoint;

comptime {
    c_abi.forceExports();
}

test {
    _ = profile;
    _ = yaml;
    _ = probe;
    _ = devmatch;
    _ = matcher;
    _ = c_abi;
}

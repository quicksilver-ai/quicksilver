//! `quickdevice` — Hardware Capability Probe, `quickdevice.yaml` Schema,
//! Deterministic Recipe Target Matcher & Pinned C11 ABI for Quicksilver.
//!
//! Enables any host (Apple Silicon Metal/NAX, AMD RDNA 4 / HIP, NVIDIA CUDA, CPU)
//! to probe and/or declare its hardware profile so `quickpack` (`qpk`) recipe files
//! select optimal device configurations cleanly and deterministically.

pub const profile = @import("profile.zig");
pub const yaml = @import("yaml.zig");
pub const probe = @import("probe.zig");
pub const device_file = @import("device_file.zig");
pub const visible_devices = @import("visible_devices.zig");
pub const devmatch = @import("devmatch.zig");
pub const matcher = @import("matcher.zig");
pub const resolve = @import("resolve.zig");
pub const recipes = @import("recipes.zig");
pub const c_abi = @import("c_abi.zig");
pub const backend_catalog = @import("backend_catalog");
pub const observe = @import("qd_observe");
pub const capability = @import("capability");
pub const cpu_level = @import("cpu_level.zig");
pub const QdObservation = observe.QdObservation;

// Top-level convenience re-exports
pub const CURRENT_SCHEMA_VERSION = profile.CURRENT_SCHEMA_VERSION;
pub const Vendor = profile.Vendor;
pub const Arch = profile.Arch;
pub const Os = profile.Os;
pub const Origin = profile.Origin;
pub const NarrowedBy = profile.NarrowedBy;
pub const MIN_PAGE_SIZE = profile.MIN_PAGE_SIZE;
pub const MAX_PAGE_SIZE = profile.MAX_PAGE_SIZE;
pub const isValidPageSize = profile.isValidPageSize;
pub const derivedWorkingSet = profile.derivedWorkingSet;
pub const MIN_OS_HEADROOM_BYTES = profile.MIN_OS_HEADROOM_BYTES;
pub const MAX_OS_HEADROOM_BYTES = profile.MAX_OS_HEADROOM_BYTES;
pub const MIN_BUDGET_FLOOR_BYTES = profile.MIN_BUDGET_FLOOR_BYTES;
pub const effectiveAllocCeiling = profile.effectiveAllocCeiling;
pub const effectiveWiredCeiling = profile.effectiveWiredCeiling;
pub const bytesToMemoryGb = profile.bytesToMemoryGb;
pub const ProbeReport = profile.ProbeReport;
pub const applyProbeReport = profile.applyProbeReport;
pub const FeatureSpec = profile.FeatureSpec;
pub const FEATURE_CATALOG = &profile.FEATURE_CATALOG;
pub const isAttestedFeature = profile.isAttestedFeature;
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
pub const CapacityOverlayError = yaml.CapacityOverlayError;
pub const OverlayError = yaml.OverlayError;
pub const ProfileDiagnostic = yaml.ProfileDiagnostic;
pub const COMPLETE_PROFILE_MAX_BYTES = yaml.COMPLETE_PROFILE_MAX_BYTES;
pub const ProfileOverlay = yaml.ProfileOverlay;
pub const parseCompleteProfile = yaml.parseCompleteProfile;
pub const validateCompleteProfile = yaml.validateCompleteProfile;
pub const parseOverlayYaml = yaml.parseOverlayYaml;
pub const mergeDeclared = yaml.mergeDeclared;
pub const mergeDeclaredYaml = yaml.mergeDeclaredYaml;
pub const serializeYaml = yaml.serializeYaml;
pub const toJson = yaml.toJson;

pub const project_overlay_name = probe.project_overlay_name;
pub const WriteTargetKind = probe.WriteTargetKind;
pub const isProjectOverlayName = probe.isProjectOverlayName;
pub const writeTarget = probe.writeTarget;
pub const userOverlayPath = probe.userOverlayPath;
pub const readCompleteProfileFile = probe.readCompleteProfileFile;
pub const ProbeOptions = probe.ProbeOptions;
pub const OverlaySources = probe.OverlaySources;
pub const VisibleDevices = visible_devices.VisibleDevices;
pub const VisibleDeviceError = visible_devices.VisibleDeviceError;
pub const VisibleDeviceDiagnostic = visible_devices.VisibleDeviceDiagnostic;
pub const AmdOrdinalValue = visible_devices.AmdOrdinalValue;
pub const AmdRuntimeOrdinals = visible_devices.AmdRuntimeOrdinals;
pub const resolveAmdRuntimeOrdinals = visible_devices.resolveAmdRuntimeOrdinals;
pub const CatalogEntry = probe.CatalogEntry;
pub const CATALOG = &probe.CATALOG;
pub const ProbedGpu = probe.ProbedGpu;
pub const HostProbe = probe.HostProbe;
pub const VendorGpuCounts = probe.VendorGpuCounts;
pub const PciBusId = probe.PciBusId;
pub const JoinKey = probe.JoinKey;
pub const formatMetalJoinKey = probe.formatMetalJoinKey;
pub const formatPciJoinKey = probe.formatPciJoinKey;
pub const parseJoinKey = probe.parseJoinKey;
pub const joinKeysEqual = probe.joinKeysEqual;
pub const LinuxDrmCard = probe.LinuxDrmCard;
pub const probeHost = probe.probeHost;
pub const probeHostDevices = probe.probeHostDevices;
pub const hostPageSize = probe.hostPageSize;
pub const parseProcMeminfoBytes = probe.parseProcMeminfoBytes;
pub const buildLinuxHostProbeWithMem = probe.buildLinuxHostProbeWithMem;
pub const observeHostNax = probe.observeHostNax;
pub const observeNaxFromObservation = probe.observeNaxFromObservation;

pub const ResolveOptions = resolve.ResolveOptions;
pub const DeviceResolution = resolve.DeviceResolution;
pub const DeviceChoice = resolve.DeviceChoice;
pub const DeviceBackends = resolve.DeviceBackends;
pub const BackendChoicePrompt = resolve.BackendChoicePrompt;
pub const SavedChoice = resolve.SavedChoice;
pub const SelectionRule = resolve.SelectionRule;
pub const resolveDevice = resolve.resolveDevice;
pub const saveBackendChoice = resolve.saveBackendChoice;
pub const loadBackendChoice = resolve.loadBackendChoice;

pub const RecipeSource = recipes.RecipeSource;
pub const SkippedEntry = recipes.SkippedEntry;
pub const RecipeBuffer = recipes.RecipeBuffer;
pub const LoadedRecipe = recipes.LoadedRecipe;
pub const RecipeSet = recipes.RecipeSet;
pub const ChainRule = recipes.ChainRule;
pub const RecipeMismatch = recipes.RecipeMismatch;
pub const SelectDiagnostic = recipes.SelectDiagnostic;
pub const Selection = recipes.Selection;
pub const loadRecipes = recipes.loadRecipes;
pub const loadRecipesWithBuffers = recipes.loadRecipesWithBuffers;
pub const loadRecipesLayered = recipes.loadRecipesLayered;
pub const selectChain = recipes.selectChain;
pub const findCatalogEntryById = probe.findCatalogEntryById;
pub const formatCatalogIds = probe.formatCatalogIds;
pub const catalogEntryToProfile = probe.catalogEntryToProfile;

pub const TargetSpec = matcher.TargetSpec;
pub const Entry = matcher.Entry;
pub const SealedSet = matcher.SealedSet;
pub const SealConflict = matcher.SealConflict;
pub const ParsedTarget = matcher.ParsedTarget;
pub const MatchProfile = matcher.MatchProfile;
pub const MatchResult = matcher.MatchResult;
pub const match = matcher.match;
pub const matchView = matcher.matchView;
pub const seal = matcher.seal;
pub const select = matcher.select;
pub const selectWithEndpoint = matcher.selectWithEndpoint;
pub const chain = matcher.chain;
pub const chainWithEndpoint = matcher.chainWithEndpoint;
pub const resolveBackend = devmatch.resolveBackend;
pub const isKnownBackendName = devmatch.isKnownBackendName;
pub const canonicalBackendName = devmatch.canonicalBackendName;

test {
    _ = profile;
    _ = yaml;
    _ = probe;
    _ = device_file;
    _ = visible_devices;
    _ = devmatch;
    _ = matcher;
    _ = resolve;
    _ = recipes;
    _ = c_abi;
    _ = cpu_level;
}

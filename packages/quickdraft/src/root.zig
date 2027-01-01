// SPDX-License-Identifier: Apache-2.0

//! `quickdraft` — Production Deterministic Speculative Decoding & Tree-Drafting Library
//! for the Quicksilver Ecosystem (`quicksilver-ai/quicksilver`).
//!
//! Pure-Zig, zero-server-bloat, 100% deterministic library with a pinned C ABI v5 (`include/quickdraft.h`):
//! - `tree`: 512-node `TreeDraft`, topological & preorder flattening, causal attention masks (`u8`/`bool`/bitset/`f32`),
//!   ancestor path tables, path extraction, and longest-accepted-path + bonus-token resolution
//! - `verify`: Target-match (`verifyGreedy`) & exact Leviathan/SpecInfer stochastic rejection sampling with `Philox4x32`
//!   (4x32-10) PRNG, explicit `ProposalKind` (`.point_mass` / `.q_rows`), one shared EOS rule, and batched
//!   verification deriving stochastic seeds from `(Handle, round)`
//! - `planner`: Online EMA `AcceptanceTracker` (keyed by full `Handle`), IRLS `VerifyBudget`, exact-shape `StepCosts`,
//!   compute-knee guard, `AdaptiveWidthPlan`, `SplashGroupPlanner`, and best-first marginal-EV `allocateSplashTreeBudget`
//! - `drafters`: `Drafter` interface + `DFlash2Controller`, `MtpController`,
//!   and heap-owned `BatchDraftPool` (generation-tagged slot state machine, round tokens, `abort`,
//!   validate-then-mutate pack/unpack/commit, and controller `ext` hooks)
//! - `lookup`: Single-owner `SuffixIndex` (lossless 4-gram `u128` hash + 8-candidate chain, `STRONG_SUFFIX`,
//!   committed-only `tailAgreement`, deferred prompt indexing, linked-list `copyAheadTree`) and stateless PLD helpers
//! - `rounds`: Startup `Timing` / `RoundLadder` (with fail-closed `parseFixed`), `Calibration`, `CopyStats`,
//!   conditional `RoundAcceptance` with idle fade, `RoundController`, and `DepthBounds`
//! - `session`: Single-owner per-request `RoundSession` (token/context budget, 3-state `SessionPolicy`,
//!   `staysPlain`, `planRound`, `commitPlain`/`commitSpec`, and EOS-after-room `SinkCommitPlan`)
//! - `c_abi`: Pinned `extern struct` + `callconv(.c)` FFI exports routed through `cabi_error`
//!   (`qd_last_error`, `qd_version`, `qd_abi_version`, `qd_version_string`, `qd_tree_*`, `qd_verify_*`,
//!   `qd_planner_*`, `qd_ngram_*`, `qd_batch_pool_*`)

const lifecycle = @import("qslifecycle");

pub const tree = @import("tree.zig");
pub const verify = @import("verify.zig");
pub const planner = @import("planner.zig");
pub const drafters = @import("drafters.zig");
pub const lookup = @import("lookup.zig");
pub const rounds = @import("rounds.zig");
pub const session = @import("session.zig");
pub const c_abi = @import("c_abi.zig");
pub const tree_draft = @import("tree_draft.zig");

// Ensure C ABI compile-time layout assertions are always checked when importing `quickdraft`.
comptime {
    _ = c_abi;
}

// ── Top-Level Re-Exports ─────────────────────────────────────────────────────

pub const Handle = lifecycle.Handle;
pub const MAX_TREE_NODES = tree.MAX_TREE_NODES;
pub const MAX_POOL_SLOTS = drafters.MAX_POOL_SLOTS;

pub const TreeError = tree.TreeError;
pub const TreeNode = tree.TreeNode;
pub const TreeDraft = tree.TreeDraft;
pub const SpecTree = tree.TreeDraft;
pub const ResolvedPath = tree.ResolvedPath;

pub const VerifyError = verify.VerifyError;
pub const TypicalAcceptance = verify.TypicalAcceptance;
pub const AcceptanceMode = verify.AcceptanceMode;
pub const AcceptanceParam = verify.AcceptanceParam;
pub const ProposalKind = verify.ProposalKind;
pub const VerifySeed = verify.VerifySeed;
pub const Philox4x32 = verify.Philox4x32;
pub const VerifyOptions = verify.VerifyOptions;
pub const LazyVerifyOptions = verify.LazyVerifyOptions;
pub const VerifyResult = verify.VerifyResult;
pub const BatchVerifySlot = verify.BatchVerifySlot;
pub const BatchVerifyResult = verify.BatchVerifyResult;
pub const VerifiedSlot = verify.VerifiedSlot;
pub const sampleCategorical = verify.sampleCategorical;
pub const capAcceptedForTokenBudget = verify.capAcceptedForTokenBudget;
pub const draftRule = verify.draftRule;
pub const verifyGreedy = verify.verifyGreedy;
pub const verifyGreedyWithOptions = verify.verifyGreedyWithOptions;
pub const verifyStochasticFullVocab = verify.verifyStochasticFullVocab;
pub const verifyTreeStochasticLazy = verify.verifyTreeStochasticLazy;
pub const verifyBatchGreedy = verify.verifyBatchGreedy;
pub const verifyBatchStochasticFullVocab = verify.verifyBatchStochasticFullVocab;

pub const PlannerError = planner.PlannerError;
pub const AcceptanceTracker = planner.AcceptanceTracker;
pub const VerifyBudget = planner.VerifyBudget;
pub const CalibParams = planner.CalibParams;
pub const AcceptancePrior = planner.AcceptancePrior;
pub const StepCosts = planner.StepCosts;
pub const ComputeKneeConfig = planner.ComputeKneeConfig;
pub const AdaptiveWidthPlan = planner.AdaptiveWidthPlan;
pub const AdaptiveWidthResult = planner.AdaptiveWidthResult;
pub const SplashGroupPlanner = planner.SplashGroupPlanner;
pub const SplashTreeBudgetConfig = planner.SplashTreeBudgetConfig;
pub const SplashTreeTopology = planner.SplashTreeTopology;
pub const allocateSplashTreeBudget = planner.allocateSplashTreeBudget;
pub const SpecPlannerConfig = planner.SpecPlannerConfig;
pub const SpecPlanner = planner.SpecPlanner;
pub const MAX_GROUP_ROWS = planner.MAX_GROUP_ROWS;
pub const GROUP_MAX_DEPTH = planner.GROUP_MAX_DEPTH;
pub const GroupAction = planner.GroupAction;
pub const GroupEntry = planner.GroupEntry;
pub const GroupRecovery = planner.GroupRecovery;
pub const GroupExecution = planner.GroupExecution;
pub const groupAction = planner.groupAction;
pub const groupEntry = planner.groupEntry;
pub const groupProbeWidth = planner.groupProbeWidth;
pub const shouldProbeGroup = planner.shouldProbeGroup;
pub const planGroupExecution = planner.planGroupExecution;

pub const DrafterError = drafters.DrafterError;
pub const DrafterKind = drafters.DrafterKind;
pub const SlotState = drafters.SlotState;
pub const DFlash2Ext = drafters.DFlash2Ext;
pub const MtpExt = drafters.MtpExt;
pub const SlotExt = drafters.SlotExt;
pub const PoolSlot = drafters.PoolSlot;
pub const ControllerHooks = drafters.ControllerHooks;
pub const DraftRequest = drafters.DraftRequest;
pub const Drafter = drafters.Drafter;
pub const TreeBudget = drafters.TreeBudget;
pub const EdgeCalibration = drafters.EdgeCalibration;
pub const SPLASH_TREE_CHILDREN = drafters.SPLASH_TREE_CHILDREN;
pub const SPLASH_TARGET_VERIFY_ROWS = drafters.SPLASH_TARGET_VERIFY_ROWS;
pub const expandBestFirstTree = drafters.expandBestFirstTree;
pub const DFlash2Config = drafters.DFlash2Config;
pub const DFlash2DraftCallback = drafters.DFlash2DraftCallback;
pub const DFlash2Controller = drafters.DFlash2Controller;
pub const MtpConfig = drafters.MtpConfig;
pub const MtpStepCandidates = drafters.MtpStepCandidates;
pub const MtpDraftCallback = drafters.MtpDraftCallback;
pub const MtpController = drafters.MtpController;
pub const PackedDraftBatch = drafters.PackedDraftBatch;
pub const PackedSlot = drafters.PackedSlot;
pub const SlotKvOp = drafters.SlotKvOp;
pub const BatchCommitSummary = drafters.BatchCommitSummary;
pub const BatchDraftPool = drafters.BatchDraftPool;

pub const LookupError = lookup.LookupError;
pub const LookupCosts = lookup.LookupCosts;
pub const SuffixMatch = lookup.SuffixMatch;
pub const TailLookupMatch = lookup.TailLookupMatch;
pub const SuffixIndexConfig = lookup.SuffixIndexConfig;
pub const SuffixIndex = lookup.SuffixIndex;
pub const PldLookup = lookup.PldLookup;
pub const BackedCopy = lookup.BackedCopy;

pub const LadderParseError = rounds.LadderParseError;
pub const RoundCosts = rounds.Costs;
pub const RoundChoice = rounds.Choice;
pub const RoundCalibration = rounds.Calibration;
pub const CopyStats = rounds.CopyStats;
pub const RoundAcceptance = rounds.RoundAcceptance;
pub const RoundLadder = rounds.RoundLadder;
pub const RoundTiming = rounds.Timing;
pub const RoundController = rounds.RoundController;
pub const DepthBoundsError = rounds.DepthBoundsError;
pub const DepthBounds = rounds.DepthBounds;

pub const SessionError = session.SessionError;
pub const SpecArm = session.SpecArm;
pub const SamplingProfile = session.SamplingProfile;
pub const SessionPolicy = session.SessionPolicy;
pub const FinishReason = session.FinishReason;
pub const CopyRule = session.CopyRule;
pub const DraftShape = session.DraftShape;
pub const RoundPlan = session.RoundPlan;
pub const SinkCommitPlan = session.SinkCommitPlan;
pub const RoundSessionConfig = session.RoundSessionConfig;
pub const RoundSession = session.RoundSession;

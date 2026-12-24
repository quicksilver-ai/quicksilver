//! Compatibility facade re-exporting `TreeDraft` (`SpecTree`) and deterministic verification
//! helpers from `tree.zig` and `verify.zig` (up to `MAX_TREE_NODES = 512`).

const tree_mod = @import("tree.zig");
const verify_mod = @import("verify.zig");

pub const MAX_TREE_NODES = tree_mod.MAX_TREE_NODES;
pub const TreeError = tree_mod.TreeError;
pub const TreeNode = tree_mod.TreeNode;
pub const SpecTree = tree_mod.TreeDraft;
pub const TreeDraft = tree_mod.TreeDraft;
pub const ResolvedPath = tree_mod.ResolvedPath;

pub const VerifyError = verify_mod.VerifyError;
pub const ProposalKind = verify_mod.ProposalKind;
pub const VerifyResult = verify_mod.VerifyResult;
pub const VerifyOptions = verify_mod.VerifyOptions;
pub const VerifySeed = verify_mod.VerifySeed;
pub const verifyGreedy = verify_mod.verifyGreedy;
pub const verifyStochasticFullVocab = verify_mod.verifyStochasticFullVocab;

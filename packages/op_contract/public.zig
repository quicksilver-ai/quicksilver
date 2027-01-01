// SPDX-License-Identifier: Apache-2.0
//! Public `op_contract` surface exposed to `quicksilver` and downstream packages.
//!
//! Re-exports the exact types and functions of `op_contract_impl` (`packages/op_contract/root.zig`)
//! EXCEPT internal exemption mints (`mintMlxCompatTicket`, `mintReplayTicket`), so external
//! packages cannot mint exempt `DispatchTicket`s at compile time or runtime (#1747).

const impl = @import("op_contract_impl");

pub const MAX_DIMS = impl.MAX_DIMS;
pub const MAX_METAL_BUFFERS = impl.MAX_METAL_BUFFERS;
pub const index_limit = impl.index_limit;
pub const isWriteInputSlot = impl.isWriteInputSlot;
pub const ParamsTag = impl.ParamsTag;
pub const isAllowedSetValueType = impl.isAllowedSetValueType;
pub const Error = impl.Error;
pub const DispatchError = impl.DispatchError;
pub const ParseError = impl.ParseError;
pub const CUSTOM_KERNEL_PREFIX = impl.CUSTOM_KERNEL_PREFIX;
pub const CUSTOM_KERNEL_FAMILY_NAME = impl.CUSTOM_KERNEL_FAMILY_NAME;
pub const kernelId = impl.kernelId;
pub const LedgerTableRole = impl.LedgerTableRole;
pub const LedgerSlot = impl.LedgerSlot;
pub const LedgerGovernedKernel = impl.LedgerGovernedKernel;
pub const LEDGER_GOVERNED_KERNELS = impl.LEDGER_GOVERNED_KERNELS;
pub const ledgerGovernedKernel = impl.ledgerGovernedKernel;
pub const ledgerTableRole = impl.ledgerTableRole;
pub const pipelineKernelId = impl.pipelineKernelId;
pub const comptimeKernelIds = impl.comptimeKernelIds;
pub const DType = impl.DType;
pub const DTypeSet = impl.DTypeSet;
pub const OperandRole = impl.OperandRole;
pub const Layout = impl.Layout;
pub const Extent = impl.Extent;
pub const Rank = impl.Rank;
pub const LayoutCap = impl.LayoutCap;
pub const ArgContract = impl.ArgContract;
pub const requiredAlignBytes = impl.requiredAlignBytes;
pub const ArgFacts = impl.ArgFacts;
pub const Facts = impl.Facts;
pub const Need = impl.Need;
pub const IndexRule = impl.IndexRule;
pub const LimitRefusal = impl.LimitRefusal;
pub const takeLimitRefusal = impl.takeLimitRefusal;
pub const checkCount = impl.checkCount;
pub const checkLimit = impl.checkLimit;
pub const OpContract = impl.OpContract;
pub const DispatchTicket = impl.DispatchTicket;
pub const Validated = impl.Validated;
pub const checkBind = impl.checkBind;
pub const mintTestTicket = impl.mintTestTicket;
pub const Span = impl.Span;
pub const checkedDimU32 = impl.checkedDimU32;
pub const checkedPosDimU32 = impl.checkedPosDimU32;
pub const checkedMulU64 = impl.checkedMulU64;
pub const checkedAddU64 = impl.checkedAddU64;
pub const dimU32 = impl.dimU32;
pub const SdpaDims = impl.SdpaDims;
pub const sdpaDims = impl.sdpaDims;
pub const SdpaDimsAsym = impl.SdpaDimsAsym;
pub const sdpaDimsAsym = impl.sdpaDimsAsym;
pub const checkByteOffsetAligned = impl.checkByteOffsetAligned;
pub const checkElementAligned = impl.checkElementAligned;
pub const isByteOffsetAligned = impl.isByteOffsetAligned;
pub const byteOffset = impl.byteOffset;
pub const checkStridedAccess = impl.checkStridedAccess;
pub const checkedElemCountWithLimit = impl.checkedElemCountWithLimit;
pub const checkedElemCount = impl.checkedElemCount;
pub const layoutOf = impl.layoutOf;
pub const computeSpanWithLimit = impl.computeSpanWithLimit;
pub const computeSpan = impl.computeSpan;
pub const overlaps = impl.overlaps;
pub const isExactSameView = impl.isExactSameView;
pub const assertValidDecl = impl.assertValidDecl;
pub const validate = impl.validate;
pub const isOpContractType = impl.isOpContractType;
pub const probeContractAlignment = impl.probeContractAlignment;

test "op_contract public surface hides internal exemption mints and shares DispatchTicket type" {
    const std = @import("std");
    comptime {
        if (@hasDecl(@This(), "mintMlxCompatTicket")) {
            @compileError("public op_contract must not export mintMlxCompatTicket");
        }
        if (@hasDecl(@This(), "mintReplayTicket")) {
            @compileError("public op_contract must not export mintReplayTicket");
        }
        if (DispatchTicket != impl.DispatchTicket) {
            @compileError("public op_contract.DispatchTicket must be identical to op_contract_impl.DispatchTicket");
        }
    }
    const zero_ticket = std.mem.zeroes(DispatchTicket);
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(zero_ticket, kernelId("any_kernel")));
}

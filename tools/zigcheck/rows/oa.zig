// SPDX-License-Identifier: Apache-2.0
//! Row family `oa` (OA-V1, OA-V1-BO, OA-V1-BO-M, OA-V1-T, OA-V1-TM, OA-V1-TR, OA-V1-TU, OA-V1-W, OA-V1-Z2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

/// Only the files that encode operations: `same`, `dense` and `byte_offset` are normal names elsewhere.
const op_args_scope = [_][]const u8{
    "packages/quickgroup-ops-host/src/ops.zig",
    "packages/quickgroup-llm-host/src/llm.zig",
    "packages/quickllm/src/llm.zig",
    "packages/quickllm/src/llm_fusion.zig",
    "packages/quickgroup-ops-host/src/mlx_nax_gemm.zig",
    "packages/quickgroup-ops-host/src/mlx_nax_qmm.zig",
    "packages/quickgroup-ops-host/src/mlx_nax_sdpa.zig",
    "packages/quickmlx/src/custom_kernel.zig",
    "packages/quicksilver-core/ext/plugin_registry.zig",
};

pub const rows = [_]Row{
    .{
        .id = "OA-V1",
        .added_by = "op-args-1b",
        .scope = &op_args_scope,
        .owners = &.{
            .{ .path = "packages/op_contract/root.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.add" },
                .name = "same",
                .count = 1,
                .reason = "legacy hand check 'same' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.check" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.combine" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.gather" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.groupedLinear" },
                .name = "dense",
                .count = 2,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.recurrent" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.recurrent" },
                .name = "overlap",
                .count = 1,
                .reason = "legacy hand check 'overlap' prior to op_contract migration",
                .remover = "area 6 follow-up",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.recurrent" },
                .name = "same",
                .count = 1,
                .reason = "legacy hand check 'same' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.rmsNorm" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.ropePositions" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "dense" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "dense" },
                .name = "isRowContiguous",
                .count = 1,
                .reason = "legacy hand check 'isRowContiguous' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "outputWidth" },
                .name = "dense",
                .count = 1,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "outputWidth" },
                .name = "same",
                .count = 1,
                .reason = "legacy hand check 'same' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "overlap" },
                .name = "overlap",
                .count = 1,
                .reason = "legacy hand check 'overlap' prior to op_contract migration",
                .remover = "area 6 follow-up",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "same" },
                .name = "dense",
                .count = 2,
                .reason = "legacy hand check 'dense' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "same" },
                .name = "same",
                .count = 1,
                .reason = "legacy hand check 'same' prior to op_contract migration",
                .remover = "op-args PR 2b",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "isRowContiguous" },
                    .{ .exact = "dense" },
                    .{ .exact = "same" },
                    .{ .exact = "overlap" },
                    .{ .exact = "parseRopeLayout" },
                    .{ .camel_prefix = "validate" },
                },
            },
        },
    },
    .{
        .id = "OA-V1-BO",
        .added_by = "op-args-1b",
        .scope = &op_args_scope,
        .owners = &.{
            .{ .path = "packages/op_contract/root.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quicksilver-core/ext/plugin_registry.zig", .decl = "QsTensorView.toTensor" },
                .name = "byte_offset",
                .count = 1,
                .reason = "copies Tensor.byte_offset into/from QsTensorView",
                .remover = "none: QsTensorView byte_offset copy",
            },
        },
        .include_tests = false,
        .rule = .{
            .no_binop_on_field = .{
                .fields = &.{"byte_offset"},
            },
        },
    },
    .{
        // Tensor.byteOffset() companion to OA-V1-BO (#1155): allows `op_contract.byteOffset(...)`
        // directly on `@import("op_contract")` while forbidding direct `Tensor.byteOffset()`
        // arithmetic/reads in op_args_scope outside `packages/op_contract/root.zig`.
        .id = "OA-V1-BO-M",
        .added_by = "tensor-loc-owner-1155",
        .scope = &op_args_scope,
        .owners = &.{
            .{ .path = "packages/op_contract/root.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quicksilver-core/ext/plugin_registry.zig", .decl = "QsTensorView.fromTensor" },
                .name = "byteOffset",
                .count = 1,
                .reason = "copies Tensor.byteOffset() into QsTensorView",
                .remover = "none: QsTensorView byteOffset copy",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "overlap" },
                .name = "byteOffset",
                .count = 4,
                .reason = "legacy byteOffset() overlap/alignment arithmetic prior to op_contract migration",
                .remover = "area 6 follow-up",
            },
        },
        .include_tests = false,
        .rule = .{
            .receiver_aware_calls = .{
                .allowed_import_module = "op_contract",
                .owner_module_methods = &.{"byteOffset"},
            },
        },
    },
    .{
        .id = "OA-V1-T",
        .added_by = "op-args-t0",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/encoder.zig" },
            .{ .path = "packages/quickmlx/src/mlx.zig" },
            .{ .path = "packages/op_contract/root.zig" },
            .{ .path = "packages/op_contract/public.zig" },
            .{ .path = "packages/quicksilver-core/replay.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "DispatchTicket" },
                },
            },
        },
    },
    .{
        .id = "OA-V1-TM",
        .added_by = "op-args-t0",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig" },
            .{ .path = "packages/op_contract/root.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "mintMlxCompatTicket" },
                },
            },
        },
    },
    .{
        .id = "OA-V1-TR",
        .added_by = "op-args-t0",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/op_contract/root.zig" },
            .{ .path = "packages/quicksilver-core/replay.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "mintReplayTicket" },
                },
            },
        },
    },
    .{
        .id = "OA-V1-TU",
        .added_by = "op-args-t1k",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/op_contract/root.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "mintUnmigratedOpTicket" },
                },
            },
        },
    },
    .{
        .id = "OA-V1-W",
        .added_by = "op-args-1b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/op_contract/root.zig" },
            .{ .path = "packages/op_contract/public.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "_route_kernels" },
                    .{ .exact = "_origin" },
                    .{ .exact = "_witness" },
                    .{ .exact = "ValidateWitness" },
                    .{ .exact = "dispatch_ticket_kernels" },
                    .{ .exact = "dispatch_ticket_origin" },
                    .{ .exact = "mintTestTicket" },
                },
            },
        },
    },
    .{
        .id = "OA-V1-Z2",
        .added_by = "op-args-t2a",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/encoder.zig" },
            .{ .path = "packages/quicksilver-core/replay.zig", .decl = "ReplayGraph.bakeReplayBatch" },
            .{ .path = "packages/quicksilver-core/replay.zig", .decl = "ReplayGraph.replayWithModeForKvPool" },
            // Holds back and reorders commands that `Encoder` has already validated (#579).
            .{ .path = "packages/quickmlx/src/order_window.zig" },
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/raw_encoder_vtable.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig" },
            .{ .path = "packages/quicksilver-core/backend/hip.zig" },
            .{ .path = "packages/quicksilver-core/backend/rdna4_hsa.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
            .{ .path = "packages/quicksilver-core/backend/plugin_export.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.start" },
                .name = "encSetKernel",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.start" },
                .name = "encLaunchBlocks",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.start" },
                .name = "encLaunchThreads",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.start" },
                .name = "encReplayBatch",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.start" },
                .name = "_raw_enc_vt",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.encOps" },
                .name = "_raw_enc_vt",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.commands" },
                .name = "encSetKernel",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/tests.zig", .decl = "WindowLog.commands" },
                .name = "encLaunchThreads",
                .count = 1,
                .reason = "order window test helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.encLaunchBlocks" },
                .name = "encLaunchBlocks",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.encLaunchThreads" },
                .name = "encLaunchThreads",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.encSetKernel" },
                .name = "encSetKernel",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.default_raw_enc_vt" },
                .name = "encLaunchBlocks",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.default_raw_enc_vt" },
                .name = "encLaunchThreads",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.default_raw_enc_vt" },
                .name = "encReplayBatch",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.default_raw_enc_vt" },
                .name = "encSetKernel",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.makeVTable" },
                .name = "_raw_enc_vt",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.makeVTableWithEnc" },
                .name = "_raw_enc_vt",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.encLaunchBlocks" },
                .name = "encLaunchBlocks",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.encLaunchThreads" },
                .name = "encLaunchThreads",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.encSetKernel" },
                .name = "encSetKernel",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.vt_with_handler" },
                .name = "encLaunchBlocks",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.vt_with_handler" },
                .name = "encLaunchThreads",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.vt_with_handler" },
                .name = "encReplayBatch",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.vt_with_handler" },
                .name = "encSetKernel",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.vt_with_handler" },
                .name = "_raw_enc_vt",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.VTABLE_WITH_HANDLER" },
                .name = "_raw_enc_vt",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.VTABLE_WITH_HANDLER" },
                .name = "encLaunchBlocks",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.VTABLE_WITH_HANDLER" },
                .name = "encLaunchThreads",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.VTABLE_WITH_HANDLER" },
                .name = "encReplayBatch",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.VTABLE_WITH_HANDLER" },
                .name = "encSetKernel",
                .count = 2,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.encLaunchBlocks" },
                .name = "encLaunchBlocks",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.encLaunchThreads" },
                .name = "encLaunchThreads",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.encSetKernel" },
                .name = "encSetKernel",
                .count = 1,
                .reason = "test mock vtable helper outside test block in test suite file",
                .remover = "none: test-only mock helper",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "RawEncoderVTable" },
                    .{ .exact = "_raw_enc_vt" },
                    .{ .exact = "encSetKernel" },
                    .{ .exact = "encReplayBatch" },
                    .{ .exact = "encLaunchBlocks" },
                    .{ .exact = "encLaunchThreads" },
                    .{ .exact = "enc_set_kernel" },
                    .{ .exact = "enc_replay_batch" },
                    .{ .exact = "enc_launch_blocks" },
                    .{ .exact = "enc_launch_threads" },
                    .{ .exact = "qs_encoder_set_pso" },
                    .{ .exact = "qs_encoder_replay_batch" },
                    .{ .exact = "qs_encoder_dispatch_threadgroups" },
                    .{ .exact = "qs_encoder_dispatch_threads" },
                },
            },
        },
    },
};

test "OA-V1, OA-V1-W, OA-V1-Z2: validate* camel_prefix semantics, witness refusal, and dispatch confinement" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const a = std.testing.allocator;

    // 1. OA-V1 `camel_prefix = "validate"` passes `validate` and non-uppercase continuations
    //    (`validated`, `validate_X`, `validate2X`), and catches both `validateRope` and `validateInputs`.
    {
        var oa_v1: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1")) {
                oa_v1 = row;
                break;
            }
        }
        var row_no_allow = oa_v1.?;
        row_no_allow.allow = &.{};
        const single = [_]zc.Row{row_no_allow};

        const src_ok =
            \\pub fn f() !void {
            \\    _ = try op_contract.validate(&c, r, &facts, {});
            \\    const validated = true;
            \\    const validate_X = 1;
            \\    const validate2X = 2;
            \\    _ = .{ validated, validate_X, validate2X };
            \\}
            \\
        ;
        var st_ok = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st_ok.deinit(a);
        var rep_ok: zc.Report = .{};
        defer rep_ok.deinit(a);
        try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub fn validate() void {}\n", &single, NO_ALLOW, &st_ok, &rep_ok);
        try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", src_ok, &single, NO_ALLOW, &st_ok, &rep_ok);
        try st_ok.finalize(a, &single, NO_ALLOW, &rep_ok);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);

        for ([_][]const u8{ "validateRope", "validateInputs" }) |bad_name| {
            const src_bad = try std.fmt.allocPrint(a, "pub fn {s}() void {{}}\n", .{bad_name});
            defer a.free(src_bad);
            var st_bad = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st_bad.deinit(a);
            var rep_bad: zc.Report = .{};
            defer rep_bad.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub fn validate() void {}\n", &single, NO_ALLOW, &st_bad, &rep_bad);
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", src_bad, &single, NO_ALLOW, &st_bad, &rep_bad);
            try st_bad.finalize(a, &single, NO_ALLOW, &rep_bad);
            try expectSingleFinding(&rep_bad, "OA-V1", 1, 8, bad_name);
        }
    }

    // 2. OA-V1-W refuses witness/ticket-field/mint construction outside `packages/op_contract/root.zig`,
    //    and OA-V1-T / OA-V1-TM / OA-V1-TR confine DispatchTicket and exemption mints to their owners.
    {
        var oa_w: ?zc.Row = null;
        var oa_t: ?zc.Row = null;
        var oa_tm: ?zc.Row = null;
        var oa_tr: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1-W")) oa_w = row;
            if (std.mem.eql(u8, row.id, "OA-V1-T")) oa_t = row;
            if (std.mem.eql(u8, row.id, "OA-V1-TM")) oa_tm = row;
            if (std.mem.eql(u8, row.id, "OA-V1-TR")) oa_tr = row;
        }
        const single_w = [_]zc.Row{oa_w.?};
        const forge = "pub fn forge() V { return .{ .route = .metal, .dims = .{}, ._witness = .{} }; }\n";
        var st = try zc.rules.RunState.init(a, &single_w, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "const ValidateWitness = struct { _route_kernels: []const u64, _origin: ?*const u8 };\n", &single_w, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/op_contract/public.zig", "pub const ok = 1;\n", &single_w, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickgroup-llm-host/src/llm.zig", forge, &single_w, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single_w, NO_ALLOW, &rep);
        try expectSingleFinding(&rep, "OA-V1-W", 1, 61, "forge");

        // Each restricted ticket field / mint name in OA-V1-W is caught outside `packages/op_contract/{root,public}.zig`.
        const bad_w_cases = [_]struct { src: []const u8, col: u32 }{
            .{ .src = "pub fn f() T { return .{ .dispatch_ticket_kernels = null }; }\n", .col = 27 },
            .{ .src = "pub fn f() T { return .{ .dispatch_ticket_origin = null }; }\n", .col = 27 },
            .{ .src = "pub fn f(v: anytype) void { _ = v._route_kernels; }\n", .col = 35 },
            .{ .src = "pub fn f(v: anytype) void { _ = v._origin; }\n", .col = 35 },
            .{ .src = "pub fn f() void { _ = oc.mintTestTicket(); }\n", .col = 26 },
        };
        for (bad_w_cases) |c| {
            var st_w = try zc.rules.RunState.init(a, &single_w, NO_ALLOW);
            defer st_w.deinit(a);
            var r_w: zc.Report = .{};
            defer r_w.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_w, NO_ALLOW, &st_w, &r_w);
            try zc.rules.checkBytes(a, "packages/op_contract/public.zig", "pub const ok = 1;\n", &single_w, NO_ALLOW, &st_w, &r_w);
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", c.src, &single_w, NO_ALLOW, &st_w, &r_w);
            try st_w.finalize(a, &single_w, NO_ALLOW, &r_w);
            try expectSingleFinding(&r_w, "OA-V1-W", 1, c.col, "f");
        }

        // OA-V1-T allows DispatchTicket in all 5 owners and refuses it in op files.
        const single_t = [_]zc.Row{oa_t.?};
        const dt_src = "pub fn f(t: op_contract.DispatchTicket) void { _ = t; }\n";
        {
            var st_t = try zc.rules.RunState.init(a, &single_t, NO_ALLOW);
            defer st_t.deinit(a);
            var r_t: zc.Report = .{};
            defer r_t.deinit(a);
            for ([_][]const u8{ "packages/quicksilver-core/encoder.zig", "packages/quickmlx/src/mlx.zig", "packages/op_contract/root.zig", "packages/op_contract/public.zig", "packages/quicksilver-core/replay.zig" }) |owner_p| {
                try zc.rules.checkBytes(a, owner_p, dt_src, &single_t, NO_ALLOW, &st_t, &r_t);
            }
            try st_t.finalize(a, &single_t, NO_ALLOW, &r_t);
            try std.testing.expectEqual(@as(usize, 0), r_t.findings.items.len);
        }
        {
            var st_t = try zc.rules.RunState.init(a, &single_t, NO_ALLOW);
            defer st_t.deinit(a);
            var r_bad_t: zc.Report = .{};
            defer r_bad_t.deinit(a);
            for ([_][]const u8{ "packages/quicksilver-core/encoder.zig", "packages/quickmlx/src/mlx.zig", "packages/op_contract/root.zig", "packages/op_contract/public.zig", "packages/quicksilver-core/replay.zig" }) |owner_p| {
                try zc.rules.checkBytes(a, owner_p, "pub const ok = 1;\n", &single_t, NO_ALLOW, &st_t, &r_bad_t);
            }
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", dt_src, &single_t, NO_ALLOW, &st_t, &r_bad_t);
            try st_t.finalize(a, &single_t, NO_ALLOW, &r_bad_t);
            try expectSingleFinding(&r_bad_t, "OA-V1-T", 1, 25, "f");
        }

        // OA-V1-TM confines mintMlxCompatTicket to mlx.zig & op_contract (refused in replay.zig).
        const single_tm = [_]zc.Row{oa_tm.?};
        const tm_src = "pub fn f() void { _ = oc.mintMlxCompatTicket(); }\n";
        {
            var st_tm = try zc.rules.RunState.init(a, &single_tm, NO_ALLOW);
            defer st_tm.deinit(a);
            var r_tm: zc.Report = .{};
            defer r_tm.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tm, NO_ALLOW, &st_tm, &r_tm);
            try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", tm_src, &single_tm, NO_ALLOW, &st_tm, &r_tm);
            try st_tm.finalize(a, &single_tm, NO_ALLOW, &r_tm);
            try std.testing.expectEqual(@as(usize, 0), r_tm.findings.items.len);
        }
        {
            var st_tm = try zc.rules.RunState.init(a, &single_tm, NO_ALLOW);
            defer st_tm.deinit(a);
            var r_tm_bad: zc.Report = .{};
            defer r_tm_bad.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tm, NO_ALLOW, &st_tm, &r_tm_bad);
            try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", "pub const ok = 1;\n", &single_tm, NO_ALLOW, &st_tm, &r_tm_bad);
            try zc.rules.checkBytes(a, "packages/quicksilver-core/replay.zig", tm_src, &single_tm, NO_ALLOW, &st_tm, &r_tm_bad);
            try st_tm.finalize(a, &single_tm, NO_ALLOW, &r_tm_bad);
            try expectSingleFinding(&r_tm_bad, "OA-V1-TM", 1, 26, "f");
        }

        // OA-V1-TR confines mintReplayTicket to replay.zig & op_contract (refused in mlx.zig).
        const single_tr = [_]zc.Row{oa_tr.?};
        const tr_src = "pub fn f() void { _ = oc.mintReplayTicket(); }\n";
        {
            var st_tr = try zc.rules.RunState.init(a, &single_tr, NO_ALLOW);
            defer st_tr.deinit(a);
            var r_tr: zc.Report = .{};
            defer r_tr.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tr, NO_ALLOW, &st_tr, &r_tr);
            try zc.rules.checkBytes(a, "packages/quicksilver-core/replay.zig", tr_src, &single_tr, NO_ALLOW, &st_tr, &r_tr);
            try st_tr.finalize(a, &single_tr, NO_ALLOW, &r_tr);
            try std.testing.expectEqual(@as(usize, 0), r_tr.findings.items.len);
        }
        {
            var st_tr = try zc.rules.RunState.init(a, &single_tr, NO_ALLOW);
            defer st_tr.deinit(a);
            var r_tr_bad: zc.Report = .{};
            defer r_tr_bad.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tr, NO_ALLOW, &st_tr, &r_tr_bad);
            try zc.rules.checkBytes(a, "packages/quicksilver-core/replay.zig", "pub const ok = 1;\n", &single_tr, NO_ALLOW, &st_tr, &r_tr_bad);
            try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", tr_src, &single_tr, NO_ALLOW, &st_tr, &r_tr_bad);
            try st_tr.finalize(a, &single_tr, NO_ALLOW, &r_tr_bad);
            try expectSingleFinding(&r_tr_bad, "OA-V1-TR", 1, 26, "f");
        }
    }

    // 3. Live OA-V1-Z2 confines backend dispatch symbols below Encoder to
    //    packages/quicksilver-core/encoder.zig + packages/quicksilver-core/backend/*.zig (#566 T2b deleted unticketed Encoder methods and OA-V1-OLD).
    {
        var oa_z2: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1-Z2")) oa_z2 = row;
        }

        var row_z2 = oa_z2.?;
        row_z2.allow = &.{};
        const single_z2 = [_]zc.Row{row_z2};
        const z2_owners = [_][]const u8{
            "packages/quicksilver-core/encoder.zig",
            "packages/quicksilver-core/backend/backend.zig",
            "packages/quicksilver-core/backend/raw_encoder_vtable.zig",
            "packages/quicksilver-core/backend/metal.zig",
            "packages/quicksilver-core/backend/cuda.zig",
            "packages/quicksilver-core/backend/hip.zig",
            "packages/quicksilver-core/backend/rdna4_hsa.zig",
            "packages/quickmlx/src/order_window.zig",
            "packages/quicksilver-core/backend/registry.zig",
            "packages/quicksilver-core/backend/plugin_export.zig",
        };
        const bad_z2_cases = [_]struct { src: []const u8, col: u32 }{
            .{ .src = "pub fn bad(vt: anytype, r: anytype, p: anytype) void { vt.encSetKernel(r, p); }\n", .col = 59 },
            .{ .src = "pub fn bad(vt: anytype) void { _ = vt._raw_enc_vt; }\n", .col = 39 },
            .{ .src = "pub fn bad() void { _ = RawEncoderVTable; }\n", .col = 25 },
            .{ .src = "pub fn bad(vt: anytype) void { _ = vt.encReplayBatch; }\n", .col = 39 },
            .{ .src = "pub fn bad(vt: anytype, r: anytype) void { vt.encLaunchBlocks(r, .{1,1,1}, .{1,1,1}); }\n", .col = 47 },
            .{ .src = "pub fn bad(vt: anytype, r: anytype) void { vt.encLaunchThreads(r, .{1,1,1}, .{1,1,1}); }\n", .col = 47 },
            .{ .src = "pub fn bad(c: anytype) void { _ = c.enc_set_kernel; }\n", .col = 37 },
            .{ .src = "pub fn bad(c: anytype) void { _ = c.enc_replay_batch; }\n", .col = 37 },
            .{ .src = "pub fn bad(c: anytype) void { c.qs_encoder_set_pso(null, null); }\n", .col = 33 },
            .{ .src = "pub fn bad(c: anytype) void { c.qs_encoder_dispatch_threadgroups(null, 1,1,1,1,1,1); }\n", .col = 33 },
            .{ .src = "pub fn bad(c: anytype) void { c.qs_encoder_dispatch_threads(null, 1,1,1,1,1,1); }\n", .col = 33 },
            .{ .src = "pub fn bad(c: anytype) void { _ = c.qs_encoder_replay_batch; }\n", .col = 37 },
        };
        for (bad_z2_cases) |c| {
            var st_z = try zc.rules.RunState.init(a, &single_z2, NO_ALLOW);
            defer st_z.deinit(a);
            var r_z: zc.Report = .{};
            defer r_z.deinit(a);
            for (z2_owners) |owner_p| {
                try zc.rules.checkBytes(a, owner_p, "pub const ok = 1;\n", &single_z2, NO_ALLOW, &st_z, &r_z);
            }
            try zc.rules.checkBytes(
                a,
                "packages/quicksilver-core/replay.zig",
                "pub const ReplayGraph = struct { pub fn bakeReplayBatch() void {} pub fn replayWithModeForKvPool() void {} };\n",
                &single_z2,
                NO_ALLOW,
                &st_z,
                &r_z,
            );
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", c.src, &single_z2, NO_ALLOW, &st_z, &r_z);
            try st_z.finalize(a, &single_z2, NO_ALLOW, &r_z);
            try expectSingleFinding(&r_z, "OA-V1-Z2", 1, c.col, "bad");
        }
    }

    // 4. Live OA-V1-TU row confines mintUnmigratedOpTicket to its per-decl allowlist,
    //    enforces exact mint count, and reports ZC-STALE when an allowed decl stops minting.
    {
        var oa_tu: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1-TU")) {
                oa_tu = row;
                break;
            }
        }
        try std.testing.expect(oa_tu != null);
        try std.testing.expectEqual(@as(usize, 1), oa_tu.?.owners.len);
        try std.testing.expectEqualStrings("packages/op_contract/root.zig", oa_tu.?.owners[0].path);
        try std.testing.expect(!oa_tu.?.include_tests);

        const tu_allow = [_]zc.Allow{.{
            .site = .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "rmsNorm" },
            .name = "mintUnmigratedOpTicket",
            .count = 1,
            .reason = "test allow",
            .remover = "op-args PR 5",
        }};
        var row_tu = oa_tu.?;
        row_tu.allow = &tu_allow;
        const single_tu = [_]zc.Row{row_tu};

        // 4a. Allowed decl minting once passes cleanly.
        {
            const ok_src = "pub fn rmsNorm() void { _ = oc.mintUnmigratedOpTicket(); }\n";
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", ok_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
        }

        // 4b. Mint in a decl NOT on the allowlist gives an OA-V1-TU finding.
        {
            const unlisted_src =
                \\pub fn rmsNorm() void { _ = oc.mintUnmigratedOpTicket(); }
                \\pub fn unlistedOp() void { _ = oc.mintUnmigratedOpTicket(); }
                \\
            ;
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", unlisted_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try expectSingleFinding(&r, "OA-V1-TU", 2, 35, "unlistedOp");
        }

        // 4c. Mint in an allowed decl used twice with count = 1 gives an OA-V1-TU finding.
        {
            const twice_src =
                \\pub fn rmsNorm() void {
                \\    _ = oc.mintUnmigratedOpTicket();
                \\    _ = oc.mintUnmigratedOpTicket();
                \\}
                \\
            ;
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", twice_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try expectSingleFinding(&r, "OA-V1-TU", 3, 12, "rmsNorm");
        }

        // 4d. Allow entry whose decl no longer mints gives ZC-STALE.
        {
            const stale_src = "pub fn rmsNorm() void {}\n";
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", stale_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("ZC-STALE", r.findings.items[0].row_id);
        }
    }
}

test "OA-V1-BO-M (#1155): forbids direct t.byteOffset() arithmetic in op_args_scope while allowing op_contract.byteOffset" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;

    const a = std.testing.allocator;
    var row = findLiveRow("OA-V1-BO-M") orelse return error.MissingOaV1BoMRow;
    try std.testing.expect(!row.include_tests);
    row.allow = &.{};
    const single = [_]zc.Row{row};

    // Negative: direct `t.byteOffset() + n` in packages/quickgroup-ops-host/src/ops.zigis rejected by OA-V1-BO-M.
    {
        const bad = "pub fn badOp(t: anytype, n: usize) usize { return t.byteOffset() + n; }\n";
        try expectCleanParse(a, bad);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub fn byteOffset(f: anytype) usize { return f.byte_offset; }\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", bad, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expect(hasFindingId(&rep, "OA-V1-BO-M"));
    }

    // Positive: `op_contract.byteOffset(f)` via `@import("op_contract")` in packages/quickgroup-ops-host/src/ops.zigpasses.
    {
        const ok =
            \\const op_contract = @import("op_contract");
            \\pub fn okOp(f: anytype) usize { return op_contract.byteOffset(f); }
            \\
        ;
        try expectCleanParse(a, ok);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/op_contract/root.zig", "pub fn byteOffset(f: anytype) usize { return f.byte_offset; }\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/ops.zig", ok, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}

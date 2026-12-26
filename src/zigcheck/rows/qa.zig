// SPDX-License-Identifier: Apache-2.0
//! Row family `qa` (QA-1, QA-2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Quantized kernel params come only from quantAdmit's QuantDims, built in one place.
        .id = "QA-1",
        .added_by = "quantAdmit (#579)",
        .scope = &.{"packages/quickmlx/src/mlx.zig"},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "QuantKernel" },
            // Unquantized gather_mm shares the gather kernel's param struct with group_size and bits 0.
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_gather_mm" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "QsGatherMmParams" },
                    .{ .exact = "QsQuantParams" },
                },
            },
        },
    },
    .{
        // quantAdmit range-checks every derived quantized dim and stores it in the type its consumers
        // use, so no QuantDims dim is cast (builtin argument) or derived (arithmetic) anywhere else.
        .id = "QA-2",
        .added_by = "quantAdmit (#580 review L1)",
        .scope = &.{"packages/quickmlx/src/mlx.zig"},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "quantAdmit" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "fpGatherAdmit" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "QuantDims" },
        },
        .include_tests = false,
        .rule = .{
            .no_binop_on_field = .{
                .fields = &.{ "k_len", "k_dim", "packed_dim", "groups_dim", "w_rows", "n_len", "n_dim", "e_len", "x_rows", "x_rows_dim" },
                .passing_positions = &.{
                    .root,                    .container_field_decl,   .container_field_type,    .container_field_align,
                    .container_field_default, .struct_init_field_name, .struct_init_field_value, .struct_init_type,
                    .array_init_elem,         .array_init_type,        .var_init,                .var_type_or_attr,
                    .assign_lhs,              .assign_rhs,             .call_callee,             .call_arg,
                    .field_access_base,       .index_base,             .index_key,               .slice_base,
                    .slice_bound,             .compare,                .binop_bool,              .unary_address_of,
                    .unary_deref,             .unary_try,              .catch_lhs,               .catch_rhs,
                    .return_val,              .break_or_continue_val,  .defer_or_errdefer,       .if_cond,
                    .if_branch,               .while_part,             .for_part,                .switch_cond,
                    .switch_case,             .block_stmt,             .type_expr,               .destructure,
                    .decl_other,
                },
            },
        },
    },
};

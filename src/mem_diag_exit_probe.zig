// SPDX-License-Identifier: Apache-2.0
//! Minimal non-test executable verifying that normal `HoldContext` activity does not emit
//! diagnostic lines (such as `[qs-mem-diag]`) to stderr on process exit.

const qs = @import("quicksilver");

pub fn main() !void {
    var dummy_queue: u8 = 0;
    var ledger = qs.MemoryLedger.init(1024 * 1024);
    defer ledger.deinit();
    const hc = try qs.lifecycle.hold.HoldContext.createForQueue(
        @ptrCast(&dummy_queue),
        null,
        null,
        null,
        &ledger,
    );
    defer hc.unref();
    _ = hc.beginHandler() orelse return error.OwnerClosed;
    hc.addInflightDeadBytes(4096);
    hc.subInflightDeadBytes(4096);
    hc.endHandler();
}

// SPDX-License-Identifier: Apache-2.0

//! The macOS QoS class of the threads that serve a request. On Apple silicon the scheduler picks a core and its clock
//! from a thread's QoS class and from what else runs. A request thread with the default class that wakes on a quiet
//! machine can start on a slow core and stay slower through the whole request: with a light client, a server's parse,
//! template and tokenize took 2.5 to 5 times as long, its time to first token about 23 ms more and its decode 0.4 % less
//! than with a busy client on the same machine. So the threads that serve a request run at QOS_CLASS_USER_INTERACTIVE,
//! and each one raises itself, because a thread that std.Thread.spawn starts does not inherit its creator's class:
//! - the engine worker (runtime.zig workerEntry), which runs the model's open, prefill and decode;
//! - qsrv's HTTP connection thread, which parses, templates and tokenizes the request.
//! Idle threads keep their class, and so does the pre-warm worker (its own UTILITY class). Elsewhere than macOS this
//! does nothing.

const std = @import("std");
const builtin = @import("builtin");

pub const QOS_CLASS_USER_INTERACTIVE: c_uint = 0x21;
pub const QOS_CLASS_DEFAULT: c_uint = 0x15;
pub const QOS_CLASS_UNSPECIFIED: c_uint = 0x00;

const darwin = if (builtin.os.tag == .macos) struct {
    extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;
    extern "c" fn qos_class_self() c_uint;
} else struct {};

pub const Error = error{QosRefused};

/// The calling thread's requested QoS class; null elsewhere than macOS.
pub fn current() ?c_uint {
    if (builtin.os.tag != .macos) return null;
    return darwin.qos_class_self();
}

fn set(class: c_uint) Error!void {
    if (builtin.os.tag != .macos) return;
    if (darwin.pthread_set_qos_class_self_np(class, 0) != 0) return error.QosRefused;
}

/// The class a raised thread goes back to.
pub const Raised = struct {
    /// Null: nothing to put back (not raised, or not macOS).
    prev: ?c_uint = null,

    /// Puts the thread back to its class (QOS_CLASS_DEFAULT when it had none set).
    pub fn restore(self: Raised) Error!void {
        const p = self.prev orelse return;
        try set(if (p == QOS_CLASS_UNSPECIFIED) QOS_CLASS_DEFAULT else p);
    }
};

/// Raises the calling thread to QOS_CLASS_USER_INTERACTIVE and says what to put back.
pub fn raise() Error!Raised {
    if (builtin.os.tag != .macos) return .{};
    const prev = darwin.qos_class_self();
    try set(QOS_CLASS_USER_INTERACTIVE);
    return .{ .prev = prev };
}

var warned: std.atomic.Value(bool) = .init(false);

/// `raise`, and on a refusal one stderr line for the whole process; the thread goes on with its class.
pub fn raiseOrWarn(what: []const u8) Raised {
    return raise() catch |err| {
        if (!warned.swap(true, .acq_rel)) {
            std.debug.print("thread QoS: the {s} could not be raised to USER_INTERACTIVE ({s}); it keeps its class\n", .{ what, @errorName(err) });
        }
        return .{};
    };
}

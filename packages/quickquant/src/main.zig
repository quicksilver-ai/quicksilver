//! `qquant` — Quickquant CLI for the Quicksilver Ecosystem (`quicksilver-ai/quicksilver`).
//!
//! Commands:
//! - `qquant formats`                                         List all 29 supported formats & bit-rates
//! - `qquant plans`                                           List all 9 built-in production quantization plans
//! - `qquant inspect <model.safetensors|model.gguf>`          Inspect tensors & estimate footprints
//! - `qquant plan <model.safetensors> [--plan <name>]`        Print JSON mixed-precision quantization plan
//! - `qquant convert <in.safetensors> <out.safetensors|out.gguf> [--format <f> | --plan <p> (.safetensors only)]`
//! - `qquant eval-kld [--method yaqa|llamacpp] --ctx <N> --ids <ids.u32> [--text <file>] <ref.dump> <arm.dump>`

const std = @import("std");
const fsopen = @import("fsopen");
const qq = @import("quickquant");
const quickweights = @import("quickweights");

const version = @import("version.zig");

const USAGE =
    \\qquant (quickquant) — Complete LLM Quantization, Calibration, Conversion & KLD CLI
    \\
    \\Usage:
    \\  qquant formats                                           List all 29 quantization formats
    \\  qquant plans                                             List all 9 built-in mixed-precision quantization plans
    \\  qquant inspect <model.safetensors|model.gguf>            Inspect tensors & estimate footprints
    \\  qquant plan <model.safetensors> [--plan <name>]          Emit JSON mixed-precision quantization plan
    \\  qquant convert <in.safetensors> <out.safetensors|.gguf>  Convert model (--format <fmt>; --plan <name> for .safetensors)
    \\  qquant eval-kld [--method yaqa|llamacpp] --ctx N --ids ids.u32 [--text file] <ref.dump> <arm.dump>
    \\                                                           Score two MSLGT001 prompt-logits dumps (default: yaqa)
    \\  qquant --version                                         Print version
    \\
;

fn writeConvertOutput(gpa: std.mem.Allocator, out_path: []const u8, bytes: []const u8) void {
    var renamed = false;
    fsopen.replaceFileTracked(gpa, fsopen.CWD, out_path, bytes, .{
        .source = .output,
        .max_bytes = 0,
    }, &renamed) catch |err| {
        var msg_buf: [512]u8 = undefined;
        const msg = qq.converter.formatWriteError(&msg_buf, out_path, renamed, err);
        std.debug.print("{s}\n", .{msg});
        std.process.exit(1);
    };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    const args = arg_list.items;
    if (args.len < 2 or std.mem.eql(u8, args[1], "help") or std.mem.eql(u8, args[1], "--help")) {
        std.debug.print("{s}", .{USAGE});
        return;
    }
    const cmd = args[1];

    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        std.debug.print("qquant {s} (quickquant for Quicksilver — {d} formats, {d} plans)\n", .{
            version.VERSION,
            qq.QuantFormat.ALL.len,
            qq.plans.ALL_PLANS.len,
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "formats")) {
        std.debug.print("  {s:<20} {s:<20} {s:>8} {s:>10} {s:>10}\n", .{ "FORMAT", "FAMILY", "BLOCK", "BYTES/BLK", "BITS/WT" });
        for (qq.QuantFormat.ALL) |fmt| {
            std.debug.print("  {s:<20} {s:<20} {d:>8} {d:>10} {d:>10.3}\n", .{
                fmt.name(),
                fmt.family().label(),
                fmt.blockSize(),
                fmt.blockBytes(),
                fmt.bitsPerWeight(),
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "plans")) {
        std.debug.print("  {s:<18} {s:<18} {s}\n", .{ "PLAN", "DEFAULT", "DESCRIPTION" });
        for (qq.plans.ALL_PLANS) |p| {
            std.debug.print("  {s:<18} {s:<18} {s}\n", .{ p.name, p.default_format.name(), p.description });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) {
            std.debug.print("qquant inspect: missing <model.safetensors|model.gguf> path\n", .{});
            std.process.exit(1);
        }
        const path = args[2];
        const gib: f64 = 1024.0 * 1024.0 * 1024.0;
        if (std.mem.endsWith(u8, path, ".gguf")) {
            // Only an unknown tensor type may skip the tensor table. A file that is cut off stays an error (#1879).
            var gf = (qq.GgufFile.open(gpa, path) catch |err| switch (err) {
                error.InvalidTensorType => qq.GgufFile.openMetadata(gpa, path, .{}),
                else => err,
            }) catch |err| {
                std.debug.print("qquant inspect: failed to open '{s}': {s}\n", .{ path, @errorName(err) });
                std.process.exit(1);
            };
            defer gf.deinit();
            std.debug.print("GGUF File: {s}\n", .{path});
            std.debug.print("  Version:         v{d}\n", .{gf.version});
            std.debug.print("  Metadata KVs:    {d}\n", .{gf.metadataCount()});
            std.debug.print("  Tensors:         {d}\n", .{gf.headerTensorCount()});
            if (gf.getMetadataString("general.name")) |gn| {
                std.debug.print("  Model Name:      {s}\n", .{gn});
            }
            return;
        }
        var st = try quickweights.SafetensorsFile.openHostReadOnly(gpa, path);
        defer st.deinit();
        const sum = qq.converter.inspectSafetensors(&st);
        std.debug.print("Safetensors File: {s}\n", .{path});
        std.debug.print("  Tensors:         {d}\n", .{sum.num_tensors});
        std.debug.print("  Total params:    {d}\n", .{sum.total_params});
        std.debug.print("  Current size:    {d:.3} GiB\n", .{@as(f64, @floatFromInt(sum.current_bytes)) / gib});
        for ([_]qq.QuantFormat{
            .fp8_e4m3,
            .hint8_h256,
            .gguf_q8_0,
            .gguf_q6_k,
            .mxfp6_e3m2,
            .gguf_q5_k,
            .mlx_q4_g64,
            .hint4l_g16_h256,
            .gguf_q4_k,
            .gguf_iq4_xs,
            .nvfp4,
            .mxfp4,
            .nf4_g64,
            .awq_int4_g128,
            .gguf_q3_k,
            .gguf_q2_k,
            .bitnet_i2_s,
        }) |fmt| {
            std.debug.print("  Est. {s:<16} {d:.3} GiB ({d:.3} bpw)\n", .{
                fmt.name(),
                @as(f64, @floatFromInt(sum.estimateBytes(fmt))) / gib,
                fmt.bitsPerWeight(),
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "plan")) {
        if (args.len < 3) {
            std.debug.print("qquant plan: missing <model.safetensors> path\n", .{});
            std.process.exit(1);
        }
        var plan_name: []const u8 = "hint4l-rp";
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--plan")) {
                if (i + 1 >= args.len) {
                    std.debug.print("qquant plan: missing value for --plan\n", .{});
                    std.process.exit(1);
                }
                i += 1;
                plan_name = args[i];
            } else {
                std.debug.print("qquant plan: unknown option '{s}' (expected --plan <name>)\n", .{args[i]});
                std.process.exit(1);
            }
        }
        const plan = qq.builtinPlan(plan_name) orelse {
            std.debug.print("qquant plan: unknown plan '{s}'\n", .{plan_name});
            std.process.exit(1);
        };
        var st = try quickweights.SafetensorsFile.openHostReadOnly(gpa, args[2]);
        defer st.deinit();
        const entries = try qq.converter.buildQuantPlan(gpa, &st, plan);
        defer gpa.free(entries);
        const json = try qq.serializePlanJson(gpa, plan.name, entries);
        defer gpa.free(json);
        std.debug.print("{s}\n", .{json});
        return;
    }

    if (std.mem.eql(u8, cmd, "convert")) {
        if (args.len < 4) {
            std.debug.print("qquant convert: usage: qquant convert <in.safetensors> <out.safetensors|.gguf> [--format <f> | --plan <p> (.safetensors only)]\n", .{});
            std.process.exit(1);
        }
        const in_path = args[2];
        const out_path = args[3];
        var fmt_opt: ?qq.QuantFormat = null;
        var plan_opt: ?qq.QuantPlan = null;
        var i: usize = 4;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--format")) {
                if (i + 1 >= args.len) {
                    std.debug.print("qquant convert: missing value for --format\n", .{});
                    std.process.exit(1);
                }
                i += 1;
                fmt_opt = qq.QuantFormat.fromString(args[i]) orelse {
                    std.debug.print("qquant convert: unknown format '{s}'\n", .{args[i]});
                    std.process.exit(1);
                };
            } else if (std.mem.eql(u8, args[i], "--plan")) {
                if (i + 1 >= args.len) {
                    std.debug.print("qquant convert: missing value for --plan\n", .{});
                    std.process.exit(1);
                }
                i += 1;
                plan_opt = qq.builtinPlan(args[i]) orelse {
                    std.debug.print("qquant convert: unknown plan '{s}'\n", .{args[i]});
                    std.process.exit(1);
                };
            } else {
                std.debug.print("qquant convert: unknown option '{s}' (expected --format <f> or --plan <p>)\n", .{args[i]});
                std.process.exit(1);
            }
        }
        if (fmt_opt != null and plan_opt != null) {
            std.debug.print("qquant convert: --format and --plan cannot be combined (a plan chooses the format of each tensor)\n", .{});
            std.process.exit(1);
        }
        qq.converter.validateConvertOptions(out_path, plan_opt) catch {
            std.debug.print("qquant convert: --plan is not supported for .gguf output (use --format <gguf_fmt> or write .safetensors)\n", .{});
            std.process.exit(1);
        };
        if (qq.converter.unsupportedConvertFormat(plan_opt, fmt_opt)) |fmt| {
            std.debug.print("qquant convert: {s} is not supported by the converter yet", .{fmt.name()});
            if (plan_opt) |p| std.debug.print(" (plan '{s}' uses it)", .{p.name});
            std.debug.print("\n", .{});
            std.process.exit(1);
        }
        var st = try quickweights.SafetensorsFile.openHostReadOnly(gpa, in_path);
        defer st.deinit();

        if (comptime @hasDecl(std.posix, "sigaction") and @hasField(std.posix.SIG, "XFSZ")) {
            const ign_act: std.posix.Sigaction = .{
                .handler = .{ .handler = std.posix.SIG.IGN },
                .mask = std.posix.sigemptyset(),
                .flags = 0,
            };
            std.posix.sigaction(.XFSZ, &ign_act, null);
        }

        if (qq.converter.isGgufOutputPath(out_path)) {
            const target_fmt = fmt_opt orelse .gguf_q4_k;
            const res = try qq.converter.convertSafetensorsToGgufBytes(gpa, &st, target_fmt, qq.converter.modelNameFromPath(in_path));
            defer gpa.free(res.bytes);
            writeConvertOutput(gpa, out_path, res.bytes);
            std.debug.print("qquant convert (GGUF {s}): {d} quantized, {d} copied, {d} -> {d} bytes, avg SNR={d:.2} dB\n", .{
                target_fmt.name(),
                res.report.tensors_converted,
                res.report.tensors_copied,
                res.report.src_bytes,
                res.report.dst_bytes,
                res.report.avg_snr_db,
            });
        } else {
            const res = try qq.converter.convertSafetensorsBytes(gpa, &st, plan_opt, fmt_opt);
            defer gpa.free(res.bytes);
            writeConvertOutput(gpa, out_path, res.bytes);
            std.debug.print("qquant convert (Safetensors): {d} quantized, {d} copied, {d} -> {d} bytes, avg SNR={d:.2} dB\n", .{
                res.report.tensors_converted,
                res.report.tensors_copied,
                res.report.src_bytes,
                res.report.dst_bytes,
                res.report.avg_snr_db,
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "eval-kld")) {
        const usage =
            "qquant eval-kld: usage: qquant eval-kld [--method yaqa|llamacpp] --ctx <N> --ids <ids.u32> [--text <file>] <ref.dump> <arm.dump>\n";
        var method: qq.KldMethod = .yaqa;
        var n_ctx: usize = 0;
        var ids_path: ?[]const u8 = null;
        var text_path: ?[]const u8 = null;
        var positional: [2][]const u8 = undefined;
        var pos_count: usize = 0;

        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (std.mem.eql(u8, arg, "--method")) {
                if (i + 1 >= args.len) {
                    std.debug.print("qquant eval-kld: missing value for --method (expected yaqa or llamacpp)\n", .{});
                    std.process.exit(1);
                }
                i += 1;
                method = qq.KldMethod.parse(args[i]) orelse {
                    std.debug.print("qquant eval-kld: unknown --method '{s}' (expected yaqa or llamacpp)\n", .{args[i]});
                    std.process.exit(1);
                };
            } else if (std.mem.eql(u8, arg, "--ctx")) {
                if (i + 1 >= args.len) {
                    std.debug.print("qquant eval-kld: missing value for --ctx\n", .{});
                    std.process.exit(1);
                }
                i += 1;
                n_ctx = std.fmt.parseInt(usize, args[i], 10) catch {
                    std.debug.print("qquant eval-kld: invalid --ctx '{s}'\n", .{args[i]});
                    std.process.exit(1);
                };
            } else if (std.mem.eql(u8, arg, "--ids")) {
                if (i + 1 >= args.len) {
                    std.debug.print("qquant eval-kld: missing value for --ids\n", .{});
                    std.process.exit(1);
                }
                i += 1;
                ids_path = args[i];
            } else if (std.mem.eql(u8, arg, "--text")) {
                if (i + 1 >= args.len) {
                    std.debug.print("qquant eval-kld: missing value for --text\n", .{});
                    std.process.exit(1);
                }
                i += 1;
                text_path = args[i];
            } else if (std.mem.startsWith(u8, arg, "-")) {
                std.debug.print("qquant eval-kld: unknown option '{s}'\n{s}", .{ arg, usage });
                std.process.exit(1);
            } else {
                if (pos_count >= 2) {
                    std.debug.print("qquant eval-kld: unexpected extra argument '{s}'\n{s}", .{ arg, usage });
                    std.process.exit(1);
                }
                positional[pos_count] = arg;
                pos_count += 1;
            }
        }
        if (pos_count != 2 or n_ctx == 0 or ids_path == null) {
            std.debug.print("{s}", .{usage});
            std.process.exit(1);
        }

        const ids_raw = try fsopen.readAlloc(gpa, fsopen.CWD, ids_path.?, .{
            .source = .typed,
            .max_bytes = 256 * 1024 * 1024,
        });
        defer gpa.free(ids_raw);

        var open_files: [3]?fsopen.File = .{ null, null, null };
        defer for (&open_files) |*mf| {
            if (mf.*) |*f| f.close();
        };
        const file_paths = [3]?[]const u8{ positional[0], positional[1], text_path };
        for (file_paths, 0..) |mp, idx| {
            if (mp) |p| {
                open_files[idx] = try fsopen.openFile(gpa, fsopen.CWD, p, .{
                    .source = .typed,
                    .max_bytes = std.math.maxInt(usize),
                });
            }
        }

        var text_label: []const u8 = ids_path.?;
        var text_sha: [64]u8 = fsopen.sha256BytesHex(ids_raw);
        if (open_files[2]) |*tf| {
            text_sha = try fsopen.sha256StreamHex(tf);
            text_label = text_path.?;
        }

        var err_detail: qq.kld.ErrorDetail = .{};
        const report = qq.kld.evalFilesWithDiag(gpa, method, n_ctx, ids_raw, open_files[0].?, open_files[1].?, &err_detail) catch |err| {
            if (err == error.WindowRecordMisaligned) {
                std.debug.print(
                    "qquant eval-kld: {s}: {s} dump window {d} records hold {d} rows, expected {d} (n_ctx - 1)\n",
                    .{ @errorName(err), @tagName(err_detail.side), err_detail.window, err_detail.got_rows, err_detail.expected_rows },
                );
            } else {
                std.debug.print("qquant eval-kld: {s}\n", .{@errorName(err)});
            }
            std.process.exit(1);
        };
        const formatted = try report.formatReport(gpa, text_label, text_sha);
        defer gpa.free(formatted);
        try std.Io.File.stdout().writeStreamingAll(io, formatted);
        return;
    }

    std.debug.print("qquant: unknown command '{s}'\n", .{cmd});
    std.process.exit(1);
}

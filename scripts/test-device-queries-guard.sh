#!/usr/bin/env bash
# Fixture tests for scripts/check-device-queries.sh (#304).
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
guard="$repo/scripts/check-device-queries.sh"
allowlist="$repo/scripts/device-query-allowlist.tsv"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pass=0
run_guard() {
  if [[ ${1:-} == "$guard" ]]; then shift; fi
  set +e
  bash "$guard" "$@" >"$work/out.log" 2>&1
  rc=$?
  set -e
}

expect_ok() {
  local name=$1
  shift
  run_guard "$@"
  if [[ $rc -ne 0 ]]; then
    echo "FAIL [$name]: expected exit 0, got $rc" >&2
    cat "$work/out.log" >&2
    exit 1
  fi
  pass=$((pass + 1))
}

expect_fail() {
  local name=$1 expected=$2
  shift 2
  run_guard "$@"
  if [[ $rc -eq 0 ]]; then
    echo "FAIL [$name]: expected non-zero exit" >&2
    cat "$work/out.log" >&2
    exit 1
  fi
  if ! grep -Fq -- "$expected" "$work/out.log"; then
    echo "FAIL [$name]: output missing '$expected'" >&2
    cat "$work/out.log" >&2
    exit 1
  fi
  pass=$((pass + 1))
}

make_fixture() {
  local root=$1
  rm -rf "$root"
  mkdir -p "$root/src" "$root/packages/quickdevice/src" "$root/packages/other/src"
  cat > "$root/packages/quickdevice/src/probe.m" <<'EOF'
// Device probing lives here.
#import <Metal/Metal.h>
int qd_metal_probe(id<MTLDevice> dev) {
    if ([dev supportsFamily:MTLGPUFamilyApple9]) return 1;
    if (dev.maxBufferLength > 0) return 2;
    return dev.hasUnifiedMemory;
}
EOF
  cat > "$root/packages/quickdevice/src/probe.zig" <<'EOF'
extern "c" fn sysctlbyname(name: [*:0]const u8, out: ?*anyopaque, len: *usize, a: ?*anyopaque, b: usize) c_int;
EOF
  cat > "$root/src/clean.c" <<'EOF'
// Device handling for the runtime.
void* qs_device_default(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); // D02
    return (void*)dev;
}
EOF
  cat > "$work/fixture-allowlist.tsv" <<'EOF'
OPEN	D02	src/clean.c	metal-device-handle	MTLCreateSystemDefaultDevice	#296 D02: create and use the Metal device handle
EOF
  cat > "$root/packages/other/src/notes.zig" <<'EOF'
// supportsFamily is mentioned only in a comment and must not fail.
pub fn nothing() void {}
EOF
}

fixture="$work/tree"
make_fixture "$fixture"
expect_ok "clean fixture" "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"
empty="$work/empty"
mkdir -p "$empty/src"
expect_fail "missing packages dir" "missing scan target directory" "$guard" --root "$empty" --allowlist "$work/fixture-allowlist.tsv"
expect_fail "missing allowlist" "missing allowlist" "$guard" --root "$fixture" --allowlist "$work/nope.tsv"

check_negative() {
  local name=$1 rule=$2 file=$3 line=$4 code=$5
  make_fixture "$fixture"
  mkdir -p "$(dirname "$fixture/$file")"
  printf '// fixture\n%s\n' "$code" > "$fixture/$file"
  expect_fail "$name" "$rule" "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"
  if ! grep -Fq -- "$file:$line" "$work/out.log"; then
    echo "FAIL [$name]: output missing exact location $file:$line" >&2
    cat "$work/out.log" >&2
    exit 1
  fi
}

check_negative "Metal supportsFamily" metal-capability src/new_metal.m 2 \
  'int probe(id<MTLDevice> d) { return [d supportsFamily:MTLGPUFamilyApple9]; }'
check_negative "Metal maxBufferLength" metal-capability src/new_metal.m 2 \
  'unsigned long probe(id<MTLDevice> d) { return (unsigned long)d.maxBufferLength; }'
check_negative "Metal recommendedMaxWorkingSetSize" metal-capability src/new_metal.m 2 \
  'unsigned long probe(id<MTLDevice> d) { return (unsigned long)d.recommendedMaxWorkingSetSize; }'
check_negative "Metal maxThreadgroupMemoryLength" metal-capability src/new_metal.m 2 \
  'unsigned long probe(id<MTLDevice> d) { return (unsigned long)d.maxThreadgroupMemoryLength; }'
check_negative "Metal maxThreadsPerThreadgroup" metal-capability src/new_metal.m 2 \
  'unsigned long probe(id<MTLDevice> d) { return (unsigned long)d.maxThreadsPerThreadgroup.width; }'
check_negative "Metal hasUnifiedMemory" metal-capability src/new_metal.m 2 \
  'int probe(id<MTLDevice> d) { return d.hasUnifiedMemory ? 1 : 0; }'
check_negative "Metal qd_metal_probe" quickdevice-metal-probe src/new_metal.m 2 \
  'extern int qd_metal_probe(void* out);'
check_negative "Metal qs_device_arch_name" quickdevice-metal-probe src/new_metal.m 2 \
  'extern int qs_device_arch_name(void* dev, char* out, unsigned long cap);'
check_negative "Metal metal-arch-string" metal-arch-string src/new_metal.m 2 \
  'static const char* arch = "applegpu_g17d";'
check_negative "CUDA cuDeviceGetAttribute" cuda-driver-query src/new_cuda.zig 2 \
  '    try cu.cuDeviceGetAttribute(&value, id, ordinal);'
check_negative "CUDA cuDeviceTotalMem" cuda-driver-query src/new_cuda.zig 2 \
  '    try cu.cuDeviceTotalMem_v2(&mem, ordinal);'
check_negative "CUDA cuDeviceGetName" cuda-driver-query src/new_cuda.zig 2 \
  '    try cu.cuDeviceGetName(&buf, len, ordinal);'
check_negative "CUDA cuDriverGetVersion" cuda-driver-query src/new_cuda.zig 2 \
  '    try cu.cuDriverGetVersion(&version);'
check_negative "CUDA cuDeviceComputeCapability" cuda-driver-query packages/backends/quickcuda/probe.py 2 \
  '    call(driver, "cuDeviceComputeCapability", ref(major), ref(minor), dev)'
check_negative "HIP hipGetDeviceProperties" hip-driver-query src/new_hip.zig 2 \
  '    if (hip.hipGetDeviceProperties(&props, ordinal) != 0) return error.NoDevice;'
check_negative "HIP hipDeviceGetAttribute" hip-driver-query src/new_hip.zig 2 \
  '    if (hip.hipDeviceGetAttribute(&v, attr, ordinal) != 0) return error.NoDevice;'
check_negative "HIP hipDeviceGetName" hip-driver-query src/new_hip.zig 2 \
  '    if (hip.hipDeviceGetName(&buf, len, ordinal) != 0) return error.NoDevice;'
check_negative "HIP hipDriverGetVersion" hip-driver-query src/new_hip.zig 2 \
  '    if (hip.hipDriverGetVersion(&ver) != 0) return error.NoDevice;'
check_negative "HIP hipRuntimeGetVersion" hip-driver-query src/new_hip.zig 2 \
  '    if (hip.hipRuntimeGetVersion(&ver) != 0) return error.NoDevice;'
check_negative "HIP hipMemGetInfo" hip-driver-query src/new_hip.zig 2 \
  '    if (hip.hipMemGetInfo(&free, &total) != 0) return error.NoDevice;'
check_negative "RDNA isSupportedRdna4Isa" rdna-isa-probe src/new_rdna.zig 2 \
  '    if (isSupportedRdna4Isa(isa)) return true;'
check_negative "Linux /sys/class/kfd" linux-hardware-probe src/new_linux.zig 2 \
  '    const fd = std.c.opendir("/sys/class/kfd/kfd/topology/nodes");'
check_negative "Linux /sys/class/drm" linux-hardware-probe src/new_linux.zig 2 \
  '    const fd = std.c.opendir("/sys/class/drm");'
check_negative "Linux /proc/driver/nvidia" linux-hardware-probe src/new_linux.zig 2 \
  '    const txt = try readFile("/proc/driver/nvidia/version");'
check_negative "Linux /proc/cpuinfo" linux-hardware-probe src/new_linux.zig 2 \
  '    const txt = try readFile("/proc/cpuinfo");'
check_negative "Linux /proc/meminfo" linux-hardware-probe src/new_linux.zig 2 \
  '    const txt = try readFile("/proc/meminfo");'
check_negative "sysctlbyname" sysctl-probe src/new_linux.zig 2 \
  '    if (macos_ffi.sysctlbyname(name, null, &len, null, 0) != 0) return null;'
check_negative "chip RTX 3090" chip-name-rtx3090 src/new_tuning.zig 2 \
  '    if (!std.mem.eql(u8, chip, "NVIDIA GeForce RTX 3090")) return 256;'
check_negative "chip Ultra heuristic" chip-sku-heuristic src/new_nax.zig 2 \
  '    if (std.mem.indexOf(u8, nm, "Ultra") != null) return .ultra;'
check_negative "chip Max/M5 heuristic" chip-sku-heuristic src/new_nax.zig 2 \
  '    if (std.mem.indexOf(u8, nm, "M5") != null) return true;'
check_negative "defaultHostEndpoint" default-host-endpoint packages/quickpack/src/manifest.zig 2 \
  '    return allocator.dupe(u8, defaultHostEndpoint());'
check_negative "metal else cpu" default-host-endpoint packages/quickpack/src/manifest.zig 2 \
  '    return if (builtin.os.tag == .macos) "metal" else "cpu";'

# Appendix E (page-size / wrap / alloc / mmap / join-key) negatives.
check_negative "page std.heap.pageSize" page-size-query src/pages.zig 2 \
  'const p = std.heap.pageSize();'
check_negative "page sysconf _SC_PAGESIZE" page-size-query src/pages.c 2 \
  'long p = sysconf(_SC_PAGESIZE);'
check_negative "page sysconf _SC_PAGE_SIZE" page-size-query src/pages.c 2 \
  'long p = sysconf(_SC_PAGE_SIZE);'
check_negative "page getpagesize" page-size-query src/pages.c 2 \
  'int p = getpagesize();'
check_negative "page vm_page_size" page-size-query src/pages.c 2 \
  'unsigned long p = (unsigned long)vm_page_size;'
check_negative "page_size_min bare" page-size-min-outside-align src/pages.zig 2 \
  'const p = std.heap.page_size_min;'
check_negative "page_size_min other call" page-size-min-outside-align src/pages.zig 2 \
  'const p = roundUp(std.heap.page_size_min);'
check_negative "page_size_min mixed line" page-size-min-outside-align src/pages.zig 2 \
  'const p = align(u8, x, std.heap.page_size_min) + @sizeOf(std.heap.page_size_min);'
check_negative "APPLE_PAGE_SIZE use" apple-page-size src/pages.zig 2 \
  'const p = types.APPLE_PAGE_SIZE;'
check_negative "bufferWrapHostNoCopy wrong fn" wrap-host-nocopy-call src/buffer.zig 2 \
  'fn other(dev: Device, ptr: *anyopaque, len: usize) void { _ = dev.vt.bufferWrapHostNoCopy(dev.raw, ptr, len); }'
check_negative "bufferWrapHostNoCopy other file" wrap-host-nocopy-call src/pages.zig 2 \
  'fn wrapIt(dev: Device, ptr: *anyopaque, len: usize) void { _ = dev.vt.bufferWrapHostNoCopy(dev.raw, ptr, len); }'
check_negative "bufferAlloc wrong fn" buffer-alloc-call src/buffer.zig 2 \
  'fn other(dev: Device, len: usize) void { _ = dev.vt.bufferAlloc(dev.raw, len, .unified_shared); }'
check_negative "bufferAlloc other file" buffer-alloc-call src/pages.zig 2 \
  'fn helper(dev: Device, len: usize) void { _ = dev.vt.bufferAlloc(dev.raw, len, .unified_shared); }'
check_negative "posix.mmap wrong weights fn" mmap-call src/weights.zig 2 \
  'fn loader(fd: fd_t) void { _ = std.posix.mmap(null, 8, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0); }'
check_negative "posix.mmap other file" mmap-call src/pages.zig 2 \
  'fn mapIt(fd: fd_t) void { _ = std.posix.mmap(null, 8, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0); }'
check_negative "posix.mmap wrong gguf fn" mmap-call packages/quickformats/src/containers/gguf.zig 2 \
  'pub fn load(allocator: Allocator, path: []const u8) void { _ = std.posix.mmap(null, 8, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0); }'
check_negative "join key metal" join-key-format src/join.zig 2 \
  'const k = try std.fmt.allocPrint(allocator, "metal:0x{x}", .{id});'
check_negative "join key pci" join-key-format src/join.zig 2 \
  'const k = try std.fmt.allocPrint(allocator, "pci:{x:0>4}:{x:0>2}:{x:0>2}.0", .{a, b, c});'
check_negative "join key ordinal" join-key-format src/join.zig 2 \
  'const k = try std.fmt.allocPrint(allocator, "ordinal:{d}", .{ord});'
check_negative "join key drm_render" join-key-format src/join.zig 2 \
  'const k = try std.fmt.allocPrint(allocator, "drm_render:{d}", .{minor});'

make_appendix_e_tree() {
  local root=$1
  rm -rf "$root"
  mkdir -p "$root/src/backend" "$root/src/mlx_compat" \
    "$root/packages/quickdevice/src" "$root/packages/quickformats/src/containers"
  cat > "$root/packages/quickdevice/src/probe.zig" <<'EOF'
pub fn page() void {
    _ = std.heap.pageSize();
    _ = std.posix.sysconf(std.posix._SC_PAGESIZE);
    _ = std.posix.getpagesize();
    _ = "metal:0x{x}";
    _ = "pci:{x}";
    _ = "ordinal:{d}";
    _ = "drm_render:{d}";
}
EOF
  cat > "$root/src/types.zig" <<'EOF'
pub const APPLE_PAGE_SIZE: usize = 16384;
EOF
  cat > "$root/src/buffer.zig" <<'EOF'
pub const Buffer = struct {
    pub fn allocDomain(dev: Device, length: usize) Error!Buffer {
        const rb = try dev.vt.bufferAlloc(dev.raw, length, .unified_shared);
        return rb;
    }
    pub fn allocCovered(dev: Device, length: usize) Error!Buffer {
        const rb = try dev.vt.bufferAlloc(dev.raw, length, .unified_shared);
        return rb;
    }
};

pub fn wrapHostRange(dev: Device, ptr: *anyopaque, len: usize) Error!*anyopaque {
    return dev.vt.bufferWrapHostNoCopy(dev.raw, ptr, len);
}

pub fn computePageBounds(ptr_addr: usize, nbytes: usize) PageBounds {
    const base = types.alignDown(ptr_addr, types.APPLE_PAGE_SIZE);
    const end = types.alignUp(ptr_addr + nbytes, types.APPLE_PAGE_SIZE);
    return end - base;
}
EOF
  cat > "$root/src/mlx_compat/mlx.zig" <<'EOF'
pub fn mlx_array_new_data_managed_payload(dp: *anyopaque) mlx_array {
    const raw = ctx.dev.vt.bufferWrapHostNoCopy(ctx.dev.raw, dp, 16) catch return .{ .ctx = null };
    return .{ .ctx = raw };
}
EOF
  cat > "$root/src/backend/metal.zig" <<'EOF'
fn bufferAlloc(dev: *anyopaque, len: usize, domain: MemoryDomain) Error!RawBuffer {
    return dev;
}
fn bufferWrapHostNoCopy(dev: *anyopaque, ptr: *anyopaque, len: usize) Error!*anyopaque {
    return ptr;
}
EOF
  cat > "$root/src/backend/registry.zig" <<'EOF'
fn makeDynamicVTable() VTable {
    const Impl = struct {
        fn bufferAlloc(dev: *anyopaque, len: usize, domain: MemoryDomain) Error!RawBuffer {
            return dev;
        }
        fn bufferWrapHostNoCopy(dev: *anyopaque, ptr: *anyopaque, len: usize) Error!*anyopaque {
            return ptr;
        }
    };
    return .{ .bufferAlloc = Impl.bufferAlloc, .bufferWrapHostNoCopy = Impl.bufferWrapHostNoCopy };
}

pub fn exportZigVTable(vt: *const VTable) QsBackendVTable {
    const Wrap = struct {
        fn bufAlloc(d: *anyopaque, len: usize) c_int {
            const rb = vt.bufferAlloc(d, len, md) catch return -1;
            return 0;
        }
        fn bufWrap(d: *anyopaque, ptr: *anyopaque, len: usize) c_int {
            out_b.* = vt.bufferWrapHostNoCopy(d, ptr, len) catch return -1;
            return 0;
        }
    };
    return .{};
}
EOF
  cat > "$root/src/weights.zig" <<'EOF'
pub const SafetensorsFile = struct {
    pub fn openIfExists(allocator: Allocator, path: []const u8) Error!?SafetensorsFile {
        const mapped = std.posix.mmap(null, 8, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0) catch return Error.BufferWrapFailed;
        return mapped;
    }
};

pub fn mmapAndParseOpenedFd(allocator: Allocator, fd: fd_t, file_len: u64) Error!SafetensorsFile {
    const mapped = std.posix.mmap(null, 8, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0) catch return Error.BufferWrapFailed;
    return mapped;
}

pub fn alignUses(allocator: Allocator) void {
    var raw: [512]u8 align(std.heap.page_size_min) = @splat(0);
    const buf = allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 16);
    // std.heap.pageSize() in a comment and "metal:0x{x}" in a comment are ignored.
}
EOF
  cat > "$root/packages/quickformats/src/containers/gguf.zig" <<'EOF'
pub const GgufFile = struct {
    pub fn open(allocator: Allocator, path: []const u8) GgufError!GgufFile {
        const mapped = std.posix.mmap(null, 24, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0) catch return error.MmapFailed;
        return mapped;
    }
};
EOF
}

cat > "$work/appendix-e-allowlist.tsv" <<'EOF'
TEMP_HOLD_SLICE_C	P08	src/buffer.zig	apple-page-size	types\.align(?:Down|Up)\(.*types\.APPLE_PAGE_SIZE\)	Slice C P08: legacy computePageBounds
TEMP_HOLD_SLICE_C	P41	src/mlx_compat/mlx.zig	wrap-host-nocopy-call	ctx\.dev\.vt\.bufferWrapHostNoCopy\(	Slice C P41: mlx_array_new_data_managed_payload
EOF
make_appendix_e_tree "$fixture"
expect_ok "Appendix E named exceptions" "$guard" --root "$fixture" --allowlist "$work/appendix-e-allowlist.tsv"

make_appendix_e_tree "$fixture"
printf 'TEMP_HOLD_SLICE_C\tP08\tsrc/weights.zig\tapple-page-size\tAPPLE_PAGE_SIZE\twrong file\n' > "$work/bad-allowlist.tsv"
expect_fail "SLICE_C file bound" "TEMP_HOLD_SLICE_C accepts only" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"
printf 'TEMP_HOLD_SLICE_C\tP08\tsrc/buffer.zig\tapple-page-size,buffer-alloc-call\tAPPLE_PAGE_SIZE\twrong rule\n' > "$work/bad-allowlist.tsv"
expect_fail "SLICE_C rule bound" "TEMP_HOLD_SLICE_C accepts only" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"
printf 'TEMP_HOLD_SLICE_C\tP01\tsrc/buffer.zig\tapple-page-size\tAPPLE_PAGE_SIZE\twrong id\n' > "$work/bad-allowlist.tsv"
expect_fail "SLICE_C id bound" "TEMP_HOLD_SLICE_C accepts only" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"
printf 'TEMP_HOLD_OTHER\tP08\tsrc/buffer.zig\tapple-page-size\tAPPLE_PAGE_SIZE\tunknown section\n' > "$work/bad-allowlist.tsv"
expect_fail "unknown section" "unknown section" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"

make_fixture "$fixture"
printf 'void* a(void) { return MTLCreateSystemDefaultDevice(); }\nint b(void* d) { return [d supportsFamily:MTLGPUFamilyApple9]; }\n' \
  > "$fixture/src/clean.c"
expect_fail "unlisted beside allowlisted" "metal-capability" "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"

make_fixture "$fixture"
cat > "$work/fixture-allowlist.tsv" <<'EOF'
OPEN	D02	src/clean.c	metal-device-handle	MTLCreateSystemDefaultDevice	#296 D02: create and use the Metal device handle
OPEN	D61	src/clean.c	pipeline-launch-limit	does_not_exist_anywhere	#296 D61: stale entry used by the test
EOF
expect_ok "stale allowlist default warns" "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"
expect_fail "stale allowlist strict fails" "STALE allowlist entry OPEN:D61" \
  "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv" --strict-allowlist

make_fixture "$fixture"
printf 'OPEN\tD04\tsrc/clean.c\tmetal-device-handle\tMTLCreateSystemDefaultDevice\tnot an OPEN id\n' > "$work/bad-allowlist.tsv"
expect_fail "OPEN bounds" "OPEN allowlist accepts only the 7 audited sites" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"
printf 'TEMP_HOLD_Q2B\tD40\tsrc/clean.c\tmetal-device-handle\tMTLCreateSystemDefaultDevice\tTEMP only in mlx.zig\n' > "$work/bad-allowlist.tsv"
expect_fail "TEMP file bound" "TEMP_HOLD_Q2B accepts only" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"
printf 'OPEN\tD02\tsrc/clean.c\tno-such-rule\tMTLCreateSystemDefaultDevice\tbad rule\n' > "$work/bad-allowlist.tsv"
expect_fail "unknown rule" "unknown rule" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"
printf 'OPEN\tD02\tsrc/clean.c\tmetal-device-handle\tMTLCreateSystemDefaultDevice\n' > "$work/bad-allowlist.tsv"
expect_fail "bad column count" "expected 6 TSV columns" \
  "$guard" --root "$fixture" --allowlist "$work/bad-allowlist.tsv"

make_fixture "$fixture"
printf 'void* a(void) { id<MTLDevice> d = MTLCreateSystemDefaultDevice(); return (void*)d; }\nint b(void* d) { return [d supportsFamily:MTLGPUFamilyApple9] + (int)(long)MTLCreateSystemDefaultDevice(); }\n' \
  > "$fixture/src/clean.c"
expect_fail "rule scoping" "metal-capability" "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"

make_fixture "$fixture"
cat > "$fixture/src/notes.zig" <<'EOF'
// supportsFamily maxBufferLength cuDeviceGetAttribute /sys/class/kfd (comment only)
// sysctlbyname("hw.memsize", 0, 0, 0, 0) in line comment
pub fn ok() void {}
EOF
cat > "$fixture/src/notes.c" <<'EOF'
/* d.maxBufferLength and d.hasUnifiedMemory in a block comment */
// "NVIDIA GeForce RTX 3090"
int ok(void) { return 0; }
EOF
expect_ok "comments ignored" "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"

make_fixture "$fixture"
cat > "$fixture/src/unit.zig" <<'EOF'
pub fn ok() bool {
    return true;
}

test "device class heuristic" {
    const nm = "Apple M5 Ultra";
    if (std.mem.indexOf(u8, nm, "Ultra") != null) {
        try std.testing.expect(true);
    }
}

test {
    _ = "NVIDIA GeForce RTX 3090";
}

test
    \\ multiline test name
{
    _ = "supportsFamily";
}
EOF
expect_ok "zig test blocks ignored" "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"

cat >> "$fixture/src/unit.zig" <<'EOF'

pub fn realQuery(nm: []const u8) bool {
    return std.mem.indexOf(u8, nm, "Pro") != null;
}
EOF
expect_fail "real query after test block" "chip-sku-heuristic" \
  "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv"

make_fixture "$fixture"
printf 'int probe(void* d) { return [d supportsFamily:MTLGPUFamilyApple9]; }\n' > "$fixture/src/new_metal.m"
run_guard "$guard" --root "$fixture" --allowlist "$work/fixture-allowlist.tsv" --report
if [[ $rc -ne 0 ]]; then
  echo "FAIL [report mode]: expected exit 0, got $rc" >&2
  cat "$work/out.log" >&2
  exit 1
fi
grep -Fq "HIT src/new_metal.m:1 rule=metal-capability allowlist=UNLISTED" "$work/out.log" || {
  echo "FAIL [report mode]: missing hit line" >&2
  cat "$work/out.log" >&2
  exit 1
}
pass=$((pass + 1))

run_guard "$guard" --root "$repo" --allowlist "$allowlist" --report
if [[ $rc -ne 0 ]]; then
  echo "FAIL [repo report]: expected exit 0, got $rc" >&2
  cat "$work/out.log" >&2
  exit 1
fi
grep -Fq "SUMMARY hits=" "$work/out.log" || {
  echo "FAIL [repo report]: missing SUMMARY" >&2
  cat "$work/out.log" >&2
  exit 1
}
pass=$((pass + 1))

site_map="$repo/scripts/device-query-site-map.tsv"
ids=$(awk -F'\t' '!/^#/ && NF {print $1}' "$site_map" | sort -u)
expected_ids=$(
  for n in $(seq 1 67); do
    [[ $n -eq 32 ]] && continue
    printf 'D%02d\n' "$n"
  done
  printf 'P01\nP02\nP03\nP04\nP05\nQ01\nL01\n'
)
if [[ "$ids" != "$(printf '%s\n' "$expected_ids" | sort -u)" ]]; then
  echo "FAIL [site map]: audit ids do not cover the 73 #296 sites" >&2
  diff <(printf '%s\n' "$expected_ids" | sort -u) <(printf '%s\n' "$ids") >&2 || true
  exit 1
fi
allow_ids=$(awk -F'\t' '!/^#/ && NF {print $2}' "$allowlist" | sort -u | tr '\n' ' ')
for required in D02 D12 D26 D35 D36 D60 D61 D40 D41 D42 D43 D44 D45 D46 D47 D48; do
  if [[ " $allow_ids " != *" $required "* ]]; then
    echo "FAIL [allowlist]: missing required site $required" >&2
    exit 1
  fi
done
pass=$((pass + 1))

run_guard "$guard" --root "$repo" --allowlist "$allowlist" --report
report_rc=$rc
report_unlisted=$(awk -F' ' '/^SUMMARY / { for (i = 1; i <= NF; i++) if ($i ~ /^unlisted=/) { sub(/^unlisted=/, "", $i); print $i } }' "$work/out.log")
if [[ $report_rc -ne 0 || -z $report_unlisted ]]; then
  echo "FAIL [repo default]: report mode did not produce SUMMARY unlisted count" >&2
  cat "$work/out.log" >&2
  exit 1
fi
run_guard "$guard" --root "$repo" --allowlist "$allowlist"
if [[ $report_unlisted -gt 0 ]]; then
  if [[ $rc -eq 0 ]]; then
    echo "FAIL [repo default]: expected non-zero while $report_unlisted unlisted sites exist" >&2
    exit 1
  fi
  grep -Fq "ERROR forbidden device query [" "$work/out.log" || {
    echo "FAIL [repo default]: missing ERROR line" >&2
    cat "$work/out.log" >&2
    exit 1
  }
else
  if [[ $rc -ne 0 ]]; then
    echo "FAIL [repo default]: expected exit 0 with no unlisted sites" >&2
    cat "$work/out.log" >&2
    exit 1
  fi
  grep -Fq "check-device-queries: OK" "$work/out.log" || {
    echo "FAIL [repo default]: missing OK line" >&2
    cat "$work/out.log" >&2
    exit 1
  }
fi
pass=$((pass + 1))

echo "PASS test-device-queries-guard: $pass checks"

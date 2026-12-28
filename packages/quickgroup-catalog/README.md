# `quickgroup-catalog`

Single-owner precompiled Metal kernel unit table (`metal_units`), AOT pipeline compilation & miss telemetry (`precompiled_catalog`), and zero-core-dependency device AOT registration hook (`aot_hook`).

## Modules

- `quickgroup_catalog`: exports `metal_units`, `precompiled_catalog`, and `aot_hook`.
- `metal_units`: direct comptime table of static and generated Metal shader units.

## Test

```sh
zig build quickgroup-catalog-test
```

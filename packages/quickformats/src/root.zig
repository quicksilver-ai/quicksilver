//! `quickformats` — Weight-format transforms and containers for the Quicksilver ecosystem.
//!
//! Modules:
//! - `registry`: The 27 LLM quantization formats, families, block geometry and bit-rates
//! - `transforms/hadamard`: Exact orthonormal Fast Walsh-Hadamard Transform (`fwht`, `fwht256`)
//! - `containers/gguf`: Zero-copy `mmap` GGUF v2/v3 reader and aligned GGUF v3 binary writer

pub const registry = @import("registry.zig");
pub const hadamard = @import("transforms/hadamard.zig");
pub const gguf = @import("containers/gguf.zig");

pub const QuantFamily = registry.QuantFamily;
pub const QuantFormat = registry.QuantFormat;

pub const fwht = hadamard.fwht;
pub const fwht256 = hadamard.fwht256;

pub const GGUF_MAGIC = gguf.GGUF_MAGIC;
pub const GGUF_VERSION_MIN = gguf.GGUF_VERSION_MIN;
pub const GGUF_VERSION_MAX = gguf.GGUF_VERSION_MAX;
pub const GGUF_DEFAULT_ALIGNMENT = gguf.GGUF_DEFAULT_ALIGNMENT;
pub const MAX_GGUF_DIMS = gguf.MAX_GGUF_DIMS;
pub const HEADER_BYTES = gguf.HEADER_BYTES;
pub const GgufError = gguf.GgufError;
pub const GgufType = gguf.GgufType;
pub const GgmlType = gguf.GgmlType;
pub const ArrayInfo = gguf.ArrayInfo;
pub const MetadataValue = gguf.MetadataValue;
pub const TensorInfo = gguf.TensorInfo;
pub const GgufFile = gguf.GgufFile;
pub const MetadataEntryValue = gguf.MetadataEntryValue;
pub const MetadataEntry = gguf.MetadataEntry;
pub const TensorSpec = gguf.TensorSpec;
pub const GgufWriter = gguf.GgufWriter;
pub const tensorByteLen = gguf.tensorByteLen;

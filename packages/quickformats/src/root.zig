//! `quickformats` — Weight-format registry, transforms, containers, CPU reference codecs,
//! and format decoders for the Quicksilver ecosystem.
//!
//! Modules:
//! - `registry`: LLM quantization formats, families, block geometry, and bit-rates
//! - `transforms/hadamard`: Exact orthonormal Fast Walsh-Hadamard Transform (`fwht`, `fwht256`)
//! - `containers/gguf`: Zero-copy `mmap` GGUF v2/v3 reader and aligned GGUF v3 binary writer
//! - `containers/safetensors_meta`: Safetensors v1 header, dtype-tag and `__metadata__` parser
//! - `containers/config_json`: `config.json` quantization-block parser (MLX, FP8, GPTQ, AWQ,
//!   compressed-tensors, bitsandbytes, HINT)
//! - `containers/manifest`: per-tensor override manifests and `ple_ngram_table.json`
//! - `containers/tiktoken`: `tiktoken.model` as the text of a `tokenizer.json`
//! - `containers/tokenizer_json`: the text of each token of a `tokenizer.json`, by id
//! - `codecs`: Canonical scalar BF16/FP8/FP6/FP4 helpers, all 28 CPU reference block/row codecs, and scalar grids
//! - `decode_cpu`: Borrowed weight row decoder to BF16 and symmetric grouped INT8
//! - `descriptor`: Single-owner `WeightDescriptor`, `ExpertCollectionDescriptor`, `Encoding`, `StorageRefs`, `Diagnostic`
//! - `detect`: Per-tensor mixed-format detection for GGUF and single/sharded Safetensors
//! - `collections`: Explicit-spec MoE expert-collection grouping and intra-collection uniformity validation

pub const registry = @import("registry.zig");
pub const hadamard = @import("transforms/hadamard.zig");
pub const gguf = @import("containers/gguf.zig");
pub const safetensors_meta = @import("containers/safetensors_meta.zig");
pub const config_json = @import("containers/config_json.zig");
pub const manifest = @import("containers/manifest.zig");
pub const tiktoken = @import("containers/tiktoken.zig");
pub const tokenizer_json = @import("containers/tokenizer_json.zig");
pub const codecs = @import("codecs/root.zig");
pub const decode_cpu = @import("decode_cpu.zig");
pub const descriptor = @import("descriptor.zig");
pub const layout = @import("layout.zig");
pub const detect = @import("detect.zig");
pub const collections = @import("collections.zig");
pub const grid = codecs.grid;

pub const containers = struct {
    pub const gguf = @import("containers/gguf.zig");
    pub const safetensors_meta = @import("containers/safetensors_meta.zig");
    pub const config_json = @import("containers/config_json.zig");
    pub const manifest = @import("containers/manifest.zig");
    pub const tiktoken = @import("containers/tiktoken.zig");
    pub const tokenizer_json = @import("containers/tokenizer_json.zig");
};

pub const DTypeTag = safetensors_meta.DTypeTag;
pub const SafetensorsHeader = safetensors_meta.Header;
pub const TensorHeader = safetensors_meta.TensorHeader;
pub const parseHeader = safetensors_meta.parseHeader;
pub const parseHeaderJson = safetensors_meta.parseHeaderJson;

pub const QuantFamily = registry.QuantFamily;
pub const QuantFormat = registry.QuantFormat;

pub const fwht = hadamard.fwht;
pub const fwht256 = hadamard.fwht256;

pub const GGUF_MAGIC = gguf.GGUF_MAGIC;
pub const GGUF_VERSION_MIN = gguf.GGUF_VERSION_MIN;
pub const GGUF_VERSION_MAX = gguf.GGUF_VERSION_MAX;
pub const GGUF_DEFAULT_ALIGNMENT = gguf.GGUF_DEFAULT_ALIGNMENT;
pub const MAX_GGUF_DIMS = gguf.MAX_GGUF_DIMS;
pub const MAX_GGUF_BUFFER_DIMS = gguf.MAX_GGUF_BUFFER_DIMS;
pub const HEADER_BYTES = gguf.HEADER_BYTES;
pub const GgufError = gguf.GgufError;
pub const GgufType = gguf.GgufType;
pub const GgmlType = gguf.GgmlType;
pub const MetadataDiag = gguf.MetadataDiag;
pub const ArrayInfo = gguf.ArrayInfo;
pub const StringArrayIterator = gguf.StringArrayIterator;
pub const FixedArrayIterator = gguf.FixedArrayIterator;
pub const U64ArrayIterator = gguf.U64ArrayIterator;
pub const I64ArrayIterator = gguf.I64ArrayIterator;
pub const U32ArrayIterator = gguf.U32ArrayIterator;
pub const I32ArrayIterator = gguf.I32ArrayIterator;
pub const BoolArrayIterator = gguf.BoolArrayIterator;
pub const F32ArrayIterator = gguf.F32ArrayIterator;
pub const ParseOptions = gguf.ParseOptions;
pub const MetadataValue = gguf.MetadataValue;
pub const TensorInfo = gguf.TensorInfo;
pub const GgufFile = gguf.GgufFile;
pub const MetadataEntryValue = gguf.MetadataEntryValue;
pub const MetadataEntry = gguf.MetadataEntry;
pub const TensorSpec = gguf.TensorSpec;
pub const GgufWriter = gguf.GgufWriter;
pub const tensorByteLen = gguf.tensorByteLen;

pub const f32ToF16Bits = codecs.float_fp8.f32ToF16Bits;
pub const bitsToF16 = codecs.float_fp8.bitsToF16;
pub const f32ToBf16 = codecs.float_fp8.f32ToBf16;
pub const bf16ToF32 = codecs.float_fp8.bf16ToF32;
pub const FloatDType = codecs.float_fp8.FloatDType;
pub const decodeFloatBytesToF32 = codecs.float_fp8.decodeFloatBytesToF32;

pub const encodeFp8E4M3 = codecs.float_fp8.encodeFp8E4M3;
pub const decodeFp8E4M3 = codecs.float_fp8.decodeFp8E4M3;
pub const encodeFp8E5M2 = codecs.float_fp8.encodeFp8E5M2;
pub const decodeFp8E5M2 = codecs.float_fp8.decodeFp8E5M2;
pub const encodeFp6E3M2 = codecs.float_fp8.encodeFp6E3M2;
pub const decodeFp6E3M2 = codecs.float_fp8.decodeFp6E3M2;
pub const E2M1_LUT = codecs.ocp_mx.E2M1_LUT;
pub const encodeE2M1 = codecs.ocp_mx.encodeE2M1;
pub const NF4_LUT = codecs.nf4.NF4_LUT;
pub const KVALUES_IQ4NL = codecs.gguf_codecs.KVALUES_IQ4NL;
pub const encodeIq4Nl = codecs.gguf_codecs.encodeIq4Nl;

pub const Fp8Block128 = codecs.float_fp8.Fp8Block128;
pub const Mxfp8Block = codecs.ocp_mx.Mxfp8Block;
pub const Mxfp6Block = codecs.ocp_mx.Mxfp6Block;
pub const Mxfp4Block = codecs.ocp_mx.Mxfp4Block;
pub const Nvfp4Block = codecs.ocp_mx.Nvfp4Block;
pub const Hint8Block = codecs.hint.Hint8Block;
pub const Hint4lBlock = codecs.hint.Hint4lBlock;
pub const Hint4mBlock = codecs.hint.Hint4mBlock;
pub const AffineQ4Block = codecs.mlx_affine.AffineQ4Block;
pub const PackedQ4G64Matrix = codecs.mlx_affine.PackedQ4G64Matrix;
pub const GgufQ8_0Block = codecs.gguf_codecs.GgufQ8_0Block;
pub const Q8_1F32Block = codecs.gguf_codecs.Q8_1F32Block;
pub const GgufQ4_0Block = codecs.gguf_codecs.GgufQ4_0Block;
pub const GgufQ4KBlock = codecs.gguf_codecs.GgufQ4KBlock;
pub const GgufQ5KBlock = codecs.gguf_codecs.GgufQ5KBlock;
pub const GgufQ6KBlock = codecs.gguf_codecs.GgufQ6KBlock;
pub const GgufQ3KBlock = codecs.gguf_codecs.GgufQ3KBlock;
pub const GgufQ2KBlock = codecs.gguf_codecs.GgufQ2KBlock;
pub const GgufIq4XsBlock = codecs.gguf_codecs.GgufIq4XsBlock;
pub const AwqInt4G128Block = codecs.awq_gptq.AwqInt4G128Block;
pub const Nf4Block = codecs.nf4.Nf4Block;
pub const BitNetI2SBlock = codecs.bitnet.BitNetI2SBlock;

pub const quantizeFp8E4M3Block = codecs.float_fp8.quantizeFp8E4M3Block;
pub const dequantizeFp8E4M3Block = codecs.float_fp8.dequantizeFp8E4M3Block;
pub const quantizeFp8E5M2Block = codecs.float_fp8.quantizeFp8E5M2Block;
pub const dequantizeFp8E5M2Block = codecs.float_fp8.dequantizeFp8E5M2Block;
pub const quantizeAffineQ4G64 = codecs.mlx_affine.quantizeAffineQ4G64;
pub const dequantizeAffineQ4G64 = codecs.mlx_affine.dequantizeAffineQ4G64;
pub const quantizeAffineBits = codecs.mlx_affine.quantizeAffineBits;
pub const dequantizeAffineBits = codecs.mlx_affine.dequantizeAffineBits;
pub const packBf16MatrixQ4G64 = codecs.mlx_affine.packBf16MatrixQ4G64;
pub const quantizeHint8H256 = codecs.hint.quantizeHint8H256;
pub const dequantizeHint8H256 = codecs.hint.dequantizeHint8H256;
pub const quantizeHint4lG16H256 = codecs.hint.quantizeHint4lG16H256;
pub const dequantizeHint4lG16H256 = codecs.hint.dequantizeHint4lG16H256;
pub const quantizeHint4mG32H256 = codecs.hint.quantizeHint4mG32H256;
pub const dequantizeHint4mG32H256 = codecs.hint.dequantizeHint4mG32H256;
pub const quantizeMxfp8 = codecs.ocp_mx.quantizeMxfp8;
pub const dequantizeMxfp8 = codecs.ocp_mx.dequantizeMxfp8;
pub const quantizeMxfp6 = codecs.ocp_mx.quantizeMxfp6;
pub const dequantizeMxfp6 = codecs.ocp_mx.dequantizeMxfp6;
pub const quantizeMxfp4 = codecs.ocp_mx.quantizeMxfp4;
pub const dequantizeMxfp4 = codecs.ocp_mx.dequantizeMxfp4;
pub const quantizeNvfp4 = codecs.ocp_mx.quantizeNvfp4;
pub const dequantizeNvfp4 = codecs.ocp_mx.dequantizeNvfp4;
pub const quantizeGgufQ8_0 = codecs.gguf_codecs.quantizeGgufQ8_0;
pub const dequantizeGgufQ8_0 = codecs.gguf_codecs.dequantizeGgufQ8_0;
pub const quantizeQ8_1F32 = codecs.gguf_codecs.quantizeQ8_1F32;
pub const dequantizeQ8_1F32 = codecs.gguf_codecs.dequantizeQ8_1F32;
pub const quantizeGgufQ4_0 = codecs.gguf_codecs.quantizeGgufQ4_0;
pub const dequantizeGgufQ4_0 = codecs.gguf_codecs.dequantizeGgufQ4_0;
pub const quantizeGgufQ4K = codecs.gguf_codecs.quantizeGgufQ4K;
pub const dequantizeGgufQ4K = codecs.gguf_codecs.dequantizeGgufQ4K;
pub const quantizeGgufQ5K = codecs.gguf_codecs.quantizeGgufQ5K;
pub const dequantizeGgufQ5K = codecs.gguf_codecs.dequantizeGgufQ5K;
pub const quantizeGgufQ6K = codecs.gguf_codecs.quantizeGgufQ6K;
pub const dequantizeGgufQ6K = codecs.gguf_codecs.dequantizeGgufQ6K;
pub const quantizeGgufQ3K = codecs.gguf_codecs.quantizeGgufQ3K;
pub const dequantizeGgufQ3K = codecs.gguf_codecs.dequantizeGgufQ3K;
pub const quantizeGgufQ2K = codecs.gguf_codecs.quantizeGgufQ2K;
pub const dequantizeGgufQ2K = codecs.gguf_codecs.dequantizeGgufQ2K;
pub const quantizeGgufIq4Xs = codecs.gguf_codecs.quantizeGgufIq4Xs;
pub const dequantizeGgufIq4Xs = codecs.gguf_codecs.dequantizeGgufIq4Xs;
pub const quantizeAwqInt4G128 = codecs.awq_gptq.quantizeAwqInt4G128;
pub const dequantizeAwqInt4G128 = codecs.awq_gptq.dequantizeAwqInt4G128;
pub const quantizeNf4G64 = codecs.nf4.quantizeNf4G64;
pub const dequantizeNf4G64 = codecs.nf4.dequantizeNf4G64;
pub const quantizeBitNetI2S = codecs.bitnet.quantizeBitNetI2S;
pub const dequantizeBitNetI2S = codecs.bitnet.dequantizeBitNetI2S;

pub const serializedBytes = codecs.row_codec.serializedBytes;
pub const quantizeRow = codecs.row_codec.quantizeRow;
pub const dequantizeRow = codecs.row_codec.dequantizeRow;
pub const repackRowWithScratch = codecs.row_codec.repackRowWithScratch;
pub const WeightPlan = decode_cpu.WeightPlan;

pub const Diagnostic = descriptor.Diagnostic;
pub const FormatSpec = descriptor.FormatSpec;
pub const StorageDType = descriptor.StorageDType;
pub const ScaleLayout = descriptor.ScaleLayout;
pub const AuxRole = descriptor.AuxRole;
pub const TensorSliceRef = descriptor.TensorSliceRef;
pub const StorageRefs = descriptor.StorageRefs;
pub const Encoding = descriptor.Encoding;
pub const WeightDescriptor = descriptor.WeightDescriptor;
pub const ExpertCollectionStorage = descriptor.ExpertCollectionStorage;
pub const ExpertCollectionDescriptor = descriptor.ExpertCollectionDescriptor;

pub const DetectResult = detect.DetectResult;
pub const detectGguf = detect.detectGguf;
pub const detectSafetensors = detect.detectSafetensors;
pub const detectSafetensorsSingle = detect.detectSafetensorsSingle;

pub const PerExpertMember = collections.PerExpertMember;
pub const StackedSpec = collections.StackedSpec;
pub const PerExpertSpec = collections.PerExpertSpec;
pub const CollectionSpec = collections.CollectionSpec;
pub const GroupCollectionsResult = collections.GroupCollectionsResult;
pub const groupExpertCollections = collections.groupExpertCollections;

test {
    _ = registry;
    _ = hadamard;
    _ = gguf;
    _ = safetensors_meta;
    _ = config_json;
    _ = manifest;
    _ = tiktoken;
    _ = tokenizer_json;
    _ = codecs;
    _ = decode_cpu;
    _ = descriptor;
    _ = layout;
    _ = detect;
    _ = collections;
}

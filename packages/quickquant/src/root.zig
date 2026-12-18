//! `quickquant` — Standalone LLM Quantization, Calibration, Binary I/O & Evaluation Suite
//! for the Quicksilver Ecosystem (`quicksilver-ai/quicksilver`).
//!
//! Format-specific codecs, transforms, containers, and row decoders live in `quickformats`
//! and are re-exported here for convenience.
//!
//! Modules:
//! - `formats` / `hadamard` / `gguf` (re-exported from `quickformats`)
//! - `safetensors_writer`: Deterministic Safetensors v1 streaming writer
//! - `calibrate`: Running activation statistics & damped Hessian `H = X^T X` Cholesky inverse
//! - `gptq`: Block-wise Optimal Brain Quantization (GPTQ) with `act_order` & HINT WHT support
//! - `awq`: Activation-Aware Weight Quantization (AWQ) scale grid search & SmoothQuant migration
//! - `metrics`: Exact `KLD(P || Q)`, symmetric `JSD`, top-1/top-5 agreement, `Perplexity`, and `ErrorMetrics`
//! - `recipes`: 9 built-in production mixed-precision recipes + glob matcher + JSON plan export
//! - `bit_alloc`: Sensitivity-driven per-layer marginal-utility bit-budget allocator
//! - `converter`: End-to-end Safetensors/GGUF model inspector, planner & converter

const qf = @import("quickformats");
pub const hadamard = qf.hadamard;
pub const formats = qf;
pub const gguf = qf.gguf;
pub const safetensors_writer = @import("safetensors_writer.zig");
pub const calibrate = @import("calibrate.zig");
pub const gptq = @import("gptq.zig");
pub const awq = @import("awq.zig");
pub const metrics = @import("metrics.zig");
pub const recipes = @import("recipes.zig");
pub const bit_alloc = @import("bit_alloc.zig");
pub const converter = @import("converter.zig");

pub const QuantFamily = qf.QuantFamily;
pub const QuantFormat = qf.QuantFormat;
pub const ErrorMetrics = metrics.ErrorMetrics;
pub const RepackResult = metrics.RepackResult;

pub const Fp8Block128 = qf.Fp8Block128;
pub const Mxfp8Block = qf.Mxfp8Block;
pub const Mxfp6Block = qf.Mxfp6Block;
pub const Mxfp4Block = qf.Mxfp4Block;
pub const Nvfp4Block = qf.Nvfp4Block;
pub const Hint8Block = qf.Hint8Block;
pub const Hint4lBlock = qf.Hint4lBlock;
pub const Hint4mBlock = qf.Hint4mBlock;
pub const AffineQ4Block = qf.AffineQ4Block;
pub const GgufQ8_0Block = qf.GgufQ8_0Block;
pub const GgufQ4_0Block = qf.GgufQ4_0Block;
pub const GgufQ4KBlock = qf.GgufQ4KBlock;
pub const GgufQ5KBlock = qf.GgufQ5KBlock;
pub const GgufQ6KBlock = qf.GgufQ6KBlock;
pub const GgufQ3KBlock = qf.GgufQ3KBlock;
pub const GgufQ2KBlock = qf.GgufQ2KBlock;
pub const AwqInt4G128Block = qf.AwqInt4G128Block;
pub const Nf4Block = qf.Nf4Block;
pub const BitNetI2SBlock = qf.BitNetI2SBlock;

pub const fwht = qf.fwht;
pub const fwht256 = qf.fwht256;

pub const encodeFp8E4M3 = qf.encodeFp8E4M3;
pub const decodeFp8E4M3 = qf.decodeFp8E4M3;
pub const encodeFp8E5M2 = qf.encodeFp8E5M2;
pub const decodeFp8E5M2 = qf.decodeFp8E5M2;
pub const encodeFp6E3M2 = qf.encodeFp6E3M2;
pub const decodeFp6E3M2 = qf.decodeFp6E3M2;
pub const encodeE2M1 = qf.encodeE2M1;

pub const quantizeAffineQ4G64 = qf.quantizeAffineQ4G64;
pub const dequantizeAffineQ4G64 = qf.dequantizeAffineQ4G64;
pub const quantizeHint8H256 = qf.quantizeHint8H256;
pub const dequantizeHint8H256 = qf.dequantizeHint8H256;
pub const quantizeHint4lG16H256 = qf.quantizeHint4lG16H256;
pub const dequantizeHint4lG16H256 = qf.dequantizeHint4lG16H256;
pub const quantizeHint4mG32H256 = qf.quantizeHint4mG32H256;
pub const dequantizeHint4mG32H256 = qf.dequantizeHint4mG32H256;
pub const quantizeMxfp8 = qf.quantizeMxfp8;
pub const dequantizeMxfp8 = qf.dequantizeMxfp8;
pub const quantizeMxfp6 = qf.quantizeMxfp6;
pub const dequantizeMxfp6 = qf.dequantizeMxfp6;
pub const quantizeMxfp4 = qf.quantizeMxfp4;
pub const dequantizeMxfp4 = qf.dequantizeMxfp4;
pub const quantizeNvfp4 = qf.quantizeNvfp4;
pub const dequantizeNvfp4 = qf.dequantizeNvfp4;
pub const quantizeGgufQ8_0 = qf.quantizeGgufQ8_0;
pub const dequantizeGgufQ8_0 = qf.dequantizeGgufQ8_0;
pub const quantizeGgufQ4_0 = qf.quantizeGgufQ4_0;
pub const dequantizeGgufQ4_0 = qf.dequantizeGgufQ4_0;
pub const quantizeGgufQ4K = qf.quantizeGgufQ4K;
pub const dequantizeGgufQ4K = qf.dequantizeGgufQ4K;
pub const quantizeGgufQ5K = qf.quantizeGgufQ5K;
pub const dequantizeGgufQ5K = qf.dequantizeGgufQ5K;
pub const quantizeGgufQ6K = qf.quantizeGgufQ6K;
pub const dequantizeGgufQ6K = qf.dequantizeGgufQ6K;
pub const quantizeGgufQ3K = qf.quantizeGgufQ3K;
pub const dequantizeGgufQ3K = qf.dequantizeGgufQ3K;
pub const quantizeGgufQ2K = qf.quantizeGgufQ2K;
pub const dequantizeGgufQ2K = qf.dequantizeGgufQ2K;
pub const quantizeAwqInt4G128 = qf.quantizeAwqInt4G128;
pub const dequantizeAwqInt4G128 = qf.dequantizeAwqInt4G128;
pub const quantizeNf4G64 = qf.quantizeNf4G64;
pub const dequantizeNf4G64 = qf.dequantizeNf4G64;
pub const quantizeBitNetI2S = qf.quantizeBitNetI2S;
pub const dequantizeBitNetI2S = qf.dequantizeBitNetI2S;

pub const serializedBytes = qf.serializedBytes;
pub const quantizeRow = qf.quantizeRow;
pub const dequantizeRow = qf.dequantizeRow;
pub const repackRow = metrics.repackRow;
pub const computeErrorMetrics = metrics.computeErrorMetrics;

pub const GgufFile = qf.GgufFile;
pub const GgufWriter = qf.GgufWriter;
pub const GgmlType = qf.GgmlType;
pub const SafetensorsWriter = safetensors_writer.SafetensorsWriter;

pub const ActivationStats = calibrate.ActivationStats;
pub const HessianAccumulator = calibrate.HessianAccumulator;
pub const choleskyInverse = calibrate.choleskyInverse;
pub const GptqConfig = gptq.GptqConfig;
pub const GptqResult = gptq.GptqResult;
pub const quantizeMatrixGptq = gptq.quantizeMatrixGptq;
pub const AwqConfig = awq.AwqConfig;
pub const AwqScaleResult = awq.AwqScaleResult;
pub const searchAwqScales = awq.searchAwqScales;
pub const computeSmoothQuantScales = awq.computeSmoothQuantScales;

pub const LogitEvalSummary = metrics.LogitEvalSummary;
pub const PplResult = metrics.PplResult;
pub const evalLogitKld = metrics.evalLogitKld;
pub const evalLogitKldBf16 = metrics.evalLogitKldBf16;
pub const evalPerplexity = metrics.evalPerplexity;

pub const QuantRecipe = recipes.QuantRecipe;
pub const PlanEntry = recipes.PlanEntry;
pub const builtinRecipe = recipes.builtinRecipe;
pub const resolveTensorFormat = recipes.resolveTensorFormat;
pub const serializePlanJson = recipes.serializePlanJson;

pub const LayerSensitivity = bit_alloc.LayerSensitivity;
pub const BitChoice = bit_alloc.BitChoice;
pub const allocateBitBudget = bit_alloc.allocateBitBudget;
pub const WeightPlan = qf.WeightPlan;

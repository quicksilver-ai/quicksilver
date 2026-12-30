//! `quickstream` — Weight Streaming, Staging Transfer Ring & Token/SSE Output Streaming Package.
//!
//! Standalone streaming companion package for Quicksilver covering three orthogonal pipelines:
//! - `weight_stream`: `LayerPrefetchPlan` (page-aligned `madvise` hints), deterministic
//!   sliding-window `WindowStreamer`, and LRU `HotSlabCache` for MoE expert / PLE n-gram slabs.
//! - `transfer_ring`: zero-allocation double/triple-buffered host staging ring (`TransferRing`)
//!   with DMA-safe slot state transitions.
//! - `token_stream`: lock-free power-of-two `SpscTokenRing`, RFC 3629 `Utf8StreamBuffer`,
//!   multi-pattern streaming `StopSequenceMatcher`, and OpenAI-compatible `formatSseDelta`.

pub const weight_stream = @import("weight_stream.zig");
pub const transfer_ring = @import("transfer_ring.zig");
pub const token_stream = @import("token_stream.zig");
pub const dma_queue = @import("dma_queue.zig");
pub const vram_pool = @import("vram_pool.zig");

// Weight streaming exports.
pub const LayerRange = weight_stream.LayerRange;
pub const AlignedRange = weight_stream.AlignedRange;
pub const computeMadviseRange = weight_stream.computeMadviseRange;
pub const LayerPrefetchPlan = weight_stream.LayerPrefetchPlan;
pub const PlanError = weight_stream.PlanError;
pub const MadviseError = weight_stream.MadviseError;
pub const WindowStreamer = weight_stream.WindowStreamer;
pub const WindowStep = weight_stream.WindowStep;
pub const WindowError = weight_stream.WindowError;
pub const HotSlabCache = weight_stream.HotSlabCache;
pub const SlabEntry = weight_stream.SlabEntry;
pub const TouchOutcome = weight_stream.TouchOutcome;
pub const adviseWillNeed = LayerPrefetchPlan.adviseWillNeed;
pub const adviseDontNeed = LayerPrefetchPlan.adviseDontNeed;

// Host staging transfer ring exports.
pub const SlotState = transfer_ring.SlotState;
pub const TransferSlot = transfer_ring.TransferSlot;
pub const TransferRing = transfer_ring.TransferRing;
pub const TransferError = transfer_ring.TransferError;

// Token & SSE output streaming exports.
pub const FinishReason = token_stream.FinishReason;
pub const TokenEvent = token_stream.TokenEvent;
pub const SpscTokenRing = token_stream.SpscTokenRing;
pub const Utf8StreamBuffer = token_stream.Utf8StreamBuffer;
pub const StopSequenceMatcher = token_stream.StopSequenceMatcher;
pub const CheckResult = token_stream.CheckResult;
pub const formatSseDelta = token_stream.formatSseDelta;

// GPU VRAM streaming & async DMA exports.
pub const DmaError = dma_queue.DmaError;
pub const DmaFence = dma_queue.DmaFence;
pub const DmaTelemetry = dma_queue.DmaTelemetry;
pub const DmaVTable = dma_queue.DmaVTable;
pub const DmaQueue = dma_queue.DmaQueue;
pub const MockDmaBackend = dma_queue.MockDmaBackend;

pub const VramBudgetError = vram_pool.VramBudgetError;
pub const VramPoolError = vram_pool.VramPoolError;
pub const VramBudgetInput = vram_pool.VramBudgetInput;
pub const VramBudgetPlan = vram_pool.VramBudgetPlan;
pub const AcquireOutcome = vram_pool.AcquireOutcome;
pub const ShrinkOutcome = vram_pool.ShrinkOutcome;
pub const VramPoolTelemetry = vram_pool.VramPoolTelemetry;
pub const VramSlabPool = vram_pool.VramSlabPool;

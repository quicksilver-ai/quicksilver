// SPDX-License-Identifier: Apache-2.0
// Copyright © 2023-2024 Apple Inc.
// Invokes vendored MLX v0.33.0 operator functors (`mlx/backend/metal/kernels/utils.h`,
// `unary_ops.h`, `binary_ops.h`, `ternary_ops.h`, MIT, see THIRD-PARTY-MLX.txt and
// packages/quickgroup-fusion/NOTICE) via the build-flattened MLX operator prelude under `.mlx_safe`.
// Composable loader, activation, GDN-decay, and store hooks for `mlx_*` compiled fusions (`#1351`).

#ifndef QS_MLX_COMPILED_HOOKS_QKH_HPP
#define QS_MLX_COMPILED_HOOKS_QKH_HPP

namespace qs_hooks {

template <typename T>
struct MlxPreludeRequired {
    QS_STATIC_CONSTEXPR bool value = false;
};

#if defined(__METAL_VERSION__) && defined(MTL_CONST)
struct MlxElemCodec {
    static QS_DEVICE QS_FORCEINLINE bfloat16_t to_mlx(qs_bf16 v) {
        return as_type<bfloat16_t>(v.bits);
    }
    static QS_DEVICE QS_FORCEINLINE qs_bf16 from_mlx(bfloat16_t v) {
        qs_bf16 r;
        r.bits = as_type<qs_u16>(v);
        return r;
    }
    static QS_DEVICE QS_FORCEINLINE float16_t to_mlx(qs_f16 v) {
        return as_type<float16_t>(v.bits);
    }
    static QS_DEVICE QS_FORCEINLINE qs_f16 from_mlx(float16_t v) {
        qs_f16 r;
        r.bits = as_type<qs_u16>(v);
        return r;
    }
    static QS_DEVICE QS_FORCEINLINE float to_mlx(float v) {
        return v;
    }
    static QS_DEVICE QS_FORCEINLINE float from_mlx(float v) {
        return v;
    }
};
#endif

// ── Elementwise 1-input loaders & stores ─────────────────────────────────────

struct MlxElemLoad1Bf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

struct MlxElemLoad1F16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

struct MlxElemLoad1F32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

struct MlxElemStore1Bf16 {
    QS_STATIC_CONSTEXPR qs_u32 WPT = 4u;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.row_idx] = v;
        return v;
    }
};

struct MlxElemStore1F16 {
    QS_STATIC_CONSTEXPR qs_u32 WPT = 4u;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.row_idx] = v;
        return v;
    }
};

struct MlxElemStore1F32 {
    QS_STATIC_CONSTEXPR qs_u32 WPT = 2u;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.row_idx] = v;
        return v;
    }
};

// ── Stock MLX 0.33.0 1-input activation functors ─────────────────────────────

#if defined(__METAL_VERSION__) && defined(MTL_CONST)

// nn.silu(x): x * sigmoid(x)
struct MlxOpSilu {
    template <typename T>
    T operator()(T x) thread {
        T sg = Sigmoid()(x);
        return Multiply()(x, sg);
    }
};

// nn.gelu_approx(x) (MLX v0.33.0 activations.py:187-190):
//   t = clip(x, -10, 10)
//   u = 1 + tanh(sqrt(2 / pi) * (t + 0.044715 * t**3))
//   v = stop_gradient(u)
//   return 0.5 * x * v + 0.5 * t * (u - v)
struct MlxOpGeluApprox {
    template <typename T>
    T operator()(T x) thread {
        T c_m10 = static_cast<T>(-10.0f);
        T c_p10 = static_cast<T>(10.0f);
        T c_3 = static_cast<T>(3.0f);
        T c_k = static_cast<T>(0.044715f);
        T c_s = static_cast<T>(0.7978845608028654f);
        T c_1 = static_cast<T>(1.0f);
        T c_half = static_cast<T>(0.5f);
        T t_lo = Maximum()(x, c_m10);
        T t = Minimum()(t_lo, c_p10);
        T t3 = Power()(t, c_3);
        T m1 = Multiply()(c_k, t3);
        T a1 = Add()(t, m1);
        T m2 = Multiply()(c_s, a1);
        T th = Tanh()(m2);
        T u = Add()(c_1, th);
        T v = u;
        T hx = Multiply()(c_half, x);
        T p1 = Multiply()(hx, v);
        T ht = Multiply()(c_half, t);
        T du = Subtract()(u, v);
        T p2 = Multiply()(ht, du);
        return Add()(p1, p2);
    }
};

// hc_act(y): silu(y / 4)
struct MlxOpHcAct {
    template <typename T>
    T operator()(T x) thread {
        T t = Divide()(x, static_cast<T>(4.0f));
        T sg = Sigmoid()(t);
        return Multiply()(t, sg);
    }
};

// nn.gelu(x): x * (1 + erf(x / sqrt(2))) / 2
struct MlxOpGelu {
    template <typename T>
    T operator()(T x) thread {
        T c_sqrt2 = static_cast<T>(1.4142135623730951f);
        T c_1 = static_cast<T>(1.0f);
        T c_2 = static_cast<T>(2.0f);
        T t1 = Divide()(x, c_sqrt2);
        T t2 = Erf()(t1);
        T t3 = Add()(c_1, t2);
        T t4 = Multiply()(x, t3);
        return Divide()(t4, c_2);
    }
};

// Classic tanh GELU without clip/stop_gradient
struct MlxOpGeluApproxPlain {
    template <typename T>
    T operator()(T x) thread {
        T c_3 = static_cast<T>(3.0f);
        T c_k = static_cast<T>(0.044715f);
        T c_s = static_cast<T>(0.7978845608028654f);
        T c_1 = static_cast<T>(1.0f);
        T c_half = static_cast<T>(0.5f);
        T x3 = Power()(x, c_3);
        T m1 = Multiply()(c_k, x3);
        T a1 = Add()(x, m1);
        T m2 = Multiply()(c_s, a1);
        T th = Tanh()(m2);
        T u = Add()(c_1, th);
        T hx = Multiply()(c_half, x);
        return Multiply()(hx, u);
    }
};

// nn.gelu_fast_approx(x): x * sigmoid(1.702 * x)
struct MlxOpGeluFastApprox {
    template <typename T>
    T operator()(T x) thread {
        T c_k = static_cast<T>(1.702f);
        T m = Multiply()(c_k, x);
        T sg = Sigmoid()(m);
        return Multiply()(x, sg);
    }
};

// nn.relu(x): maximum(x, 0)
struct MlxOpRelu {
    template <typename T>
    T operator()(T x) thread {
        return Maximum()(x, static_cast<T>(0.0f));
    }
};

// nn.relu2(x): square(maximum(x, 0))
struct MlxOpRelu2 {
    template <typename T>
    T operator()(T x) thread {
        T r = Maximum()(x, static_cast<T>(0.0f));
        return Square()(r);
    }
};

// nn.relu6(x): minimum(maximum(x, 0), 6)
struct MlxOpRelu6 {
    template <typename T>
    T operator()(T x) thread {
        T r = Maximum()(x, static_cast<T>(0.0f));
        return Minimum()(r, static_cast<T>(6.0f));
    }
};

// nn.softplus(x): logaddexp(x, 0)
struct MlxOpSoftplus {
    template <typename T>
    T operator()(T x) thread {
        return LogAddExp()(x, static_cast<T>(0.0f));
    }
};

// nn.log_sigmoid(x): -logaddexp(-x, 0)
struct MlxOpLogSigmoid {
    template <typename T>
    T operator()(T x) thread {
        T nx = Negative()(x);
        T sp = LogAddExp()(nx, static_cast<T>(0.0f));
        return Negative()(sp);
    }
};

// nn.softsign(x): x / (1 + abs(x))
struct MlxOpSoftsign {
    template <typename T>
    T operator()(T x) thread {
        T ax = Abs()(x);
        T d = Add()(static_cast<T>(1.0f), ax);
        return Divide()(x, d);
    }
};

// nn.mish(x): x * tanh(logaddexp(x, 0))
struct MlxOpMish {
    template <typename T>
    T operator()(T x) thread {
        T sp = LogAddExp()(x, static_cast<T>(0.0f));
        T th = Tanh()(sp);
        return Multiply()(x, th);
    }
};

// nn.hardswish(x): x * minimum(maximum(x + 3, 0), 6) / 6
struct MlxOpHardswish {
    template <typename T>
    T operator()(T x) thread {
        T c_0 = static_cast<T>(0.0f);
        T c_3 = static_cast<T>(3.0f);
        T c_6 = static_cast<T>(6.0f);
        T s = Add()(x, c_3);
        T mx = Maximum()(s, c_0);
        T mn = Minimum()(mx, c_6);
        T prod = Multiply()(x, mn);
        return Divide()(prod, c_6);
    }
};

// nn.hard_tanh(x, -1, 1): minimum(maximum(x, -1), 1)
struct MlxOpHardTanh {
    template <typename T>
    T operator()(T x) thread {
        T lo = Maximum()(x, static_cast<T>(-1.0f));
        return Minimum()(lo, static_cast<T>(1.0f));
    }
};

// nn.celu(x, alpha=1.0): maximum(x, 0) + 1.0 * (exp(minimum(x, 0) / 1.0) - 1)
struct MlxOpCelu1 {
    template <typename T>
    T operator()(T x) thread {
        T c_0 = static_cast<T>(0.0f);
        T c_1 = static_cast<T>(1.0f);
        T pos = Maximum()(x, c_0);
        T neg = Minimum()(x, c_0);
        T d = Divide()(neg, c_1);
        T e = Exp()(d);
        T sub = Subtract()(e, c_1);
        T sc = Multiply()(c_1, sub);
        return Add()(pos, sc);
    }
};

#else

struct MlxOpSilu {};
struct MlxOpGeluApprox {};
struct MlxOpHcAct {};
struct MlxOpGelu {};
struct MlxOpGeluApproxPlain {};
struct MlxOpGeluFastApprox {};
struct MlxOpRelu {};
struct MlxOpRelu2 {};
struct MlxOpRelu6 {};
struct MlxOpSoftplus {};
struct MlxOpLogSigmoid {};
struct MlxOpSoftsign {};
struct MlxOpMish {};
struct MlxOpHardswish {};
struct MlxOpHardTanh {};
struct MlxOpCelu1 {};

#endif

template <typename Functor>
struct MlxUnaryEval {
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval(qs_bf16 x) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxElemCodec::from_mlx(Functor()(MlxElemCodec::to_mlx(x)));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<Functor>::value, "MLX prelude required");
        return x;
#else
        return x;
#endif
    }
    static QS_DEVICE QS_FORCEINLINE qs_f16 eval(qs_f16 x) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxElemCodec::from_mlx(Functor()(MlxElemCodec::to_mlx(x)));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<Functor>::value, "MLX prelude required");
        return x;
#else
        return x;
#endif
    }
    static QS_DEVICE QS_FORCEINLINE float eval(float x) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return Functor()(x);
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<Functor>::value, "MLX prelude required");
        return x;
#else
        return x;
#endif
    }
};

#define QS_MLX_DEFINE_U1_HOOKS(Name, Functor)                                                \
struct Mlx##Name##Bf16Hook {                                                                 \
    template <typename CtxT>                                                                 \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {       \
        (void)ctx;                                                                           \
        return MlxUnaryEval<Functor>::eval(x);                                               \
    }                                                                                        \
};                                                                                           \
struct Mlx##Name##F16Hook {                                                                  \
    template <typename CtxT>                                                                 \
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 x, QS_CONST_REF(CtxT) ctx) {         \
        (void)ctx;                                                                           \
        return MlxUnaryEval<Functor>::eval(x);                                               \
    }                                                                                        \
};                                                                                           \
struct Mlx##Name##F32Hook {                                                                  \
    template <typename CtxT>                                                                 \
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {           \
        (void)ctx;                                                                           \
        return MlxUnaryEval<Functor>::eval(x);                                               \
    }                                                                                        \
};

QS_MLX_DEFINE_U1_HOOKS(Silu, MlxOpSilu)
QS_MLX_DEFINE_U1_HOOKS(GeluApprox, MlxOpGeluApprox)
QS_MLX_DEFINE_U1_HOOKS(HcAct, MlxOpHcAct)
QS_MLX_DEFINE_U1_HOOKS(Gelu, MlxOpGelu)
QS_MLX_DEFINE_U1_HOOKS(GeluApproxPlain, MlxOpGeluApproxPlain)
QS_MLX_DEFINE_U1_HOOKS(GeluFastApprox, MlxOpGeluFastApprox)
QS_MLX_DEFINE_U1_HOOKS(Relu, MlxOpRelu)
QS_MLX_DEFINE_U1_HOOKS(Relu2, MlxOpRelu2)
QS_MLX_DEFINE_U1_HOOKS(Relu6, MlxOpRelu6)
QS_MLX_DEFINE_U1_HOOKS(Softplus, MlxOpSoftplus)
QS_MLX_DEFINE_U1_HOOKS(LogSigmoid, MlxOpLogSigmoid)
QS_MLX_DEFINE_U1_HOOKS(Softsign, MlxOpSoftsign)
QS_MLX_DEFINE_U1_HOOKS(Mish, MlxOpMish)
QS_MLX_DEFINE_U1_HOOKS(Hardswish, MlxOpHardswish)
QS_MLX_DEFINE_U1_HOOKS(HardTanh, MlxOpHardTanh)
QS_MLX_DEFINE_U1_HOOKS(Celu1, MlxOpCelu1)

#undef QS_MLX_DEFINE_U1_HOOKS

// ── Dual-loading binary gated-activation loaders ────────────────────────────
// Issue BOTH `x_in[col_idx]` and `b_in[k_idx]` loads up-front before the transcendental
// activation (`exp`/`pow`/`tanh`/`erf`) so `b_in` latency overlaps with activation math
// (matching Stock MLX's `binary_vv` / `binary_g` load schedule with 0-ULP bit parity).

template <typename ActFunctor, bool Signed>
struct MlxGatedLoad2Eval {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_bf16(QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 a = Signed ? ctx.qs__op_x_in[(qs_i32)ctx.col_idx] : ctx.qs__op_x_in[ctx.col_idx];
        const qs_bf16 b = Signed ? ctx.qs__op_b_in[(qs_i32)ctx.k_idx] : ctx.qs__op_b_in[ctx.k_idx];
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        const bfloat16_t ta = MlxElemCodec::to_mlx(a);
        const bfloat16_t tb = MlxElemCodec::to_mlx(b);
        return MlxElemCodec::from_mlx(Multiply()(ActFunctor()(ta), tb));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)b;
        return a;
#else
        (void)b;
        return a;
#endif
    }
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 eval_f16(QS_CONST_REF(CtxT) ctx) {
        const qs_f16 a = Signed ? ctx.qs__op_x_in[(qs_i32)ctx.col_idx] : ctx.qs__op_x_in[ctx.col_idx];
        const qs_f16 b = Signed ? ctx.qs__op_b_in[(qs_i32)ctx.k_idx] : ctx.qs__op_b_in[ctx.k_idx];
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        const float16_t ta = MlxElemCodec::to_mlx(a);
        const float16_t tb = MlxElemCodec::to_mlx(b);
        return MlxElemCodec::from_mlx(Multiply()(ActFunctor()(ta), tb));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)b;
        return a;
#else
        (void)b;
        return a;
#endif
    }
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float eval_f32(QS_CONST_REF(CtxT) ctx) {
        const float a = Signed ? ctx.qs__op_x_in[(qs_i32)ctx.col_idx] : ctx.qs__op_x_in[ctx.col_idx];
        const float b = Signed ? ctx.qs__op_b_in[(qs_i32)ctx.k_idx] : ctx.qs__op_b_in[ctx.k_idx];
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return Multiply()(ActFunctor()(a), b);
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)b;
        return a;
#else
        (void)b;
        return a;
#endif
    }
};

#define QS_MLX_DEFINE_B2_LOAD2(Name, Functor)                                                    \
struct MlxGatedLoad2##Name##Bf16 {                                                               \
    template <typename CtxT>                                                                     \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {                      \
        return MlxGatedLoad2Eval<Functor, false>::eval_bf16(ctx);                                \
    }                                                                                            \
};                                                                                               \
struct MlxGatedLoad2##Name##F16 {                                                                \
    template <typename CtxT>                                                                     \
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {                       \
        return MlxGatedLoad2Eval<Functor, false>::eval_f16(ctx);                                 \
    }                                                                                            \
};                                                                                               \
struct MlxGatedLoad2##Name##F32 {                                                                \
    template <typename CtxT>                                                                     \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {                        \
        return MlxGatedLoad2Eval<Functor, false>::eval_f32(ctx);                                 \
    }                                                                                            \
};                                                                                               \
struct MlxGatedLoad2##Name##SignedBf16 {                                                         \
    template <typename CtxT>                                                                     \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {                      \
        return MlxGatedLoad2Eval<Functor, true>::eval_bf16(ctx);                                 \
    }                                                                                            \
};                                                                                               \
struct MlxGatedLoad2##Name##SignedF16 {                                                          \
    template <typename CtxT>                                                                     \
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {                       \
        return MlxGatedLoad2Eval<Functor, true>::eval_f16(ctx);                                  \
    }                                                                                            \
};                                                                                               \
struct MlxGatedLoad2##Name##SignedF32 {                                                          \
    template <typename CtxT>                                                                     \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {                        \
        return MlxGatedLoad2Eval<Functor, true>::eval_f32(ctx);                                  \
    }                                                                                            \
};

QS_MLX_DEFINE_B2_LOAD2(Silu, MlxOpSilu)
QS_MLX_DEFINE_B2_LOAD2(GeluApprox, MlxOpGeluApprox)
QS_MLX_DEFINE_B2_LOAD2(GeluApproxPlain, MlxOpGeluApproxPlain)
QS_MLX_DEFINE_B2_LOAD2(Gelu, MlxOpGelu)
QS_MLX_DEFINE_B2_LOAD2(GeluFastApprox, MlxOpGeluFastApprox)

#undef QS_MLX_DEFINE_B2_LOAD2

// ── Float32-promoted SwiGLU dual loaders (Qwen3.5 GDN gated-RMSNorm: silu(f32(z)) * f32(y) -> T) ──

template <bool Signed>
struct MlxSwigluF32Load2Eval {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_bf16(QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 a = Signed ? ctx.qs__op_x_in[(qs_i32)ctx.col_idx] : ctx.qs__op_x_in[ctx.col_idx];
        const qs_bf16 b = Signed ? ctx.qs__op_b_in[(qs_i32)ctx.k_idx] : ctx.qs__op_b_in[ctx.k_idx];
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        const float a32 = static_cast<float>(MlxElemCodec::to_mlx(a));
        const float b32 = static_cast<float>(MlxElemCodec::to_mlx(b));
        return MlxElemCodec::from_mlx(static_cast<bfloat16_t>(Multiply()(MlxOpSilu()(a32), b32)));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)b;
        return a;
#else
        (void)b;
        return a;
#endif
    }
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 eval_f16(QS_CONST_REF(CtxT) ctx) {
        const qs_f16 a = Signed ? ctx.qs__op_x_in[(qs_i32)ctx.col_idx] : ctx.qs__op_x_in[ctx.col_idx];
        const qs_f16 b = Signed ? ctx.qs__op_b_in[(qs_i32)ctx.k_idx] : ctx.qs__op_b_in[ctx.k_idx];
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        const float a32 = static_cast<float>(MlxElemCodec::to_mlx(a));
        const float b32 = static_cast<float>(MlxElemCodec::to_mlx(b));
        return MlxElemCodec::from_mlx(static_cast<float16_t>(Multiply()(MlxOpSilu()(a32), b32)));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)b;
        return a;
#else
        (void)b;
        return a;
#endif
    }
};

struct MlxSwigluF32Load2Bf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return MlxSwigluF32Load2Eval<false>::eval_bf16(ctx);
    }
};

struct MlxSwigluF32Load2F16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return MlxSwigluF32Load2Eval<false>::eval_f16(ctx);
    }
};

struct MlxSwigluF32Load2SignedBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return MlxSwigluF32Load2Eval<true>::eval_bf16(ctx);
    }
};

struct MlxSwigluF32Load2SignedF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return MlxSwigluF32Load2Eval<true>::eval_f16(ctx);
    }
};

// ── Parameterized SwigluOAI(gate, x, alpha, limit) hooks (GPT-OSS / MiniMax) ──

#if defined(__METAL_VERSION__) && defined(MTL_CONST)
struct MlxSwigluOaiEval {
    template <typename T>
    static QS_DEVICE QS_FORCEINLINE T decode_bits(qs_u32 bits);

    template <typename T>
    static QS_DEVICE QS_FORCEINLINE T run(T gate, T x, qs_u32 alpha_bits, qs_u32 limit_bits, qs_u32 neg_limit_bits) {
        T c_alpha = decode_bits<T>(alpha_bits);
        T c_limit = decode_bits<T>(limit_bits);
        T c_neg_limit = decode_bits<T>(neg_limit_bits);
        T c_1 = static_cast<T>(1.0f);
        T x_lo = Maximum()(x, c_neg_limit);
        T x_cl = Minimum()(x_lo, c_limit);
        T x_p1 = Add()(x_cl, c_1);
        T g = Minimum()(gate, c_limit);
        T ag = Multiply()(c_alpha, g);
        T sg = Sigmoid()(ag);
        T glu = Multiply()(g, sg);
        return Multiply()(x_p1, glu);
    }
};

template <>
QS_DEVICE QS_FORCEINLINE float MlxSwigluOaiEval::decode_bits<float>(qs_u32 bits) {
    return as_type<float>(bits);
}
template <>
QS_DEVICE QS_FORCEINLINE float16_t MlxSwigluOaiEval::decode_bits<float16_t>(qs_u32 bits) {
    return as_type<float16_t>(static_cast<qs_u16>(bits));
}
template <>
QS_DEVICE QS_FORCEINLINE bfloat16_t MlxSwigluOaiEval::decode_bits<bfloat16_t>(qs_u32 bits) {
    return as_type<bfloat16_t>(static_cast<qs_u16>(bits));
}
#endif

struct MlxSwigluOaiBf16Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 gate, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxElemCodec::from_mlx(MlxSwigluOaiEval::run(
            MlxElemCodec::to_mlx(gate),
            MlxElemCodec::to_mlx(ctx.qs__op_b_in[ctx.k_idx]),
            ctx.qs__op_alpha_bits,
            ctx.qs__op_limit_bits,
            ctx.qs__op_neg_limit_bits
        ));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)ctx;
        return gate;
#else
        (void)ctx;
        return gate;
#endif
    }
};

struct MlxSwigluOaiF16Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 gate, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxElemCodec::from_mlx(MlxSwigluOaiEval::run(
            MlxElemCodec::to_mlx(gate),
            MlxElemCodec::to_mlx(ctx.qs__op_b_in[ctx.k_idx]),
            ctx.qs__op_alpha_bits,
            ctx.qs__op_limit_bits,
            ctx.qs__op_neg_limit_bits
        ));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)ctx;
        return gate;
#else
        (void)ctx;
        return gate;
#endif
    }
};

struct MlxSwigluOaiF32Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float gate, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxSwigluOaiEval::run(
            gate,
            ctx.qs__op_b_in[ctx.k_idx],
            ctx.qs__op_alpha_bits,
            ctx.qs__op_limit_bits,
            ctx.qs__op_neg_limit_bits
        );
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)ctx;
        return gate;
#else
        (void)ctx;
        return gate;
#endif
    }
};

// ── Qwen3.5 gated_delta compute_g(A_log, a, dt_bias) loader hooks ────────────
//   exp(-exp(A_log.astype(float32)) * softplus(a + dt_bias))

struct MlxGdnGEval {
    template <typename QsT, typename QsAlog>
    static QS_DEVICE QS_FORCEINLINE float eval(QsAlog a_log_v, QsT a_v, QsT dt_bias_v) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        auto t_alog = MlxElemCodec::to_mlx(a_log_v);
        auto t_a = MlxElemCodec::to_mlx(a_v);
        auto t_db = MlxElemCodec::to_mlx(dt_bias_v);
        typedef decltype(t_a) T;
        float a32 = static_cast<float>(t_alog);
        float e = Exp()(a32);
        float ne = Negative()(e);
        T x = Add()(t_a, t_db);
        T sp = LogAddExp()(x, static_cast<T>(0.0f));
        float prod = Multiply()(ne, static_cast<float>(sp));
        return Exp()(prod);
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<QsT>::value, "MLX prelude required");
        (void)a_log_v;
        (void)a_v;
        (void)dt_bias_v;
        return 0.0f;
#else
        (void)a_log_v;
        (void)a_v;
        (void)dt_bias_v;
        return 0.0f;
#endif
    }
};

#define QS_MLX_DEFINE_GDN_G_LOAD(Suffix)                                                     \
struct MlxGdnGLoad##Suffix {                                                                 \
    template <typename CtxT>                                                                 \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {                    \
        const qs_u32 idx = ctx.col_idx;                                                      \
        const qs_u32 h = idx % ctx.qs__op_heads;                                             \
        return MlxGdnGEval::eval(ctx.qs__op_a_log[h], ctx.qs__op_a_in[idx], ctx.qs__op_dt_bias[h]); \
    }                                                                                        \
};

QS_MLX_DEFINE_GDN_G_LOAD(Bf16Bf16)
QS_MLX_DEFINE_GDN_G_LOAD(Bf16F32)
QS_MLX_DEFINE_GDN_G_LOAD(F16F16)
QS_MLX_DEFINE_GDN_G_LOAD(F16F32)
QS_MLX_DEFINE_GDN_G_LOAD(F32F32)

#undef QS_MLX_DEFINE_GDN_G_LOAD

// ── Qwen3.5 gated_delta `_compute_g_beta` store epilogue (`beta = sigmoid(b)`) ──

struct MlxGdnBetaStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float g_unused, QS_CONST_REF(CtxT) ctx) {
        (void)g_unused;
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        qs_bf16 r = MlxElemCodec::from_mlx(Sigmoid()(MlxElemCodec::to_mlx(ctx.qs__op_b_in[ctx.col_idx])));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        qs_bf16 r = ctx.qs__op_b_in[ctx.col_idx];
#else
        qs_bf16 r = ctx.qs__op_b_in[ctx.col_idx];
#endif
        ctx.qs__op_beta_out[ctx.row_idx] = r;
        return r;
    }
};

struct MlxGdnBetaStoreF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float g_unused, QS_CONST_REF(CtxT) ctx) {
        (void)g_unused;
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        qs_f16 r = MlxElemCodec::from_mlx(Sigmoid()(MlxElemCodec::to_mlx(ctx.qs__op_b_in[ctx.col_idx])));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        qs_f16 r = ctx.qs__op_b_in[ctx.col_idx];
#else
        qs_f16 r = ctx.qs__op_b_in[ctx.col_idx];
#endif
        ctx.qs__op_beta_out[ctx.row_idx] = r;
        return r;
    }
};

struct MlxGdnBetaStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float g_unused, QS_CONST_REF(CtxT) ctx) {
        (void)g_unused;
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        float r = Sigmoid()(ctx.qs__op_b_in[ctx.col_idx]);
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        float r = ctx.qs__op_b_in[ctx.col_idx];
#else
        float r = ctx.qs__op_b_in[ctx.col_idx];
#endif
        ctx.qs__op_beta_out[ctx.row_idx] = r;
        return r;
    }
};

// ── Strided / broadcast index_map hooks (`NodeRole.index_map`) ───────────────
// Uses wrapping `qs_u32` multiply-add (zero signed-overflow UB in C++14/Metal) and returns a
// signed `qs_i32` element offset supporting positive, zero (broadcast), and negative (flipped)
// strides. Host validates exact 32-bit signed offset bounds in i128 before dispatch.

struct MlxStridedAIdx {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 nd = ctx.row_len;
        qs_u32 off = ctx.row_idx * (qs_u32)ctx.qs__op_a0;
        if (nd > 1u) off += ctx.col_idx * (qs_u32)ctx.qs__op_a1;
        if (nd > 2u) off += ctx.k_idx * (qs_u32)ctx.qs__op_a2;
        if (nd > 3u) off += ctx.batch_idx * (qs_u32)ctx.qs__op_a3;
        if (nd > 4u) {
            off += ctx.group_idx * (qs_u32)ctx.qs__op_a4;
            off += ctx.lane_idx * (qs_u32)ctx.qs__op_a5;
            off += ctx.warp_idx * (qs_u32)ctx.qs__op_a6;
            off += ctx.head_idx * (qs_u32)ctx.qs__op_a7;
        }
        return (qs_i32)off;
    }
};

struct MlxStridedBIdx {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 nd = ctx.row_len;
        qs_u32 off = ctx.row_idx * (qs_u32)ctx.qs__op_b0;
        if (nd > 1u) off += ctx.col_idx * (qs_u32)ctx.qs__op_b1;
        if (nd > 2u) off += ctx.k_idx * (qs_u32)ctx.qs__op_b2;
        if (nd > 3u) off += ctx.batch_idx * (qs_u32)ctx.qs__op_b3;
        if (nd > 4u) {
            off += ctx.group_idx * (qs_u32)ctx.qs__op_b4;
            off += ctx.lane_idx * (qs_u32)ctx.qs__op_b5;
            off += ctx.warp_idx * (qs_u32)ctx.qs__op_b6;
            off += ctx.head_idx * (qs_u32)ctx.qs__op_b7;
        }
        return (qs_i32)off;
    }
};

// ── Signed-offset 1-input loaders & SwigluOAI hooks for strided/flipped views ──

struct MlxElemLoad1SignedBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[(qs_i32)ctx.col_idx];
    }
};

struct MlxElemLoad1SignedF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[(qs_i32)ctx.col_idx];
    }
};

struct MlxElemLoad1SignedF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[(qs_i32)ctx.col_idx];
    }
};

struct MlxSwigluOaiSignedBf16Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 gate, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxElemCodec::from_mlx(MlxSwigluOaiEval::run(
            MlxElemCodec::to_mlx(gate),
            MlxElemCodec::to_mlx(ctx.qs__op_b_in[(qs_i32)ctx.k_idx]),
            ctx.qs__op_alpha_bits,
            ctx.qs__op_limit_bits,
            ctx.qs__op_neg_limit_bits
        ));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)ctx;
        return gate;
#else
        (void)ctx;
        return gate;
#endif
    }
};

struct MlxSwigluOaiSignedF16Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 gate, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxElemCodec::from_mlx(MlxSwigluOaiEval::run(
            MlxElemCodec::to_mlx(gate),
            MlxElemCodec::to_mlx(ctx.qs__op_b_in[(qs_i32)ctx.k_idx]),
            ctx.qs__op_alpha_bits,
            ctx.qs__op_limit_bits,
            ctx.qs__op_neg_limit_bits
        ));
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)ctx;
        return gate;
#else
        (void)ctx;
        return gate;
#endif
    }
};

struct MlxSwigluOaiSignedF32Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float gate, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        return MlxSwigluOaiEval::run(
            gate,
            ctx.qs__op_b_in[(qs_i32)ctx.k_idx],
            ctx.qs__op_alpha_bits,
            ctx.qs__op_limit_bits,
            ctx.qs__op_neg_limit_bits
        );
#elif defined(__METAL_VERSION__)
        static_assert(MlxPreludeRequired<CtxT>::value, "MLX prelude required");
        (void)ctx;
        return gate;
#else
        (void)ctx;
        return gate;
#endif
    }
};

} // namespace qs_hooks

#endif // QS_MLX_COMPILED_HOOKS_QKH_HPP

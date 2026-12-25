// Standalone C runner for the fixed selection of scripts/abi/sweep.py (#1369).
// Compiled once against stock MLX-C (libmlxc.dylib) and once against libquicksilver.dylib,
// linked with scripts/abi/kernel-trace.m so every dispatched Metal kernel is recorded without
// Python, pip, numpy, or nanobind. Outputs the exact TSV format consumed by `sweep.py cmp`.
#include <CommonCrypto/CommonDigest.h>
#include <mlx/c/mlx.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int kernel_trace_start(void);
extern const char *kernel_trace_take(void);

#define NOISE_LEN 1048573u  // prime, matching sweep.py so consecutive rows differ

static float g_noise[3][NOISE_LEN];
static mlx_stream g_stream;
static mlx_array g_none;
static char g_last_err[256];

static void on_mlx_error(const char *msg, void *data) {
    (void)data;
    if (!msg) return;
    size_t j = 0;
    for (size_t i = 0; msg[i] && j + 1 < sizeof(g_last_err); i++) {
        char ch = msg[i];
        g_last_err[j++] = (ch == '\n' || ch == '\r' || ch == '\t') ? ' ' : ch;
    }
    g_last_err[j] = '\0';
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void init_noise(void) {
    const double two_pi = 6.283185307179586476925286766559;
    for (int seed = 0; seed < 3; seed++) {
        uint64_t st = 0x1369000000000001ull + (uint64_t)seed * 0x9e3779b97f4a7c15ull;
        for (size_t i = 0; i < NOISE_LEN; i += 2) {
            double u1 = ((double)(splitmix64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double u2 = ((double)(splitmix64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double r = sqrt(-2.0 * log(u1));
            double th = two_pi * u2;
            g_noise[seed][i] = (float)(r * cos(th));
            if (i + 1 < NOISE_LEN) g_noise[seed][i + 1] = (float)(r * sin(th));
        }
    }
}

static uint16_t f32_to_bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static void write_elem(unsigned char *buf, size_t idx, mlx_dtype dt, float v) {
    if (dt == MLX_FLOAT32) {
        ((float *)buf)[idx] = v;
    } else if (dt == MLX_FLOAT16) {
        ((_Float16 *)buf)[idx] = (_Float16)v;
    } else {
        ((uint16_t *)buf)[idx] = f32_to_bf16(v);
    }
}

static size_t dtype_bytes(mlx_dtype dt) {
    switch (dt) {
        case MLX_BOOL:
        case MLX_UINT8:
        case MLX_INT8:
            return 1;
        case MLX_FLOAT16:
        case MLX_BFLOAT16:
        case MLX_UINT16:
        case MLX_INT16:
            return 2;
        case MLX_FLOAT32:
        case MLX_UINT32:
        case MLX_INT32:
            return 4;
        default:
            return 8;
    }
}

static const char *dtype_name(mlx_dtype dt) {
    switch (dt) {
        case MLX_BOOL: return "bool";
        case MLX_UINT8: return "uint8";
        case MLX_UINT16: return "uint16";
        case MLX_UINT32: return "uint32";
        case MLX_UINT64: return "uint64";
        case MLX_INT8: return "int8";
        case MLX_INT16: return "int16";
        case MLX_INT32: return "int32";
        case MLX_INT64: return "int64";
        case MLX_FLOAT16: return "float16";
        case MLX_BFLOAT16: return "bfloat16";
        case MLX_FLOAT32: return "float32";
        case MLX_FLOAT64: return "float64";
        case MLX_COMPLEX64: return "complex64";
        default: return "unknown";
    }
}

static mlx_dtype parse_dtype(const char *s) {
    if (strcmp(s, "bfloat16") == 0) return MLX_BFLOAT16;
    if (strcmp(s, "float16") == 0) return MLX_FLOAT16;
    if (strcmp(s, "float32") == 0) return MLX_FLOAT32;
    fprintf(stderr, "sweep-selection: unknown dtype '%s'\n", s);
    exit(2);
}

enum value_transform { XFORM_NONE = 0, XFORM_ABS = 1, XFORM_ABS_PLUS_HALF = 2 };

static mlx_array make_normal(const int *dims, int ndim, mlx_dtype dt, int seed, float scale, enum value_transform xform) {
    size_t n = 1;
    for (int i = 0; i < ndim; i++) n *= (size_t)dims[i];
    size_t esz = dtype_bytes(dt);
    unsigned char *buf = malloc(n * esz + 1);
    if (!buf) {
        fprintf(stderr, "sweep-selection: out of memory (%zu bytes)\n", n * esz);
        exit(2);
    }
    const float *src = g_noise[seed];
    for (size_t i = 0; i < n; i++) {
        float v = src[i % NOISE_LEN] * scale;
        if (xform == XFORM_ABS) v = fabsf(v);
        else if (xform == XFORM_ABS_PLUS_HALF) v = fabsf(v) + 0.5f;
        write_elem(buf, i, dt, v);
    }
    mlx_array a = mlx_array_new_data(buf, dims, ndim, dt);
    free(buf);
    if (mlx_array_eval(a) != 0) {
        fprintf(stderr, "sweep-selection: failed to eval input\n");
        exit(2);
    }
    return a;
}

static mlx_array make_scalar(mlx_dtype dt, float v) {
    unsigned char buf[8];
    write_elem(buf, 0, dt, v);
    mlx_array a = mlx_array_new_data(buf, NULL, 0, dt);
    if (mlx_array_eval(a) != 0) {
        fprintf(stderr, "sweep-selection: failed to eval scalar\n");
        exit(2);
    }
    return a;
}

static mlx_array make_u32_weights(int n, int cols, uint64_t seed) {
    size_t total = (size_t)n * (size_t)cols;
    uint32_t *buf = malloc(total * sizeof(uint32_t) + 1);
    if (!buf) {
        fprintf(stderr, "sweep-selection: out of memory (%zu bytes)\n", total * sizeof(uint32_t));
        exit(2);
    }
    uint64_t st = seed;
    for (size_t i = 0; i < total; i++) buf[i] = (uint32_t)(splitmix64(&st) >> 32);
    int dims[2] = { n, cols };
    mlx_array a = mlx_array_new_data(buf, dims, 2, MLX_UINT32);
    free(buf);
    if (mlx_array_eval(a) != 0) {
        fprintf(stderr, "sweep-selection: failed to eval weights\n");
        exit(2);
    }
    return a;
}

static void emit_result(const char *line, mlx_array out, const char *kernels) {
    mlx_array dense = mlx_array_new();
    if (mlx_contiguous(&dense, out, false, g_stream) != 0 || mlx_array_eval(dense) != 0) {
        printf("%s\terror\t%s\n", line, g_last_err[0] ? g_last_err : "contiguous/eval failed");
        mlx_array_free(dense);
        return;
    }
    mlx_dtype dt = mlx_array_dtype(dense);
    const unsigned char *raw = NULL;
    switch (dt) {
        case MLX_FLOAT32: raw = (const unsigned char *)mlx_array_data_float32(dense); break;
        case MLX_FLOAT16: raw = (const unsigned char *)mlx_array_data_float16(dense); break;
        case MLX_BFLOAT16: raw = (const unsigned char *)mlx_array_data_bfloat16(dense); break;
        case MLX_UINT32: raw = (const unsigned char *)mlx_array_data_uint32(dense); break;
        case MLX_INT32: raw = (const unsigned char *)mlx_array_data_int32(dense); break;
        case MLX_UINT16: raw = (const unsigned char *)mlx_array_data_uint16(dense); break;
        case MLX_UINT8: raw = (const unsigned char *)mlx_array_data_uint8(dense); break;
        case MLX_BOOL: raw = (const unsigned char *)mlx_array_data_bool(dense); break;
        default:
            fprintf(stderr, "sweep-selection: unsupported output dtype %d\n", (int)dt);
            exit(2);
    }
    if (!raw) {
        fprintf(stderr, "sweep-selection: null output data pointer\n");
        exit(2);
    }
    size_t nbytes = mlx_array_nbytes(dense);
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = nbytes - off;
        if (chunk > (1u << 30)) chunk = (1u << 30);
        CC_SHA256_Update(&ctx, raw + off, (CC_LONG)chunk);
        off += chunk;
    }
    CC_SHA256_Final(hash, &ctx);

    printf("%s\t%s[", line, dtype_name(dt));
    size_t nd = mlx_array_ndim(out);
    for (size_t i = 0; i < nd; i++) {
        if (i > 0) fputs(", ", stdout);
        printf("%d", mlx_array_dim(out, (int)i));
    }
    fputs("]:", stdout);
    for (int i = 0; i < 8; i++) printf("%02x", hash[i]);
    printf("\t%s\n", kernels ? kernels : "");
    mlx_array_free(dense);
}

static char *dup_str(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = malloc(n);
    if (!p) {
        fprintf(stderr, "sweep-selection: out of memory\n");
        exit(2);
    }
    memcpy(p, s, n);
    return p;
}

static void finish_case(const char *line, int rc, mlx_array y) {
    if (rc != 0) {
        printf("%s\terror\t%s\n", line, g_last_err[0] ? g_last_err : "call failed");
        mlx_array_free(y);
        return;
    }
    if (mlx_array_eval(y) != 0 || mlx_synchronize(g_stream) != 0) {
        printf("%s\terror\t%s\n", line, g_last_err[0] ? g_last_err : "eval failed");
        mlx_array_free(y);
        return;
    }
    const char *k_raw = kernel_trace_take();
    char *kernels = dup_str(k_raw ? k_raw : "");
    emit_result(line, y, kernels);
    free(kernels);
    mlx_array_free(y);
}

static void reset_trace(void) {
    g_last_err[0] = '\0';
    if (mlx_synchronize(g_stream) != 0) {
        fprintf(stderr, "sweep-selection: mlx_synchronize failed\n");
        exit(2);
    }
    (void)kernel_trace_take();
}

static int sdpa_call(mlx_array *out, mlx_array q, mlx_array k, mlx_array v, float scale, const char *mode, mlx_array mask) {
#ifdef OLD_SDPA
    return mlx_fast_scaled_dot_product_attention(out, q, k, v, scale, mode, mask, g_none, false, g_stream);
#else
    return mlx_fast_scaled_dot_product_attention(out, q, k, v, scale, -1, mode, mask, g_none, false, g_stream);
#endif
}

static int run_binary_op(const char *op, mlx_array *out, mlx_array a, mlx_array b) {
    if (strcmp(op, "add") == 0) return mlx_add(out, a, b, g_stream);
    if (strcmp(op, "multiply") == 0) return mlx_multiply(out, a, b, g_stream);
    if (strcmp(op, "subtract") == 0) return mlx_subtract(out, a, b, g_stream);
    if (strcmp(op, "divide") == 0) return mlx_divide(out, a, b, g_stream);
    if (strcmp(op, "maximum") == 0) return mlx_maximum(out, a, b, g_stream);
    if (strcmp(op, "minimum") == 0) return mlx_minimum(out, a, b, g_stream);
    if (strcmp(op, "power") == 0) return mlx_power(out, a, b, g_stream);
    fprintf(stderr, "sweep-selection: unknown binary op '%s'\n", op);
    exit(2);
}

static void run_case(const char *line) {
    char op[32] = {0}, dt_s[16] = {0}, mask_s[16] = {0}, form_s[16] = {0}, freqs_s[16] = {0};
    int bits = 0, group = 0, m = 0, n = 0, k = 0;
    int dim = 0, heads = 0, kv = 0, q = 0, keys = 0, offset = 0, rows = 0;

    if (sscanf(line, "qmm dtype=%15s bits=%d group=%d m=%d n=%d k=%d", dt_s, &bits, &group, &m, &n, &k) == 6) {
        mlx_dtype dt = parse_dtype(dt_s);
        uint64_t wseed = ((uint64_t)bits << 32) ^ ((uint64_t)n << 16) ^ (uint64_t)k ^ 0x51a7c3d1ull;
        mlx_array w = make_u32_weights(n, (k * bits) / 32, wseed);
        int gdims[2] = { n, k / group };
        mlx_array scales = make_normal(gdims, 2, dt, 1, 0.01f, XFORM_NONE);
        mlx_array biases = make_normal(gdims, 2, dt, 2, 0.1f, XFORM_NONE);
        int xdims[3] = { 1, m, k };
        mlx_array x = make_normal(xdims, 3, dt, 0, 1.0f, XFORM_NONE);
        reset_trace();
        mlx_array y = mlx_array_new();
        int rc = mlx_quantized_matmul(
            &y, x, w, scales, biases, true,
            (mlx_optional_int){ group, true },
            (mlx_optional_int){ bits, true },
            "affine", g_stream);
        finish_case(line, rc, y);
        mlx_array_free(x);
        mlx_array_free(biases);
        mlx_array_free(scales);
        mlx_array_free(w);
        return;
    }

    if (sscanf(line, "matmul dtype=%15s m=%d n=%d k=%d", dt_s, &m, &n, &k) == 4) {
        mlx_dtype dt = parse_dtype(dt_s);
        int xdims[3] = { 1, m, k };
        int wdims[2] = { n, k };
        mlx_array x = make_normal(xdims, 3, dt, 0, 1.0f, XFORM_NONE);
        mlx_array w_raw = make_normal(wdims, 2, dt, 1, 1.0f, XFORM_NONE);
        mlx_array w = mlx_array_new();
        if (mlx_transpose(&w, w_raw, g_stream) != 0 || mlx_array_eval(w) != 0) {
            fprintf(stderr, "sweep-selection: matmul transpose setup failed\n");
            exit(2);
        }
        reset_trace();
        mlx_array y = mlx_array_new();
        int rc = mlx_matmul(&y, x, w, g_stream);
        finish_case(line, rc, y);
        mlx_array_free(w);
        mlx_array_free(w_raw);
        mlx_array_free(x);
        return;
    }

    if (sscanf(line, "sdpa dtype=%15s dim=%d heads=%d kv=%d q=%d keys=%d mask=%15s",
               dt_s, &dim, &heads, &kv, &q, &keys, mask_s) == 7) {
        mlx_dtype dt = parse_dtype(dt_s);
        int qdims[4] = { 1, heads, q, dim };
        int kvdims[4] = { 1, kv, keys, dim };
        mlx_array qa = make_normal(qdims, 4, dt, 0, 1.0f, XFORM_NONE);
        mlx_array ka = make_normal(kvdims, 4, dt, 1, 1.0f, XFORM_NONE);
        mlx_array va = make_normal(kvdims, 4, dt, 2, 1.0f, XFORM_NONE);
        mlx_array mask = g_none;
        bool own_mask = false;
        const char *mode = "";
        if (strcmp(mask_s, "causal") == 0) {
            mode = "causal";
        } else if (strcmp(mask_s, "bool") == 0 || strcmp(mask_s, "float") == 0) {
            mode = "array";
            own_mask = true;
            int mdims[4] = { 1, 1, q, keys };
            size_t total = (size_t)q * (size_t)keys;
            if (strcmp(mask_s, "bool") == 0) {
                bool *mb = malloc(total + 1);
                if (!mb) exit(2);
                for (int r = 0; r < q; r++) {
                    int lim = (keys - q) + r;
                    for (int c = 0; c < keys; c++) mb[(size_t)r * (size_t)keys + (size_t)c] = (c <= lim);
                }
                mask = mlx_array_new_data(mb, mdims, 4, MLX_BOOL);
                free(mb);
            } else {
                unsigned char *mf = malloc(total * dtype_bytes(dt) + 1);
                if (!mf) exit(2);
                for (int r = 0; r < q; r++) {
                    int lim = (keys - q) + r;
                    for (int c = 0; c < keys; c++) {
                        write_elem(mf, (size_t)r * (size_t)keys + (size_t)c, dt, (c <= lim) ? 0.0f : -1e4f);
                    }
                }
                mask = mlx_array_new_data(mf, mdims, 4, dt);
                free(mf);
            }
            if (mlx_array_eval(mask) != 0) exit(2);
        }
        reset_trace();
        mlx_array y = mlx_array_new();
        float scale = (float)(1.0 / sqrt((double)dim));
        int rc = sdpa_call(&y, qa, ka, va, scale, mode, mask);
        finish_case(line, rc, y);
        if (own_mask) mlx_array_free(mask);
        mlx_array_free(va);
        mlx_array_free(ka);
        mlx_array_free(qa);
        return;
    }

    if (sscanf(line, "rope dtype=%15s dim=%d q=%d offset=%d freqs=%15s",
               dt_s, &dim, &q, &offset, freqs_s) == 5) {
        mlx_dtype dt = parse_dtype(dt_s);
        bool use_freqs = (strcmp(freqs_s, "True") == 0);
        int xdims[4] = { 1, 8, q, dim };
        mlx_array x = make_normal(xdims, 4, dt, 0, 1.0f, XFORM_NONE);
        mlx_array freqs = g_none;
        if (use_freqs) {
            int fdim = dim / 2;
            float *fb = malloc((size_t)fdim * sizeof(float));
            if (!fb) exit(2);
            for (int i = 0; i < fdim; i++) fb[i] = powf(1e4f, (float)(2 * i) / (float)dim);
            freqs = mlx_array_new_data(fb, &fdim, 1, MLX_FLOAT32);
            free(fb);
            if (mlx_array_eval(freqs) != 0) exit(2);
        }
        reset_trace();
        mlx_array y = mlx_array_new();
        mlx_optional_float base = use_freqs ? (mlx_optional_float){ 0.0f, false } : (mlx_optional_float){ 1e6f, true };
        int rc = mlx_fast_rope(&y, x, dim, false, base, 1.0f, offset, freqs, g_stream);
        finish_case(line, rc, y);
        if (use_freqs) mlx_array_free(freqs);
        mlx_array_free(x);
        return;
    }

    if (sscanf(line, "%31s dtype=%15s rows=%d n=%d form=%15s", op, dt_s, &rows, &n, form_s) == 5) {
        mlx_dtype dt = parse_dtype(dt_s);
        enum value_transform xf = (strcmp(op, "power") == 0) ? XFORM_ABS_PLUS_HALF : XFORM_NONE;
        int xdims[3] = { 1, rows, n };
        mlx_array x = make_normal(xdims, 3, dt, 0, 1.0f, xf);
        mlx_array rhs = g_none;
        mlx_array y_full = g_none;
        bool own_y_full = false;
        if (strcmp(form_s, "vs") == 0 || strcmp(form_s, "sv") == 0) {
            rhs = make_scalar(dt, 1.5f);
        } else if (strcmp(form_s, "vv") == 0) {
            rhs = make_normal(xdims, 3, dt, 1, 1.0f, XFORM_NONE);
        } else if (strcmp(form_s, "row") == 0) {
            rhs = make_normal(&n, 1, dt, 1, 1.0f, XFORM_NONE);
        } else if (strcmp(form_s, "odd") == 0) {
            int np1 = n + 1;
            y_full = make_normal(&np1, 1, dt, 1, 1.0f, XFORM_NONE);
            own_y_full = true;
            rhs = mlx_array_new();
            int start[1] = { 1 }, stop[1] = { n + 1 }, stride[1] = { 1 };
            if (mlx_slice(&rhs, y_full, start, 1, stop, 1, stride, 1, g_stream) != 0 || mlx_array_eval(rhs) != 0) {
                fprintf(stderr, "sweep-selection: odd slice setup failed\n");
                exit(2);
            }
        } else {
            fprintf(stderr, "sweep-selection: unknown form '%s'\n", form_s);
            exit(2);
        }
        reset_trace();
        mlx_array y = mlx_array_new();
        int rc = (strcmp(form_s, "sv") == 0) ? run_binary_op(op, &y, rhs, x) : run_binary_op(op, &y, x, rhs);
        finish_case(line, rc, y);
        mlx_array_free(rhs);
        if (own_y_full) mlx_array_free(y_full);
        mlx_array_free(x);
        return;
    }

    if (sscanf(line, "%31s dtype=%15s rows=%d n=%d", op, dt_s, &rows, &n) == 4) {
        mlx_dtype dt = parse_dtype(dt_s);
        enum value_transform xf = (strcmp(op, "log") == 0 || strcmp(op, "sqrt") == 0) ? XFORM_ABS : XFORM_NONE;
        int xdims[3] = { 1, rows, n };
        mlx_array x = make_normal(xdims, 3, dt, 0, 1.0f, xf);
        mlx_array w = g_none;
        bool own_w = false;
        if (strcmp(op, "rms_norm") == 0) {
            w = make_normal(&n, 1, dt, 1, 1.0f, XFORM_NONE);
            own_w = true;
        }
        reset_trace();
        mlx_array y = mlx_array_new();
        int rc = -1;
        if (strcmp(op, "rms_norm") == 0) rc = mlx_fast_rms_norm(&y, x, w, 1e-6f, g_stream);
        else if (strcmp(op, "softmax") == 0) rc = mlx_softmax_axis(&y, x, -1, false, g_stream);
        else if (strcmp(op, "softmax_precise") == 0) rc = mlx_softmax_axis(&y, x, -1, true, g_stream);
        else if (strcmp(op, "logsumexp") == 0) rc = mlx_logsumexp_axis(&y, x, -1, false, g_stream);
        else if (strcmp(op, "argmax") == 0) rc = mlx_argmax_axis(&y, x, -1, false, g_stream);
        else if (strcmp(op, "sum") == 0) rc = mlx_sum_axis(&y, x, -1, false, g_stream);
        else if (strcmp(op, "mean") == 0) rc = mlx_mean_axis(&y, x, -1, false, g_stream);
        else if (strcmp(op, "max") == 0) rc = mlx_max_axis(&y, x, -1, false, g_stream);
        else if (strcmp(op, "tanh") == 0) rc = mlx_tanh(&y, x, g_stream);
        else if (strcmp(op, "sigmoid") == 0) rc = mlx_sigmoid(&y, x, g_stream);
        else if (strcmp(op, "exp") == 0) rc = mlx_exp(&y, x, g_stream);
        else if (strcmp(op, "log") == 0) rc = mlx_log(&y, x, g_stream);
        else if (strcmp(op, "sqrt") == 0) rc = mlx_sqrt(&y, x, g_stream);
        else {
            fprintf(stderr, "sweep-selection: unknown op '%s'\n", op);
            exit(2);
        }
        finish_case(line, rc, y);
        if (own_w) mlx_array_free(w);
        mlx_array_free(x);
        return;
    }

    fprintf(stderr, "sweep-selection: cannot parse case '%s'\n", line);
    exit(2);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <sweep-selection.tsv>\n", argv[0]);
        return 2;
    }
    if (kernel_trace_start() != 0) {
        fprintf(stderr, "sweep-selection: Metal kernel hooks failed to install\n");
        return 2;
    }
    mlx_set_error_handler(on_mlx_error, NULL, NULL);
    init_noise();
    g_stream = mlx_default_gpu_stream_new();
    g_none = mlx_array_new();

    FILE *fp = fopen(argv[1], "r");
    if (!fp) {
        perror(argv[1]);
        return 2;
    }
    char buf[512];
    int count = 0;
    while (fgets(buf, sizeof(buf), fp)) {
        size_t len = strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = '\0';
        if (len == 0 || buf[0] == '#') continue;
        run_case(buf);
        count++;
    }
    fclose(fp);
    printf("#end\t%d\t\n", count);
    mlx_array_free(g_none);
    mlx_stream_free(g_stream);
    return 0;
}

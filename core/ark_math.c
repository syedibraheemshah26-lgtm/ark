#include "ark_core.h"

#include <float.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static int g_threads = 1;

#if defined(__GNUC__) || defined(__clang__)
#define ARK_POPCOUNT64(x) __builtin_popcountll((unsigned long long)(x))
#else
static int ark_popcount64_fallback(uint64_t v)
{
    int n = 0;
    while (v) { v &= v - 1u; ++n; }
    return n;
}
#define ARK_POPCOUNT64(x) ark_popcount64_fallback(x)
#endif

typedef struct {
    size_t   words;
    float    scale;
    uint64_t *bits[8];
    uint64_t *sign;
} ark_xbits_t;

void ark_tern_masks_from_i8(const int8_t *w, size_t rows, size_t cols,
                            uint64_t *pos, uint64_t *neg)
{
    if (!w || !pos || !neg) return;
    size_t words = (cols + 63u) / 64u;
    memset(pos, 0, rows * words * sizeof(uint64_t));
    memset(neg, 0, rows * words * sizeof(uint64_t));
    for (size_t r = 0; r < rows; ++r) {
        const int8_t *row = w + r * cols;
        uint64_t *p = pos + r * words;
        uint64_t *n = neg + r * words;
        for (size_t c = 0; c < cols; ++c) {
            int8_t v = row[c];
            if (v > 0) p[c >> 6] |= 1ULL << (c & 63u);
            else if (v < 0) n[c >> 6] |= 1ULL << (c & 63u);
        }
    }
}

static int ark_xbits_build(const float *x, size_t n, ark_xbits_t *xb)
{
    if (!x || !xb || n == 0) return -1;
    size_t words = (n + 63u) / 64u;
    uint64_t *mem = (uint64_t *)calloc(words * 9u, sizeof(uint64_t));
    if (!mem) return -1;
    memset(xb, 0, sizeof(*xb));
    xb->words = words;
    for (int b = 0; b < 8; ++b) xb->bits[b] = mem + (size_t)b * words;
    xb->sign = mem + 8u * words;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > mx) mx = a;
    }
    xb->scale = mx > 1e-12f ? mx / 127.0f : 1.0f;
    for (size_t i = 0; i < n; ++i) {
        long q = lrintf(x[i] / xb->scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        uint64_t mag = (uint64_t)(q < 0 ? -q : q);
        uint64_t bit = 1ULL << (i & 63u);
        if (q < 0) xb->sign[i >> 6] |= bit;
        for (int b = 0; b < 8; ++b)
            if (mag & (1ULL << b)) xb->bits[b][i >> 6] |= bit;
    }
    return 0;
}

static void ark_xbits_free(ark_xbits_t *xb)
{
    if (xb && xb->bits[0]) free(xb->bits[0]);
    if (xb) memset(xb, 0, sizeof(*xb));
}

static float ark_bitslice_dot(const uint64_t *pos, const uint64_t *neg,
                              const ark_xbits_t *xb)
{
    int64_t total = 0;
    for (size_t w = 0; w < xb->words; ++w) {
        uint64_t s = xb->sign[w];
        uint64_t p = pos[w], n = neg[w];
        uint64_t plus = (p & ~s) | (n & s);
        uint64_t minus = (n & ~s) | (p & s);
        int64_t word = 0;
        for (int b = 0; b < 8; ++b) {
            int64_t d = (int64_t)ARK_POPCOUNT64(plus & xb->bits[b][w]) -
                        (int64_t)ARK_POPCOUNT64(minus & xb->bits[b][w]);
            word += d << b;
        }
        total += word;
    }
    return (float)total * xb->scale;
}

static int ark_ensure_mask_buffers(ark_model_t *m, size_t need_words)
{
    if (!m || need_words == 0) return -1;
    if (need_words <= m->mm_mask_cap &&
        m->mm_pos[0] && m->mm_neg[0] && m->mm_pos[1] && m->mm_neg[1])
        return 0;
    uint64_t *p0 = (uint64_t *)realloc(m->mm_pos[0], need_words * sizeof(uint64_t));
    uint64_t *n0 = (uint64_t *)realloc(m->mm_neg[0], need_words * sizeof(uint64_t));
    uint64_t *p1 = (uint64_t *)realloc(m->mm_pos[1], need_words * sizeof(uint64_t));
    uint64_t *n1 = (uint64_t *)realloc(m->mm_neg[1], need_words * sizeof(uint64_t));
    if (!p0 || !n0 || !p1 || !n1) {
        free(p0); free(n0); free(p1); free(n1);
        m->mm_pos[0] = m->mm_pos[1] = NULL;
        m->mm_neg[0] = m->mm_neg[1] = NULL;
        m->mm_mask_cap = 0;
        return -1;
    }
    m->mm_pos[0] = p0; m->mm_neg[0] = n0;
    m->mm_pos[1] = p1; m->mm_neg[1] = n1;
    m->mm_mask_cap = need_words;
    return 0;
}

int ark_default_threads(void)
{
#if defined(_OPENMP)
    int n = omp_get_num_procs();
    return n > 0 ? n : 1;
#else
    return 1;
#endif
}

void ark_set_threads(int n)
{
    if (n < 1) n = 1;
    if (n > ARK_MAX_THREADS) n = ARK_MAX_THREADS;
    g_threads = n;
#if defined(_OPENMP)
    omp_set_dynamic(0);
    omp_set_num_threads(n);
#endif
}

int ark_get_threads(void)
{
    return g_threads;
}

/* ------------------------------------------------------------------ */
/* Quantization                                                        */
/* ------------------------------------------------------------------ */

size_t ark_row_stride(int quant, size_t cols)
{
    switch (quant) {
    case ARK_Q_TERNARY: return (cols + 4u) / 5u;
    case ARK_Q_INT4:    return (cols + 1u) / 2u;
    default:            return cols * sizeof(float);
    }
}

int ark_code_min(int quant)
{
    if (quant == ARK_Q_TERNARY) return -1;
    if (quant == ARK_Q_INT4) return -8;
    return 0;
}

int ark_code_max(int quant)
{
    if (quant == ARK_Q_TERNARY) return 1;
    if (quant == ARK_Q_INT4) return 7;
    return 0;
}

static const int POW3[5] = {1, 3, 9, 27, 81};
static uint8_t g_tern_lut[256][5];
static int g_tern_ready;

static void ensure_tern_lut(void)
{
    if (g_tern_ready) return;
    for (int b = 0; b < 256; ++b) {
        int v = b;
        for (int d = 0; d < 5; ++d) {
            g_tern_lut[b][d] = (uint8_t)(v % 3);
            v /= 3;
        }
    }
    g_tern_ready = 1;
}

int ark_unpack_code(const uint8_t *row, int quant, size_t col)
{
    if (quant == ARK_Q_TERNARY) {
        ensure_tern_lut();
        return (int)g_tern_lut[row[col / 5u]][col % 5u] - 1;
    }
    if (quant == ARK_Q_INT4) {
        uint8_t b = row[col / 2u];
        int nib = (col & 1u) ? (b >> 4) : (b & 0x0Fu);
        return nib - 8;
    }
    return 0;
}

void ark_pack_code(uint8_t *row, int quant, size_t col, int code)
{
    if (quant == ARK_Q_TERNARY) {
        ensure_tern_lut();
        size_t byte = col / 5u;
        int d = (int)(col % 5u);
        int cur = g_tern_lut[row[byte]][d];
        int digit = code + 1;
        row[byte] = (uint8_t)(row[byte] + (digit - cur) * POW3[d]);
        return;
    }
    if (quant == ARK_Q_INT4) {
        size_t byte = col / 2u;
        int shift = (col & 1u) ? 4 : 0;
        uint8_t nib = (uint8_t)(code + 8);
        row[byte] = (uint8_t)((row[byte] & (0x0Fu << (shift ? 0 : 4))) |
                              (nib << shift));
    }
}

float ark_row_scale(const ark_model_t *m, const ark_tensor_entry_t *t, size_t row)
{
    if (t->quant == ARK_Q_FP32 || t->scale_count == 0) return 1.0f;
    const float *s = (const float *)(const void *)(m->map + t->scale_off);
    if (row >= t->scale_count) row = t->scale_count - 1u;
    return s[row];
}

void ark_unpack_tile(const ark_model_t *m, const ark_tensor_entry_t *t,
                     size_t row0, size_t nrows, int8_t *out)
{
    ark_lazy_init_rows((ark_model_t *)(uintptr_t)m, t, row0, nrows);
    size_t cols = t->row_len;
    size_t stride = ark_row_stride((int)t->quant, cols);
    const uint8_t *base = m->map + t->data_off + row0 * stride;

    if (t->quant == ARK_Q_TERNARY) {
        ensure_tern_lut();
        for (size_t r = 0; r < nrows; ++r) {
            const uint8_t *row = base + r * stride;
            int8_t *dst = out + r * cols;
            size_t c = 0;
            for (; c + 5 <= cols; c += 5) {
                const uint8_t *lut = g_tern_lut[row[c / 5u]];
                dst[c] = (int8_t)(lut[0] - 1);
                dst[c + 1] = (int8_t)(lut[1] - 1);
                dst[c + 2] = (int8_t)(lut[2] - 1);
                dst[c + 3] = (int8_t)(lut[3] - 1);
                dst[c + 4] = (int8_t)(lut[4] - 1);
            }
            for (; c < cols; ++c) dst[c] = (int8_t)ark_unpack_code(row, ARK_Q_TERNARY, c);
        }
        return;
    }
    if (t->quant == ARK_Q_INT4) {
        for (size_t r = 0; r < nrows; ++r) {
            const uint8_t *row = base + r * stride;
            int8_t *dst = out + r * cols;
            size_t c = 0;
            for (; c + 2 <= cols; c += 2) {
                uint8_t b = row[c / 2u];
                dst[c] = (int8_t)((b & 0x0Fu) - 8);
                dst[c + 1] = (int8_t)((b >> 4) - 8);
            }
            if (c < cols) dst[c] = (int8_t)((row[c / 2u] & 0x0Fu) - 8);
        }
        return;
    }
    for (size_t r = 0; r < nrows; ++r) {
        const uint8_t *row = base + r * stride;
        const float *fp = (const float *)(const void *)row;
        int8_t *dst = out + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            float v = fp[c];
            dst[c] = (int8_t)(v > 127.0f ? 127.0f : (v < -128.0f ? -128.0f : v));
        }
    }
}

void ark_unpack_codes(const uint8_t *codes, int quant, size_t rows, size_t cols,
                      int8_t *out)
{
    if (!codes || !out) return;
    size_t stride = ark_row_stride(quant, cols);
    if (quant == ARK_Q_TERNARY) {
        ensure_tern_lut();
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t *row = codes + r * stride;
            int8_t *dst = out + r * cols;
            size_t c = 0;
            for (; c + 5 <= cols; c += 5) {
                const uint8_t *lut = g_tern_lut[row[c / 5u]];
                dst[c] = (int8_t)(lut[0] - 1);
                dst[c + 1] = (int8_t)(lut[1] - 1);
                dst[c + 2] = (int8_t)(lut[2] - 1);
                dst[c + 3] = (int8_t)(lut[3] - 1);
                dst[c + 4] = (int8_t)(lut[4] - 1);
            }
            for (; c < cols; ++c)
                dst[c] = (int8_t)ark_unpack_code(row, ARK_Q_TERNARY, c);
        }
        return;
    }
    if (quant == ARK_Q_INT4) {
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t *row = codes + r * stride;
            int8_t *dst = out + r * cols;
            size_t c = 0;
            for (; c + 2 <= cols; c += 2) {
                uint8_t b = row[c / 2u];
                dst[c] = (int8_t)((b & 0x0Fu) - 8);
                dst[c + 1] = (int8_t)((b >> 4) - 8);
            }
            if (c < cols) dst[c] = (int8_t)((row[c / 2u] & 0x0Fu) - 8);
        }
        return;
    }
    memcpy(out, codes, rows * cols);
}

void ark_capture_begin(ark_model_t *m, int tensor, size_t row0, size_t rows,
                       size_t cols)
{
    if (!m) return;
    free(m->cap_x);
    free(m->cap_y);
    m->cap_x = (float *)calloc(cols ? cols : 1u, sizeof(float));
    m->cap_y = (float *)calloc(rows ? rows : 1u, sizeof(float));
    m->cap_tensor = tensor;
    m->cap_row0 = row0;
    m->cap_rows = rows;
    m->cap_cols = cols;
    m->cap_has_x = 0;
    m->cap_has_y = 0;
}

void ark_capture_clear(ark_model_t *m)
{
    if (!m) return;
    m->cap_tensor = -1;
    m->cap_has_x = 0;
    m->cap_has_y = 0;
}

void ark_capture_rows(ark_model_t *m, const ark_tensor_entry_t *t, size_t row0,
                      size_t nrows, const float *x, const float *y)
{
    if (!m || !t || m->cap_tensor < 0) return;
    if (t != &m->tensors[m->cap_tensor]) return;
    if (m->cap_x && x && !m->cap_has_x) {
        memcpy(m->cap_x, x, m->cap_cols * sizeof(float));
        m->cap_has_x = 1;
    }
    if (!m->cap_y || !y) return;
    size_t lo = row0 > m->cap_row0 ? row0 : m->cap_row0;
    size_t hi = row0 + nrows;
    size_t cap_hi = m->cap_row0 + m->cap_rows;
    if (hi > cap_hi) hi = cap_hi;
    for (size_t r = lo; r < hi; ++r) {
        m->cap_y[r - m->cap_row0] = y[r - row0];
        m->cap_has_y = 1;
    }
}

void ark_capture_scalar(ark_model_t *m, const ark_tensor_entry_t *t, size_t row,
                        const float *x, size_t n, float y)
{
    if (!m || !t || m->cap_tensor < 0) return;
    if (t != &m->tensors[m->cap_tensor]) return;
    if (m->cap_x && x && !m->cap_has_x) {
        size_t nn = n < m->cap_cols ? n : m->cap_cols;
        memcpy(m->cap_x, x, nn * sizeof(float));
        m->cap_has_x = 1;
    }
    if (m->cap_y && row >= m->cap_row0 && row < m->cap_row0 + m->cap_rows) {
        m->cap_y[row - m->cap_row0] = y;
        m->cap_has_y = 1;
    }
}

int ark_capture_ready(const ark_model_t *m)
{
    return m && m->cap_has_x && m->cap_has_y;
}

void ark_embed_row(const ark_model_t *m, const ark_tensor_entry_t *t,
                   size_t row, float *out)
{
    ark_lazy_init_rows((ark_model_t *)(uintptr_t)m, t, row, 1);
    size_t cols = t->row_len;
    size_t stride = ark_row_stride((int)t->quant, cols);
    const uint8_t *p = m->map + t->data_off + row * stride;
    if (t->quant == ARK_Q_FP32) {
        memcpy(out, p, cols * sizeof(float));
        return;
    }
    float scale = ark_row_scale(m, t, row);
    if (t->quant == ARK_Q_TERNARY) {
        ensure_tern_lut();
        size_t c = 0;
        for (; c + 5 <= cols; c += 5) {
            const uint8_t *lut = g_tern_lut[p[c / 5u]];
            out[c] = scale * (float)(lut[0] - 1);
            out[c + 1] = scale * (float)(lut[1] - 1);
            out[c + 2] = scale * (float)(lut[2] - 1);
            out[c + 3] = scale * (float)(lut[3] - 1);
            out[c + 4] = scale * (float)(lut[4] - 1);
        }
        for (; c < cols; ++c)
            out[c] = scale * (float)ark_unpack_code(p, ARK_Q_TERNARY, c);
        return;
    }
    if (t->quant == ARK_Q_INT4) {
        size_t c = 0;
        for (; c + 2 <= cols; c += 2) {
            uint8_t b = p[c / 2u];
            out[c] = scale * (float)((b & 0x0Fu) - 8);
            out[c + 1] = scale * (float)((b >> 4) - 8);
        }
        if (c < cols) out[c] = scale * (float)((p[c / 2u] & 0x0Fu) - 8);
        return;
    }
}

/* ------------------------------------------------------------------ */
/* Streaming matmul (the "chocolate drip")                             */
/* ------------------------------------------------------------------ */

static void unpack_rows_quant(const ark_model_t *m, const ark_tensor_entry_t *t,
                              size_t row0, size_t nrows, int8_t *out)
{
    ark_unpack_tile(m, t, row0, nrows, out);
}

float ark_dot_i8_f32(const int8_t *w, const float *x, size_t n)
{
    if (!w || !x || n == 0) return 0.0f;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    size_t c = 0;
    for (; c + 8 <= n; c += 8) {
        __m128i bytes = _mm_loadl_epi64((const __m128i *)(const void *)(w + c));
        __m256i vi = _mm256_cvtepi8_epi32(bytes);
        __m256 vf = _mm256_cvtepi32_ps(vi);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(vf, _mm256_loadu_ps(x + c)));
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    float sum = lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                lanes[4] + lanes[5] + lanes[6] + lanes[7];
    for (; c < n; ++c) sum += (float)w[c] * x[c];
    return sum;
#elif defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t c = 0;
    for (; c + 8 <= n; c += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(w + c));
        int32x4_t lo = vmovl_s16(vget_low_s16(w16));
        int32x4_t hi = vmovl_s16(vget_high_s16(w16));
        acc = vmlaq_f32(acc, vcvtq_f32_s32(lo), vld1q_f32(x + c));
        acc = vmlaq_f32(acc, vcvtq_f32_s32(hi), vld1q_f32(x + c + 4));
    }
    float32x2_t pair = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    float sum = vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
    for (; c < n; ++c) sum += (float)w[c] * x[c];
    return sum;
#else
    float acc = 0.0f;
#pragma omp simd reduction(+:acc)
    for (size_t c = 0; c < n; ++c) acc += (float)w[c] * x[c];
    return acc;
#endif
}

float ark_dot_i8_f32_idx(const int8_t *w, const float *x, const int *idx, size_t nidx)
{
    float acc = 0.0f;
    for (size_t j = 0; j < nidx; ++j) {
        int c = idx[j];
        acc += (float)w[c] * x[c];
    }
    return acc;
}

static void capture_matmul_rows(ark_model_t *m, ark_tensor_entry_t *t,
                                size_t row0, size_t nrows,
                                const float *x, const float *y)
{
    ark_capture_rows(m, t, row0, nrows, x, y);
}

/* Bit-sliced ternary matmul: the weight tile is converted once into twin
   +1/-1 masks; activation magnitudes become eight bit planes.  Each 64-wide
   chunk is then 16 popcounts instead of 64 float multiplies. */
static int ark_matmul_ternary(ark_model_t *m, ark_tensor_entry_t *t,
                              const float *x, float *y)
{
    size_t rows = ark_tensor_rows(t);
    size_t cols = ark_tensor_cols(t);
    if (!m || !x || !y || rows == 0 || cols == 0) return -1;
    ark_xbits_t xb;
    if (ark_xbits_build(x, cols, &xb) < 0) return -1;

    size_t stride = ark_row_stride((int)t->quant, cols);
    size_t tile_bytes = m->tile_bytes ? m->tile_bytes : ARK_TILE_BYTES;
    size_t tile_rows = tile_bytes / (stride ? stride : 1u);
    if (tile_rows == 0) tile_rows = 1;
    if (tile_rows > rows) tile_rows = rows;
    size_t words = (cols + 63u) / 64u;
    if (ark_ensure_mask_buffers(m, tile_rows * words) < 0) {
        ark_xbits_free(&xb);
        return -1;
    }

    size_t need = tile_rows * cols;
    if (need > m->mm_cap) {
        int8_t *a = (int8_t *)realloc(m->mm_buf[0], need);
        int8_t *b = (int8_t *)realloc(m->mm_buf[1], need);
        if (a) m->mm_buf[0] = a;
        if (b) m->mm_buf[1] = b;
        if (a && b) m->mm_cap = need;
    }
    int8_t *buf[2] = { m->mm_buf[0], m->mm_buf[1] };
    int local_buf = 0;
    if (!buf[0] || !buf[1] || m->mm_cap < need) {
        buf[0] = (int8_t *)malloc(need ? need : 1u);
        buf[1] = (int8_t *)malloc(need ? need : 1u);
        local_buf = 1;
    }
    if (!buf[0] || !buf[1]) {
        free(buf[0]); free(buf[1]);
        ark_xbits_free(&xb);
        return -1;
    }

    int tid = (int)(t - m->tensors);
    if (m->cache.budget_bytes > 0) {
        for (size_t done = 0; done < rows; ) {
            size_t n = (rows - done < tile_rows) ? rows - done : tile_rows;
            const uint64_t *pos = ark_cache_get_ternary(m, tid, done, n, cols, NULL);
            const uint64_t *neg = NULL;
            if (pos) {
                pos = ark_cache_get_ternary(m, tid, done, n, cols, &neg);
            }
            int cached = pos != NULL;
            if (!cached) {
                const int8_t *cur = ark_cache_get(m, tid, done, n, cols);
                if (!cur) {
                    ark_unpack_tile(m, t, done, n, buf[0]);
                    ark_cache_put(m, tid, done, n, cols, buf[0]);
                    cur = buf[0];
                }
                ark_tern_masks_from_i8(cur, n, cols, m->mm_pos[0], m->mm_neg[0]);
                pos = m->mm_pos[0];
                neg = m->mm_neg[0];
            }
#pragma omp parallel for schedule(static) if(n > 64)
            for (long long rr = 0; rr < (long long)n; ++rr) {
                float scale = ark_row_scale(m, t, done + (size_t)rr);
                y[done + (size_t)rr] = ark_bitslice_dot(
                    pos + (size_t)rr * words, neg + (size_t)rr * words, &xb) * scale;
            }
            capture_matmul_rows(m, t, done, n, x, y + done);
            if (!cached)
                ark_madvise_drop((void *)(m->map + t->data_off + done * stride),
                                 n * stride);
            done += n;
        }
        if (local_buf) { free(buf[0]); free(buf[1]); }
        ark_xbits_free(&xb);
        return 0;
    }

    size_t n = rows < tile_rows ? rows : tile_rows;
    ark_unpack_tile(m, t, 0, n, buf[0]);
    ark_tern_masks_from_i8(buf[0], n, cols, m->mm_pos[0], m->mm_neg[0]);
    int front = 0;
    for (size_t done = 0; done < rows; ) {
        size_t next0 = done + n;
        size_t nn = (next0 < rows) ? ((rows - next0 < tile_rows) ? rows - next0 : tile_rows) : 0;
        if (nn > 0) {
            ark_unpack_tile(m, t, next0, nn, buf[front ^ 1]);
            ark_tern_masks_from_i8(buf[front ^ 1], nn, cols,
                                   m->mm_pos[front ^ 1], m->mm_neg[front ^ 1]);
        }
        const uint64_t *pos = m->mm_pos[front];
        const uint64_t *neg = m->mm_neg[front];
#pragma omp parallel for schedule(static) if(n > 64)
        for (long long rr = 0; rr < (long long)n; ++rr) {
            float scale = ark_row_scale(m, t, done + (size_t)rr);
            y[done + (size_t)rr] = ark_bitslice_dot(
                pos + (size_t)rr * words, neg + (size_t)rr * words, &xb) * scale;
        }
        capture_matmul_rows(m, t, done, n, x, y + done);
        ark_madvise_drop((void *)(m->map + t->data_off + done * stride), n * stride);
        front ^= 1;
        done += n;
        n = nn;
    }
    if (local_buf) { free(buf[0]); free(buf[1]); }
    ark_xbits_free(&xb);
    return 0;
}

void ark_matmul(ark_model_t *m, ark_tensor_entry_t *t, const float *x, float *y)
{
    size_t rows = ark_tensor_rows(t);
    size_t cols = ark_tensor_cols(t);
    if (rows == 0 || cols == 0) return;

    if (t->quant == ARK_Q_FP32) {
        const float *w = (const float *)(const void *)(m->map + t->data_off);
        ark_matmul_f32(w, x, y, rows, cols);
        capture_matmul_rows(m, t, 0, rows, x, y);
        ark_madvise_drop((void *)(m->map + t->data_off), t->packed_bytes);
        return;
    }

    /* Hot cached tiles use the AVX2/NEON int8 dot; cold streamed tiles use
       the bit-slice POPCNT path so unpacking and ternary decode stay fused. */
    if (t->quant == ARK_Q_TERNARY && m->cache.budget_bytes == 0 &&
        ark_matmul_ternary(m, t, x, y) == 0)
        return;

    size_t stride = ark_row_stride((int)t->quant, cols);
    size_t tile_bytes = m->tile_bytes ? m->tile_bytes : ARK_TILE_BYTES;
    size_t tile_rows = tile_bytes / (stride ? stride : 1u);
    if (tile_rows == 0) tile_rows = 1;
    if (tile_rows > rows) tile_rows = rows;
    int tid = (int)(t - m->tensors);

    size_t need = tile_rows * cols;
    if (need > m->mm_cap) {
        int8_t *a = (int8_t *)realloc(m->mm_buf[0], need);
        int8_t *b = (int8_t *)realloc(m->mm_buf[1], need);
        if (a) m->mm_buf[0] = a;
        if (b) m->mm_buf[1] = b;
        if (a && b) m->mm_cap = need;
    }
    int8_t *buf[2] = { m->mm_buf[0], m->mm_buf[1] };
    int local_buf = 0;
    if (!buf[0] || !buf[1] || m->mm_cap < need) {
        buf[0] = (int8_t *)malloc(need);
        buf[1] = (int8_t *)malloc(need);
        local_buf = 1;
    }
    if (!buf[0] || !buf[1]) {
        free(buf[0]);
        free(buf[1]);
        int8_t *one = (int8_t *)malloc(cols);
        if (!one) return;
        for (size_t r = 0; r < rows; ++r) {
            ark_unpack_tile(m, t, r, 1, one);
            float scale = ark_row_scale(m, t, r);
            y[r] = ark_dot_i8_f32(one, x, cols) * scale;
        }
        free(one);
        return;
    }

    if (m->cache.budget_bytes > 0) {
        for (size_t done = 0; done < rows; ) {
            size_t n = (rows - done < tile_rows) ? rows - done : tile_rows;
            const int8_t *cur = ark_cache_get(m, tid, done, n, cols);
            int cached = cur != NULL;
            if (!cached) {
                unpack_rows_quant(m, t, done, n, buf[0]);
                ark_cache_put(m, tid, done, n, cols, buf[0]);
                cur = buf[0];
            }
#pragma omp parallel for schedule(static) if(n > 64)
            for (long long rr = 0; rr < (long long)n; ++rr) {
                const int8_t *row = cur + (size_t)rr * cols;
                float scale = ark_row_scale(m, t, done + (size_t)rr);
                y[done + (size_t)rr] = ark_dot_i8_f32(row, x, cols) * scale;
            }
            capture_matmul_rows(m, t, done, n, x, y + done);
            if (!cached)
                ark_madvise_drop((void *)(m->map + t->data_off + done * stride),
                                 n * stride);
            done += n;
        }
        if (local_buf) { free(buf[0]); free(buf[1]); }
        return;
    }

    size_t n = rows < tile_rows ? rows : tile_rows;
    unpack_rows_quant(m, t, 0, n, buf[0]);

    int front = 0;
    for (size_t done = 0; done < rows; ) {
        size_t next0 = done + n;
        size_t nn = (next0 < rows) ? ((rows - next0 < tile_rows) ? rows - next0 : tile_rows) : 0;
        if (nn > 0) unpack_rows_quant(m, t, next0, nn, buf[front ^ 1]);

        int8_t *cur = buf[front];
#pragma omp parallel for schedule(static) if(n > 64)
        for (long long rr = 0; rr < (long long)n; ++rr) {
            const int8_t *row = cur + (size_t)rr * cols;
            float scale = ark_row_scale(m, t, done + (size_t)rr);
            y[done + (size_t)rr] = ark_dot_i8_f32(row, x, cols) * scale;
        }
        capture_matmul_rows(m, t, done, n, x, y + done);
        ark_madvise_drop((void *)(m->map + t->data_off + done * stride),
                         n * stride);
        front ^= 1;
        done += n;
        n = nn;
    }

    if (local_buf) {
        free(buf[0]);
        free(buf[1]);
    }
}

void ark_matmul_hot(ark_model_t *m, ark_tensor_entry_t *t, const float *x, float *y,
                    const int *idx, size_t nidx)
{
    if (!idx || nidx == 0) {
        ark_matmul(m, t, x, y);
        return;
    }
    size_t rows = ark_tensor_rows(t);
    size_t cols = ark_tensor_cols(t);
    if (rows == 0 || cols == 0) return;

    if (t->quant == ARK_Q_FP32) {
        const float *w = (const float *)(const void *)(m->map + t->data_off);
#pragma omp parallel for schedule(static) if(rows > 64)
        for (long long rr = 0; rr < (long long)rows; ++rr) {
            const float *row = w + (size_t)rr * cols;
            float acc = 0.0f;
            for (size_t j = 0; j < nidx; ++j) {
                int c = idx[j];
                acc += row[c] * x[c];
            }
            y[rr] = acc;
        }
        capture_matmul_rows(m, t, 0, rows, x, y);
        ark_madvise_drop((void *)(m->map + t->data_off), t->packed_bytes);
        return;
    }

    size_t stride = ark_row_stride((int)t->quant, cols);
    size_t tile_bytes = m->tile_bytes ? m->tile_bytes : ARK_TILE_BYTES;
    size_t tile_rows = tile_bytes / (stride ? stride : 1u);
    if (tile_rows == 0) tile_rows = 1;
    if (tile_rows > rows) tile_rows = rows;
    int tid = (int)(t - m->tensors);

    size_t need = tile_rows * cols;
    int8_t *buf = (int8_t *)malloc(need ? need : 1u);
    if (!buf) {
        ark_matmul(m, t, x, y);
        return;
    }
    for (size_t done = 0; done < rows; ) {
        size_t nr = (rows - done < tile_rows) ? rows - done : tile_rows;
        const int8_t *cur = NULL;
        int cached = 0;
        if (m->cache.budget_bytes > 0)
            cur = ark_cache_get(m, tid, done, nr, cols);
        if (cur) {
            cached = 1;
        } else {
            ark_unpack_tile(m, t, done, nr, buf);
            if (m->cache.budget_bytes > 0)
                ark_cache_put(m, tid, done, nr, cols, buf);
            cur = buf;
        }
#pragma omp parallel for schedule(static) if(nr > 64)
        for (long long rr = 0; rr < (long long)nr; ++rr) {
            const int8_t *row = cur + (size_t)rr * cols;
            float scale = ark_row_scale(m, t, done + (size_t)rr);
            y[done + (size_t)rr] = ark_dot_i8_f32_idx(row, x, idx, nidx) * scale;
        }
        capture_matmul_rows(m, t, done, nr, x, y + done);
        if (!cached)
            ark_madvise_drop((void *)(m->map + t->data_off + done * stride),
                             nr * stride);
        done += nr;
    }
    free(buf);
}

void ark_matvec_rows(ark_model_t *m, ark_tensor_entry_t *t, size_t row0, size_t nrows,
                     const float *x, float *y)
{
    if (!m || !t || nrows == 0) return;
    size_t cols = ark_tensor_cols(t);
    size_t rows = ark_tensor_rows(t);
    if (row0 >= rows) return;
    if (row0 + nrows > rows) nrows = rows - row0;
    size_t stride = ark_row_stride((int)t->quant, cols);
    if (t->quant == ARK_Q_FP32) {
        const float *w = (const float *)(const void *)(m->map + t->data_off);
        for (size_t r = 0; r < nrows; ++r) {
            const float *row = w + (row0 + r) * cols;
            float acc = 0.0f;
#pragma omp simd reduction(+:acc)
            for (size_t c = 0; c < cols; ++c) acc += row[c] * x[c];
            y[r] = acc;
        }
        return;
    }
    size_t need = nrows * cols;
    if (need == 0) need = 1;
    int8_t *tmp = (int8_t *)malloc(need);
    if (!tmp) return;
    ark_unpack_tile(m, t, row0, nrows, tmp);
    for (size_t r = 0; r < nrows; ++r) {
        float scale = ark_row_scale(m, t, row0 + r);
        y[r] = ark_dot_i8_f32(tmp + r * cols, x, cols) * scale;
    }
    free(tmp);
    (void)stride;
}

void ark_matmul_f32(const float *w, const float *x, float *y, size_t rows, size_t cols)
{
#pragma omp parallel for schedule(static) if(rows > 64)
    for (long long rr = 0; rr < (long long)rows; ++rr) {
        const float *row = w + (size_t)rr * cols;
        float acc = 0.0f;
#pragma omp simd reduction(+:acc)
        for (size_t c = 0; c < cols; ++c) acc += row[c] * x[c];
        y[rr] = acc;
    }
}

void ark_matmul_f32_nt(const float *w, const float *x, float *y, size_t rows, size_t cols)
{
    /* w is [cols, rows] row-major; produce [rows]. */
#pragma omp parallel for schedule(static) if(rows > 64)
    for (long long r = 0; r < (long long)rows; ++r) y[r] = 0.0f;
    for (size_t c = 0; c < cols; ++c) {
        float xv = x[c];
        const float *row = w + c * rows;
        for (size_t r = 0; r < rows; ++r) y[r] += xv * row[r];
    }
}

/* ------------------------------------------------------------------ */
/* Activations and norms                                               */
/* ------------------------------------------------------------------ */

void ark_rmsnorm(const float *x, const float *w, float *y, size_t d)
{
    double ss = 0.0;
    for (size_t i = 0; i < d; ++i) ss += (double)x[i] * (double)x[i];
    float rms = (float)(1.0 / sqrt(ss / (double)(d ? d : 1u) + 1e-5));
    for (size_t i = 0; i < d; ++i) y[i] = x[i] * rms * (w ? w[i] : 1.0f);
}

float ark_dot(const float *a, const float *b, size_t n)
{
    float acc = 0.0f;
#pragma omp simd reduction(+:acc)
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

float ark_sigmoidf(float x)
{
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

float ark_siluf(float x)
{
    return x * ark_sigmoidf(x);
}

float ark_phi(float x)
{
    /* 1 + ELU(x): strictly positive, the paper's default feature map. */
    return x > 0.0f ? 1.0f + x : expf(x);
}

/* ------------------------------------------------------------------ */
/* RNG and sampling                                                    */
/* ------------------------------------------------------------------ */

uint64_t ark_splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

int ark_sign_at(uint64_t seed, uint64_t step, uint64_t tile, uint64_t elem)
{
    uint64_t h = seed;
    h ^= ark_splitmix64(step + 0x9E3779B97F4A7C15ULL);
    h ^= ark_splitmix64(tile + 0xD1B54A32D192ED03ULL);
    h ^= ark_splitmix64(elem + 0x94D049BB133111EBULL);
    return (ark_splitmix64(h) & 1ULL) ? 1 : -1;
}

int ark_orth_sign(uint64_t seed, uint64_t step, uint64_t tile, uint64_t elem, int k)
{
    static const int H[ARK_MEZO_K][ARK_MEZO_K] = {
        { 1,  1,  1,  1},
        { 1, -1,  1, -1},
        { 1,  1, -1, -1},
        { 1, -1, -1,  1}
    };
    if (k < 0 || k >= ARK_MEZO_K) k = 0;
    int base = ark_sign_at(seed, step, tile, elem / ARK_MEZO_K);
    return base * H[k][elem % ARK_MEZO_K];
}

int ark_z_at(uint64_t seed, uint64_t step, uint64_t tile, uint64_t elem, int sparse)
{
    uint64_t h = seed;
    h ^= ark_splitmix64(step + 0x9E3779B97F4A7C15ULL);
    h ^= ark_splitmix64(tile + 0xD1B54A32D192ED03ULL);
    h ^= ark_splitmix64(elem + 0x94D049BB133111EBULL);
    uint64_t r = ark_splitmix64(h);
    if (sparse && ((r >> 8) & 7ULL) != 0ULL) return 0;
    return (r & 1ULL) ? 1 : -1;
}

float ark_softmax_topk(const float *logits, size_t n, float temp, int top_k,
                       uint64_t *rng)
{
    if (n == 0) return -1.0f;
    if (temp <= 0.0f) temp = 1.0f;
    if (top_k <= 0 || (size_t)top_k > n) top_k = (int)n;

    float *scaled = (float *)malloc(n * sizeof(float));
    if (!scaled) return 0.0f;
    float mx = -FLT_MAX;
    for (size_t i = 0; i < n; ++i) {
        scaled[i] = logits[i] / temp;
        if (scaled[i] > mx) mx = scaled[i];
    }

    /* Keep only the top-k logits (selection is fine for demo vocab sizes). */
    if ((size_t)top_k < n) {
        float thresh = -FLT_MAX;
        float *tmp = (float *)malloc(n * sizeof(float));
        if (tmp) {
            memcpy(tmp, scaled, n * sizeof(float));
            for (int k = 0; k < top_k; ++k) {
                size_t bi = 0;
                for (size_t i = 1; i < n; ++i) if (tmp[i] > tmp[bi]) bi = i;
                thresh = tmp[bi];
                tmp[bi] = -FLT_MAX;
            }
            free(tmp);
            for (size_t i = 0; i < n; ++i)
                if (scaled[i] < thresh) scaled[i] = -FLT_MAX;
        }
    }

    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (scaled[i] == -FLT_MAX) { scaled[i] = 0.0f; continue; }
        scaled[i] = expf(scaled[i] - mx);
        sum += (double)scaled[i];
    }
    if (sum <= 0.0) {
        free(scaled);
        return 0.0f;
    }

    uint64_t r = ark_splitmix64(*rng + 0x9E3779B97F4A7C15ULL);
    *rng = r;
    double target = (double)(r >> 11) / (double)(1ULL << 53) * sum;
    double acc = 0.0;
    size_t pick = n - 1u;
    for (size_t i = 0; i < n; ++i) {
        acc += (double)scaled[i];
        if (acc >= target) { pick = i; break; }
    }
    free(scaled);
    return (float)pick;
}

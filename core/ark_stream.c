#if !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#define _POSIX_C_SOURCE 200809L

#include "ark_core.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/mman.h>
#include <unistd.h>
#define ARK_HAVE_MMAP 1
#endif

#if defined(__linux__)
#include <sys/resource.h>
#endif

#define ARK_MEZO_EPS_F32 1e-3f
#define ARK_ALIGN64(x) (((x) + 63u) & ~(size_t)63u)

/* ------------------------------------------------------------------ */
/* Utilities                                                           */
/* ------------------------------------------------------------------ */

/* Eight positional sub-chunk bins preserve beginning/middle/end ordering
   without materializing a 2D token backprop matrix. */
int ark_seq_bin(int index, int count)
{
    if (count < 1) return 0;
    if (index < 0) index = 0;
    if (index >= count) index = count - 1;
    int b = (int)(((long long)index * ARK_WAVE_BINS) / (long long)count);
    if (b < 0) b = 0;
    if (b >= ARK_WAVE_BINS) b = ARK_WAVE_BINS - 1;
    return b;
}

void ark_seq_bin_accumulate(float *bins, const float *x, int d, int bin)
{
    if (!bins || !x || d < 1) return;
    if (bin < 0) bin = 0;
    if (bin >= ARK_WAVE_BINS) bin = ARK_WAVE_BINS - 1;
    float *dst = bins + (size_t)bin * (size_t)d;
    for (int c = 0; c < d; ++c) dst[c] += x[c];
}

double ark_now_sec(void)
{
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
    return (double)time(NULL);
}

uint64_t ark_unix_time(void)
{
    return (uint64_t)time(NULL);
}

double ark_rss_mb(void)
{
#if defined(__linux__)
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "VmRSS:", 6) == 0) {
                unsigned long kb = 0;
                if (sscanf(line + 6, "%lu", &kb) == 1) {
                    fclose(f);
                    return (double)kb / 1024.0;
                }
            }
        }
        fclose(f);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0)
        return (double)ru.ru_maxrss / 1024.0;
#elif defined(__APPLE__)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0)
        return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#endif
    return 0.0;
}

void ark_madvise_drop(void *p, size_t n)
{
#if defined(ARK_HAVE_MMAP) && defined(MADV_DONTNEED)
    if (!p || n == 0) return;
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) pg = 4096;
    uintptr_t start = (uintptr_t)p;
    uintptr_t end = start + n;
    start &= ~((uintptr_t)pg - 1u);
    end = (end + (uintptr_t)pg - 1u) & ~((uintptr_t)pg - 1u);
    (void)madvise((void *)start, (size_t)(end - start), MADV_DONTNEED);
#else
    (void)p;
    (void)n;
#endif
}

size_t ark_cache_used_bytes(const ark_model_t *m)
{
    return m ? m->cache.used_bytes : 0u;
}

static void cache_evict_lru(ark_model_t *m)
{
    ark_tile_cache_t *c = &m->cache;
    if (c->n == 0) return;
    size_t victim = 0;
    for (size_t i = 1; i < c->n; ++i)
        if (c->v[i].used < c->v[victim].used) victim = i;
    free(c->v[victim].data);
    free(c->v[victim].pos_mask);
    free(c->v[victim].neg_mask);
    c->used_bytes -= c->v[victim].bytes;
    c->evictions++;
    if (victim + 1 < c->n)
        memmove(&c->v[victim], &c->v[victim + 1],
                (c->n - victim - 1) * sizeof(c->v[0]));
    c->n--;
}

void ark_cache_clear(ark_model_t *m)
{
    if (!m) return;
    for (size_t i = 0; i < m->cache.n; ++i) {
        free(m->cache.v[i].data);
        free(m->cache.v[i].pos_mask);
        free(m->cache.v[i].neg_mask);
    }
    free(m->cache.v);
    memset(&m->cache, 0, sizeof(m->cache));
}

void ark_cache_set_budget(ark_model_t *m, size_t bytes)
{
    if (!m) return;
    m->cache.budget_bytes = bytes;
    while (m->cache.used_bytes > m->cache.budget_bytes && m->cache.n)
        cache_evict_lru(m);
    if (bytes == 0) {
        ark_cache_clear(m);
        m->tile_bytes = ARK_TILE_BYTES;
        return;
    }
    size_t tile = bytes / 8u;
    if (tile < ARK_TILE_BYTES) tile = ARK_TILE_BYTES;
    if (tile > 32u * 1024u * 1024u) tile = 32u * 1024u * 1024u;
    m->tile_bytes = tile;
}

const int8_t *ark_cache_get(ark_model_t *m, int tensor, size_t row0,
                            size_t nrows, size_t cols)
{
    if (!m || m->cache.budget_bytes == 0) return NULL;
    ark_tile_cache_t *c = &m->cache;
    for (size_t i = 0; i < c->n; ++i) {
        ark_cache_entry_t *e = &c->v[i];
        if (e->tensor == tensor && e->row0 == row0 && e->nrows == nrows &&
            e->cols == cols) {
            e->used = ++c->clock;
            c->hits++;
            return e->data;
        }
    }
    c->misses++;
    return NULL;
}

const uint64_t *ark_cache_get_ternary(ark_model_t *m, int tensor, size_t row0,
                                      size_t nrows, size_t cols,
                                      const uint64_t **neg_out)
{
    if (neg_out) *neg_out = NULL;
    if (!m || m->cache.budget_bytes == 0) return NULL;
    ark_tile_cache_t *c = &m->cache;
    for (size_t i = 0; i < c->n; ++i) {
        ark_cache_entry_t *e = &c->v[i];
        if (e->tensor == tensor && e->row0 == row0 && e->nrows == nrows &&
            e->cols == cols && e->pos_mask && e->neg_mask) {
            e->used = ++c->clock;
            c->hits++;
            if (neg_out) *neg_out = e->neg_mask;
            return e->pos_mask;
        }
    }
    c->misses++;
    return NULL;
}

void ark_cache_put(ark_model_t *m, int tensor, size_t row0, size_t nrows,
                   size_t cols, const int8_t *data)
{
    if (!m || !data || m->cache.budget_bytes == 0) return;
    size_t data_bytes = nrows * cols;
    if (data_bytes == 0 || data_bytes > m->cache.budget_bytes) return;
    int ternary = m->tensors[tensor].quant == ARK_Q_TERNARY;
    size_t words = ternary ? (cols + 63u) / 64u : 0u;
    size_t mask_bytes = ternary ? nrows * words * 2u * sizeof(uint64_t) : 0u;
    size_t bytes = data_bytes + mask_bytes;
    ark_tile_cache_t *c = &m->cache;
    for (size_t i = 0; i < c->n; ++i) {
        ark_cache_entry_t *e = &c->v[i];
        if (e->tensor == tensor && e->row0 == row0 && e->nrows == nrows &&
            e->cols == cols) {
            memcpy(e->data, data, data_bytes);
            if (ternary && e->pos_mask && e->neg_mask)
                ark_tern_masks_from_i8(data, nrows, cols, e->pos_mask, e->neg_mask);
            e->used = ++c->clock;
            return;
        }
    }
    while (c->used_bytes + bytes > c->budget_bytes && c->n)
        cache_evict_lru(m);
    if (c->n == c->cap) {
        size_t cap = c->cap ? c->cap * 2u : 64u;
        ark_cache_entry_t *nv = (ark_cache_entry_t *)realloc(
            c->v, cap * sizeof(c->v[0]));
        if (!nv) return;
        c->v = nv;
        c->cap = cap;
    }
    int8_t *copy = (int8_t *)malloc(data_bytes);
    if (!copy) return;
    memcpy(copy, data, data_bytes);
    uint64_t *pos = NULL, *neg = NULL;
    if (ternary) {
        pos = (uint64_t *)calloc((nrows && words) ? nrows * words : 1u,
                                 sizeof(uint64_t));
        neg = (uint64_t *)calloc((nrows && words) ? nrows * words : 1u,
                                 sizeof(uint64_t));
        if (!pos || !neg) {
            free(copy); free(pos); free(neg);
            return;
        }
        ark_tern_masks_from_i8(data, nrows, cols, pos, neg);
    }
    ark_cache_entry_t *e = &c->v[c->n++];
    memset(e, 0, sizeof(*e));
    e->tensor = tensor;
    e->row0 = row0;
    e->nrows = nrows;
    e->cols = cols;
    e->data = copy;
    e->pos_mask = pos;
    e->neg_mask = neg;
    e->mask_words = words;
    e->bytes = bytes;
    e->used = ++c->clock;
    c->used_bytes += bytes;
}

/* ------------------------------------------------------------------ */
/* Error-feedback ternary residual nibbles                             */
/* ------------------------------------------------------------------ */

typedef struct {
    int      tensor;
    size_t   row0;
    size_t   rows;
    size_t   cols;
    uint8_t *nibble;   /* 4-bit signed residual, two weights per byte */
} ark_ef_entry_t;

#define ARK_EF_MAX 512
static ark_ef_entry_t g_ef[ARK_EF_MAX];
static int g_ef_n = 0;
static uint64_t g_ef_flips_total = 0;

static int ef_nibble_get(const uint8_t *p, size_t i)
{
    uint8_t v = p[i >> 1];
    int x = (i & 1u) ? (int)(v >> 4) : (int)(v & 15u);
    return x >= 8 ? x - 16 : x;
}

static void ef_nibble_set(uint8_t *p, size_t i, int v)
{
    if (v > 7) v = 7;
    if (v < -8) v = -8;
    uint8_t u = (uint8_t)(v & 15);
    if (i & 1u)
        p[i >> 1] = (uint8_t)((p[i >> 1] & 0x0fu) | (u << 4));
    else
        p[i >> 1] = (uint8_t)((p[i >> 1] & 0xf0u) | u);
}

static ark_ef_entry_t *ef_entry(ark_model_t *m, const ark_tile_ref_t *r,
                                size_t cols)
{
    (void)m;
    for (int i = 0; i < g_ef_n; ++i)
        if (g_ef[i].tensor == r->tensor && g_ef[i].row0 == r->row_start)
            return &g_ef[i];
    if (g_ef_n >= ARK_EF_MAX) return NULL;
    ark_ef_entry_t *e = &g_ef[g_ef_n++];
    e->tensor = r->tensor;
    e->row0 = r->row_start;
    e->rows = r->row_count;
    e->cols = cols;
    size_t n = e->rows * e->cols;
    e->nibble = (uint8_t *)calloc((n + 1u) / 2u, 1);
    if (!e->nibble) { --g_ef_n; return NULL; }
    return e;
}

void ark_ef_reset(void)
{
    for (int i = 0; i < g_ef_n; ++i) free(g_ef[i].nibble);
    memset(g_ef, 0, sizeof(g_ef));
    g_ef_n = 0;
    g_ef_flips_total = 0;
}

uint64_t ark_ef_flips(void) { return g_ef_flips_total; }

int ark_ef_apply(ark_model_t *m, const ark_tile_ref_t *r,
                 const float *grad, float lr, uint64_t *flips_out)
{
    if (!m || !r || !grad || r->row_count == 0) return -1;
    ark_tensor_entry_t *t = &m->tensors[r->tensor];
    size_t cols = ark_tensor_cols(t);
    if (cols == 0) return -1;
    if (t->quant == ARK_Q_FP32) {
        float *w = ark_tensor_f32(m, t);
        if (!w) return -1;
        float *base = w + (size_t)r->row_start * cols;
        for (size_t i = 0; i < (size_t)r->row_count * cols; ++i)
            base[i] -= lr * grad[i];
        ark_cache_drop_tensor(m, r->tensor);
        return 0;
    }
    ark_lazy_init_rows(m, t, r->row_start, r->row_count);
    ark_ef_entry_t *e = ef_entry(m, r, cols);
    if (!e) return -1;
    size_t stride = ark_row_stride((int)t->quant, cols);
    uint8_t *rows = m->map + t->data_off + (size_t)r->row_start * stride;
    int lo = ark_code_min((int)t->quant);
    int hi = ark_code_max((int)t->quant);
    uint64_t flips = 0;
    for (size_t rr = 0; rr < r->row_count; ++rr) {
        uint8_t *rp = rows + rr * stride;
        float sc = ark_row_scale(m, t, r->row_start + rr);
        for (size_t c = 0; c < cols; ++c) {
            size_t k = rr * cols + c;
            int code = ark_unpack_code(rp, (int)t->quant, c);
            float g = grad[k] * lr;
            if (g > 8.0f) g = 8.0f;
            if (g < -8.0f) g = -8.0f;
            int res = ef_nibble_get(e->nibble, k) + (int)lrintf(g * 8.0f);
            while (res >= 4 && code < hi) { code++; res -= 8; flips++; }
            while (res <= -4 && code > lo) { code--; res += 8; flips++; }
            if (res > 7) res = 7;
            if (res < -8) res = -8;
            ef_nibble_set(e->nibble, k, res);
            if (code != ark_unpack_code(rp, (int)t->quant, c))
                ark_pack_code(rp, (int)t->quant, c, code);
            (void)sc;
        }
    }
    g_ef_flips_total += flips;
    if (flips_out) *flips_out = flips;
    ark_cache_drop_tensor(m, r->tensor);
    return 0;
}

void ark_cache_drop_tensor(ark_model_t *m, int tensor)
{
    if (!m) return;
    ark_tile_cache_t *c = &m->cache;
    for (size_t i = 0; i < c->n; ) {
        if (c->v[i].tensor == tensor) {
            free(c->v[i].data);
            free(c->v[i].pos_mask);
            free(c->v[i].neg_mask);
            c->used_bytes -= c->v[i].bytes;
            if (i + 1 < c->n)
                memmove(&c->v[i], &c->v[i + 1], (c->n - i - 1) * sizeof(c->v[0]));
            c->n--;
        } else {
            ++i;
        }
    }
}

size_t ark_tensor_rows(const ark_tensor_entry_t *t)
{
    return t->ndim >= 1 ? (size_t)t->dims[0] : 1u;
}

size_t ark_tensor_cols(const ark_tensor_entry_t *t)
{
    return t->ndim >= 2 ? (size_t)t->dims[1] : 1u;
}

ark_tensor_entry_t *ark_tensor_find(ark_model_t *m, const char *name)
{
    for (int i = 0; i < m->n_tensors; ++i)
        if (strncmp(m->tensors[i].name, name, ARK_NAME_LEN) == 0)
            return &m->tensors[i];
    return NULL;
}

float *ark_tensor_f32(ark_model_t *m, ark_tensor_entry_t *t)
{
    if (!t || t->quant != ARK_Q_FP32) return NULL;
    return (float *)(void *)(m->map + t->data_off);
}

/* ------------------------------------------------------------------ */
/* Model open / close                                                  */
/* ------------------------------------------------------------------ */

int ark_model_open(ark_model_t *m, const char *path, int writable)
{
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    m->cap_tensor = -1;
    m->tile_bytes = ARK_TILE_BYTES;
    m->writable = writable;
    snprintf(m->path, sizeof(m->path), "%s", path);

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(&m->hdr, sizeof(m->hdr), 1, f) != 1) { fclose(f); return -2; }
    if (memcmp(m->hdr.magic, ARK_MAGIC, 8) != 0) { fclose(f); return -3; }
    if (m->hdr.n_tensors > ARK_MAX_TENSORS) { fclose(f); return -4; }
    m->n_tensors = (int)m->hdr.n_tensors;
    if (fread(m->tensors, sizeof(ark_tensor_entry_t), (size_t)m->n_tensors, f) !=
        (size_t)m->n_tensors) {
        fclose(f);
        return -5;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fclose(f);
    if (sz <= 0) return -6;
    m->map_size = (size_t)sz;

#if defined(ARK_HAVE_MMAP)
    int flags = writable ? O_RDWR : O_RDONLY;
    m->fd = open(path, flags);
    if (m->fd < 0) return -7;
    int prot = PROT_READ | (writable ? PROT_WRITE : 0);
    /* Read-only inference uses a private mapping so MADV_DONTNEED can
     * evict streamed tiles from RSS; training keeps MAP_SHARED to persist. */
    int mflags = writable ? MAP_SHARED : MAP_PRIVATE;
    void *p = mmap(NULL, m->map_size, prot, mflags, m->fd, 0);
    if (p == MAP_FAILED) {
        close(m->fd);
        m->fd = -1;
        return -8;
    }
    m->map = (uint8_t *)p;
#else
    m->map = (uint8_t *)malloc(m->map_size);
    if (!m->map) return -8;
    f = fopen(path, writable ? "r+b" : "rb");
    if (!f) { free(m->map); m->map = NULL; return -7; }
    if (fread(m->map, 1, m->map_size, f) != m->map_size) {
        fclose(f);
        free(m->map);
        m->map = NULL;
        return -8;
    }
    fclose(f);
#endif
    return 0;
}

void ark_model_close(ark_model_t *m)
{
    if (!m) return;
    free(m->mm_buf[0]);
    free(m->mm_buf[1]);
    free(m->mm_pos[0]);
    free(m->mm_pos[1]);
    free(m->mm_neg[0]);
    free(m->mm_neg[1]);
    m->mm_buf[0] = m->mm_buf[1] = NULL;
    m->mm_pos[0] = m->mm_pos[1] = NULL;
    m->mm_neg[0] = m->mm_neg[1] = NULL;
    m->mm_cap = 0;
    m->mm_mask_cap = 0;
    free(m->cap_x);
    free(m->cap_y);
    m->cap_x = m->cap_y = NULL;
    ark_cache_clear(m);
    if (!m->map) return;
    if (m->writable) memcpy(m->map, &m->hdr, sizeof(m->hdr));
#if defined(ARK_HAVE_MMAP)
    if (m->writable) msync(m->map, m->map_size, MS_SYNC);
    munmap(m->map, m->map_size);
    if (m->fd >= 0) close(m->fd);
#else
    if (m->writable) {
        FILE *f = fopen(m->path, "r+b");
        if (f) {
            fwrite(m->map, 1, m->map_size, f);
            fclose(f);
        }
    }
    free(m->map);
#endif
    m->map = NULL;
    m->fd = -1;
}

int ark_model_flush(ark_model_t *m)
{
    if (!m || !m->map) return -1;
    if (m->writable) memcpy(m->map, &m->hdr, sizeof(m->hdr));
#if defined(ARK_HAVE_MMAP)
    /* Only the header changes per step; syncing the whole multi-hundred-MB
     * mapping would turn every training step into a full-file writeback. */
    if (m->writable) {
        size_t pg = (size_t)sysconf(_SC_PAGESIZE);
        if (pg == 0) pg = 4096;
        return msync(m->map, pg, MS_SYNC) == 0 ? 0 : -1;
    }
#endif
    return 0;
}

/* ------------------------------------------------------------------ */
/* Presets                                                             */
/* ------------------------------------------------------------------ */

int ark_preset_config(const char *name, ark_header_t *hdr)
{
    if (!name || !hdr) return -1;
    if (strcmp(name, "tiny") == 0) {
        hdr->d_model = 96; hdr->n_heads = 6; hdr->n_kv_heads = 2;
        hdr->d_ff = 256; hdr->n_phys_layers = 2; hdr->n_loops_max = 4;
    } else if (strcmp(name, "pocket") == 0) {
        hdr->d_model = 1024; hdr->n_heads = 16; hdr->n_kv_heads = 4;
        hdr->d_ff = 4096; hdr->n_phys_layers = 11; hdr->n_loops_max = 3;
    } else if (strcmp(name, "potato") == 0) {
        hdr->d_model = 1536; hdr->n_heads = 16; hdr->n_kv_heads = 4;
        hdr->d_ff = 6144; hdr->n_phys_layers = 15; hdr->n_loops_max = 4;
    } else if (strcmp(name, "deep") == 0) {
        /* 24 physical layers folded 64x: ~10B virtual, ~34 MB on disk. */
        hdr->d_model = 768; hdr->n_heads = 16; hdr->n_kv_heads = 2;
        hdr->d_ff = 2304; hdr->n_phys_layers = 24; hdr->n_loops_max = 64;
        hdr->max_seq = 8192;
    } else {
        return -2;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Model creation                                                      */
/* ------------------------------------------------------------------ */

static int add_tensor(ark_header_t *h, ark_tensor_entry_t *e, int *n,
                      const char *name, uint32_t rows, uint32_t cols, uint32_t quant)
{
    if (*n >= ARK_MAX_TENSORS) return -1;
    ark_tensor_entry_t *t = &e[*n];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, ARK_NAME_LEN, "%s", name);
    t->ndim = 2;
    t->dims[0] = rows;
    t->dims[1] = cols;
    t->quant = quant;
    t->row_len = cols;
    t->n_elem = (uint64_t)rows * (uint64_t)cols;
    t->flags = 0;
    (void)h;
    (*n)++;
    return 0;
}

static int build_tensor_spec(ark_header_t *h, ark_tensor_entry_t *e)
{
    int n = 0;
    uint32_t d = h->d_model;
    uint32_t dh = d / h->n_heads;
    uint32_t kvw = h->n_kv_heads * dh;
    uint32_t lr = h->lora_rank ? h->lora_rank : 4u;
    uint32_t bulk = (h->flags & ARK_FLAG_FP32_ALL) ? ARK_Q_FP32
                    : (h->quant == ARK_Q_INT4 ? ARK_Q_INT4 : ARK_Q_TERNARY);
    uint32_t ioq = (h->flags & (ARK_FLAG_FP32_IO | ARK_FLAG_FP32_ALL)) ? ARK_Q_FP32 : bulk;

    uint32_t loop_cap = h->reserved[0] ? h->reserved[0] : h->n_loops_max;
    uint32_t step_cap = loop_cap < 64u ? loop_cap : 64u;
    uint32_t adapter_cap = step_cap;
    if (add_tensor(h, e, &n, "tok_emb", h->vocab_size, d, ioq) < 0) return -1;
    if (add_tensor(h, e, &n, "lm_head", h->vocab_size, d, ioq) < 0) return -1;
    if (add_tensor(h, e, &n, "final_norm", d, 1, ARK_Q_FP32) < 0) return -1;
    if (add_tensor(h, e, &n, "step_emb", step_cap, d, ARK_Q_FP32) < 0) return -1;
    if (add_tensor(h, e, &n, "step_gate", step_cap, d, ARK_Q_FP32) < 0) return -1;
    if (add_tensor(h, e, &n, "loop_jump", d, 1, ARK_Q_FP32) < 0) return -1;
    if (add_tensor(h, e, &n, "loop_loraA", adapter_cap * lr, d, ARK_Q_FP32) < 0) return -1;
    if (add_tensor(h, e, &n, "loop_loraB", adapter_cap * d, lr, ARK_Q_FP32) < 0) return -1;

    for (uint32_t l = 0; l < h->n_phys_layers; ++l) {
        char nm[ARK_NAME_LEN];
#define ADD(fmt, r, c, q) do { \
            snprintf(nm, sizeof(nm), fmt, l); \
            if (add_tensor(h, e, &n, nm, (r), (c), (q)) < 0) return -1; \
        } while (0)
        ADD("b%u.attn_norm", d, 1, ARK_Q_FP32);
        ADD("b%u.Wq", d, d, bulk);
        ADD("b%u.Wk", kvw, d, bulk);
        ADD("b%u.Wv", kvw, d, bulk);
        ADD("b%u.Wo", d, d, bulk);
        ADD("b%u.W1", h->d_ff, d, bulk);
        ADD("b%u.W3", h->d_ff, d, bulk);
        ADD("b%u.W2", d, h->d_ff, bulk);
        ADD("b%u.mlp_norm", d, 1, ARK_Q_FP32);
        ADD("b%u.out_norm", d, 1, ARK_Q_FP32);
        ADD("b%u.out_gate", d, 1, ARK_Q_FP32);
        ADD("b%u.router", h->n_kv_heads, d, ARK_Q_FP32);
        ADD("b%u.router_bias", h->n_kv_heads, 1, ARK_Q_FP32);
        ADD("b%u.forget", h->n_kv_heads, d, ARK_Q_FP32);
        ADD("b%u.forget_bias", h->n_kv_heads, 1, ARK_Q_FP32);
        ADD("b%u.depth", d, 1, ARK_Q_FP32);
        ADD("b%u.depth_bias", 1, 1, ARK_Q_FP32);
        ADD("b%u.qnorm", dh, 1, ARK_Q_FP32);
        ADD("b%u.knorm", dh, 1, ARK_Q_FP32);
        ADD("b%u.qnorm_lin", dh, 1, ARK_Q_FP32);
        ADD("b%u.knorm_lin", dh, 1, ARK_Q_FP32);
        ADD("b%u.loraAq", lr, d, ARK_Q_FP32);
        ADD("b%u.loraBq", d, lr, ARK_Q_FP32);
        ADD("b%u.loraAk", lr, d, ARK_Q_FP32);
        ADD("b%u.loraBk", kvw, lr, ARK_Q_FP32);
#undef ADD
    }
    return n;
}

static void init_f32_value(const char *name, float *v, size_t n, uint32_t d_model,
                           uint64_t *rng)
{
    float base = 0.0f;
    int kind = 0; /* 0 random, 1 one, 2 zero */
    if (strstr(name, "norm")) { base = 1.0f; kind = 1; }
    else if (strstr(name, "router_bias")) { base = -0.07f * sqrtf((float)d_model); kind = 1; }
    else if (strstr(name, "forget_bias")) { base = 2.0f; kind = 1; }
    else if (strstr(name, "depth_bias")) { base = -2.0f; kind = 1; }
    else if (strstr(name, "step_gate")) { kind = 2; }
    else if (strstr(name, "loraB")) { kind = 2; }
    else if (strstr(name, "out_gate")) { base = 0.7f; kind = 1; }
    else if (strstr(name, "step_emb")) { base = 0.02f; }
    else if (strstr(name, "router")) { base = 0.09f; }
    else if (strstr(name, "forget") || strstr(name, "depth") ||
             strstr(name, "loraA")) { base = 0.02f; }
    else { base = 0.02f; }

    for (size_t i = 0; i < n; ++i) {
        if (kind == 1) v[i] = base;
        else if (kind == 2) v[i] = 0.0f;
        else {
            uint64_t r = ark_splitmix64(*rng + i * 0x9E3779B97F4A7C15ULL);
            *rng = r;
            float u = (float)((r >> 11) & 0xFFFFFF) / (float)0x1000000;
            v[i] = base * (u * 2.0f - 1.0f);
        }
    }
}

static void fill_quant_block(uint8_t *buf, size_t nrows, size_t cols, int quant,
                             uint64_t *rng)
{
    size_t stride = ark_row_stride(quant, cols);
    for (size_t r = 0; r < nrows; ++r) {
        uint8_t *row = buf + r * stride;
        memset(row, 0, stride);
        for (size_t c = 0; c < cols; ++c) {
            uint64_t x = ark_splitmix64(*rng);
            *rng = x;
            int code;
            if (quant == ARK_Q_TERNARY) {
                unsigned m = (unsigned)(x % 100u);
                code = (m < 25u) ? -1 : ((m < 75u) ? 0 : 1);
            } else {
                code = (int)(x % 15u) - 7;
            }
            ark_pack_code(row, quant, c, code);
        }
    }
}

static uint64_t lazy_row_seed(const ark_tensor_entry_t *t, size_t row,
                               uint64_t base)
{
    uint64_t h = 1469598103934665603ULL ^ base;
    for (const char *p = t->name; *p; ++p) {
        h ^= (uint64_t)(unsigned char)*p;
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)row * 0x9E3779B97F4A7C15ULL;
    return ark_splitmix64(h);
}

/* Fast creation leaves bulk quantized rows sparse.  The first tile/row that
   touches a row fills only that row and records it in a compact bitmap. */
void ark_lazy_init_rows(ark_model_t *m, const ark_tensor_entry_t *t,
                        size_t row0, size_t nrows)
{
    if (!m || !t || !m->map || !(m->hdr.flags & ARK_FLAG_LAZY_INIT)) return;
    if (!t->init_off || t->quant == ARK_Q_FP32 || t->row_len == 0) return;
    if (row0 >= t->dims[0]) return;
    if (row0 + nrows > t->dims[0]) nrows = t->dims[0] - row0;
    size_t stride = ark_row_stride((int)t->quant, t->row_len);
    uint8_t *bitmap = m->map + t->init_off;
    for (size_t r = row0; r < row0 + nrows; ++r) {
        size_t byte = r >> 3;
        uint8_t mask = (uint8_t)(1u << (r & 7u));
        if (bitmap[byte] & mask) continue;
        uint8_t *row = m->map + t->data_off + r * stride;
        uint64_t rng = lazy_row_seed(t, r, m->hdr.rng_seed);
        fill_quant_block(row, 1, t->row_len, (int)t->quant, &rng);
        bitmap[byte] |= mask;
    }
}

static int write_zeros(FILE *f, size_t n)
{
    static const uint8_t zeros[64] = {0};
    while (n > 0) {
        size_t k = n < sizeof(zeros) ? n : sizeof(zeros);
        if (fwrite(zeros, 1, k, f) != k) return -1;
        n -= k;
    }
    return 0;
}

int ark_model_create(const char *path, ark_header_t *hdr, int verbose)
{
    if (!hdr) return -1;
    uint32_t dh = hdr->d_model / hdr->n_heads;
    if (dh == 0 || hdr->d_model % hdr->n_heads != 0) return -2;
    if (hdr->n_kv_heads == 0 || hdr->n_heads % hdr->n_kv_heads != 0) return -3;
    if (hdr->vocab_size < 2 || hdr->n_phys_layers == 0) return -4;

    memset(hdr->magic, 0, sizeof(hdr->magic));
    memcpy(hdr->magic, ARK_MAGIC, 8);
    hdr->version = 1;
    if (hdr->lora_rank == 0) hdr->lora_rank = 4;
    if (hdr->kl_samples == 0) hdr->kl_samples = 10;
    if (hdr->retention_target <= 0.0f || hdr->retention_target >= 1.0f)
        hdr->retention_target = 0.10f;
    if (hdr->router_tau <= 0.0f || hdr->router_tau >= 1.0f)
        hdr->router_tau = 0.5f;
    if (hdr->lr <= 0.0f) hdr->lr = 0.02f;
    if (hdr->budget_weight <= 0.0f) hdr->budget_weight = 1.0f;
    if (hdr->kl_weight <= 0.0f) hdr->kl_weight = 0.05f;
    if (hdr->budget_lambda <= 0.0f) hdr->budget_lambda = 0.1f;
    if (hdr->n_loops_max == 0) hdr->n_loops_max = 1;
    if (hdr->reserved[0] < hdr->n_loops_max) hdr->reserved[0] = hdr->n_loops_max;
    if (hdr->reserved[0] < 4096u) hdr->reserved[0] = 4096u;
    if (hdr->max_seq == 0) hdr->max_seq = 2048;
    hdr->cur_loops = 1;
    hdr->cur_ctx = 64;
    hdr->created_unix = ark_unix_time();
    if (hdr->rng_seed == 0) hdr->rng_seed = 1234567;

    ark_tensor_entry_t entries[ARK_MAX_TENSORS];
    int n = build_tensor_spec(hdr, entries);
    if (n < 0) return -5;
    hdr->n_tensors = (uint32_t)n;

    /* Layout: header, entries, then packed data blocks, then scales. */
    size_t off = sizeof(ark_header_t) + (size_t)n * sizeof(ark_tensor_entry_t);
    off = ARK_ALIGN64(off);
    for (int i = 0; i < n; ++i) {
        size_t stride = ark_row_stride((int)entries[i].quant, entries[i].row_len);
        entries[i].data_off = off;
        entries[i].packed_bytes = (uint64_t)stride * entries[i].dims[0];
        off += (size_t)entries[i].packed_bytes;
        off = ARK_ALIGN64(off);
    }
    for (int i = 0; i < n; ++i) {
        if (entries[i].quant == ARK_Q_FP32) {
            entries[i].scale_off = 0;
            entries[i].scale_count = 0;
        } else {
            entries[i].scale_off = off;
            entries[i].scale_count = entries[i].dims[0];
            off += (size_t)entries[i].scale_count * sizeof(float);
            off = ARK_ALIGN64(off);
        }
    }

    size_t total_bytes = off;
    int fast_create = total_bytes > (64u * 1024u * 1024u);
    if (fast_create) {
        hdr->flags |= ARK_FLAG_LAZY_INIT;
        for (int i = 0; i < n; ++i) {
            if (entries[i].quant == ARK_Q_FP32) continue;
            entries[i].init_bytes = (uint32_t)((entries[i].dims[0] + 7u) / 8u);
            entries[i].init_off = off;
            off += entries[i].init_bytes;
            off = ARK_ALIGN64(off);
        }
        FILE *ff = fopen(path, "wb");
        if (!ff) return -6;
        if (fwrite(hdr, sizeof(*hdr), 1, ff) != 1 ||
            fwrite(entries, sizeof(ark_tensor_entry_t), (size_t)n, ff) != (size_t)n) {
            fclose(ff);
            return -7;
        }
        /* Scales are tiny and must be exact before the first tile arrives. */
        for (int i = 0; i < n; ++i) {
            ark_tensor_entry_t *t = &entries[i];
            if (t->quant == ARK_Q_FP32) {
                size_t nf = (size_t)t->dims[0] * t->dims[1];
                if (nf <= (8u * 1024u * 1024u) / sizeof(float)) {
                    float *vals = (float *)malloc(nf * sizeof(float));
                    if (!vals) { fclose(ff); return -8; }
                    uint64_t rng = hdr->rng_seed ^ (0xD1B54A32D192ED03ULL + (uint64_t)i);
                    init_f32_value(t->name, vals, nf, hdr->d_model, &rng);
                    if (fseek(ff, (long)t->data_off, SEEK_SET) != 0 ||
                        fwrite(vals, sizeof(float), nf, ff) != nf) {
                        free(vals); fclose(ff); return -7;
                    }
                    free(vals);
                }
                continue;
            }
            float *scales = (float *)malloc((size_t)t->scale_count * sizeof(float));
            if (!scales) { fclose(ff); return -8; }
            float denom = sqrtf((float)(t->row_len ? t->row_len : 1u));
            for (uint32_t r = 0; r < t->scale_count; ++r)
                scales[r] = (t->quant == ARK_Q_INT4) ? (1.0f / (denom * 3.0f)) : (0.8f / denom);
            if (fseek(ff, (long)t->scale_off, SEEK_SET) != 0 ||
                fwrite(scales, sizeof(float), t->scale_count, ff) != t->scale_count) {
                free(scales); fclose(ff); return -7;
            }
            free(scales);
        }
        if (off > 0) {
            if (fseek(ff, (long)(off - 1u), SEEK_SET) != 0 || fputc(0, ff) == EOF) {
                fclose(ff);
                return -7;
            }
        }
        fclose(ff);
        if (verbose)
            printf("{\"event\":\"create_progress\",\"index\":%d,\"total\":%d,"
                   "\"done\":true,\"lazy\":true}\n", n, n);
        return 0;
    }

    FILE *f = fopen(path, "wb");
    if (!f) return -6;
    if (fwrite(hdr, sizeof(*hdr), 1, f) != 1 ||
        fwrite(entries, sizeof(ark_tensor_entry_t), (size_t)n, f) != (size_t)n) {
        fclose(f);
        return -7;
    }
    size_t pos = sizeof(*hdr) + (size_t)n * sizeof(ark_tensor_entry_t);
    size_t first_data = (size_t)entries[0].data_off;
    if (first_data > pos) { if (write_zeros(f, first_data - pos) < 0) { fclose(f); return -7; } pos = first_data; }

    uint64_t rng = hdr->rng_seed ^ 0xD1B54A32D192ED03ULL;
    uint8_t *block = NULL;
    size_t block_rows = 64;

    for (int i = 0; i < n; ++i) {
        ark_tensor_entry_t *t = &entries[i];
        if ((size_t)t->data_off > pos) {
            if (write_zeros(f, (size_t)t->data_off - pos) < 0) { fclose(f); free(block); return -7; }
            pos = (size_t)t->data_off;
        }
        size_t rows = t->dims[0];
        size_t cols = t->dims[1];
        if (t->quant == ARK_Q_FP32) {
            size_t nf = rows * cols;
            float *vals = (float *)malloc(nf * sizeof(float));
            if (!vals) { fclose(f); free(block); return -8; }
            init_f32_value(t->name, vals, nf, hdr->d_model, &rng);
            if (fwrite(vals, sizeof(float), nf, f) != nf) {
                free(vals); fclose(f); free(block); return -7;
            }
            free(vals);
            pos += nf * sizeof(float);
        } else {
            size_t stride = ark_row_stride((int)t->quant, cols);
            size_t br = rows < block_rows ? rows : block_rows;
            block = (uint8_t *)realloc(block, br * stride);
            if (!block) { fclose(f); return -8; }
            for (size_t r0 = 0; r0 < rows; r0 += br) {
                size_t nr = (rows - r0 < br) ? rows - r0 : br;
                fill_quant_block(block, nr, cols, (int)t->quant, &rng);
                if (fwrite(block, stride, nr, f) != nr) {
                    fclose(f); free(block); return -7;
                }
                pos += nr * stride;
            }
            if (verbose && (i % 8) == 0)
                printf("{\"event\":\"create_progress\",\"tensor\":\"%s\",\"index\":%d,\"total\":%d}\n",
                       t->name, i + 1, n);
        }
        if ((size_t)t->data_off + t->packed_bytes > pos) {
            /* nothing; keeps pos in sync if padding was skipped */
        }
    }
    free(block);
    block = NULL;

    for (int i = 0; i < n; ++i) {
        ark_tensor_entry_t *t = &entries[i];
        if (t->quant == ARK_Q_FP32) continue;
        if ((size_t)t->scale_off > pos) {
            if (write_zeros(f, (size_t)t->scale_off - pos) < 0) { fclose(f); return -7; }
            pos = (size_t)t->scale_off;
        }
        size_t rows = t->dims[0];
        size_t cols = t->dims[1];
        float *scales = (float *)malloc(rows * sizeof(float));
        if (!scales) { fclose(f); return -8; }
        float denom = sqrtf((float)(cols ? cols : 1u));
        for (size_t r = 0; r < rows; ++r)
            scales[r] = (t->quant == ARK_Q_INT4) ? (1.0f / (denom * 3.0f)) : (0.8f / denom);
        if (fwrite(scales, sizeof(float), rows, f) != rows) {
            free(scales); fclose(f); return -7;
        }
        free(scales);
        pos += rows * sizeof(float);
    }

    fclose(f);
    if (verbose)
        printf("{\"event\":\"create_progress\",\"index\":%d,\"total\":%d,\"done\":true}\n", n, n);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Tile list for analytic streaming updates                            */
/* ------------------------------------------------------------------ */

static int tile_priority(const char *name)
{
    if (strstr(name, "router") || strstr(name, "forget") ||
        strstr(name, "depth") || strstr(name, "step_") ||
        strstr(name, "out_gate") || strstr(name, "lora"))
        return 0;
    if (strstr(name, "Wq") || strstr(name, "Wk") ||
        strstr(name, "Wv") || strstr(name, "Wo"))
        return 1;
    if (strstr(name, "W1") || strstr(name, "W3") || strstr(name, "W2"))
        return 2;
    return 3;
}

int ark_tiles_build(ark_model_t *m, size_t tile_bytes, ark_tile_list_t *out)
{
    if (!m || !out) return -1;
    out->v = NULL;
    out->n = 0;
    size_t cap = 0;
    for (int i = 0; i < m->n_tensors; ++i) {
        ark_tensor_entry_t *t = &m->tensors[i];
        size_t rows = ark_tensor_rows(t);
        size_t cols = ark_tensor_cols(t);
        size_t stride = ark_row_stride((int)t->quant, cols);
        size_t tr = stride ? (tile_bytes / stride) : rows;
        if (tr == 0) tr = 1;
        for (size_t r0 = 0; r0 < rows; r0 += tr) {
            size_t nr = (rows - r0 < tr) ? rows - r0 : tr;
            if (out->n == cap) {
                size_t nc = cap ? cap * 2u : 64u;
                ark_tile_ref_t *nv = (ark_tile_ref_t *)realloc(out->v, nc * sizeof(*nv));
                if (!nv) { free(out->v); out->v = NULL; out->n = 0; return -2; }
                out->v = nv;
                cap = nc;
            }
            out->v[out->n].tensor = i;
            out->v[out->n].row_start = (uint32_t)r0;
            out->v[out->n].row_count = (uint32_t)nr;
            out->n++;
        }
    }
    /* Stable insertion sort: routers/gates and loop adapters stream first. */
    for (size_t i = 1; i < out->n; ++i) {
        ark_tile_ref_t key = out->v[i];
        int kp = tile_priority(m->tensors[key.tensor].name);
        size_t j = i;
        while (j > 0) {
            int jp = tile_priority(m->tensors[out->v[j - 1].tensor].name);
            if (jp < kp || (jp == kp && out->v[j - 1].tensor <= key.tensor)) break;
            out->v[j] = out->v[j - 1];
            --j;
        }
        out->v[j] = key;
    }
    return 0;
}

void ark_tiles_free(ark_tile_list_t *tl)
{
    if (!tl) return;
    free(tl->v);
    tl->v = NULL;
    tl->n = 0;
}

static uint64_t tile_id_of(const ark_tile_ref_t *r)
{
    return (uint64_t)r->tensor * 1000003ULL + (uint64_t)r->row_start;
}

int ark_tile_shift(ark_model_t *m, const ark_tile_ref_t *r, int mult,
                   uint64_t seed, uint64_t step)
{
    if (!m || !r) return -1;
    ark_tensor_entry_t *t = &m->tensors[r->tensor];
    ark_lazy_init_rows(m, t, r->row_start, r->row_count);
    size_t cols = ark_tensor_cols(t);
    size_t stride = ark_row_stride((int)t->quant, cols);
    uint64_t tid = tile_id_of(r);

    if (t->quant == ARK_Q_FP32) {
        float *base = (float *)(void *)(m->map + t->data_off + (size_t)r->row_start * stride);
        size_t n = (size_t)r->row_count * cols;
        for (size_t i = 0; i < n; ++i) {
            int s = ark_sign_at(seed, step, tid, i);
            base[i] += (float)mult * ARK_MEZO_EPS_F32 * (float)s;
        }
        return 0;
    }

    int lo = ark_code_min((int)t->quant);
    int hi = ark_code_max((int)t->quant);
    for (uint32_t rr = 0; rr < r->row_count; ++rr) {
        size_t row = (size_t)r->row_start + rr;
        uint8_t *rp = m->map + t->data_off + row * stride;
        for (size_t c = 0; c < cols; ++c) {
            int s = ark_z_at(seed, step, tid, (uint64_t)rr * cols + c, 1);
            if (s == 0) continue;
            int code = ark_unpack_code(rp, (int)t->quant, c);
            code += mult * s;
            if (code < lo) code = lo;
            if (code > hi) code = hi;
            ark_pack_code(rp, (int)t->quant, c, code);
        }
    }
    return 0;
}

int ark_tile_finish(ark_model_t *m, const ark_tile_ref_t *r, float lr,
                    uint64_t seed, uint64_t step, float dloss)
{
    if (!m || !r) return -1;
    ark_tensor_entry_t *t = &m->tensors[r->tensor];
    ark_lazy_init_rows(m, t, r->row_start, r->row_count);
    size_t cols = ark_tensor_cols(t);
    size_t stride = ark_row_stride((int)t->quant, cols);
    uint64_t tid = tile_id_of(r);

    if (t->quant == ARK_Q_FP32) {
        float *base = (float *)(void *)(m->map + t->data_off + (size_t)r->row_start * stride);
        size_t n = (size_t)r->row_count * cols;
        float g = dloss / (2.0f * ARK_MEZO_EPS_F32);
        if (g > 5.0f) g = 5.0f;
        if (g < -5.0f) g = -5.0f;
        for (size_t i = 0; i < n; ++i) {
            int s = ark_sign_at(seed, step, tid, i);
            float z = (float)s;
            base[i] += ARK_MEZO_EPS_F32 * z;      /* revert */
            base[i] -= lr * g * z;                /* MeZO update */
            if (base[i] > 8.0f) base[i] = 8.0f;
            if (base[i] < -8.0f) base[i] = -8.0f;
        }
        return 0;
    }

    int lo = ark_code_min((int)t->quant);
    int hi = ark_code_max((int)t->quant);
    int gsign = 0;
    if (dloss > 1e-7f) gsign = -1;       /* decrease code along z */
    else if (dloss < -1e-7f) gsign = 1;  /* increase code along z */
    uint64_t prob = (uint64_t)((lr > 0.0f ? lr : 0.0f) * 10000.0f);
    if (prob > 10000u) prob = 10000u;
    for (uint32_t rr = 0; rr < r->row_count; ++rr) {
        size_t row = (size_t)r->row_start + rr;
        uint8_t *rp = m->map + t->data_off + row * stride;
        for (size_t c = 0; c < cols; ++c) {
            int s = ark_z_at(seed, step, tid, (uint64_t)rr * cols + c, 1);
            if (s == 0) continue;
            int code = ark_unpack_code(rp, (int)t->quant, c);
            code += s;              /* revert to base */
            if (prob >= 10000u ||
                (ark_splitmix64((uint64_t)rr * cols + c + tid) % 10000u) < prob)
                code += gsign * s;  /* sign-SGD on the quantized code */
            if (code < lo) code = lo;
            if (code > hi) code = hi;
            ark_pack_code(rp, (int)t->quant, c, code);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Elastic repack: fold/unfold physical layers without RAM blow-up     */
/* ------------------------------------------------------------------ */

static uint32_t repack_source_layer(uint32_t l, uint32_t old_layers,
                                    uint32_t new_layers)
{
    if (new_layers < old_layers)
        return (uint32_t)((uint64_t)l * old_layers / new_layers);
    return l % old_layers;
}

static void repack_source_name(char *dst, size_t cap, const char *new_name,
                               uint32_t old_layers, uint32_t new_layers)
{
    unsigned layer = 0;
    char suffix[128];
    if (sscanf(new_name, "b%u.%127s", &layer, suffix) == 2) {
        uint32_t src = repack_source_layer(layer, old_layers, new_layers);
        snprintf(dst, cap, "b%u.%s", src, suffix);
    } else {
        snprintf(dst, cap, "%.*s", ARK_NAME_LEN - 1, new_name);
    }
}

int ark_model_repack_layers(const char *path, uint32_t new_layers,
                            uint32_t new_loops, int verbose)
{
    if (!path || new_layers == 0 || new_loops == 0) return -1;

    ark_model_t old;
    if (ark_model_open(&old, path, 0) != 0) return -2;
    uint32_t old_layers = old.hdr.n_phys_layers;
    if (old_layers == 0) { ark_model_close(&old); return -3; }

    ark_header_t nh = old.hdr;
    nh.n_phys_layers = new_layers;
    nh.n_loops_max = new_loops;
    nh.cur_loops = 1;
    if (nh.reserved[0] < new_loops) nh.reserved[0] = new_loops;
    if (nh.reserved[0] < 4096u) nh.reserved[0] = 4096u;

    ark_tensor_entry_t ne[ARK_MAX_TENSORS];
    int nn = build_tensor_spec(&nh, ne);
    if (nn < 0) { ark_model_close(&old); return -4; }
    nh.n_tensors = (uint32_t)nn;

    size_t off = sizeof(ark_header_t) + (size_t)nn * sizeof(ark_tensor_entry_t);
    off = ARK_ALIGN64(off);
    for (int i = 0; i < nn; ++i) {
        size_t stride = ark_row_stride((int)ne[i].quant, ne[i].row_len);
        ne[i].data_off = off;
        ne[i].packed_bytes = (uint64_t)stride * ne[i].dims[0];
        off += (size_t)ne[i].packed_bytes;
        off = ARK_ALIGN64(off);
    }
    for (int i = 0; i < nn; ++i) {
        if (ne[i].quant == ARK_Q_FP32) {
            ne[i].scale_off = 0;
            ne[i].scale_count = 0;
        } else {
            ne[i].scale_off = off;
            ne[i].scale_count = ne[i].dims[0];
            off += (size_t)ne[i].scale_count * sizeof(float);
            off = ARK_ALIGN64(off);
        }
    }

    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 8);
    if (!tmp) { ark_model_close(&old); return -5; }
    snprintf(tmp, plen + 8, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); ark_model_close(&old); return -6; }
    int rc = 0;
    if (fwrite(&nh, sizeof(nh), 1, f) != 1 ||
        fwrite(ne, sizeof(ark_tensor_entry_t), (size_t)nn, f) != (size_t)nn) {
        rc = -7;
        goto done;
    }
    {
        size_t pos = sizeof(ark_header_t) + (size_t)nn * sizeof(ark_tensor_entry_t);
        for (int i = 0; i < nn; ++i) {
            ark_tensor_entry_t *t = &ne[i];
            if ((size_t)t->data_off < pos) { rc = -7; goto done; }
            if ((size_t)t->data_off > pos) {
                if (write_zeros(f, (size_t)t->data_off - pos) < 0) { rc = -7; goto done; }
            }
            char srcname[256];
            repack_source_name(srcname, sizeof(srcname), t->name,
                               old_layers, new_layers);
            ark_tensor_entry_t *ot = ark_tensor_find(&old, srcname);
            if (ot && ot->data_off + ot->packed_bytes <= old.map_size) {
                size_t ncopy = (size_t)(ot->packed_bytes < t->packed_bytes ?
                                        ot->packed_bytes : t->packed_bytes);
                if (ncopy && fwrite(old.map + ot->data_off, 1, ncopy, f) != ncopy) {
                    rc = -7; goto done;
                }
                if (t->packed_bytes > ncopy &&
                    write_zeros(f, (size_t)(t->packed_bytes - ncopy)) < 0) {
                    rc = -7; goto done;
                }
            } else if (write_zeros(f, (size_t)t->packed_bytes) < 0) {
                rc = -7; goto done;
            }
            pos = (size_t)t->data_off + (size_t)t->packed_bytes;
        }
        for (int i = 0; i < nn; ++i) {
            ark_tensor_entry_t *t = &ne[i];
            if (!t->scale_off) continue;
            if ((size_t)t->scale_off < pos) { rc = -7; goto done; }
            if ((size_t)t->scale_off > pos) {
                if (write_zeros(f, (size_t)t->scale_off - pos) < 0) { rc = -7; goto done; }
            }
            char srcname[256];
            repack_source_name(srcname, sizeof(srcname), t->name,
                               old_layers, new_layers);
            ark_tensor_entry_t *ot = ark_tensor_find(&old, srcname);
            size_t nbytes = (size_t)t->scale_count * sizeof(float);
            if (ot && ot->scale_off && ot->scale_count &&
                ot->scale_off + nbytes <= old.map_size) {
                size_t ncopy = (size_t)ot->scale_count * sizeof(float);
                if (ncopy > nbytes) ncopy = nbytes;
                if (ncopy && fwrite(old.map + ot->scale_off, 1, ncopy, f) != ncopy) {
                    rc = -7; goto done;
                }
                if (nbytes > ncopy && write_zeros(f, nbytes - ncopy) < 0) {
                    rc = -7; goto done;
                }
            } else if (write_zeros(f, nbytes) < 0) {
                rc = -7; goto done;
            }
            pos = (size_t)t->scale_off + nbytes;
        }
    }
    if (fflush(f) != 0) rc = -7;
done:
    if (fclose(f) != 0 && rc == 0) rc = -7;
    ark_model_close(&old);
    if (rc == 0) {
#if defined(_WIN32)
        remove(path);
#endif
        if (rename(tmp, path) != 0) rc = -8;
    }
    if (rc != 0) remove(tmp);
    free(tmp);
    if (rc == 0 && verbose)
        printf("{\"event\":\"repack_progress\",\"layers\":%u,\"loops\":%u}\n",
               new_layers, new_loops);
    return rc;
}

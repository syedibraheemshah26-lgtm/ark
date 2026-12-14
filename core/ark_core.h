/*
 * ArkForge core — Attention Routing Kernels (Ark) engine.
 *
 * Portable C11. No BLAS, no PyTorch, no CUDA. Weights live in a flat
 * mmap'd .arkmodel file and are streamed through a ping-pong buffer.
 */
#ifndef ARK_CORE_H
#define ARK_CORE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define ARK_VERSION "1.8.1"
#define ARK_MAGIC "ARKMDL01"
#define ARK_MAX_TENSORS 2048
#define ARK_NAME_LEN 32
#define ARK_MAX_DIMS 4
#define ARK_TILE_BYTES (2u * 1024u * 1024u)
#define ARK_MEZO_K 4
#define ARK_TILE_REFRESH 1
#define ARK_HOT_KEEP_DIV 10
#define ARK_MAX_THREADS 256
#define ARK_DEFAULT_HOPS 16
#define ARK_FAST_HOPS 8
#define ARK_DEEP_HOPS 32
#define ARK_MAX_ACTIVE_HOPS 32
#define ARK_FLAG_FP32_IO 1u
#define ARK_FLAG_FP32_ALL 2u
#define ARK_FLAG_LAZY_INIT 4u
#define ARK_GPU_NAME_LEN 128

typedef struct {
    int  detected;
    char name[ARK_GPU_NAME_LEN];
    char backend[32];
    int  vram_total_mb;
    int  vram_free_mb;
    char reason[160];
} ark_gpu_info_t;

int  ark_gpu_probe(ark_gpu_info_t *out);
int  ark_gpu_init(int enabled, int vram_mb);
void ark_gpu_shutdown(void);
int  ark_gpu_active(void);
const char *ark_gpu_backend(void);

enum {
    ARK_Q_TERNARY = 0, /* 1.58-bit: -1/0/+1, 5 per byte */
    ARK_Q_INT4    = 1, /* 4-bit: -8..7, 2 per byte     */
    ARK_Q_FP32    = 2  /* unquantized master tensor    */
};

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t n_tensors;

    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t d_ff;
    uint32_t n_phys_layers;
    uint32_t n_loops_max;
    uint32_t vocab_size;
    uint32_t max_seq;

    uint32_t quant;
    uint32_t flags;
    uint32_t kl_samples;
    uint32_t cur_loops;
    uint32_t cur_ctx;
    uint32_t lora_rank;

    float retention_target;
    float router_tau;
    float lr;
    float budget_lambda;
    float kl_weight;
    float budget_weight;

    uint64_t train_steps;
    uint64_t train_tokens;
    uint64_t rng_seed;
    uint64_t created_unix;

    uint32_t reserved[8];
} ark_header_t;

typedef struct {
    char     name[ARK_NAME_LEN];
    uint32_t ndim;
    uint32_t dims[ARK_MAX_DIMS];
    uint32_t quant;
    uint32_t row_len;      /* columns per row (for scale lookup) */
    uint64_t n_elem;
    uint64_t data_off;     /* packed data offset */
    uint64_t packed_bytes;
    uint64_t scale_off;    /* fp32 scale per row, 0 for fp32 tensors */
    uint64_t init_off;     /* lazy-init bitmap, 0 when fully initialized */
    uint32_t scale_count;
    uint32_t init_bytes;
    uint32_t flags;
    uint32_t reserved;
} ark_tensor_entry_t;

typedef struct {
    int      tensor;
    size_t   row0;
    size_t   nrows;
    size_t   cols;
    int8_t  *data;
    uint64_t *pos_mask;   /* ternary +1 bit planes, one word per 64 cols */
    uint64_t *neg_mask;   /* ternary -1 bit planes */
    size_t   mask_words;
    size_t   bytes;
    uint64_t used;
} ark_cache_entry_t;

typedef struct {
    ark_cache_entry_t *v;
    size_t             n;
    size_t             cap;
    size_t             budget_bytes;
    size_t             used_bytes;
    uint64_t           clock;
    uint64_t           hits;
    uint64_t           misses;
    uint64_t           evictions;
} ark_tile_cache_t;

typedef struct {
    ark_header_t         hdr;
    ark_tensor_entry_t   tensors[ARK_MAX_TENSORS];
    int                  n_tensors;
    uint8_t             *map;
    size_t               map_size;
    int                  fd;
    int                  writable;
    char                 path[512];
    int8_t              *mm_buf[2];   /* reusable unpack buffers for streaming matmul */
    uint64_t            *mm_pos[2];   /* ternary bit-slice ping-pong buffers */
    uint64_t            *mm_neg[2];
    size_t               mm_cap;
    size_t               mm_mask_cap; /* words per ping-pong mask buffer */
    size_t               tile_bytes;  /* adaptive streaming tile size */
    ark_tile_cache_t     cache;       /* pinned unpacked hot tiles */

    /* One-tile activation capture used by tile-subspace MeZO. */
    int                  cap_tensor;
    size_t               cap_row0;
    size_t               cap_rows;
    size_t               cap_cols;
    float               *cap_x;
    float               *cap_y;
    int                  cap_has_x;
    int                  cap_has_y;
} ark_model_t;

/* Ping-pong tile streamer. */
typedef struct {
    ark_model_t        *m;
    ark_tensor_entry_t *t;
    size_t              rows;
    size_t              cols;
    size_t              stride;
    size_t              tile_rows;
    size_t              n_tiles;
    size_t              cur;
    size_t              front_row0;
    size_t              front_rows;
    int8_t             *codes[2];
    size_t              codes_cap;
    int                 front;
} ark_stream_t;

typedef struct {
    int      tensor;
    uint32_t row_start;
    uint32_t row_count;
} ark_tile_ref_t;

typedef struct {
    ark_tile_ref_t *v;
    size_t          n;
} ark_tile_list_t;

/* ---- ark_stream.c ---------------------------------------------------- */
int  ark_model_open(ark_model_t *m, const char *path, int writable);
void ark_model_close(ark_model_t *m);
int  ark_model_flush(ark_model_t *m);
ark_tensor_entry_t *ark_tensor_find(ark_model_t *m, const char *name);
float *ark_tensor_f32(ark_model_t *m, ark_tensor_entry_t *t);
size_t ark_tensor_rows(const ark_tensor_entry_t *t);
size_t ark_tensor_cols(const ark_tensor_entry_t *t);

int  ark_model_create(const char *path, ark_header_t *hdr, int verbose);
int  ark_model_repack_layers(const char *path, uint32_t new_layers,
                             uint32_t new_loops, int verbose);
int  ark_preset_config(const char *name, ark_header_t *hdr);

void ark_madvise_drop(void *p, size_t n);
void ark_cache_set_budget(ark_model_t *m, size_t bytes);
void ark_cache_clear(ark_model_t *m);
const int8_t *ark_cache_get(ark_model_t *m, int tensor, size_t row0,
                            size_t nrows, size_t cols);
const uint64_t *ark_cache_get_ternary(ark_model_t *m, int tensor, size_t row0,
                                      size_t nrows, size_t cols,
                                      const uint64_t **neg_out);
void ark_cache_put(ark_model_t *m, int tensor, size_t row0, size_t nrows,
                   size_t cols, const int8_t *data);
void ark_cache_drop_tensor(ark_model_t *m, int tensor);
size_t ark_cache_used_bytes(const ark_model_t *m);

/* Error-feedback ternary accumulator (4-bit residual nibble per weight). */
void ark_lazy_init_rows(ark_model_t *m, const ark_tensor_entry_t *t,
                        size_t row0, size_t nrows);
int  ark_ef_apply(ark_model_t *m, const ark_tile_ref_t *r,
                  const float *grad, float lr, uint64_t *flips_out);
uint64_t ark_ef_flips(void);
void ark_ef_reset(void);

/* Global Wave-Jolt state.  Summaries are 8 positional sub-chunks so token
   order survives folding and streaming. */
#define ARK_WAVE_BINS 8
typedef struct {
    int      enabled;
    float    hz;
    double   interval;
    double   last_time;
    uint64_t jolts;
    uint64_t tiles_updated;
    uint64_t flips;
    uint64_t head_updates;
    uint64_t forward_pulses;
    uint64_t backward_pulses;
    uint64_t subchunks;
    uint64_t skipped;
    uint64_t fastforward_tokens;
    float    head_delta;
    float    delta_norm;
    float    importance;
    float    bin_spread;
    float    last_loss;
    int      bins;
    int      last_tile;
} ark_wave_stats_t;

void ark_wave_configure(int enabled, float hz);
void ark_wave_reset(void);
ark_wave_stats_t ark_wave_stats(void);
void ark_wave_set_summary(const float *x, int d);
void ark_wave_set_delta(const float *delta, int d);
void ark_wave_set_sequence(const float *feat, int n, int d, int T);
void ark_wave_record(ark_model_t *m, const ark_tile_ref_t *r,
                     const float *x, int d);
void ark_wave_record_bin(ark_model_t *m, const ark_tile_ref_t *r,
                         const float *x, int d, int bin);
int  ark_wave_jolt(ark_model_t *m, ark_tile_list_t *tiles,
                   uint64_t step, float lr);
int  ark_wave_tick(ark_model_t *m, ark_tile_list_t *tiles,
                   uint64_t step, float lr);
double ark_rss_mb(void);
int    ark_seq_bin(int index, int count);
void   ark_seq_bin_accumulate(float *bins, const float *x, int d, int bin);
double ark_now_sec(void);
uint64_t ark_unix_time(void);

/* Cooperative mid-step training control. */
void ark_train_set_control(const char *pause_path, const char *stop_path);
void ark_train_set_threads_cfg(const char *path);
void ark_train_clear_control(void);
int  ark_train_interrupted(void);
int  ark_train_poll(void);

int  ark_tiles_build(ark_model_t *m, size_t tile_bytes, ark_tile_list_t *out);
void ark_tiles_free(ark_tile_list_t *tl);
int  ark_tile_shift(ark_model_t *m, const ark_tile_ref_t *r, int mult,
                    uint64_t seed, uint64_t step);
int  ark_tile_finish(ark_model_t *m, const ark_tile_ref_t *r, float lr,
                     uint64_t seed, uint64_t step, float dloss);

/* ---- ark_math.c ------------------------------------------------------ */
size_t ark_row_stride(int quant, size_t cols);
int    ark_code_min(int quant);
int    ark_code_max(int quant);
int    ark_unpack_code(const uint8_t *row, int quant, size_t col);
void   ark_pack_code(uint8_t *row, int quant, size_t col, int code);
void   ark_unpack_tile(const ark_model_t *m, const ark_tensor_entry_t *t,
                       size_t row0, size_t nrows, int8_t *out);
float  ark_row_scale(const ark_model_t *m, const ark_tensor_entry_t *t, size_t row);
void   ark_embed_row(const ark_model_t *m, const ark_tensor_entry_t *t,
                     size_t row, float *out);

void ark_matmul(ark_model_t *m, ark_tensor_entry_t *t, const float *x, float *y);
void ark_matmul_hot(ark_model_t *m, ark_tensor_entry_t *t, const float *x, float *y,
                    const int *idx, size_t nidx);
void ark_matvec_rows(ark_model_t *m, ark_tensor_entry_t *t, size_t row0, size_t nrows,
                     const float *x, float *y);
void ark_matmul_f32(const float *w, const float *x, float *y, size_t rows, size_t cols);
void ark_matmul_f32_nt(const float *w, const float *x, float *y, size_t rows, size_t cols);
float ark_dot_i8_f32(const int8_t *w, const float *x, size_t n);
float ark_dot_i8_f32_idx(const int8_t *w, const float *x, const int *idx, size_t nidx);
void  ark_tern_masks_from_i8(const int8_t *w, size_t rows, size_t cols,
                             uint64_t *pos, uint64_t *neg);
void ark_unpack_codes(const uint8_t *codes, int quant, size_t rows, size_t cols,
                      int8_t *out);
void ark_set_threads(int n);
int  ark_get_threads(void);
int  ark_default_threads(void);
void ark_capture_begin(ark_model_t *m, int tensor, size_t row0, size_t rows,
                       size_t cols);
void ark_capture_clear(ark_model_t *m);
void ark_capture_rows(ark_model_t *m, const ark_tensor_entry_t *t, size_t row0,
                      size_t nrows, const float *x, const float *y);
void ark_capture_scalar(ark_model_t *m, const ark_tensor_entry_t *t, size_t row,
                        const float *x, size_t n, float y);
int  ark_capture_ready(const ark_model_t *m);
int  ark_orth_sign(uint64_t seed, uint64_t step, uint64_t tile, uint64_t elem, int k);
void ark_rmsnorm(const float *x, const float *w, float *y, size_t d);
float ark_dot(const float *a, const float *b, size_t n);
float ark_sigmoidf(float x);
float ark_siluf(float x);
float ark_phi(float x);
float ark_softmax_topk(const float *logits, size_t n, float temp, int top_k,
                       uint64_t *rng);

uint64_t ark_splitmix64(uint64_t x);
int ark_sign_at(uint64_t seed, uint64_t step, uint64_t tile, uint64_t elem);
int ark_z_at(uint64_t seed, uint64_t step, uint64_t tile, uint64_t elem, int sparse);

/* ---- ark_train.c ----------------------------------------------------- */
typedef struct {
    int      cap;
    int      count;
    float   *k;
    float   *v;
    float   *lpos;
    int     *pos;
} ark_kv_t;

typedef struct {
    int      K, K_max, L, KH, H, dh, d, ff, vocab, ctx, ctx_max;
    int      active_hops, hops_req, cur_hop, adapter_cap, step_cap;
    float   *S;      /* [K*L*KH*dh*dh] */
    float   *z;      /* [K*L*KH*dh]    */
    float   *logf;   /* [K*L*KH]       */
    ark_kv_t *kv;    /* [K*L*KH]       */

    float   *x, *h, *q, *k, *v, *qlin, *klin;
    float   *attn, *tmp, *ff1, *ff3, *logits;
    float   *ctx_trace; /* running token-embedding context for the readout */
    float   *qexp, *kexp, *qphi, *kphi, *num_lin, *num_exp;
    float   *lora_tmp, *lora_q, *lora_k;
    float   *lora_adapt;
    int     *hot_idx;
    int      hot_n;
    int      hot_total;
    int      hot_kept;

    /* Tile-subspace MeZO cache state. */
    int      tile_active;
    int      tile_K;
    int      tile_ctx;
    float    tile_base_loss;
    int      tile_has_base;

    int      prev_token;
    int      prev_token2;
    int      step_retained;
    int      step_total;
    long long retained_total;
    long long entries_total;

    /* router distillation buffers (loop 0) */
    int      kl_on;
    int      kl_T;
    int      kl_cap;
    int      kl_Q;
    int      kl_layers;
    int     *kl_sample_pos; /* [kl_Q] */
    float   *kl_kexp;       /* [L*T*KH*dh] */
    float   *kl_klin;       /* [L*T*KH*dh] */
    float   *kl_v;          /* [L*T*KH*dh] */
    float   *kl_p;          /* [L*T*KH]    */
    float   *kl_r;          /* [L*T*KH]    */
    float   *kl_logf;       /* [L*T*KH]    */
    float   *kl_qexp;       /* [L*Q*H*dh]  */
    float   *kl_qlin;       /* [L*Q*H*dh]  */
} ark_fwd_t;

ark_fwd_t *ark_fwd_new(const ark_model_t *m, int max_ctx, int kl_on);
void       ark_fwd_free(ark_fwd_t *f);
void       ark_fwd_reset(ark_fwd_t *f, int K, int ctx, int kl_on);
void       ark_fwd_set_hops(ark_fwd_t *f, int hops);
int        ark_fwd_step(ark_model_t *m, ark_fwd_t *f, int token, int pos);
float      ark_forward_loss(ark_model_t *m, ark_fwd_t *f, const int32_t *tokens,
                            int B, int T, int K, float *kl_out, float *ret_out);
float      ark_router_kl(ark_model_t *m, ark_fwd_t *f, int T, int Q);
int        ark_generate(ark_model_t *m, ark_fwd_t *f, const int32_t *prompt,
                        int np, int max_new, float temp, int top_k,
                        int32_t *out, int *out_n, int *trace_keep,
                        int *trace_total, uint64_t seed);
float      ark_mezo_step(ark_model_t *m, ark_fwd_t *f, ark_tile_list_t *tiles,
                         const int32_t *tokens, int B, int T, int K,
                         float lr, uint64_t seed, uint64_t step,
                         float *kl_out, float *ret_out);
float      ark_mezo_step_tile(ark_model_t *m, ark_fwd_t *f, ark_tile_list_t *tiles,
                              const int32_t *tokens, int B, int T, int K,
                              float lr, uint64_t seed, uint64_t step,
                              float *kl_out, float *ret_out,
                              int *active_tile, float *local_out,
                              float *hot_out, int *threads_out);

/* ---- main.c ---------------------------------------------------------- */
int ark_cmd_create(int argc, char **argv);
int ark_cmd_info(int argc, char **argv);
int ark_cmd_train(int argc, char **argv);
int ark_cmd_generate(int argc, char **argv);

#endif /* ARK_CORE_H */

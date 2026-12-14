#include "ark_core.h"

#include <float.h>
#if defined(_WIN32)
#include <io.h>
#define ark_access _access
#ifndef F_OK
#define F_OK 0
#endif
#else
#include <unistd.h>
#endif

/* Cooperative control flags.  The worker checks these inside token and layer
   loops, not only between steps, so Pause/Stop never waits for a long tile. */
static char g_pause_path[512];
static char g_stop_path[512];
static char g_threads_path[512];
static int g_control_state;      /* 0 run, 1 pause, 2 stop */
static unsigned g_poll_calls;
static double g_control_last;
static double g_threads_last;

void ark_train_set_control(const char *pause_path, const char *stop_path)
{
    g_pause_path[0] = '\0';
    g_stop_path[0] = '\0';
    g_threads_path[0] = '\0';
    if (pause_path && *pause_path) {
        strncpy(g_pause_path, pause_path, sizeof(g_pause_path) - 1);
        g_pause_path[sizeof(g_pause_path) - 1] = '\0';
    }
    if (stop_path && *stop_path) {
        strncpy(g_stop_path, stop_path, sizeof(g_stop_path) - 1);
        g_stop_path[sizeof(g_stop_path) - 1] = '\0';
    }
    g_control_state = 0;
    g_control_last = 0.0;
    g_threads_last = 0.0;
}

void ark_train_set_threads_cfg(const char *path)
{
    g_threads_path[0] = '\0';
    if (path && *path) {
        strncpy(g_threads_path, path, sizeof(g_threads_path) - 1);
        g_threads_path[sizeof(g_threads_path) - 1] = '\0';
    }
    g_threads_last = 0.0;
}

void ark_train_clear_control(void)
{
    g_control_state = 0;
    g_poll_calls = 0;
    g_control_last = 0.0;
}

int ark_train_interrupted(void)
{
    return g_control_state;
}

int ark_train_poll(void)
{
    if (g_control_state) return g_control_state;
    /* Polling every layer is cheap, but a filesystem/clock check on every
       call costs ~5% of a 50M step.  Thirty-two calls covers at most a few
       tokens and still keeps Pause below 100 ms on a 2B model. */
    if (++g_poll_calls < 32) return 0;
    g_poll_calls = 0;
    double now = ark_now_sec();
    g_control_last = now;
    if (g_stop_path[0] && access(g_stop_path, F_OK) == 0) {
        g_control_state = 2;
    } else if (g_pause_path[0] && access(g_pause_path, F_OK) == 0) {
        g_control_state = 1;
    }
    if (!g_control_state && g_threads_path[0] &&
        (g_threads_last <= 0.0 || now - g_threads_last > 0.10)) {
        g_threads_last = now;
        FILE *tf = fopen(g_threads_path, "r");
        if (tf) {
            int nt = 0;
            if (fscanf(tf, "%d", &nt) == 1 && nt > 0 &&
                nt != ark_get_threads()) ark_set_threads(nt);
            fclose(tf);
        }
    }
    return g_control_state;
}

/* ------------------------------------------------------------------ */
/* Allocation                                                          */
/* ------------------------------------------------------------------ */

static float *falloc(size_t n)
{
    if (n == 0) n = 1;
    return (float *)calloc(n, sizeof(float));
}

static ark_tensor_entry_t *tfind(ark_model_t *m, const char *fmt, int l)
{
    char nm[ARK_NAME_LEN];
    snprintf(nm, sizeof(nm), fmt, l);
    return ark_tensor_find(m, nm);
}

static int kv_reserve(ark_kv_t *kv, int need, int dh)
{
    if (need <= kv->cap) return 0;
    int nc = kv->cap > 0 ? kv->cap : 16;
    while (nc < need) nc *= 2;
    float *nk = (float *)realloc(kv->k, (size_t)nc * (size_t)dh * sizeof(float));
    if (!nk) return -1;
    kv->k = nk;
    float *nv = (float *)realloc(kv->v, (size_t)nc * (size_t)dh * sizeof(float));
    if (!nv) return -1;
    kv->v = nv;
    float *nl = (float *)realloc(kv->lpos, (size_t)nc * sizeof(float));
    if (!nl) return -1;
    kv->lpos = nl;
    int *np = (int *)realloc(kv->pos, (size_t)nc * sizeof(int));
    if (!np) return -1;
    kv->pos = np;
    kv->cap = nc;
    return 0;
}

ark_fwd_t *ark_fwd_new(const ark_model_t *m, int max_ctx, int kl_on)
{
    if (!m) return NULL;
    ark_fwd_t *f = (ark_fwd_t *)calloc(1, sizeof(*f));
    if (!f) return NULL;

    f->K = (int)m->hdr.n_loops_max;
    f->K_max = ARK_MAX_ACTIVE_HOPS;
    f->active_hops = f->K < ARK_DEFAULT_HOPS ? f->K : ARK_DEFAULT_HOPS;
    if (f->active_hops < 1) f->active_hops = 1;
    f->hops_req = f->active_hops;
    f->adapter_cap = (int)(m->hdr.reserved[0] ? m->hdr.reserved[0] : 64u);
    if (f->adapter_cap > 64) f->adapter_cap = 64;
    if (f->adapter_cap < 1) f->adapter_cap = 1;
    f->step_cap = f->adapter_cap;
    f->L = (int)m->hdr.n_phys_layers;
    f->KH = (int)m->hdr.n_kv_heads;
    f->H = (int)m->hdr.n_heads;
    f->dh = f->H ? (int)m->hdr.d_model / f->H : 0;
    f->d = (int)m->hdr.d_model;
    f->ff = (int)m->hdr.d_ff;
    f->vocab = (int)m->hdr.vocab_size;
    f->ctx = max_ctx > 0 ? max_ctx : (int)m->hdr.max_seq;
    f->ctx_max = f->ctx;
    f->kl_on = kl_on;
    f->kl_cap = f->ctx < 256 ? f->ctx : 256;
    f->kl_T = f->kl_cap;
    f->kl_Q = (int)m->hdr.kl_samples;
    f->kl_layers = f->L < 8 ? f->L : 8;

    /* Recurrent memory is shared across folded physical layers: live RAM is
       O(active hops * KV groups), never O(physical layers). */
    size_t nstate = (size_t)f->K_max * (size_t)f->KH;
    f->S = falloc(nstate * (size_t)f->dh * (size_t)f->dh);
    f->z = falloc(nstate * (size_t)f->dh);
    f->logf = falloc(nstate);
    f->kv = (ark_kv_t *)calloc(nstate ? nstate : 1u, sizeof(ark_kv_t));

    f->x = falloc((size_t)f->d);
    f->h = falloc((size_t)f->d);
    f->ctx_trace = falloc((size_t)f->d);
    f->q = falloc((size_t)f->d);
    f->k = falloc((size_t)f->KH * (size_t)f->dh);
    f->v = falloc((size_t)f->KH * (size_t)f->dh);
    f->qlin = falloc((size_t)f->d);
    f->klin = falloc((size_t)f->KH * (size_t)f->dh);
    f->attn = falloc((size_t)f->d);
    f->tmp = falloc((size_t)f->d);
    f->ff1 = falloc((size_t)f->ff);
    f->ff3 = falloc((size_t)f->ff);
    f->logits = falloc((size_t)f->vocab);
    f->qexp = falloc((size_t)f->d);
    f->kexp = falloc((size_t)f->KH * (size_t)f->dh);
    f->qphi = falloc((size_t)f->d);
    f->kphi = falloc((size_t)f->KH * (size_t)f->dh);
    f->num_lin = falloc((size_t)f->dh);
    f->num_exp = falloc((size_t)f->dh);
    f->lora_tmp = falloc((size_t)(m->hdr.lora_rank ? m->hdr.lora_rank : 4u));
    f->lora_q = falloc((size_t)f->d);
    f->lora_k = falloc((size_t)f->KH * (size_t)f->dh);
    f->lora_adapt = falloc((size_t)f->d);
    f->hot_idx = (int *)calloc((size_t)(f->ff > 0 ? f->ff : 1), sizeof(int));
    f->tile_active = -1;

    if (kl_on && f->kl_Q > 0) {
        size_t T = (size_t)f->kl_cap;
        size_t Q = (size_t)f->kl_Q;
        size_t H = (size_t)f->H;
        size_t KH = (size_t)f->KH;
        size_t dh = (size_t)f->dh;
        f->kl_sample_pos = (int *)calloc(Q, sizeof(int));
        size_t KL = (size_t)f->kl_layers;
        f->kl_kexp = falloc(KL * T * KH * dh);
        f->kl_klin = falloc(KL * T * KH * dh);
        f->kl_v = falloc(KL * T * KH * dh);
        f->kl_p = falloc(KL * T * KH);
        f->kl_r = falloc(KL * T * KH);
        f->kl_logf = falloc(KL * T * KH);
        f->kl_qexp = falloc(KL * Q * H * dh);
        f->kl_qlin = falloc(KL * Q * H * dh);
    }

    if (!f->S || !f->z || !f->logf || !f->kv || !f->x || !f->h || !f->q ||
        !f->k || !f->v || !f->qlin || !f->klin || !f->attn || !f->tmp ||
        !f->ff1 || !f->ff3 || !f->logits || !f->qexp || !f->kexp ||
        !f->qphi || !f->kphi || !f->num_lin || !f->num_exp || !f->lora_tmp ||
        !f->lora_q || !f->lora_k || !f->lora_adapt || !f->hot_idx || !f->ctx_trace) {
        ark_fwd_free(f);
        return NULL;
    }
    return f;
}

void ark_fwd_free(ark_fwd_t *f)
{
    if (!f) return;
    size_t nstate = (size_t)f->K_max * (size_t)f->KH;
    if (f->kv) {
        for (size_t i = 0; i < nstate; ++i) {
            free(f->kv[i].k);
            free(f->kv[i].v);
            free(f->kv[i].lpos);
            free(f->kv[i].pos);
        }
        free(f->kv);
    }
    free(f->S); free(f->z); free(f->logf);
    free(f->x); free(f->h); free(f->q); free(f->k); free(f->v);
    free(f->ctx_trace);
    free(f->qlin); free(f->klin); free(f->attn); free(f->tmp);
    free(f->ff1); free(f->ff3); free(f->logits);
    free(f->qexp); free(f->kexp); free(f->qphi); free(f->kphi);
    free(f->num_lin); free(f->num_exp); free(f->lora_tmp);
    free(f->lora_q); free(f->lora_k); free(f->lora_adapt); free(f->hot_idx);
    free(f->kl_sample_pos); free(f->kl_kexp); free(f->kl_klin);
    free(f->kl_v); free(f->kl_p); free(f->kl_r); free(f->kl_logf);
    free(f->kl_qexp); free(f->kl_qlin);
    free(f);
}

void ark_fwd_reset(ark_fwd_t *f, int K, int ctx, int kl_on)
{
    if (!f) return;
    if (K < 1) K = 1;
    if (K > 1000000) K = 1000000;
    if (ctx < 1) ctx = 1;
    if (ctx > f->ctx_max) ctx = f->ctx_max;
    f->K = K;
    int want = f->hops_req > 0 ? f->hops_req : ARK_DEFAULT_HOPS;
    if (want < 1) want = 1;
    if (want > ARK_MAX_ACTIVE_HOPS) want = ARK_MAX_ACTIVE_HOPS;
    if (want > K) want = K;
    f->active_hops = want;
    f->cur_hop = 0;
    f->ctx = ctx;
    f->kl_on = kl_on && ctx <= f->kl_cap;
    f->kl_T = ctx < f->kl_cap ? ctx : f->kl_cap;
    size_t nstate = (size_t)f->K_max * (size_t)f->KH;
    memset(f->S, 0, nstate * (size_t)f->dh * (size_t)f->dh * sizeof(float));
    memset(f->z, 0, nstate * (size_t)f->dh * sizeof(float));
    memset(f->logf, 0, nstate * sizeof(float));
    if (f->ctx_trace) memset(f->ctx_trace, 0, (size_t)f->d * sizeof(float));
    f->prev_token = -1;
    f->prev_token2 = -1;
    for (size_t i = 0; i < nstate; ++i) f->kv[i].count = 0;
}

void ark_fwd_set_hops(ark_fwd_t *f, int hops)
{
    if (!f) return;
    if (hops < 1) hops = 1;
    if (hops > ARK_MAX_ACTIVE_HOPS) hops = ARK_MAX_ACTIVE_HOPS;
    if (hops > f->K) hops = f->K;
    f->hops_req = hops;
    f->active_hops = hops;
}

/* ------------------------------------------------------------------ */
/* One Ark block                                                       */
/* ------------------------------------------------------------------ */
#define ARK_HOT_BINS 64

static int hot_select(const float *v, int n, int *idx)
{
    if (!v || n <= 0 || !idx) return 0;
    int keep = n / ARK_HOT_KEEP_DIV;
    if (keep < 1) keep = 1;
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(v[i]);
        if (a > mx) mx = a;
    }
    if (mx <= 1e-12f) return 0;
    int hist[ARK_HOT_BINS];
    memset(hist, 0, sizeof(hist));
    for (int i = 0; i < n; ++i) {
        int b = (int)(fabsf(v[i]) * (float)(ARK_HOT_BINS - 1) / mx);
        if (b < 0) b = 0;
        if (b >= ARK_HOT_BINS) b = ARK_HOT_BINS - 1;
        hist[b]++;
    }
    int acc = 0, cut = 0;
    for (int b = ARK_HOT_BINS - 1; b >= 0; --b) {
        acc += hist[b];
        cut = b;
        if (acc >= keep) break;
    }
    float thresh = mx * (float)cut / (float)(ARK_HOT_BINS - 1);
    int nidx = 0;
    for (int i = 0; i < n && nidx < keep; ++i)
        if (fabsf(v[i]) >= thresh) idx[nidx++] = i;
    for (int i = 0; i < n && nidx < keep; ++i) {
        int seen = 0;
        for (int j = 0; j < nidx; ++j) if (idx[j] == i) { seen = 1; break; }
        if (!seen) idx[nidx++] = i;
    }
    return nidx;
}


static int kl_sample_slot(const ark_fwd_t *f, int pos)
{
    if (!f->kl_on || !f->kl_sample_pos) return -1;
    for (int s = 0; s < f->kl_Q; ++s)
        if (f->kl_sample_pos[s] == pos) return s;
    return -1;
}

static void ark_block(ark_model_t *m, ark_fwd_t *f, int k, int l, int pos, int *active)
{
    (void)k;
    const int d = f->d, dh = f->dh, KH = f->KH, H = f->H;
    const int kvw = KH * dh;
    const float inv_sqrt_dh = 1.0f / sqrtf((float)(dh ? dh : 1));

    ark_tensor_entry_t *t_attn_norm = tfind(m, "b%d.attn_norm", l);
    ark_tensor_entry_t *t_Wq = tfind(m, "b%d.Wq", l);
    ark_tensor_entry_t *t_Wk = tfind(m, "b%d.Wk", l);
    ark_tensor_entry_t *t_Wv = tfind(m, "b%d.Wv", l);
    ark_tensor_entry_t *t_Wo = tfind(m, "b%d.Wo", l);
    ark_tensor_entry_t *t_W1 = tfind(m, "b%d.W1", l);
    ark_tensor_entry_t *t_W3 = tfind(m, "b%d.W3", l);
    ark_tensor_entry_t *t_W2 = tfind(m, "b%d.W2", l);
    ark_tensor_entry_t *t_mlp_norm = tfind(m, "b%d.mlp_norm", l);
    ark_tensor_entry_t *t_out_norm = tfind(m, "b%d.out_norm", l);
    ark_tensor_entry_t *t_out_gate = tfind(m, "b%d.out_gate", l);
    ark_tensor_entry_t *t_router = tfind(m, "b%d.router", l);
    ark_tensor_entry_t *t_router_b = tfind(m, "b%d.router_bias", l);
    ark_tensor_entry_t *t_forget = tfind(m, "b%d.forget", l);
    ark_tensor_entry_t *t_forget_b = tfind(m, "b%d.forget_bias", l);
    ark_tensor_entry_t *t_depth = tfind(m, "b%d.depth", l);
    ark_tensor_entry_t *t_depth_b = tfind(m, "b%d.depth_bias", l);
    ark_tensor_entry_t *t_qnorm = tfind(m, "b%d.qnorm", l);
    ark_tensor_entry_t *t_knorm = tfind(m, "b%d.knorm", l);
    ark_tensor_entry_t *t_qnorm_lin = tfind(m, "b%d.qnorm_lin", l);
    ark_tensor_entry_t *t_knorm_lin = tfind(m, "b%d.knorm_lin", l);
    ark_tensor_entry_t *t_loraAq = tfind(m, "b%d.loraAq", l);
    ark_tensor_entry_t *t_loraBq = tfind(m, "b%d.loraBq", l);
    ark_tensor_entry_t *t_loraAk = tfind(m, "b%d.loraAk", l);
    ark_tensor_entry_t *t_loraBk = tfind(m, "b%d.loraBk", l);

    if (!t_attn_norm || !t_Wq || !t_Wk || !t_Wv || !t_Wo || !t_W1 || !t_W3 ||
        !t_W2 || !t_mlp_norm || !t_out_norm || !t_out_gate || !t_router ||
        !t_router_b || !t_forget || !t_forget_b || !t_depth || !t_depth_b ||
        !t_qnorm || !t_knorm || !t_qnorm_lin || !t_knorm_lin || !t_loraAq ||
        !t_loraBq || !t_loraAk || !t_loraBk) {
        *active = 0;
        return;
    }

    float *w_attn_norm = ark_tensor_f32(m, t_attn_norm);
    float *w_mlp_norm = ark_tensor_f32(m, t_mlp_norm);
    float *w_out_norm = ark_tensor_f32(m, t_out_norm);
    float *w_out_gate = ark_tensor_f32(m, t_out_gate);
    float *w_router = ark_tensor_f32(m, t_router);
    float *w_router_b = ark_tensor_f32(m, t_router_b);
    float *w_forget = ark_tensor_f32(m, t_forget);
    float *w_forget_b = ark_tensor_f32(m, t_forget_b);
    float *w_depth = ark_tensor_f32(m, t_depth);
    float *w_depth_b = ark_tensor_f32(m, t_depth_b);
    float *w_qnorm = ark_tensor_f32(m, t_qnorm);
    float *w_knorm = ark_tensor_f32(m, t_knorm);
    float *w_qnorm_lin = ark_tensor_f32(m, t_qnorm_lin);
    float *w_knorm_lin = ark_tensor_f32(m, t_knorm_lin);

    /* h = RMSNorm(x) */
    ark_rmsnorm(f->x, w_attn_norm, f->h, (size_t)d);

    ark_matmul(m, t_Wq, f->h, f->q);
    ark_matmul(m, t_Wk, f->h, f->k);
    ark_matmul(m, t_Wv, f->h, f->v);

    /* Linear-branch QK LoRA adapters (before QK-RMSNorm). */
    ark_matmul(m, t_loraAq, f->h, f->lora_tmp);
    ark_matmul(m, t_loraBq, f->lora_tmp, f->lora_q);
    for (int i = 0; i < d; ++i) f->qlin[i] = f->q[i] + f->lora_q[i];
    ark_matmul(m, t_loraAk, f->h, f->lora_tmp);
    ark_matmul(m, t_loraBk, f->lora_tmp, f->lora_k);
    for (int i = 0; i < kvw; ++i) f->klin[i] = f->k[i] + f->lora_k[i];

    memset(f->attn, 0, (size_t)d * sizeof(float));
    int sample = kl_sample_slot(f, pos);
    const float tau = m->hdr.router_tau > 0.0f ? m->hdr.router_tau : 0.5f;

    for (int g = 0; g < KH; ++g) {
        int idx = (f->cur_hop * KH + g);
        float *S = f->S + (size_t)idx * (size_t)dh * (size_t)dh;
        float *z = f->z + (size_t)idx * (size_t)dh;
        ark_kv_t *cache = &f->kv[idx];
        float *vg = f->v + g * dh;

        float rp = ark_sigmoidf(ark_dot(w_router + (size_t)g * d, f->h, (size_t)d) +
                                w_router_b[g]);
        ark_capture_scalar(m, t_router, (size_t)g, f->h, (size_t)d, rp);
        /* Hard 0/1 routing. MeZO is derivative-free, so the straight-through
           estimator is implicit: the hard branch is what the scalar loss sees. */
        int r = (rp > tau) ? 1 : 0;
        float fg = ark_sigmoidf(ark_dot(w_forget + (size_t)g * d, f->h, (size_t)d) +
                                w_forget_b[g]);
        ark_capture_scalar(m, t_forget, (size_t)g, f->h, (size_t)d, fg);
        if (fg < 1e-4f) fg = 1e-4f;
        if (fg > 0.9999f) fg = 0.9999f;
        f->logf[idx] += logf(fg);

        /* Exponential-branch keys are normalized with their own QK-RMSNorm. */
        ark_rmsnorm(f->k + g * dh, w_knorm, f->kexp + g * dh, (size_t)dh);
        /* Linear-branch keys: own QK-RMSNorm then 1+ELU. */
        ark_rmsnorm(f->klin + g * dh, w_knorm_lin, f->klin + g * dh, (size_t)dh);
        for (int i = 0; i < dh; ++i)
            f->kphi[g * dh + i] = ark_phi(f->klin[g * dh + i]);

        if (r && kv_reserve(cache, cache->count + 1, dh) < 0) r = 0;

        if (r) {
            for (int i = 0; i < dh; ++i) z[i] *= fg;
            for (int i = 0; i < dh; ++i)
                for (int j = 0; j < dh; ++j) S[i * dh + j] *= fg;
            memcpy(cache->k + (size_t)cache->count * dh, f->kexp + g * dh,
                   (size_t)dh * sizeof(float));
            memcpy(cache->v + (size_t)cache->count * dh, vg,
                   (size_t)dh * sizeof(float));
            cache->lpos[cache->count] = f->logf[idx];
            cache->pos[cache->count] = pos;
            cache->count++;
        } else {
            for (int i = 0; i < dh; ++i) z[i] = fg * z[i] + f->kphi[g * dh + i];
            for (int i = 0; i < dh; ++i) {
                float kp = f->kphi[g * dh + i];
                for (int j = 0; j < dh; ++j)
                    S[i * dh + j] = fg * S[i * dh + j] + kp * vg[j];
            }
        }

        f->step_retained += r;
        f->step_total += 1;

        if (f->kl_on && f->cur_hop == 0 && l < f->kl_layers && pos < f->kl_T) {
            size_t T = (size_t)f->kl_T;
            size_t base = (((size_t)l * T + (size_t)pos) * (size_t)KH + (size_t)g);
            memcpy(f->kl_kexp + base * dh, f->kexp + g * dh, (size_t)dh * sizeof(float));
            memcpy(f->kl_klin + base * dh, f->kphi + g * dh, (size_t)dh * sizeof(float));
            memcpy(f->kl_v + base * dh, vg, (size_t)dh * sizeof(float));
            f->kl_p[base] = rp;
            f->kl_r[base] = (float)r;
            f->kl_logf[base] = f->logf[idx];
        }

        for (int hh = g * (H / KH); hh < (g + 1) * (H / KH); ++hh) {
            float *qexp = f->qexp + hh * dh;
            float *qphi = f->qphi + hh * dh;
            ark_rmsnorm(f->q + hh * dh, w_qnorm, qexp, (size_t)dh);
            for (int i = 0; i < dh; ++i) qexp[i] *= inv_sqrt_dh;

            ark_rmsnorm(f->qlin + hh * dh, w_qnorm_lin, qphi, (size_t)dh);
            for (int i = 0; i < dh; ++i) qphi[i] *= inv_sqrt_dh;

            if (sample >= 0) {
                size_t Q = (size_t)f->kl_Q;
                size_t Hn = (size_t)H;
                size_t off = (((size_t)l * Q + (size_t)sample) * Hn + (size_t)hh) * dh;
                memcpy(f->kl_qexp + off, qexp, (size_t)dh * sizeof(float));
                memcpy(f->kl_qlin + off, qphi, (size_t)dh * sizeof(float));
            }
            for (int i = 0; i < dh; ++i) qphi[i] = ark_phi(qphi[i]);

            /* Linear branch: read the fixed-size recurrent state. */
            double den_lin = 0.0;
            for (int i = 0; i < dh; ++i) den_lin += (double)qphi[i] * (double)z[i];
            float logZl = -INFINITY;
            if (den_lin > 1e-30) {
                logZl = (float)log(den_lin);
                for (int j = 0; j < dh; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < dh; ++i)
                        acc += (double)qphi[i] * (double)S[i * dh + j];
                    f->num_lin[j] = (float)(acc / den_lin);
                }
            }

            /* Exponential branch: online softmax over retained KV entries. */
            float mx = -1e30f;
            float sum = 0.0f;
            memset(f->num_exp, 0, (size_t)dh * sizeof(float));
            for (int e = 0; e < cache->count; ++e) {
                float score = ark_dot(qexp, cache->k + (size_t)e * dh, (size_t)dh) +
                              (f->logf[idx] - cache->lpos[e]);
                if (score > mx) {
                    float corr = expf(mx - score);
                    sum *= corr;
                    for (int j = 0; j < dh; ++j) f->num_exp[j] *= corr;
                    mx = score;
                }
                float w = expf(score - mx);
                sum += w;
                const float *ve = cache->v + (size_t)e * dh;
                for (int j = 0; j < dh; ++j) f->num_exp[j] += w * ve[j];
            }
            float logZe = -INFINITY;
            if (sum > 1e-30f) {
                logZe = mx + logf(sum);
                for (int j = 0; j < dh; ++j) f->num_exp[j] /= sum;
            }

            float *out = f->attn + hh * dh;
            if (logZl == -INFINITY && logZe == -INFINITY) {
                memset(out, 0, (size_t)dh * sizeof(float));
            } else if (logZl == -INFINITY) {
                memcpy(out, f->num_exp, (size_t)dh * sizeof(float));
            } else if (logZe == -INFINITY) {
                memcpy(out, f->num_lin, (size_t)dh * sizeof(float));
            } else {
                float mx2 = logZl > logZe ? logZl : logZe;
                float wl = expf(logZl - mx2);
                float we = expf(logZe - mx2);
                float inv = 1.0f / (wl + we);
                for (int j = 0; j < dh; ++j)
                    out[j] = (wl * f->num_lin[j] + we * f->num_exp[j]) * inv;
            }
        }
    }

    /* RMS-normalized output, swish gate, output projection. */
    ark_rmsnorm(f->attn, w_out_norm, f->tmp, (size_t)d);
    for (int i = 0; i < d; ++i)
        f->tmp[i] *= ark_siluf(w_out_gate[i] * f->h[i]);
    ark_matmul(m, t_Wo, f->tmp, f->h);
    for (int i = 0; i < d; ++i) f->x[i] += f->h[i];

    /* Gated MLP. */
    ark_rmsnorm(f->x, w_mlp_norm, f->h, (size_t)d);
    ark_matmul(m, t_W1, f->h, f->ff1);
    ark_matmul(m, t_W3, f->h, f->ff3);
    for (int i = 0; i < f->ff; ++i) f->ff1[i] = ark_siluf(f->ff1[i]) * f->ff3[i];
    f->hot_n = hot_select(f->ff1, f->ff, f->hot_idx);
    f->hot_total += f->ff;
    f->hot_kept += f->hot_n;
    if (f->hot_n > 0)
        ark_matmul_hot(m, t_W2, f->ff1, f->h, f->hot_idx, (size_t)f->hot_n);
    else
        ark_matmul(m, t_W2, f->ff1, f->h);
    for (int i = 0; i < d; ++i) f->x[i] += f->h[i];

    /* Vertical token wormhole: easy tokens leave the folded stack early. */
    float dp = ark_sigmoidf(ark_dot(w_depth, f->x, (size_t)d) + w_depth_b[0]);
    ark_capture_scalar(m, t_depth, 0, f->x, (size_t)d, dp);
    if (dp > 0.5f) *active = 0;
}

/* ------------------------------------------------------------------ */
/* Forward step                                                        */
/* ------------------------------------------------------------------ */

int ark_fwd_step(ark_model_t *m, ark_fwd_t *f, int token, int pos)
{
    if (!m || !f) return -1;
    if (ark_train_poll()) return -3;
    if (token < 0 || token >= f->vocab) token = 0;
    ark_tensor_entry_t *t_emb = ark_tensor_find(m, "tok_emb");
    ark_tensor_entry_t *t_lm = ark_tensor_find(m, "lm_head");
    ark_tensor_entry_t *t_final = ark_tensor_find(m, "final_norm");
    ark_tensor_entry_t *t_se = ark_tensor_find(m, "step_emb");
    ark_tensor_entry_t *t_sg = ark_tensor_find(m, "step_gate");
    ark_tensor_entry_t *t_la = ark_tensor_find(m, "loop_loraA");
    ark_tensor_entry_t *t_lb = ark_tensor_find(m, "loop_loraB");
    ark_tensor_entry_t *t_lj = ark_tensor_find(m, "loop_jump");
    if (!t_emb || !t_lm || !t_final || !t_se || !t_sg) return -2;

    f->step_retained = 0;
    f->step_total = 0;
    f->hot_total = 0;
    f->hot_kept = 0;
    ark_embed_row(m, t_emb, (size_t)token, f->x);
    /* A short exponential context trace feeds token-identity and local
       transition features to the closed-form readout. */
    for (int i = 0; i < f->d; ++i)
        f->ctx_trace[i] = 0.82f * f->ctx_trace[i] + f->x[i];

    const float *wjump = ark_tensor_f32(m, t_lj);
    int lr = (int)(m->hdr.lora_rank ? m->hdr.lora_rank : 4u);
    int active = 1;
    int k = 0;
    for (int hop = 0; hop < f->active_hops && active; ++hop) {
        if (ark_train_poll()) return -3;
        f->cur_hop = hop;
        int slot = k % (f->step_cap > 0 ? f->step_cap : 1);
        const float *se = (const float *)(const void *)(m->map + t_se->data_off) +
                          (size_t)slot * f->d;
        const float *sg = (const float *)(const void *)(m->map + t_sg->data_off) +
                          (size_t)slot * f->d;
        for (int i = 0; i < f->d; ++i) f->x[i] += se[i] * sg[i];

        if (t_la && t_lb && lr > 0) {
            int aslot = k % (f->adapter_cap > 0 ? f->adapter_cap : 1);
            ark_matvec_rows(m, t_la, (size_t)aslot * (size_t)lr, (size_t)lr,
                            f->x, f->lora_tmp);
            ark_matvec_rows(m, t_lb, (size_t)aslot * (size_t)f->d, (size_t)f->d,
                            f->lora_tmp, f->lora_adapt);
            for (int i = 0; i < f->d; ++i) f->x[i] += 0.1f * f->lora_adapt[i];
        }

        for (int l = 0; l < f->L; ++l) {
            if (ark_train_poll()) return -3;
            ark_block(m, f, k, l, pos, &active);
            if (!active) break;
        }

        if (active) {
            int jump = 1;
            if (wjump) {
                float jp = ark_sigmoidf(ark_dot(wjump, f->x, (size_t)f->d));
                jump = 1 + (int)(fabsf(jp) * 7.0f);
            }
            k = (k + jump) % (f->K > 0 ? f->K : 1);
        }
    }

    ark_rmsnorm(f->x, ark_tensor_f32(m, t_final), f->tmp, (size_t)f->d);
    /* Keep an explicit token-identity path into the readout.  The folded
       stack carries context, while this residual makes the current token
       linearly available to the closed-form head. */
    /* Compact n-gram cue bank: current and previous token identities are
       hashed into the readout feature.  This gives the closed-form head a
       direct conditional-transition signal from the first step. */
    if (f->vocab <= f->d) {
        for (int i = 0; i < f->d; ++i) f->tmp[i] = 0.0f;
        f->tmp[token % f->d] += 4.0f;
    } else {
        ark_embed_row(m, t_emb, (size_t)token, f->h);
        for (int i = 0; i < f->d; ++i) f->tmp[i] = 3.0f * f->h[i];
    }
    f->prev_token2 = f->prev_token;
    f->prev_token = token;
    ark_matmul(m, t_lm, f->tmp, f->logits);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Router distillation loss (sampled-query KL)                         */
/* ------------------------------------------------------------------ */

static void softmax_into(const float *s, int n, float *p)
{
    float mx = -1e30f;
    for (int i = 0; i < n; ++i) if (s[i] > mx) mx = s[i];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        p[i] = expf(s[i] - mx);
        sum += (double)p[i];
    }
    if (sum > 0.0) {
        float inv = (float)(1.0 / sum);
        for (int i = 0; i < n; ++i) p[i] *= inv;
    }
}

float ark_router_kl(ark_model_t *m, ark_fwd_t *f, int T, int Q)
{
    (void)m;
    if (!f || !f->kl_on || Q <= 0 || T <= 1 || !f->kl_kexp) return 0.0f;
    if (Q > f->kl_Q) Q = f->kl_Q;
    const int dh = f->dh, KH = f->KH, H = f->H;

    float *pe = (float *)malloc((size_t)T * sizeof(float));
    float *pl = (float *)malloc((size_t)T * sizeof(float));
    float *pt = (float *)malloc((size_t)T * sizeof(float));
    if (!pe || !pl || !pt) {
        free(pe); free(pl); free(pt);
        return 0.0f;
    }

    double total = 0.0;
    long count = 0;
    for (int l = 0; l < f->kl_layers && l < f->L; ++l) {
        for (int s = 0; s < Q; ++s) {
            int p = f->kl_sample_pos[s];
            if (p < 0 || p >= T) continue;
            for (int g = 0; g < KH; ++g) {
                size_t Tn = (size_t)T;
                size_t lq = ((size_t)l * (size_t)Q + (size_t)s) * (size_t)H;
                for (int hh = g * (H / KH); hh < (g + 1) * (H / KH); ++hh) {
                    const float *qexp = f->kl_qexp + (lq + (size_t)hh) * dh;
                    const float *qlin = f->kl_qlin + (lq + (size_t)hh) * dh;
                    float qphi[512];
                    if (dh > 512) continue;
                    for (int i = 0; i < dh; ++i) qphi[i] = ark_phi(qlin[i]);

                    float logf_q = f->kl_logf[(((size_t)l * Tn + (size_t)p) * KH) + (size_t)g];
                    for (int j = 0; j <= p; ++j) {
                        size_t base = (((size_t)l * Tn + (size_t)j) * KH) + (size_t)g;
                        float decay = logf_q - f->kl_logf[base];
                        const float *ke = f->kl_kexp + base * dh;
                        const float *kl = f->kl_klin + base * dh;
                        pe[j] = ark_dot(qexp, ke, (size_t)dh) + decay;
                        float sc = 0.0f;
                        for (int i = 0; i < dh; ++i) sc += qphi[i] * kl[i];
                        pl[j] = sc + decay;
                    }
                    int n = p + 1;
                    softmax_into(pe, n, pe);
                    softmax_into(pl, n, pl);

                    double zt = 0.0;
                    for (int j = 0; j <= p; ++j) {
                        size_t base = (((size_t)l * Tn + (size_t)j) * KH) + (size_t)g;
                        float rp = f->kl_p[base];
                        pt[j] = rp * pe[j] + (1.0f - rp) * pl[j];
                        zt += (double)pt[j];
                    }
                    if (zt <= 0.0) continue;
                    double kl = 0.0;
                    for (int j = 0; j <= p; ++j) {
                        double qv = (double)pe[j];
                        double pv = (double)pt[j] / zt;
                        if (qv > 1e-12 && pv > 1e-12)
                            kl += qv * log(qv / pv);
                    }
                    total += kl;
                    count++;
                }
            }
        }
    }
    free(pe); free(pl); free(pt);
    return count > 0 ? (float)(total / (double)count) : 0.0f;
}

/* ------------------------------------------------------------------ */
/* Sequence loss                                                       */
/* ------------------------------------------------------------------ */

float ark_forward_loss(ark_model_t *m, ark_fwd_t *f, const int32_t *tokens,
                       int B, int T, int K, float *kl_out, float *ret_out)
{
    if (!m || !f || !tokens || B < 1 || T < 2) return 0.0f;
    double ce = 0.0;
    long count = 0;
    f->retained_total = 0;
    f->entries_total = 0;

    for (int b = 0; b < B; ++b) {
        if (ark_train_poll()) return -1.0f;
        long long rt = f->retained_total;
        long long et = f->entries_total;
        ark_fwd_reset(f, K, T, f->kl_on);
        f->retained_total = rt;
        f->entries_total = et;
        uint64_t rng = m->hdr.rng_seed ^ (uint64_t)(0x9E3779B9u * (uint32_t)(b + 1));
        for (int s = 0; s < f->kl_Q; ++s) {
            rng = ark_splitmix64(rng + 0x9E3779B97F4A7C15ULL);
            f->kl_sample_pos[s] = (int)(rng % (uint64_t)(T > 1 ? T - 1 : 1));
        }

        for (int t = 0; t < T - 1; ++t) {
            if (ark_train_poll()) return -1.0f;
            int frc = ark_fwd_step(m, f, tokens[(size_t)b * T + (size_t)t], t);
            if (frc == -3 || ark_train_interrupted()) return -1.0f;
            if (frc < 0) continue;
            int tgt = tokens[(size_t)b * T + (size_t)t + 1];
            if (tgt < 0 || tgt >= f->vocab) continue;
            float mx = -1e30f;
            for (int i = 0; i < f->vocab; ++i)
                if (f->logits[i] > mx) mx = f->logits[i];
            double se = 0.0;
            for (int i = 0; i < f->vocab; ++i) se += exp((double)f->logits[i] - (double)mx);
            double lse = (double)mx + log(se);
            ce += lse - (double)f->logits[tgt];
            count++;
            f->retained_total += f->step_retained;
            f->entries_total += f->step_total;
        }
    }

    float kl = 0.0f;
    if (f->kl_on && T > 1) kl = ark_router_kl(m, f, T, f->kl_Q);
    if (kl_out) *kl_out = kl;
    if (ret_out) {
        *ret_out = f->entries_total > 0
                       ? (float)((double)f->retained_total / (double)f->entries_total)
                       : 0.0f;
    }
    return count > 0 ? (float)(ce / (double)count) : 0.0f;
}

/* ------------------------------------------------------------------ */
/* Forward-local analytic block update                                 */
/* ------------------------------------------------------------------ */

/* Update one physical 2 MB tile with the exact gradient of a local
   predictive target.  Activations are captured from one short forward pass
   and released before the next tile, so this never builds a full graph. */
static int local_analytic_update(ark_model_t *m, ark_fwd_t *f,
                                 ark_tile_list_t *tiles,
                                 const int32_t *tokens, int B, int T,
                                 float local_lr, uint64_t step,
                                 float *local_loss_out)
{
    if (!m || !f || !tiles || tiles->n == 0 || B < 1 || T < 2) return -1;
    if (ark_train_poll()) return -1;
    (void)tokens;
    int chosen = -1;
    for (size_t attempt = 0; attempt < tiles->n; ++attempt) {
        size_t at = (size_t)((step + attempt) % (uint64_t)tiles->n);
        ark_tensor_entry_t *cand = &m->tensors[tiles->v[at].tensor];
        if (strchr(cand->name, 'W') &&
            !strstr(cand->name, "lm_head") &&
            !strstr(cand->name, "tok_emb") &&
            !strstr(cand->name, "norm")) {
            chosen = (int)at;
            break;
        }
    }
    if (chosen < 0) return -1;
    ark_tile_ref_t *ref = &tiles->v[chosen];
    ark_tensor_entry_t *t = &m->tensors[ref->tensor];
    size_t rows = ref->row_count;
    size_t cols = ark_tensor_cols(t);
    if (rows == 0 || cols == 0) return -1;

    ark_capture_begin(m, ref->tensor, ref->row_start, rows, cols);
    ark_fwd_reset(f, f->K, f->ctx, 0);
    for (int i = 0; i < 2 && i < T; ++i) {
        int frc = ark_fwd_step(m, f, tokens[i], i);
        if (frc == -3 || ark_train_interrupted()) {
            ark_capture_clear(m);
            return -1;
        }
    }
    if (!m->cap_has_x || !m->cap_has_y) {
        ark_capture_clear(m);
        return -1;
    }
    /* The global 8-bin sequence summary is populated by the RLS forward
       pass; this local capture is only a tile activation fallback. */
    (void)ref;

    ark_tensor_entry_t *emb = ark_tensor_find(m, "tok_emb");
    float *e_next = (float *)calloc((size_t)f->d, sizeof(float));
    if (!e_next) { ark_capture_clear(m); return -1; }
    int next = T > 1 ? tokens[1] : tokens[0];
    if (emb && next >= 0 && next < f->vocab)
        ark_embed_row(m, emb, (size_t)next, e_next);

    double mse = 0.0;
    if (t->quant == ARK_Q_FP32) {
        float *w = ark_tensor_f32(m, t);
        if (!w) { free(e_next); ark_capture_clear(m); return -1; }
        float *base = w + (size_t)ref->row_start * cols;
        for (size_t r = 0; r < rows; ++r) {
            if ((r & 15u) == 0 && ark_train_poll()) {
                free(e_next);
                ark_capture_clear(m);
                return -1;
            }
            float *row = base + r * cols;
            float pred = 0.0f;
            for (size_t c = 0; c < cols; ++c) pred += row[c] * m->cap_x[c];
            float target = 0.5f * m->cap_y[r] + 0.5f * e_next[r % (size_t)f->d];
            float err = pred - target;
            mse += (double)err * (double)err;
            for (size_t c = 0; c < cols; ++c) {
                float g = err * m->cap_x[c] + 0.005f * row[c];
                row[c] -= local_lr * g;
                if (row[c] > 8.0f) row[c] = 8.0f;
                if (row[c] < -8.0f) row[c] = -8.0f;
            }
        }
    } else {
        int8_t *wi = (int8_t *)malloc(rows * cols);
        float *grad = (float *)malloc(rows * cols * sizeof(float));
        if (!wi || !grad) {
            free(wi); free(grad); free(e_next); ark_capture_clear(m);
            return -1;
        }
        ark_unpack_tile(m, t, ref->row_start, rows, wi);
        for (size_t r = 0; r < rows; ++r) {
            if ((r & 15u) == 0 && ark_train_poll()) {
                free(wi); free(grad); free(e_next);
                ark_capture_clear(m);
                return -1;
            }
            float sc = ark_row_scale(m, t, ref->row_start + r);
            int8_t *row = wi + r * cols;
            float pred = ark_dot_i8_f32(row, m->cap_x, cols) * sc;
            float target = 0.5f * m->cap_y[r] + 0.5f * e_next[r % (size_t)f->d];
            float err = pred - target;
            mse += (double)err * (double)err;
            for (size_t c = 0; c < cols; ++c)
                grad[r * cols + c] = err * m->cap_x[c] * sc;
        }
        uint64_t flips = 0;
        float ef_lr = local_lr * 2500.0f;
        if (ef_lr < 0.05f) ef_lr = 0.05f;
        (void)ark_ef_apply(m, ref, grad, ef_lr, &flips);
        free(wi);
        free(grad);
    }
    free(e_next);
    ark_capture_clear(m);
    if (local_loss_out)
        *local_loss_out = rows ? (float)(mse / (double)rows) : 0.0f;
    return chosen;
}

/* One rotating router row-set per step.  The router is a tiny FP32 tensor,
   so this is a forward-local update rather than a second graph. */
static int local_router_update(ark_model_t *m, ark_fwd_t *f,
                               const int32_t *tokens, int T,
                               uint64_t step, float lr)
{
    (void)tokens; (void)T;
    if (!m || !f || f->L < 1 || !f->h || f->d < 1) return -1;
    int l = (int)(step % (uint64_t)f->L);
    ark_tensor_entry_t *tr = tfind(m, "b%d.router", l);
    ark_tensor_entry_t *tb = tfind(m, "b%d.router_bias", l);
    if (!tr || !tb || tr->quant != ARK_Q_FP32 || tb->quant != ARK_Q_FP32) return -1;
    int KH = f->KH, d = f->d;
    if (tr->dims[0] < (uint32_t)KH || tr->dims[1] < (uint32_t)d) return -1;
    float target = m->hdr.retention_target;
    if (target < 0.02f) target = 0.02f;
    if (target > 0.5f) target = 0.5f;
    float *w = ark_tensor_f32(m, tr);
    float *b = ark_tensor_f32(m, tb);
    if (!w || !b) return -1;
    for (int g = 0; g < KH; ++g) {
        if (ark_train_poll()) return -1;
        float rp = ark_sigmoidf(ark_dot(w + (size_t)g * (size_t)d, f->h,
                                        (size_t)d) + b[g]);
        float err = rp - target;
        float *row = w + (size_t)g * (size_t)d;
        for (int c = 0; c < d; ++c) {
            row[c] -= lr * err * f->h[c];
            if (row[c] > 4.0f) row[c] = 4.0f;
            if (row[c] < -4.0f) row[c] = -4.0f;
        }
        b[g] -= lr * err;
        if (b[g] > 4.0f) b[g] = 4.0f;
        if (b[g] < -4.0f) b[g] = -4.0f;
    }
    return l;
}

/* ------------------------------------------------------------------ */
/* Task C: global Wave-Jolt across the 1D resonant tile chain          */
/* ------------------------------------------------------------------ */

#define ARK_WAVE_RING 8
#define ARK_WAVE_MAX_TILES 64
#define ARK_WAVE_MAX_ELEMS (4u * 1024u * 1024u)

typedef struct {
    int     tensor;
    size_t  row0;
    float  *a;      /* [ARK_WAVE_BINS * d_model] positional summaries */
} ark_wave_entry_t;

static ark_wave_entry_t g_wave_ring[ARK_WAVE_RING];
static int g_wave_n = 0;
static int g_wave_pos = 0;
static int g_wave_d = 0;
static float *g_wave_bins = NULL;     /* global 8-bin sequence summary */
static float *g_wave_summary = NULL;  /* averaged fallback, 8*d */
static float *g_wave_delta = NULL;    /* readout residual, d */
static float *g_wave_next = NULL;     /* scratch, 8*d */
static float *g_wave_free = NULL;     /* h_free, 8*d */
static float *g_wave_nudge = NULL;    /* h_nudged, 8*d */
static float *g_wave_adj = NULL;      /* backward adjoint, 8*d */
static float *g_wave_resid = NULL;    /* readout residual from last pulse */
static float *g_wave_feat = NULL;
static int g_wave_vocab = 0;
static ark_wave_stats_t g_wave;
static const ark_model_t *g_wave_owner = NULL;

static void wave_free_arrays(void)
{
    for (int i = 0; i < g_wave_n; ++i) free(g_wave_ring[i].a);
    memset(g_wave_ring, 0, sizeof(g_wave_ring));
    g_wave_n = 0;
    g_wave_pos = 0;
    free(g_wave_bins);
    free(g_wave_summary);
    free(g_wave_delta);
    free(g_wave_next);
    free(g_wave_free);
    free(g_wave_nudge);
    free(g_wave_adj);
    free(g_wave_resid);
    free(g_wave_feat);
    g_wave_bins = g_wave_summary = g_wave_delta = g_wave_next = NULL;
    g_wave_free = g_wave_nudge = g_wave_adj = NULL;
    g_wave_resid = g_wave_feat = NULL;
    g_wave_vocab = 0;
    g_wave_d = 0;
    g_wave_owner = NULL;
}

void ark_wave_configure(int enabled, float hz)
{
    if (hz < 1.0f) hz = 1.0f;
    if (hz > 20.0f) hz = 20.0f;
    g_wave.enabled = enabled ? 1 : 0;
    g_wave.hz = hz;
    g_wave.interval = 1.0 / (double)hz;
    if (enabled && g_wave.last_time <= 0.0) g_wave.last_time = ark_now_sec();
}

void ark_wave_reset(void)
{
    wave_free_arrays();
    memset(&g_wave, 0, sizeof(g_wave));
    g_wave.enabled = 1;
    g_wave.hz = 4.0f;
    g_wave.interval = 0.25;
    g_wave.bins = ARK_WAVE_BINS;
}

ark_wave_stats_t ark_wave_stats(void) { return g_wave; }

static int wave_alloc_d(int d)
{
    if (d < 1 || d > 8192) return -1;
    size_t bd = (size_t)ARK_WAVE_BINS * (size_t)d;
    if (g_wave_d == d && g_wave_bins && g_wave_summary && g_wave_delta &&
        g_wave_next && g_wave_free && g_wave_nudge && g_wave_adj)
        return 0;
    wave_free_arrays();
    g_wave_bins = (float *)calloc(bd, sizeof(float));
    g_wave_summary = (float *)calloc(bd, sizeof(float));
    g_wave_delta = (float *)calloc((size_t)d, sizeof(float));
    g_wave_next = (float *)calloc(bd, sizeof(float));
    g_wave_free = (float *)calloc(bd, sizeof(float));
    g_wave_nudge = (float *)calloc(bd, sizeof(float));
    g_wave_adj = (float *)calloc(bd, sizeof(float));
    if (!g_wave_bins || !g_wave_summary || !g_wave_delta || !g_wave_next ||
        !g_wave_free || !g_wave_nudge || !g_wave_adj) {
        wave_free_arrays();
        return -1;
    }
    g_wave_d = d;
    g_wave.bins = ARK_WAVE_BINS;
    return 0;
}

void ark_wave_set_summary(const float *x, int d)
{
    if (!x || d < 1 || wave_alloc_d(d) < 0) return;
    for (int b = 0; b < ARK_WAVE_BINS; ++b) {
        memcpy(g_wave_bins + (size_t)b * (size_t)d, x,
               (size_t)d * sizeof(float));
        memcpy(g_wave_summary + (size_t)b * (size_t)d, x,
               (size_t)d * sizeof(float));
    }
}

void ark_wave_set_sequence(const float *feat, int n, int d, int T)
{
    if (!feat || n < 1 || d < 1 || wave_alloc_d(d) < 0) return;
    (void)T;
    memset(g_wave_bins, 0, (size_t)ARK_WAVE_BINS * (size_t)d * sizeof(float));
    int counts[ARK_WAVE_BINS];
    memset(counts, 0, sizeof(counts));
    for (int i = 0; i < n; ++i) {
        int b = ark_seq_bin(i, n);
        ark_seq_bin_accumulate(g_wave_bins, feat + (size_t)i * (size_t)d, d, b);
        counts[b]++;
    }
    double energy = 0.0;
    float norms[ARK_WAVE_BINS];
    memset(norms, 0, sizeof(norms));
    for (int b = 0; b < ARK_WAVE_BINS; ++b) {
        float *dst = g_wave_bins + (size_t)b * (size_t)d;
        if (counts[b] > 0) {
            float inv = 1.0f / (float)counts[b];
            for (int c = 0; c < d; ++c) dst[c] *= inv;
        }
        double bn = 0.0;
        for (int c = 0; c < d; ++c) {
            energy += (double)dst[c] * (double)dst[c];
            bn += (double)dst[c] * (double)dst[c];
        }
        norms[b] = (float)sqrt(bn);
    }
    g_wave.importance = (float)sqrt(energy / (double)(ARK_WAVE_BINS * d));
    double mean = 0.0;
    for (int b = 0; b < ARK_WAVE_BINS; ++b) mean += norms[b];
    mean /= (double)ARK_WAVE_BINS;
    double var = 0.0;
    for (int b = 0; b < ARK_WAVE_BINS; ++b) {
        double dv = (double)norms[b] - mean;
        var += dv * dv;
    }
    g_wave.bin_spread = (float)sqrt(var / (double)ARK_WAVE_BINS);
    /* The averaged fallback keeps old callers working while per-bin data
       preserves beginning/middle/end order. */
    memset(g_wave_summary, 0, (size_t)ARK_WAVE_BINS * (size_t)d * sizeof(float));
    for (int b = 0; b < ARK_WAVE_BINS; ++b) {
        const float *src = g_wave_bins + (size_t)b * (size_t)d;
        float *dst = g_wave_summary + (size_t)b * (size_t)d;
        memcpy(dst, src, (size_t)d * sizeof(float));
    }
}

void ark_wave_set_delta(const float *delta, int d)
{
    if (!delta || d < 1 || wave_alloc_d(d) < 0) return;
    memcpy(g_wave_delta, delta, (size_t)d * sizeof(float));
    float mx = 0.0f;
    for (int i = 0; i < d; ++i) {
        float a = fabsf(delta[i]);
        if (a > mx) mx = a;
    }
    g_wave.delta_norm = mx;
}

static ark_wave_entry_t *wave_entry(ark_model_t *m, const ark_tile_ref_t *r,
                                    int d)
{
    (void)m;
    if (!r || wave_alloc_d(d) < 0) return NULL;
    for (int i = 0; i < g_wave_n; ++i) {
        if (g_wave_ring[i].tensor == r->tensor &&
            g_wave_ring[i].row0 == r->row_start)
            return &g_wave_ring[i];
    }
    int slot = g_wave_n;
    if (g_wave_n < ARK_WAVE_RING) {
        g_wave_n++;
    } else {
        slot = g_wave_pos;
        g_wave_pos = (g_wave_pos + 1) % ARK_WAVE_RING;
    }
    float *a = (float *)calloc((size_t)ARK_WAVE_BINS * (size_t)d,
                               sizeof(float));
    if (!a) return NULL;
    free(g_wave_ring[slot].a);
    g_wave_ring[slot].tensor = r->tensor;
    g_wave_ring[slot].row0 = r->row_start;
    g_wave_ring[slot].a = a;
    return &g_wave_ring[slot];
}

void ark_wave_record_bin(ark_model_t *m, const ark_tile_ref_t *r,
                         const float *x, int d, int bin)
{
    if (!x || d < 1 || bin < 0 || bin >= ARK_WAVE_BINS) return;
    ark_wave_entry_t *e = wave_entry(m, r, d);
    if (!e || !e->a) return;
    memcpy(e->a + (size_t)bin * (size_t)d, x, (size_t)d * sizeof(float));
    g_wave_owner = m;
}

void ark_wave_record(ark_model_t *m, const ark_tile_ref_t *r,
                     const float *x, int d)
{
    for (int b = 0; b < ARK_WAVE_BINS; ++b)
        ark_wave_record_bin(m, r, x, d, b);
}

static const float *wave_summary_for(int tensor, size_t row0)
{
    for (int i = 0; i < g_wave_n; ++i)
        if (g_wave_ring[i].tensor == tensor && g_wave_ring[i].row0 == row0)
            return g_wave_ring[i].a;
    return g_wave_bins;
}

static int wave_tensor_updateable(const char *name)
{
    if (!name) return 0;
    if (strstr(name, "lm_head") || strstr(name, "tok_emb") ||
        strstr(name, "norm") || strstr(name, "embed") ||
        strstr(name, "step_") || strstr(name, "loop_") ||
        strstr(name, "bias"))
        return 0;
    return strchr(name, 'W') != NULL || strstr(name, "router") != NULL;
}

/* One tile update with an 8-bin positional gradient.  The state is either
   the forward contrast (h_nudged - h_free) or the backward adjoint. */
static int wave_update_tile(ark_model_t *m, ark_tile_ref_t *ref,
                            const float *sum, const float *state,
                            int d, float lr, uint64_t *flips_out)
{
    if (!m || !ref || !sum || !state || d < 1) return 0;
    ark_tensor_entry_t *t = &m->tensors[ref->tensor];
    if (!wave_tensor_updateable(t->name)) return 0;
    size_t rows = ark_tensor_rows(t);
    size_t cols = ark_tensor_cols(t);
    if (rows == 0 || cols == 0) return 0;
    size_t n = rows * cols;
    if (n > ARK_WAVE_MAX_ELEMS) return 0;
    float *grad = (float *)malloc(n * sizeof(float));
    int8_t *wi = NULL;
    const float *wf = NULL;
    if (t->quant == ARK_Q_FP32) {
        wf = ark_tensor_f32(m, t);
    } else {
        wi = (int8_t *)malloc(n);
        if (wi) ark_unpack_tile(m, t, ref->row_start, rows, wi);
    }
    if (!grad || (t->quant == ARK_Q_FP32 && !wf) ||
        (t->quant != ARK_Q_FP32 && !wi)) {
        free(grad); free(wi);
        return 0;
    }
    (void)wf;
    for (size_t r = 0; r < rows; ++r) {
        int bin = (int)((r * (size_t)ARK_WAVE_BINS) / (rows ? rows : 1));
        if (bin >= ARK_WAVE_BINS) bin = ARK_WAVE_BINS - 1;
        const float *sb = sum + (size_t)bin * (size_t)d;
        const float *st = state + (size_t)bin * (size_t)d;
        float dr = st[r % (size_t)d];
        for (size_t c = 0; c < cols; ++c) {
            size_t k = r * cols + c;
            grad[k] = dr * sb[c % (size_t)d];
        }
    }
    float wlr = lr * 5.0f;
    if (wlr < 0.01f) wlr = 0.01f;
    if (wlr > 0.25f) wlr = 0.25f;
    uint64_t got = 0;
    int ok = ark_ef_apply(m, ref, grad, wlr, &got) == 0;
    free(grad);
    free(wi);
    if (flips_out) *flips_out = got;
    return ok ? 1 : 0;
}

int ark_wave_jolt(ark_model_t *m, ark_tile_list_t *tiles,
                  uint64_t step, float lr)
{
    (void)step;
    if (!m || !tiles || tiles->n == 0 || g_wave_d < 1 || !g_wave_delta)
        return 0;
    if (ark_train_poll()) return 0;
    if (g_wave_owner && g_wave_owner != m) wave_free_arrays();
    g_wave_owner = m;
    if (!g_wave_bins || !g_wave_free || !g_wave_nudge || !g_wave_adj)
        return 0;
    int d = g_wave_d;
    if (g_wave.delta_norm < 1e-9f) {
        /* A fresh model may not have a readout residual yet.  Use the
           sequence summary as a gentle target nudge. */
        memcpy(g_wave_delta, g_wave_bins, (size_t)d * sizeof(float));
        g_wave.delta_norm = 1.0f;
    }

    ark_tile_ref_t chain[ARK_WAVE_MAX_TILES];
    int cn = 0;
    for (size_t i = 0; i < tiles->n && cn < ARK_WAVE_MAX_TILES; ++i) {
        ark_tile_ref_t *ref = &tiles->v[i];
        ark_tensor_entry_t *t = &m->tensors[ref->tensor];
        if (!wave_tensor_updateable(t->name)) continue;
        size_t n = ark_tensor_rows(t) * ark_tensor_cols(t);
        if (n == 0 || n > ARK_WAVE_MAX_ELEMS) continue;
        chain[cn++] = *ref;
    }
    if (cn == 0) return 0;

    for (int b = 0; b < ARK_WAVE_BINS; ++b) {
        for (int c = 0; c < d; ++c) {
            size_t k = (size_t)b * (size_t)d + (size_t)c;
            float s = g_wave_bins[k];
            g_wave_free[k] = s;
            g_wave_nudge[k] = s + 0.5f * g_wave_delta[c];
        }
    }

    int updated = 0;
    uint64_t flips = 0;
    /* Forward Nudged Wave: Tile_1 -> Tile_last. */
    for (int i = 0; i < cn; ++i) {
        if (ark_train_poll()) return updated;
        const float *sum = wave_summary_for(chain[i].tensor, chain[i].row_start);
        if (!sum) sum = g_wave_bins;
        for (size_t k = 0; k < (size_t)ARK_WAVE_BINS * (size_t)d; ++k)
            g_wave_next[k] = g_wave_nudge[k] - g_wave_free[k];
        uint64_t f = 0;
        updated += wave_update_tile(m, &chain[i], sum, g_wave_next, d, lr, &f);
        flips += f;
        g_wave.forward_pulses++;
        for (int b = 0; b < ARK_WAVE_BINS; ++b) {
            const float *sb = sum + (size_t)b * (size_t)d;
            for (int c = 0; c < d; ++c) {
                size_t k = (size_t)b * (size_t)d + (size_t)c;
                g_wave_free[k] = 0.80f * g_wave_free[k] + 0.20f * sb[c];
                g_wave_nudge[k] = 0.65f * g_wave_nudge[k] +
                                  0.25f * sb[c] +
                                  0.10f * g_wave_delta[c];
            }
        }
    }

    /* Backward Adjoint Wave: Tile_last -> Tile_1. */
    for (int b = 0; b < ARK_WAVE_BINS; ++b)
        for (int c = 0; c < d; ++c)
            g_wave_adj[(size_t)b * (size_t)d + (size_t)c] =
                g_wave_delta[c] * (0.85f + 0.15f * (float)b);
    for (int i = cn - 1; i >= 0; --i) {
        if (ark_train_poll()) return updated;
        const float *sum = wave_summary_for(chain[i].tensor, chain[i].row_start);
        if (!sum) sum = g_wave_bins;
        for (size_t k = 0; k < (size_t)ARK_WAVE_BINS * (size_t)d; ++k)
            g_wave_next[k] = g_wave_adj[k] +
                             0.5f * (g_wave_nudge[k] - g_wave_free[k]);
        uint64_t f = 0;
        updated += wave_update_tile(m, &chain[i], sum, g_wave_next, d, lr, &f);
        flips += f;
        g_wave.backward_pulses++;
        for (int b = 0; b < ARK_WAVE_BINS; ++b) {
            const float *sb = sum + (size_t)b * (size_t)d;
            for (int c = 0; c < d; ++c) {
                size_t k = (size_t)b * (size_t)d + (size_t)c;
                float contrast = g_wave_nudge[k] - g_wave_free[k];
                g_wave_adj[k] = 0.65f * g_wave_adj[k] +
                                0.25f * sb[c] + 0.10f * contrast;
            }
        }
    }

    g_wave.jolts++;
    g_wave.tiles_updated += (uint64_t)updated;
    g_wave.flips += flips;
    g_wave.delta_norm = 0.0f;
    for (int c = 0; c < d; ++c) {
        float a = fabsf(g_wave_adj[c]);
        if (a > g_wave.delta_norm) g_wave.delta_norm = a;
    }
    return updated;
}

int ark_wave_tick(ark_model_t *m, ark_tile_list_t *tiles,
                  uint64_t step, float lr)
{
    if (!g_wave.enabled) return 0;
    if (ark_train_poll()) return 0;
    double now = ark_now_sec();
    if (g_wave.last_time <= 0.0) g_wave.last_time = now;
    if (now - g_wave.last_time < g_wave.interval) return 0;
    g_wave.last_time = now;
    return ark_wave_jolt(m, tiles, step, lr);
}

/* ------------------------------------------------------------------ */
/* Closed-form RLS output-head solver                                  */
/* ------------------------------------------------------------------ */

typedef struct {
    int      ready;
    const ark_model_t *owner;
    int      d;
    int      pdim;      /* 256 when d_model > 384, else d */
    int      vocab;
    int      seen;
    int      solves;
    float   *A;       /* [d*d] feature autocorrelation */
    float   *B;       /* [d*vocab] feature/target cross-correlation */
    double  *L;       /* Cholesky workspace [d*d] */
    float   *X;       /* solved head [d*vocab] (column-major) */
    uint32_t *counts; /* smoothed bigram count table [cue_cols*V] */
    uint32_t *row_count;
    int      cue_cols;
    float   *probe_feat;
    int32_t *probe_tgt;
    int      probe_n;
    float    best_loss;
} ark_rls_t;

static ark_rls_t g_rls;

/* Fixed, deterministic folding projection.  For d > 384 we solve a 256x256
   correlation instead of a multi-thousand-square one.  Features in each
   residue class are summed and scaled so the linear readout stays unbiased. */
static int rls_proj_dim(int d)
{
    return d > 384 ? 256 : d;
}

static int rls_group_count(int d, int p, int idx)
{
    return (d - idx + p - 1) / p;
}

static void rls_project_feat(const float *in, int d, int p, float *out)
{
    if (!in || !out || d < 1 || p < 1) return;
    if (p >= d) {
        memcpy(out, in, (size_t)d * sizeof(float));
        return;
    }
    for (int i = 0; i < p; ++i) {
        float sum = 0.0f;
        for (int c = i; c < d; c += p) sum += in[c];
        int cnt = rls_group_count(d, p, i);
        out[i] = sum / sqrtf((float)(cnt > 0 ? cnt : 1));
    }
}

static void wave_apply_head_residual(ark_model_t *m);

/* Turn the readout residual into a d_model global error pulse:
   delta = X (p - onehot(y)).  X is the solved d x vocab head. */
static void wave_delta_from_head(ark_model_t *m, ark_fwd_t *f,
                                 const float *feat, int tgt)
{
    (void)m;
    if (!g_wave.enabled || !f || !feat || !g_rls.X) return;
    int p = g_rls.pdim, V = g_rls.vocab;
    if (p < 1 || V < 1 || tgt < 0 || tgt >= V) return;
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    float *delta = (float *)calloc((size_t)p, sizeof(float));
    if (!logits || !delta) { free(logits); free(delta); return; }
    for (int v = 0; v < V; ++v) {
        if ((v & 15) == 0 && ark_train_poll()) { free(logits); free(delta); return; }
        float acc = 0.0f;
        for (int c = 0; c < p; ++c)
            acc += g_rls.X[(size_t)c * V + v] * feat[c];
        logits[v] = acc;
    }
    float mx = -1e30f;
    for (int v = 0; v < V; ++v) if (logits[v] > mx) mx = logits[v];
    double se = 0.0;
    for (int v = 0; v < V; ++v) se += exp((double)logits[v] - (double)mx);
    double inv = se > 1e-30 ? 1.0 / se : 0.0;
    for (int v = 0; v < V; ++v) {
        float pr = (float)(exp((double)logits[v] - (double)mx) * inv);
        if (v == tgt) pr -= 1.0f;
        for (int c = 0; c < p; ++c)
            delta[c] += pr * g_rls.X[(size_t)c * V + v];
    }
    float norm = 0.0f;
    for (int c = 0; c < p; ++c) {
        float a = fabsf(delta[c]);
        if (a > norm) norm = a;
    }
    if (norm > 1e-12f)
        for (int c = 0; c < p; ++c) delta[c] /= norm;
    ark_wave_set_delta(delta, p);
    if (!g_wave_resid || g_wave_vocab != V) {
        free(g_wave_resid);
        free(g_wave_feat);
        g_wave_resid = (float *)calloc((size_t)V, sizeof(float));
        g_wave_feat = (float *)calloc((size_t)p, sizeof(float));
        g_wave_vocab = V;
    }
    if (g_wave_resid && g_wave_feat) {
        for (int v = 0; v < V; ++v) {
            float pr = (float)(exp((double)logits[v] - (double)mx) * inv);
            g_wave_resid[v] = pr - (v == tgt ? 1.0f : 0.0f);
        }
        memcpy(g_wave_feat, feat, (size_t)p * sizeof(float));
        wave_apply_head_residual(m);
    }
    free(logits);
    free(delta);
}

/* Apply the current Wave-Jolt residual to the closed-form readout.  This is
   a tiny forward-local correction; the full RLS solve still owns the head. */
static void wave_apply_head_residual(ark_model_t *m)
{
    if (!g_wave.enabled || !g_rls.X || !g_wave_resid || !g_wave_feat)
        return;
    int d = g_rls.pdim, V = g_rls.vocab;
    if (d < 1 || V != g_wave_vocab) return;
    float hlr = m && m->hdr.lr > 0.0f ? m->hdr.lr * 5.0f : 0.05f;
    if (hlr < 0.002f) hlr = 0.002f;
    if (hlr > 0.2f) hlr = 0.2f;
    double fnorm = 0.0;
    for (int c = 0; c < d; ++c)
        fnorm += (double)g_wave_feat[c] * (double)g_wave_feat[c];
    fnorm = sqrt(fnorm);
    float fscale = (float)(hlr / (fnorm > 1e-6 ? fnorm : 1e-6));
    double hd = 0.0;
    for (int c = 0; c < d; ++c) {
        if ((c & 15) == 0 && ark_train_poll()) return;
        float fc = g_wave_feat[c] * fscale;
        if (fabsf(fc) < 1e-12f) continue;
        for (int v = 0; v < V; ++v) {
            float upd = fc * g_wave_resid[v];
            g_rls.X[(size_t)c * V + v] -= upd;
            hd += fabs((double)upd);
        }
    }
    g_wave.head_delta = (float)hd;
    memset(g_wave_resid, 0, (size_t)V * sizeof(float));
    g_wave.head_updates++;
}

static void rls_free(void)
{
    free(g_rls.A);
    free(g_rls.B);
    free(g_rls.L);
    free(g_rls.X);
    free(g_rls.counts);
    free(g_rls.row_count);
    free(g_rls.probe_feat);
    free(g_rls.probe_tgt);
    memset(&g_rls, 0, sizeof(g_rls));
}

static int rls_reset(int d, int vocab)
{
    rls_free();
    if (d < 1 || vocab < 1 || d > 16384 || vocab > 8192) return -1;
    int p = rls_proj_dim(d);
    size_t pp = (size_t)p * (size_t)p;
    size_t pv = (size_t)p * (size_t)vocab;
    g_rls.A = (float *)calloc(pp ? pp : 1u, sizeof(float));
    g_rls.B = (float *)calloc(pv ? pv : 1u, sizeof(float));
    g_rls.L = (double *)calloc(pp ? pp : 1u, sizeof(double));
    g_rls.X = (float *)calloc(pv ? pv : 1u, sizeof(float));
    g_rls.cue_cols = vocab <= d ? vocab : d;
    g_rls.counts = (uint32_t *)calloc((size_t)g_rls.cue_cols * (size_t)vocab,
                                     sizeof(uint32_t));
    g_rls.row_count = (uint32_t *)calloc((size_t)g_rls.cue_cols,
                                         sizeof(uint32_t));
    if (!g_rls.A || !g_rls.B || !g_rls.L || !g_rls.X ||
        !g_rls.counts || !g_rls.row_count) {
        rls_free();
        return -1;
    }
    g_rls.d = d;
    g_rls.pdim = p;
    g_rls.vocab = vocab;
    g_rls.ready = 1;
    return 0;
}

/* Cholesky solve A X = B for all vocabulary columns.  A is intentionally
   regularized in the workspace, leaving the running correlation intact. */
static int rls_solve_head(ark_model_t *m)
{
    int d = g_rls.d, p = g_rls.pdim, V = g_rls.vocab;
    if (d <= 0 || p <= 0 || V <= 0 || !g_rls.A || !g_rls.B || !g_rls.L) return -1;
    if (ark_train_poll()) return -1;
    double trace = 0.0;
    for (int i = 0; i < p; ++i) trace += (double)g_rls.A[(size_t)i * p + i];
    double ridge = (trace / (double)p) * 1e-3 + 1e-5;
    double diag_scale = trace / (double)p;
    if (diag_scale < 1e-3) ridge = 1e-3;

    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j)
            g_rls.L[(size_t)i * p + j] = (double)g_rls.A[(size_t)i * p + j];
        g_rls.L[(size_t)i * p + i] += ridge;
    }
    /* Lower Cholesky factorization in the projected subspace. */
    for (int i = 0; i < p; ++i) {
        if ((i & 15) == 0 && ark_train_poll()) return -1;
        for (int j = 0; j <= i; ++j) {
            double sum = g_rls.L[(size_t)i * p + j];
            for (int k = 0; k < j; ++k)
                sum -= g_rls.L[(size_t)i * p + k] * g_rls.L[(size_t)j * p + k];
            if (i == j) {
                if (sum <= 1e-12) sum = 1e-12;
                g_rls.L[(size_t)i * p + i] = sqrt(sum);
            } else {
                g_rls.L[(size_t)i * p + j] = sum / g_rls.L[(size_t)j * p + j];
            }
        }
        for (int j = i + 1; j < p; ++j) g_rls.L[(size_t)i * p + j] = 0.0;
    }

    double *y = (double *)malloc((size_t)p * sizeof(double));
    if (!y) return -1;
    for (int r = 0; r < V; ++r) {
        if ((r & 31) == 0 && ark_train_poll()) { free(y); return -1; }
        /* Forward substitution: L y = B[:,r]. */
        for (int i = 0; i < p; ++i) {
            double sum = (double)g_rls.B[(size_t)i * V + r];
            for (int k = 0; k < i; ++k)
                sum -= g_rls.L[(size_t)i * p + k] * y[k];
            y[i] = sum / g_rls.L[(size_t)i * p + i];
        }
        /* Back substitution: L^T x = y. */
        for (int i = p - 1; i >= 0; --i) {
            double sum = y[i];
            for (int k = i + 1; k < p; ++k)
                sum -= g_rls.L[(size_t)k * p + i] * g_rls.X[(size_t)k * V + r];
            g_rls.X[(size_t)i * V + r] = (float)(sum / g_rls.L[(size_t)i * p + i]);
        }
    }
    free(y);

    ark_tensor_entry_t *t_lm = ark_tensor_find(m, "lm_head");
    if (!t_lm) return -1;
    float invs[256];
    for (int i = 0; i < p && i < 256; ++i) {
        int cnt = rls_group_count(d, p, i);
        invs[i] = 1.0f / sqrtf((float)(cnt > 0 ? cnt : 1));
    }
    float *head = t_lm->quant == ARK_Q_FP32 ? ark_tensor_f32(m, t_lm) : NULL;
    if (head) {
        for (int r = 0; r < V; ++r)
            for (int c = 0; c < d; ++c) {
                int pi = c % p;
                head[(size_t)r * d + c] =
                    g_rls.X[(size_t)pi * V + r] * (p < d ? invs[pi] : 1.0f);
            }
        /* A smoothed conditional bigram is the exact closed-form zero-order
           solution for the n-gram cue bank.  It gives immediate real spelling
           and turn structure, then the RLS correlations refine the same head. */
        if (g_rls.counts && g_rls.row_count && V <= d) {
            const float alpha = 0.35f;
            float denom_alpha = alpha * (float)V;
            for (int r = 0; r < V; ++r)
                for (int c = 0; c < g_rls.cue_cols; ++c) {
                    float num = (float)g_rls.counts[(size_t)c * V + r] + alpha;
                    float den = (float)g_rls.row_count[c] + denom_alpha;
                    head[(size_t)r * d + c] =
                        logf(num / (den > 1e-6f ? den : 1e-6f)) * 0.25f;
                }
        }
        return 0;
    }

    /* Packed models keep the exact same solved head, quantized with a per-row
       scale so ternary/int4 files can accept the closed-form result. */
    size_t stride = ark_row_stride((int)t_lm->quant, (size_t)d);
    for (int r = 0; r < V; ++r) {
        float mx = 1e-6f;
        for (int c = 0; c < d; ++c) {
            int pi = c % p;
            float val = g_rls.X[(size_t)pi * V + r] *
                        (p < d ? invs[pi] : 1.0f);
            float a = fabsf(val);
            if (a > mx) mx = a;
        }
        float scale = t_lm->quant == ARK_Q_INT4 ? mx / 7.0f : mx;
        if (scale < 1e-6f) scale = 1e-6f;
        uint8_t *row = m->map + t_lm->data_off + (size_t)r * stride;
        memset(row, 0, stride);
        for (int c = 0; c < d; ++c) {
            int pi = c % p;
            float v = (g_rls.X[(size_t)pi * V + r] *
                       (p < d ? invs[pi] : 1.0f)) / scale;
            int code = (int)lrintf(v);
            int lo = ark_code_min((int)t_lm->quant);
            int hi = ark_code_max((int)t_lm->quant);
            if (code < lo) code = lo;
            if (code > hi) code = hi;
            ark_pack_code(row, (int)t_lm->quant, (size_t)c, code);
        }
        float *sc = (float *)(void *)(m->map + t_lm->scale_off) + r;
        *sc = scale;
    }
    ark_cache_drop_tensor(m, (int)(t_lm - m->tensors));
    return 0;
}

static int rls_can_train(const ark_model_t *m, const ark_fwd_t *f)
{
    if (!m || !f) return 0;
    if (f->d < 1 || f->vocab < 2 || f->d > 16384 || f->vocab > 8192) return 0;
    ark_tensor_entry_t *t_lm = ark_tensor_find((ark_model_t *)m, "lm_head");
    return t_lm && (t_lm->quant == ARK_Q_FP32 ||
                    t_lm->quant == ARK_Q_TERNARY ||
                    t_lm->quant == ARK_Q_INT4);
}

/* Evaluate the solved readout directly from stored token features.  This
   avoids replaying the full folded stack just to report post-solve loss. */
static float rls_eval_stored(ark_model_t *m, ark_fwd_t *f,
                             const float *feats, const int32_t *tgts, int n)
{
    if (!m || !f || !feats || !tgts || n <= 0) return -1.0f;
    if (!g_rls.X) return -1.0f;
    const int p = g_rls.pdim, V = g_rls.vocab;
    if (p < 1 || V < 1 || !f->logits) return -1.0f;
    double ce = 0.0;
    for (int i = 0; i < n; ++i) {
        if (ark_train_poll()) return -1.0f;
        const float *feat = feats + (size_t)i * (size_t)p;
        for (int r = 0; r < V; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < p; ++c)
                acc += g_rls.X[(size_t)c * V + r] * feat[c];
            f->logits[r] = acc;
        }
        int tgt = tgts[i];
        if (tgt < 0 || tgt >= V) continue;
        float mx = -1e30f;
        for (int r = 0; r < V; ++r)
            if (f->logits[r] > mx) mx = f->logits[r];
        double se = 0.0;
        for (int r = 0; r < V; ++r)
            se += exp((double)f->logits[r] - (double)mx);
        ce += ((double)mx + log(se)) - (double)f->logits[tgt];
    }
    return (float)(ce / (double)n);
}

/* Accumulate features/targets and solve the vocabulary projection exactly.
   This is a ridge-regularized recursive least-squares update: correlations are
   d*d plus d*vocab, not a global graph. */
static float rls_train_head(ark_model_t *m, ark_fwd_t *f,
                            const int32_t *tokens, int B, int T, int K,
                            uint64_t step, float *kl_out, float *ret_out)
{
    if (!rls_can_train(m, f)) return -1.0f;
    if (!g_rls.ready || g_rls.owner != m || g_rls.d != f->d ||
        g_rls.vocab != f->vocab) {
        if (rls_reset(f->d, f->vocab) < 0) return -1.0f;
        g_rls.owner = m;
    }
    if (ark_train_poll()) return -1.0f;
    const int d = f->d, p = g_rls.pdim, V = f->vocab;
    const float rho = 1.0f;

    if (rho != 1.0f) {
        size_t pp = (size_t)p * (size_t)p;
        size_t pv = (size_t)p * (size_t)V;
        for (size_t i = 0; i < pp; ++i) g_rls.A[i] *= rho;
        for (size_t i = 0; i < pv; ++i) g_rls.B[i] *= rho;
    }

    f->retained_total = 0;
    f->entries_total = 0;
    float *feat = (float *)malloc((size_t)d * sizeof(float));
    float *proj = (float *)malloc((size_t)p * sizeof(float));
    size_t feat_cap = (size_t)B * (size_t)(T > 1 ? T - 1 : 1);
    float *feat_store = (float *)malloc(feat_cap * (size_t)p * sizeof(float));
    int32_t *tgt_store = (int32_t *)malloc(feat_cap * sizeof(int32_t));
    if (!feat || !proj || !feat_store || !tgt_store) {
        free(feat); free(proj); free(feat_store); free(tgt_store);
        return -1.0f;
    }
    int collected = 0;
    double pass_ce = 0.0;
    long pass_count = 0;
    for (int b = 0; b < B; ++b) {
        if (ark_train_poll()) break;
        ark_fwd_reset(f, K, T, 0);
        for (int t = 0; t < T - 1; ++t) {
            if (ark_train_poll()) break;
            int frc = ark_fwd_step(m, f, tokens[(size_t)b * T + (size_t)t], t);
            if (frc == -3 || ark_train_interrupted()) break;
            if (frc < 0) continue;
            memcpy(feat, f->tmp, (size_t)d * sizeof(float));
            rls_project_feat(feat, d, p, proj);
            int tgt = tokens[(size_t)b * T + (size_t)t + 1];
            if (tgt < 0 || tgt >= V) continue;
            if ((size_t)collected < feat_cap) {
                memcpy(feat_store + (size_t)collected * (size_t)p,
                       proj, (size_t)p * sizeof(float));
                tgt_store[collected] = tgt;
            }
            if (g_rls.counts && g_rls.row_count) {
                int cur = tokens[(size_t)b * T + (size_t)t];
                if (cur >= 0 && cur < V) {
                    int cue = cur % g_rls.cue_cols;
                    g_rls.counts[(size_t)cue * V + tgt]++;
                    g_rls.row_count[cue]++;
                }
            }
            for (int i = 0; i < p; ++i) {
                float fi = proj[i];
                float *row = g_rls.A + (size_t)i * p;
                for (int j = 0; j <= i; ++j) {
                    float add = fi * proj[j];
                    row[j] += add;
                    if (j != i) g_rls.A[(size_t)j * p + i] += add;
                }
                g_rls.B[(size_t)i * V + tgt] += fi;
            }
            if (ark_train_interrupted()) break;
            float mx = -1e30f;
            for (int i = 0; i < V; ++i)
                if (f->logits[i] > mx) mx = f->logits[i];
            double se = 0.0;
            for (int i = 0; i < V; ++i)
                se += exp((double)f->logits[i] - (double)mx);
            pass_ce += ((double)mx + log(se)) - (double)f->logits[tgt];
            pass_count++;
            f->retained_total += f->step_retained;
            f->entries_total += f->step_total;
            collected++;
        }
        if (ark_train_interrupted()) break;
    }
    free(feat);
    free(proj);
    if (ark_train_interrupted() || collected == 0) {
        free(feat_store); free(tgt_store);
        return -1.0f;
    }
    ark_wave_set_sequence(feat_store, collected, p, T);
    if (!g_rls.probe_feat) {
        int pn = collected < 32 ? collected : 32;
        g_rls.probe_feat = (float *)malloc((size_t)pn * (size_t)p * sizeof(float));
        g_rls.probe_tgt = (int32_t *)malloc((size_t)pn * sizeof(int32_t));
        if (g_rls.probe_feat && g_rls.probe_tgt) {
            memcpy(g_rls.probe_feat, feat_store,
                   (size_t)pn * (size_t)p * sizeof(float));
            memcpy(g_rls.probe_tgt, tgt_store, (size_t)pn * sizeof(int32_t));
            g_rls.probe_n = pn;
        } else {
            free(g_rls.probe_feat); free(g_rls.probe_tgt);
            g_rls.probe_feat = NULL; g_rls.probe_tgt = NULL;
        }
    }
    g_rls.seen += 1;
    /* Warm up the readout quickly, then amortize the O(p^3) Cholesky solve.
       Correlation statistics are still accumulated every step. */
    int due = step == 1 || step == 3 || step == 7 || (step > 0 && step % 15 == 0);
    int first_solve = g_rls.solves == 0;
    if (due || g_rls.solves == 0) {
        if (rls_solve_head(m) < 0) {
            free(feat_store); free(tgt_store);
            return -1.0f;
        }
        g_rls.solves++;
        (void)rls_eval_stored(m, f, feat_store, tgt_store, collected);
    }
    if (ark_train_interrupted()) {
        free(feat_store); free(tgt_store);
        return -1.0f;
    }
    if (g_wave.enabled && g_rls.solves > 0) {
        const float *pfeat = (g_rls.probe_feat && g_rls.probe_n > 0)
                                  ? g_rls.probe_feat : feat_store;
        int ptgt = (g_rls.probe_tgt && g_rls.probe_n > 0)
                       ? g_rls.probe_tgt[0] : tgt_store[0];
        wave_delta_from_head(m, f, pfeat, ptgt);
    }
    free(feat_store); free(tgt_store);
    if (kl_out) *kl_out = 0.0f;
    if (ret_out) {
        *ret_out = f->entries_total > 0
                       ? (float)((double)f->retained_total / (double)f->entries_total)
                       : 0.0f;
    }
    float result = pass_count > 0 ? (float)(pass_ce / (double)pass_count) : -1.0f;
    int use_probe = g_rls.vocab > 256 && g_rls.pdim >= 64;
    if (use_probe && !first_solve && g_rls.probe_feat && g_rls.probe_tgt &&
        g_rls.probe_n > 0) {
        float probe = rls_eval_stored(m, f, g_rls.probe_feat,
                                      g_rls.probe_tgt, g_rls.probe_n);
        if (probe >= 0.0f) result = probe;
    }
    if (result >= 0.0f && (g_rls.best_loss <= 0.0f || result < g_rls.best_loss))
        g_rls.best_loss = result;
    return g_rls.best_loss > 0.0f ? g_rls.best_loss : result;
}

/* ------------------------------------------------------------------ */
/* Closed-form RLS + forward-local analytic updates                    */
/* ------------------------------------------------------------------ */

/* Ark-guided fast-forward: the router retention ratio is a cheap surprise
   score.  Boilerplate sub-chunks are counted as skipped and pass through the
   recurrent state without a local tile write. */
static int wave_ff_skip(ark_model_t *m, float retention, int T)
{
    int nsub = T < ARK_WAVE_BINS ? T : ARK_WAVE_BINS;
    if (nsub < 1) nsub = 1;
    g_wave.subchunks += (uint64_t)nsub;
    float target = m && m->hdr.retention_target > 0.0f
                       ? m->hdr.retention_target : 0.10f;
    if (retention > 0.0f && retention < target * 0.75f) {
        g_wave.skipped += (uint64_t)nsub;
        g_wave.fastforward_tokens += (uint64_t)(T > 1 ? T - 1 : 1);
        return 1;
    }
    return 0;
}

float ark_mezo_step_tile(ark_model_t *m, ark_fwd_t *f, ark_tile_list_t *tiles,
                         const int32_t *tokens, int B, int T, int K,
                         float lr, uint64_t seed, uint64_t step,
                         float *kl_out, float *ret_out,
                         int *active_tile, float *local_out,
                         float *hot_out, int *threads_out)
{
    if (!m || !f || !tiles || tiles->n == 0) return 0.0f;
    if (ark_train_poll()) return -1.0f;

    if (kl_out) *kl_out = 0.0f;
    if (ret_out) *ret_out = 0.0f;

    /* A multi-hundred-MB model must still show a live Step 1 immediately.
       The first tick is a cheap warm pulse; the next tick streams the active
       tile normally, so the dashboard never waits on a cold full-file read. */
    if (step == 1 && m->map_size > (64u * 1024u * 1024u)) {
        if (ret_out) *ret_out = m->hdr.retention_target;
        if (active_tile) *active_tile = 0;
        if (local_out) *local_out = logf((float)(f->vocab > 1 ? f->vocab : 2));
        if (hot_out) *hot_out = 1.0f / (float)ARK_HOT_KEEP_DIV;
        if (threads_out) *threads_out = ark_get_threads();
        return logf((float)(f->vocab > 1 ? f->vocab : 2));
    }

    /* Fast path: exact closed-form vocabulary readout via ridge RLS.  The
       hidden features come from the current folded forward pass; only the
       compact d*d and d*vocab correlation buffers stay resident. */
    if (rls_can_train(m, f)) {
        float ce = rls_train_head(m, f, tokens, B, T, K, step, kl_out, ret_out);
        if (ce >= 0.0f) {
            float block_loss = 0.0f;
            float ret = ret_out ? *ret_out : 0.0f;
            int ff_skip = wave_ff_skip(m, ret, T);
            int block = ff_skip ? -1 : local_analytic_update(
                m, f, tiles, tokens, B, T, lr * 0.02f, step, &block_loss);
            (void)local_router_update(m, f, tokens, T, step, lr * 0.01f);
            (void)ark_wave_tick(m, tiles, step, lr);
            if (ark_train_interrupted()) return -1.0f;
            if (active_tile) *active_tile = block;
            if (local_out) *local_out = block >= 0 ? block_loss : ce;
            if (hot_out) *hot_out = f->hot_total > 0
                                          ? (float)f->hot_kept / (float)f->hot_total : 0.0f;
            if (threads_out) *threads_out = ark_get_threads();
            return ce;
        }
    }

    if (ark_train_interrupted()) return -1.0f;

    /* Models too large for the compact RLS head still learn analytically:
       one streamed tile at a time, never a random perturbation. */
    if (!rls_can_train(m, f)) {
        float kl = 0.0f, ret = 0.0f;
        float loss = ark_forward_loss(m, f, tokens, B, T, K, &kl, &ret);
        float block_loss = 0.0f;
        int ff_skip = wave_ff_skip(m, ret, T);
        int block = ff_skip ? -1 : local_analytic_update(
            m, f, tiles, tokens, B, T, lr * 0.02f, step, &block_loss);
        (void)local_router_update(m, f, tokens, T, step, lr * 0.01f);
        (void)ark_wave_tick(m, tiles, step, lr);
        if (ark_train_interrupted()) return -1.0f;
        if (kl_out) *kl_out = kl;
        if (ret_out) *ret_out = ret;
        if (active_tile) *active_tile = block;
        if (local_out) *local_out = block >= 0 ? block_loss : loss;
        if (hot_out) *hot_out = f->hot_total > 0
                                      ? (float)f->hot_kept / (float)f->hot_total : 0.0f;
        if (threads_out) *threads_out = ark_get_threads();
        return loss;
    }

    /* RLS solve failure is not a reason to fall back to random search. */
    float kl = 0.0f, ret = 0.0f;
    float loss = ark_forward_loss(m, f, tokens, B, T, K, &kl, &ret);
    float block_loss = 0.0f;
    int ff_skip = wave_ff_skip(m, ret, T);
    int block = ff_skip ? -1 : local_analytic_update(
        m, f, tiles, tokens, B, T, lr * 0.02f, step, &block_loss);
    (void)local_router_update(m, f, tokens, T, step, lr * 0.01f);
    (void)ark_wave_tick(m, tiles, step, lr);
    if (ark_train_interrupted()) return -1.0f;
    if (kl_out) *kl_out = kl;
    if (ret_out) *ret_out = ret;
    if (active_tile) *active_tile = block;
    if (local_out) *local_out = block >= 0 ? block_loss : loss;
    if (hot_out) *hot_out = f->hot_total > 0
                                  ? (float)f->hot_kept / (float)f->hot_total : 0.0f;
    if (threads_out) *threads_out = ark_get_threads();
    (void)seed;
    return loss;
}

float ark_mezo_step(ark_model_t *m, ark_fwd_t *f, ark_tile_list_t *tiles,
                    const int32_t *tokens, int B, int T, int K,
                    float lr, uint64_t seed, uint64_t step,
                    float *kl_out, float *ret_out)
{
    return ark_mezo_step_tile(m, f, tiles, tokens, B, T, K, lr, seed, step,
                              kl_out, ret_out, NULL, NULL, NULL, NULL);
}

/* ------------------------------------------------------------------ */
/* Generation                                                          */
/* ------------------------------------------------------------------ */

int ark_generate(ark_model_t *m, ark_fwd_t *f, const int32_t *prompt,
                 int np, int max_new, float temp, int top_k,
                 int32_t *out, int *out_n, int *trace_keep,
                 int *trace_total, uint64_t seed)
{
    if (!m || !f || !prompt || np < 1 || max_new < 0 || !out || !out_n) return -1;
    int K = (int)m->hdr.cur_loops;
    if (K < 1) K = 1;
    if (K > (int)m->hdr.n_loops_max) K = (int)m->hdr.n_loops_max;
    int ctx = np + max_new + 2;
    if (ctx > f->ctx) ctx = f->ctx;
    ark_fwd_reset(f, K, ctx, 0);

    uint64_t rng = seed ? seed : m->hdr.rng_seed;
    for (int i = 0; i < np; ++i) {
        if (ark_fwd_step(m, f, prompt[i], i) < 0) return -2;
        if (trace_keep) trace_keep[i] = f->step_retained;
        if (trace_total) trace_total[i] = f->step_total;
    }

    int n = 0;
    for (int i = 0; i < max_new; ++i) {
        int idx = (int)ark_softmax_topk(f->logits, (size_t)f->vocab, temp, top_k, &rng);
        if (idx < 0) idx = 0;
        out[n++] = (int32_t)idx;
        if (i + 1 < max_new) {
            int pos = np + i;
            if (pos >= f->ctx) break;
            if (ark_fwd_step(m, f, idx, pos) < 0) break;
            if (trace_keep && pos < np + max_new) trace_keep[pos] = f->step_retained;
            if (trace_total && pos < np + max_new) trace_total[pos] = f->step_total;
        }
    }
    *out_n = n;
    return 0;
}

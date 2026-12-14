#define _POSIX_C_SOURCE 200809L

#include "ark_core.h"

#include <inttypes.h>
#include <signal.h>
#include <sys/stat.h>
#if defined(_WIN32)
#include <windows.h>
#define ark_usleep(us) Sleep((DWORD)((us) / 1000))
#else
#include <time.h>
#define ark_usleep(us) do { \
    struct timespec _ark_ts = { (time_t)((us) / 1000000), \
                                (long)(((us) % 1000000) * 1000) }; \
    nanosleep(&_ark_ts, NULL); \
} while (0)
#endif

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig)
{
    (void)sig;
    g_stop = 1;
}

static const char *opt(int argc, char **argv, const char *name, const char *def)
{
    for (int i = 1; i + 1 < argc; ++i)
        if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return def;
}

static int has_flag(int argc, char **argv, const char *name)
{
    for (int i = 1; i < argc; ++i)
        if (strcmp(argv[i], name) == 0) return 1;
    return 0;
}

static uint64_t file_size(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return (uint64_t)st.st_size;
}

static int file_exists(const char *path)
{
    if (!path || !*path) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int read_threads_cfg(const char *path, int fallback)
{
    if (!path || !*path) return fallback;
    FILE *f = fopen(path, "r");
    if (!f) return fallback;
    int n = fallback;
    if (fscanf(f, "%d", &n) != 1) n = fallback;
    fclose(f);
    return n;
}

static int read_cache_cfg(const char *path, int fallback)
{
    if (!path || !*path) return fallback;
    FILE *f = fopen(path, "r");
    if (!f) return fallback;
    char line[256];
    int value = fallback;
    while (fgets(line, sizeof(line), f)) {
        char *hit = strstr(line, "cache_mb");
        if (!hit) continue;
        char *sep = strpbrk(hit, "=:");
        if (!sep) continue;
        value = atoi(sep + 1);
        break;
    }
    fclose(f);
    return value < 0 ? 0 : value;
}

static void read_wave_cfg(const char *path, int *enabled, float *hz)
{
    if (!path || !*path || !enabled || !hz) return;
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        char *eq = strpbrk(line, "=:");
        if (!eq) continue;
        *eq = '\0';
        char *key = line;
        while (*key == ' ' || *key == '\t') key++;
        char *end = key + strlen(key);
        while (end > key && (end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        char *val = eq + 1;
        while (*val == ' ' || *val == '\t') val++;
        if (strcmp(key, "wave_enabled") == 0)
            *enabled = atoi(val) ? 1 : 0;
        else if (strcmp(key, "wave_hz") == 0)
            *hz = (float)atof(val);
    }
    fclose(f);
}

static uint64_t physical_params(const ark_model_t *m)
{
    uint64_t n = 0;
    for (int i = 0; i < m->n_tensors; ++i) n += m->tensors[i].n_elem;
    return n;
}

static const char *quant_name(uint32_t q)
{
    if (q == ARK_Q_INT4) return "int4";
    if (q == ARK_Q_FP32) return "fp32";
    return "ternary";
}

int ark_cmd_create(int argc, char **argv)
{
    const char *out = opt(argc, argv, "--out", NULL);
    const char *preset = opt(argc, argv, "--preset", NULL);
    if (!out) {
        fprintf(stderr, "create: --out required\n");
        return 2;
    }

    ark_header_t h = {0};
    h.d_model = 96;
    h.n_heads = 6;
    h.n_kv_heads = 2;
    h.d_ff = 256;
    h.n_phys_layers = 2;
    h.n_loops_max = 4;
    h.vocab_size = 512;
    h.max_seq = 512;
    h.quant = ARK_Q_INT4;
    h.lora_rank = 4;
    h.retention_target = 0.10f;
    h.router_tau = 0.5f;
    h.kl_samples = 10;
    h.kl_weight = 0.05f;
    h.budget_weight = 1.0f;
    h.budget_lambda = 0.1f;
    h.lr = 0.02f;

    if (preset) {
        if (ark_preset_config(preset, &h) != 0) {
            fprintf(stderr, "create: unknown preset '%s'\n", preset);
            return 2;
        }
        h.quant = strcmp(preset, "tiny") == 0 ? ARK_Q_INT4 : ARK_Q_TERNARY;
        h.max_seq = strcmp(preset, "deep") == 0 ? 8192u
                   : (strcmp(preset, "potato") == 0 ? 4096u : 2048u);
        if (strcmp(preset, "tiny") == 0) {
            h.flags |= ARK_FLAG_FP32_IO | ARK_FLAG_FP32_ALL;
            h.lr = 0.0005f;
        }
    }
    if (has_flag(argc, argv, "--fp32-io")) h.flags |= ARK_FLAG_FP32_IO;
    if (has_flag(argc, argv, "--fp32-all")) h.flags |= ARK_FLAG_FP32_IO | ARK_FLAG_FP32_ALL;

    const char *v;
    if ((v = opt(argc, argv, "--d-model", NULL))) h.d_model = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--heads", NULL))) h.n_heads = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--kv-heads", NULL))) h.n_kv_heads = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--ff", NULL))) h.d_ff = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--layers", NULL))) h.n_phys_layers = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--loops", NULL))) h.n_loops_max = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--vocab", NULL))) h.vocab_size = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--max-seq", NULL))) h.max_seq = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--lora", NULL))) h.lora_rank = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--seed", NULL))) h.rng_seed = (uint64_t)strtoull(v, NULL, 10);
    if ((v = opt(argc, argv, "--retention", NULL))) h.retention_target = (float)atof(v);
    if ((v = opt(argc, argv, "--tau", NULL))) h.router_tau = (float)atof(v);
    if ((v = opt(argc, argv, "--lr", NULL))) h.lr = (float)atof(v);
    if ((v = opt(argc, argv, "--kl-samples", NULL))) h.kl_samples = (uint32_t)atoi(v);
    if ((v = opt(argc, argv, "--kl-weight", NULL))) h.kl_weight = (float)atof(v);
    if ((v = opt(argc, argv, "--quant", NULL))) {
        h.quant = strcmp(v, "int4") == 0 ? ARK_Q_INT4 : ARK_Q_TERNARY;
    }

    int verbose = has_flag(argc, argv, "--verbose");
    int rc = ark_model_create(out, &h, verbose);
    if (rc != 0) {
        printf("{\"event\":\"error\",\"message\":\"create failed\",\"code\":%d}\n", rc);
        fprintf(stderr, "{\"event\":\"error\",\"message\":\"create failed\",\"code\":%d}\n", rc);
        fflush(stderr);
        return 1;
    }
    uint64_t bytes = file_size(out);
    uint64_t phys = 0;
    ark_model_t check;
    if (ark_model_open(&check, out, 0) == 0) {
        phys = physical_params(&check);
        ark_model_close(&check);
    }
    const char *qname = (h.flags & ARK_FLAG_FP32_ALL) ? "fp32"
                        : ((h.flags & ARK_FLAG_FP32_IO) ? "mixed" : quant_name(h.quant));
    printf("{\"event\":\"created\",\"path\":\"%s\",\"bytes\":%" PRIu64
           ",\"physical_params\":%" PRIu64 ",\"virtual_params\":%" PRIu64
           ",\"loops\":%u,\"quant\":\"%s\"}\n",
           out, bytes, phys, phys * h.n_loops_max, h.n_loops_max, qname);
    return 0;
}

int ark_cmd_info(int argc, char **argv)
{
    const char *path = opt(argc, argv, "--model", NULL);
    if (!path) { fprintf(stderr, "info: --model required\n"); return 2; }
    ark_model_t m;
    int rc = ark_model_open(&m, path, 0);
    if (rc != 0) {
        printf("{\"event\":\"error\",\"message\":\"open failed\",\"code\":%d}\n", rc);
        return 1;
    }
    uint64_t phys = physical_params(&m);
    uint64_t bytes = file_size(path);
    uint32_t loop_cap = m.hdr.reserved[0] ? m.hdr.reserved[0] : m.hdr.n_loops_max;
    const char *qname = (m.hdr.flags & ARK_FLAG_FP32_ALL) ? "fp32"
                        : ((m.hdr.flags & ARK_FLAG_FP32_IO) ? "mixed" : quant_name(m.hdr.quant));
    printf("{\"event\":\"info\",\"path\":\"%s\",\"bytes\":%" PRIu64
           ",\"physical_params\":%" PRIu64 ",\"virtual_params\":%" PRIu64
           ",\"active_params\":%" PRIu64 ",\"d_model\":%u,\"n_heads\":%u"
           ",\"n_kv_heads\":%u,\"d_ff\":%u,\"layers\":%u,\"loops_max\":%u"
           ",\"loops_capacity\":%u,\"cur_loops\":%u,\"cur_ctx\":%u"
           ",\"vocab\":%u,\"quant\":\"%s\",\"retention_target\":%.4f"
           ",\"train_steps\":%" PRIu64 ",\"train_tokens\":%" PRIu64
           ",\"tile_mezo\":0,\"trainer\":\"rls_local\",\"mezo_k\":%d,\"tile_refresh\":%d"
           ",\"hot_sparsity\":%.2f,\"default_hops\":%d,\"max_active_hops\":%d"
           ",\"threads\":%d}\n",
           path, bytes, phys, phys * m.hdr.n_loops_max,
           phys * (m.hdr.cur_loops ? m.hdr.cur_loops : 1u),
           m.hdr.d_model, m.hdr.n_heads, m.hdr.n_kv_heads, m.hdr.d_ff,
           m.hdr.n_phys_layers, m.hdr.n_loops_max, loop_cap, m.hdr.cur_loops,
           m.hdr.cur_ctx, m.hdr.vocab_size, qname,
           (double)m.hdr.retention_target, m.hdr.train_steps, m.hdr.train_tokens,
           ARK_MEZO_K, ARK_TILE_REFRESH, 1.0 / (double)ARK_HOT_KEEP_DIV,
           ARK_DEFAULT_HOPS, ARK_MAX_ACTIVE_HOPS, ark_default_threads());
    ark_model_close(&m);
    return 0;
}

int ark_cmd_expand(int argc, char **argv)
{
    const char *path = opt(argc, argv, "--model", NULL);
    const char *loops_s = opt(argc, argv, "--loops", NULL);
    if (!path || !loops_s) {
        fprintf(stderr, "expand: --model and --loops required\n");
        return 2;
    }
    int loops = atoi(loops_s);
    ark_model_t m;
    if (ark_model_open(&m, path, 1) != 0) {
        printf("{\"event\":\"error\",\"message\":\"open failed\"}\n");
        return 1;
    }
    uint32_t cap = m.hdr.reserved[0] ? m.hdr.reserved[0] : m.hdr.n_loops_max;
    if (loops < 1 || (uint32_t)loops > cap) {
        printf("{\"event\":\"error\",\"message\":\"loops outside capacity\"}\n");
        ark_model_close(&m);
        return 1;
    }
    m.hdr.n_loops_max = (uint32_t)loops;
    m.hdr.cur_loops = (uint32_t)loops;
    if (ark_model_flush(&m) != 0) {
        printf("{\"event\":\"error\",\"message\":\"flush failed\"}\n");
        ark_model_close(&m);
        return 1;
    }
    uint64_t phys = physical_params(&m);
    printf("{\"event\":\"expanded\",\"path\":\"%s\",\"loops\":%d"
           ",\"loops_capacity\":%u,\"physical_params\":%" PRIu64
           ",\"virtual_params\":%" PRIu64 "}\n",
           path, loops, cap, phys, phys * (uint64_t)loops);
    ark_model_close(&m);
    return 0;
}

int ark_cmd_repack(int argc, char **argv)
{
    const char *path = opt(argc, argv, "--model", NULL);
    if (!path) { fprintf(stderr, "repack: --model required\n"); return 2; }
    int shrink = has_flag(argc, argv, "--shrink");
    int expand = has_flag(argc, argv, "--expand");
    int factor = atoi(opt(argc, argv, "--factor", "2"));
    if (factor < 2) factor = 2;
    ark_model_t m;
    if (ark_model_open(&m, path, 0) != 0) {
        printf("{\"event\":\"error\",\"message\":\"open failed\"}\n");
        return 1;
    }
    uint32_t old_layers = m.hdr.n_phys_layers;
    uint32_t old_loops = m.hdr.n_loops_max;
    uint32_t cap = m.hdr.reserved[0] ? m.hdr.reserved[0] : old_loops;
    ark_model_close(&m);
    if (old_layers == 0) {
        printf("{\"event\":\"error\",\"message\":\"bad layer count\"}\n");
        return 1;
    }

    uint32_t new_layers = old_layers;
    uint32_t new_loops = old_loops;
    const char *layers_s = opt(argc, argv, "--layers", NULL);
    const char *loops_s = opt(argc, argv, "--loops", NULL);
    if (layers_s) new_layers = (uint32_t)strtoul(layers_s, NULL, 10);
    else if (shrink) new_layers = old_layers / (uint32_t)factor;
    else if (expand) new_layers = old_layers * (uint32_t)factor;
    if (new_layers < 1) new_layers = 1;
    if (loops_s) new_loops = (uint32_t)strtoul(loops_s, NULL, 10);
    else if (shrink) new_loops = old_loops * (uint32_t)factor;
    else if (expand) new_loops = old_loops / (uint32_t)factor;
    if (new_loops < 1) new_loops = 1;
    if (new_loops > cap) new_loops = cap;
    if (new_layers == old_layers && new_loops == old_loops) {
        printf("{\"event\":\"error\",\"message\":\"repack would not change the model\"}\n");
        return 1;
    }
    if (ark_model_repack_layers(path, new_layers, new_loops, 1) != 0) {
        printf("{\"event\":\"error\",\"message\":\"repack failed\"}\n");
        return 1;
    }
    if (ark_model_open(&m, path, 0) != 0) {
        printf("{\"event\":\"error\",\"message\":\"reopen failed\"}\n");
        return 1;
    }
    uint64_t phys = physical_params(&m);
    uint64_t virt = phys * (uint64_t)new_loops;
    printf("{\"event\":\"repacked\",\"path\":\"%s\",\"layers\":%u,\"loops\":%u"
           ",\"loops_capacity\":%u,\"physical_params\":%" PRIu64
           ",\"virtual_params\":%" PRIu64 ",\"bytes\":%" PRIu64 "}\n",
           path, new_layers, new_loops, cap, phys, virt, file_size(path));
    ark_model_close(&m);
    return 0;
}

static int32_t *load_tokens(const char *path, size_t *n_out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz % 4) != 0) { fclose(f); return NULL; }
    size_t n = (size_t)sz / sizeof(int32_t);
    int32_t *tok = (int32_t *)malloc(n * sizeof(int32_t));
    if (!tok) { fclose(f); return NULL; }
    if (fread(tok, sizeof(int32_t), n, f) != n) {
        free(tok);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *n_out = n;
    return tok;
}

int ark_cmd_train(int argc, char **argv)
{
    const char *model_path = opt(argc, argv, "--model", NULL);
    const char *tokens_path = opt(argc, argv, "--tokens", NULL);
    if (!model_path || !tokens_path) {
        fprintf(stderr, "train: --model and --tokens required\n");
        return 2;
    }

    uint64_t steps = (uint64_t)strtoull(opt(argc, argv, "--steps", "100"), NULL, 10);
    int B = atoi(opt(argc, argv, "--batch", "1"));
    int T = atoi(opt(argc, argv, "--ctx", "256"));
    int loops = atoi(opt(argc, argv, "--loops", "1"));
    int max_loops = atoi(opt(argc, argv, "--max-loops", "0"));
    uint64_t stage_steps = (uint64_t)strtoull(opt(argc, argv, "--stage-steps", "100"), NULL, 10);
    int curriculum = !has_flag(argc, argv, "--no-curriculum");
    float lr = (float)atof(opt(argc, argv, "--lr", "0"));
    uint64_t seed = (uint64_t)strtoull(opt(argc, argv, "--seed", "0"), NULL, 10);
    uint64_t start_step = (uint64_t)strtoull(opt(argc, argv, "--start-step", "0"), NULL, 10);
    const char *pause_flag = opt(argc, argv, "--pause-flag", NULL);
    const char *stop_flag = opt(argc, argv, "--stop-flag", NULL);
    const char *threads_cfg = opt(argc, argv, "--threads-cfg", NULL);
    const char *cache_cfg = opt(argc, argv, "--cache-cfg", NULL);
    const char *wave_cfg = opt(argc, argv, "--wave-cfg", NULL);
    int threads = atoi(opt(argc, argv, "--threads", "0"));
    int hops = atoi(opt(argc, argv, "--hops", "0"));
    int cache_mb = atoi(opt(argc, argv, "--cache-mb", "0"));
    int gpu_enabled = atoi(opt(argc, argv, "--gpu", "0"));
    int vram_mb = atoi(opt(argc, argv, "--vram-mb", "0"));
    float target_loss = (float)atof(opt(argc, argv, "--target-loss", "0"));
    int wave_enabled = atoi(opt(argc, argv, "--wave", "1"));
    float wave_hz = (float)atof(opt(argc, argv, "--wave-hz", "4"));

    ark_model_t m;
    int rc = ark_model_open(&m, model_path, 1);
    if (rc != 0) {
        printf("{\"event\":\"error\",\"message\":\"open failed\",\"code\":%d}\n", rc);
        return 1;
    }
    size_t n_tokens = 0;
    int32_t *tok = load_tokens(tokens_path, &n_tokens);
    if (!tok || n_tokens < 3) {
        printf("{\"event\":\"error\",\"message\":\"token file missing or too small\"}\n");
        free(tok);
        ark_model_close(&m);
        return 1;
    }

    uint32_t loop_cap = m.hdr.reserved[0] ? m.hdr.reserved[0] : m.hdr.n_loops_max;
    if (loop_cap < m.hdr.n_loops_max) loop_cap = m.hdr.n_loops_max;
    if (max_loops <= 0 || max_loops > (int)loop_cap) max_loops = (int)loop_cap;
    if (loops < 1) loops = 1;
    if (loops > max_loops) loops = max_loops;
    if (B < 1) B = 1;
    if (T < 2) T = 2;
    if ((size_t)T >= n_tokens) T = (int)(n_tokens - 1);
    if (lr <= 0.0f) lr = m.hdr.lr > 0.0f ? m.hdr.lr : 0.02f;
    if (seed == 0) seed = m.hdr.rng_seed ^ 0x9E3779B97F4A7C15ULL;

    uint64_t base_steps = m.hdr.train_steps;
    if (start_step > 0) base_steps = start_step;
    if (curriculum && stage_steps > 0 && base_steps > 0) {
        uint64_t advances = base_steps / stage_steps;
        for (uint64_t i = 0; i < advances && loops < max_loops; ++i) loops *= 2;
        if (loops > max_loops) loops = max_loops;
    }

    if (threads <= 0) threads = read_threads_cfg(threads_cfg, ark_default_threads());
    ark_set_threads(threads);
    threads = ark_get_threads();
    if (cache_mb <= 0 && cache_cfg) cache_mb = read_cache_cfg(cache_cfg, 0);
    if (cache_mb < 0) cache_mb = 0;
    ark_cache_set_budget(&m, (size_t)cache_mb * 1024u * 1024u);
    ark_gpu_init(gpu_enabled, vram_mb);
    ark_ef_reset();
    ark_wave_reset();
    ark_wave_configure(wave_enabled, wave_hz);
    ark_train_set_control(pause_flag, stop_flag);
    ark_train_set_threads_cfg(threads_cfg);

    int max_ctx = (int)m.hdr.max_seq;
    if (max_ctx < T) max_ctx = T;
    ark_fwd_t *fwd = ark_fwd_new(&m, max_ctx, 1);
    if (!fwd) {
        printf("{\"event\":\"error\",\"message\":\"forward alloc failed\"}\n");
        free(tok);
        ark_model_close(&m);
        return 1;
    }
    if (hops > 0) ark_fwd_set_hops(fwd, hops);
    hops = fwd->active_hops;

    ark_tile_list_t tiles;
    if (ark_tiles_build(&m, m.tile_bytes, &tiles) != 0) {
        printf("{\"event\":\"error\",\"message\":\"tile build failed\"}\n");
        ark_fwd_free(fwd);
        free(tok);
        ark_model_close(&m);
        return 1;
    }
    uint64_t tile_bytes_total = 0;
    for (size_t i = 0; i < tiles.n; ++i) {
        ark_tensor_entry_t *t = &m.tensors[tiles.v[i].tensor];
        tile_bytes_total += (uint64_t)ark_row_stride((int)t->quant, t->row_len) *
                            (uint64_t)tiles.v[i].row_count;
    }

    int32_t *batch = (int32_t *)malloc((size_t)B * (size_t)max_ctx * sizeof(int32_t));
    if (!batch) {
        printf("{\"event\":\"error\",\"message\":\"batch alloc failed\"}\n");
        ark_tiles_free(&tiles);
        ark_fwd_free(fwd);
        free(tok);
        ark_model_close(&m);
        return 1;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    uint64_t rng = seed;
    double t0 = ark_now_sec();
    double last = t0;
    uint64_t tokens_seen = 0;
    float last_loss = 0.0f, last_kl = 0.0f, last_ret = 0.0f;
    int stage = 0;
    int paused = 0, target_hit = 0;
    static const int stage_ctx[4] = {256, 512, 1024, 8192};

    printf("{\"event\":\"start\",\"model\":\"%s\",\"steps\":%" PRIu64
           ",\"start_step\":%" PRIu64 ",\"batch\":%d,\"ctx\":%d,\"loops\":%d"
           ",\"lr\":%.6f,\"ram_mb\":%.1f,\"tiles\":%zu"
           ",\"physical_params\":%" PRIu64 ",\"threads\":%d,\"hops\":%d"
           ",\"tile_mezo\":0,\"trainer\":\"rls_local\",\"rls\":1"
           ",\"local_analytic\":1,\"mezo_k\":%d,\"tile_refresh\":%d,\"hot_keep\":%.2f"
           ",\"cache_mb\":%d,\"tile_mb\":%.1f,\"gpu\":%d,\"gpu_backend\":\"%s\""
           ",\"wave_enabled\":%d,\"wave_hz\":%.2f,\"wave_bins\":%d,"
           "\"wave_seq_order\":1}\n",
           model_path, steps, base_steps, B, T, loops, (double)lr, ark_rss_mb(),
           tiles.n, physical_params(&m), threads, hops, ARK_MEZO_K,
           ARK_TILE_REFRESH, 1.0 / (double)ARK_HOT_KEEP_DIV,
           cache_mb, (double)m.tile_bytes / (1024.0 * 1024.0),
           ark_gpu_active(), ark_gpu_backend(),
           ark_wave_stats().enabled, (double)ark_wave_stats().hz,
           ARK_WAVE_BINS);
    fflush(stdout);

    for (uint64_t step = 1; step <= steps; ++step) {
        if (g_stop) break;
        if (file_exists(stop_flag)) { g_stop = 1; break; }
        if (file_exists(pause_flag)) {
            paused = 1;
            printf("{\"event\":\"paused\",\"steps\":%" PRIu64
                   ",\"tokens\":%" PRIu64 ",\"loss\":%.5f,\"elapsed\":%.2f"
                   ",\"loops\":%d,\"ctx\":%d,\"ram_mb\":%.1f}\n",
                   m.hdr.train_steps, m.hdr.train_tokens, (double)last_loss,
                   ark_now_sec() - t0, loops, T, ark_rss_mb());
            fflush(stdout);
            /* Keep the worker and its pinned tiles warm.  Resume clears the
               flag and the same process continues at the next token step. */
            while (file_exists(pause_flag) && !g_stop &&
                   !file_exists(stop_flag)) ark_usleep(25000);
            if (g_stop || file_exists(stop_flag)) { g_stop = 1; paused = 0; break; }
            paused = 0;
            ark_train_clear_control();
            last = ark_now_sec();
            printf("{\"event\":\"resumed\",\"steps\":%" PRIu64
                   ",\"tokens\":%" PRIu64 "}\n",
                   m.hdr.train_steps, m.hdr.train_tokens);
            fflush(stdout);
        }

        if (threads_cfg && *threads_cfg) {
            int nt = read_threads_cfg(threads_cfg, threads);
            if (nt != threads) {
                ark_set_threads(nt);
                threads = ark_get_threads();
            }
        }
        if (wave_cfg && *wave_cfg) {
            int we = wave_enabled;
            float wh = wave_hz;
            read_wave_cfg(wave_cfg, &we, &wh);
            if (we != wave_enabled || fabsf(wh - wave_hz) > 1e-4f) {
                wave_enabled = we;
                wave_hz = wh;
                ark_wave_configure(wave_enabled, wave_hz);
                printf("{\"event\":\"wave\",\"enabled\":%d,\"hz\":%.2f}\n",
                       wave_enabled, (double)wave_hz);
                fflush(stdout);
            }
        }
        if (cache_cfg && *cache_cfg) {
            int nc = read_cache_cfg(cache_cfg, cache_mb);
            if (nc != cache_mb) {
                cache_mb = nc;
                ark_cache_set_budget(&m, (size_t)cache_mb * 1024u * 1024u);
                printf("{\"event\":\"cache\",\"cache_mb\":%d,\"tile_mb\":%.1f}\n",
                       cache_mb, (double)m.tile_bytes / (1024.0 * 1024.0));
                fflush(stdout);
            }
        }

        uint64_t gstep = base_steps + step;
        if (curriculum && gstep > 1 && stage_steps > 0 &&
            ((gstep - 1) % stage_steps) == 0 && loops < max_loops) {
            loops *= 2;
            if (loops > max_loops) loops = max_loops;
            T = stage_ctx[stage];
            if (stage < 3) stage++;
            if (T > max_ctx) T = max_ctx;
            if ((size_t)T >= n_tokens) T = (int)(n_tokens - 1);
            printf("{\"event\":\"stage\",\"stage\":%d,\"loops\":%d,\"ctx\":%d}\n",
                   stage, loops, T);
            fflush(stdout);
        }

        for (int b = 0; b < B; ++b) {
            rng = ark_splitmix64(rng + 0x9E3779B97F4A7C15ULL);
            size_t span = n_tokens - (size_t)T;
            size_t off = span > 0 ? (size_t)(rng % (uint64_t)span) : 0;
            for (int t = 0; t < T; ++t)
                batch[(size_t)b * T + t] = tok[off + (size_t)t];
        }

        float kl = 0.0f, ret = 0.0f, local_loss = 0.0f, hot_pct = 0.0f;
        int active_tile = -1, used_threads = threads;
        float loss = ark_mezo_step_tile(&m, fwd, &tiles, batch, B, T, loops,
                                        lr, seed, gstep, &kl, &ret,
                                        &active_tile, &local_loss, &hot_pct,
                                        &used_threads);
        int ctl = ark_train_interrupted();
        if (ctl) {
            /* Do not commit a partially accumulated step.  Persist the last
               complete header, drop no locks (none are held), and wait in a
               lock-free sleep loop until Resume removes the flag. */
            ark_model_flush(&m);
            if (ctl == 2) { g_stop = 1; break; }
            paused = 1;
            printf("{\"event\":\"paused\",\"steps\":%" PRIu64
                   ",\"tokens\":%" PRIu64 ",\"loss\":%.5f,\"elapsed\":%.2f"
                   ",\"loops\":%d,\"ctx\":%d,\"ram_mb\":%.1f}\n",
                   m.hdr.train_steps, m.hdr.train_tokens, (double)last_loss,
                   ark_now_sec() - t0, loops, T, ark_rss_mb());
            fflush(stdout);
            while (file_exists(pause_flag) && !g_stop &&
                   !file_exists(stop_flag)) ark_usleep(25000);
            if (g_stop || file_exists(stop_flag)) {
                g_stop = 1;
                paused = 0;
                break;
            }
            paused = 0;
            ark_train_clear_control();
            last = ark_now_sec();
            printf("{\"event\":\"resumed\",\"steps\":%" PRIu64
                   ",\"tokens\":%" PRIu64 "}\n",
                   m.hdr.train_steps, m.hdr.train_tokens);
            fflush(stdout);
            step--;  /* retry the interrupted step from its committed state */
            continue;
        }
        if (!isfinite(loss)) loss = 999.0f;

        m.hdr.train_steps = gstep;
        m.hdr.train_tokens += (uint64_t)B * (uint64_t)(T - 1);
        m.hdr.cur_loops = (uint32_t)loops;
        m.hdr.cur_ctx = (uint32_t)T;
        m.hdr.budget_lambda += 0.01f * ((1.0f - m.hdr.retention_target) - (1.0f - ret));
        if (m.hdr.budget_lambda < 0.0f) m.hdr.budget_lambda = 0.0f;
        if (m.hdr.budget_lambda > 10.0f) m.hdr.budget_lambda = 10.0f;
        lr *= 0.9995f;
        m.hdr.lr = lr;
        ark_model_flush(&m);

        tokens_seen = m.hdr.train_tokens;
        double now = ark_now_sec();
        double dt = now - last;
        if (dt <= 1e-9) dt = 1e-9;
        last = now;
        last_loss = loss;
        last_kl = kl;
        last_ret = ret;

        double tok_s = (double)((uint64_t)B * (uint64_t)(T - 1)) / dt;
        double steps_s = 1.0 / dt;
        double disk_mbs = (double)tile_bytes_total * 5.0 / dt / 1e6;
        ark_wave_stats_t ws = ark_wave_stats();
        printf("{\"event\":\"step\",\"step\":%" PRIu64 ",\"loss\":%.5f"
               ",\"ppl\":%.4f,\"kl\":%.6f,\"retention\":%.4f,\"loops\":%d"
               ",\"ctx\":%d,\"ram_mb\":%.1f,\"tok_s\":%.1f,\"steps_s\":%.2f"
               ",\"disk_mb_s\":%.1f,\"lambda\":%.4f,\"tokens\":%" PRIu64
               ",\"elapsed\":%.2f,\"tile\":%d,\"local_loss\":%.6f"
               ",\"hot_pct\":%.4f,\"threads\":%d,\"hops\":%d"
               ",\"trainer\":\"rls_local\",\"cache_mb\":%d,\"cache_used_mb\":%.1f,\"cache_hits\":%llu"
               ",\"cache_misses\":%llu,\"gpu\":%d,\"wave_jolts\":%llu,\"wave_tiles\":%llu"
               ",\"ef_flips\":%llu,\"wave_hz\":%.2f,\"wave_enabled\":%d"
               ",\"wave_head\":%llu,\"wave_head_delta\":%.6f"
               ",\"wave_forward_pulses\":%llu,\"wave_backward_pulses\":%llu"
               ",\"wave_bins\":%d,\"wave_importance\":%.6f,\"wave_bin_spread\":%.8f"
               ",\"ff_subchunks\":%llu,\"ff_skipped\":%llu"
               ",\"ff_tokens\":%llu}\n",
               gstep, (double)loss, (double)expf(loss > 20.0f ? 20.0f : loss),
               (double)kl, (double)ret, loops, T, ark_rss_mb(), tok_s, steps_s,
               disk_mbs, (double)m.hdr.budget_lambda, tokens_seen,
               now - t0, active_tile, (double)local_loss, (double)hot_pct,
               used_threads, fwd->active_hops,
               cache_mb, (double)ark_cache_used_bytes(&m) / (1024.0 * 1024.0),
               (unsigned long long)m.cache.hits,
               (unsigned long long)m.cache.misses, ark_gpu_active(),
               (unsigned long long)ws.jolts, (unsigned long long)ws.tiles_updated,
               (unsigned long long)ark_ef_flips(), (double)ws.hz,
               ws.enabled, (unsigned long long)ws.head_updates,
               (double)ws.head_delta,
               (unsigned long long)ws.forward_pulses,
               (unsigned long long)ws.backward_pulses,
               ws.bins, (double)ws.importance, (double)ws.bin_spread,
               (unsigned long long)ws.subchunks,
               (unsigned long long)ws.skipped,
               (unsigned long long)ws.fastforward_tokens);
        fflush(stdout);

        if (target_loss > 0.0f && loss <= target_loss) {
            target_hit = 1;
            break;
        }
    }

    ark_model_flush(&m);
    const char *final_event = paused ? "paused"
                             : (g_stop ? "stopped" : "done");
    printf("{\"event\":\"%s\",\"steps\":%" PRIu64 ",\"tokens\":%" PRIu64
           ",\"loss\":%.5f,\"kl\":%.6f,\"retention\":%.4f,\"loops\":%d"
           ",\"ctx\":%d,\"elapsed\":%.2f,\"ram_mb\":%.1f,\"target_hit\":%d"
           ",\"wave_jolts\":%llu,\"wave_tiles\":%llu,\"ef_flips\":%llu,\"wave_hz\":%.2f"
           ",\"wave_forward_pulses\":%llu,\"wave_backward_pulses\":%llu"
           ",\"wave_bins\":%d,\"ff_skipped\":%llu}\n",
           final_event, m.hdr.train_steps, m.hdr.train_tokens,
           (double)last_loss, (double)last_kl, (double)last_ret, loops, T,
           ark_now_sec() - t0, ark_rss_mb(), target_hit,
           (unsigned long long)ark_wave_stats().jolts,
           (unsigned long long)ark_wave_stats().tiles_updated,
           (unsigned long long)ark_ef_flips(), (double)ark_wave_stats().hz,
           (unsigned long long)ark_wave_stats().forward_pulses,
           (unsigned long long)ark_wave_stats().backward_pulses,
           ark_wave_stats().bins,
           (unsigned long long)ark_wave_stats().skipped);
    fflush(stdout);

    free(batch);
    ark_tiles_free(&tiles);
    ark_fwd_free(fwd);
    free(tok);
    ark_model_close(&m);
    ark_gpu_shutdown();
    return 0;
}

static int parse_prompt(const char *s, int32_t **out, int *n_out)
{
    int cap = 16, n = 0;
    int32_t *v = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!v) return -1;
    const char *p = s;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\t') p++;
        if (!*p) break;
        char *end = NULL;
        long x = strtol(p, &end, 10);
        if (end == p) break;
        if (n == cap) {
            cap *= 2;
            int32_t *nv = (int32_t *)realloc(v, (size_t)cap * sizeof(int32_t));
            if (!nv) { free(v); return -1; }
            v = nv;
        }
        v[n++] = (int32_t)x;
        p = end;
    }
    *out = v;
    *n_out = n;
    return 0;
}

int ark_cmd_generate(int argc, char **argv)
{
    const char *model_path = opt(argc, argv, "--model", NULL);
    const char *prompt_s = opt(argc, argv, "--prompt-tokens", NULL);
    if (!model_path || !prompt_s) {
        fprintf(stderr, "generate: --model and --prompt-tokens required\n");
        return 2;
    }
    int max_new = atoi(opt(argc, argv, "--max-tokens", "32"));
    float temp = (float)atof(opt(argc, argv, "--temp", "0.8"));
    int top_k = atoi(opt(argc, argv, "--top-k", "40"));
    uint64_t seed = (uint64_t)strtoull(opt(argc, argv, "--seed", "0"), NULL, 10);
    int want_trace = has_flag(argc, argv, "--trace");
    int hops = atoi(opt(argc, argv, "--hops", "0"));
    int ctx_req = atoi(opt(argc, argv, "--ctx", "0"));
    int cache_mb = atoi(opt(argc, argv, "--cache-mb", "0"));

    int32_t *prompt = NULL;
    int np = 0;
    if (parse_prompt(prompt_s, &prompt, &np) != 0 || np < 1) {
        printf("{\"event\":\"error\",\"message\":\"bad prompt tokens\"}\n");
        free(prompt);
        return 1;
    }

    ark_model_t m;
    int rc = ark_model_open(&m, model_path, 0);
    if (rc != 0) {
        printf("{\"event\":\"error\",\"message\":\"open failed\",\"code\":%d}\n", rc);
        free(prompt);
        return 1;
    }
    int ctx = np + max_new + 4;
    if (ctx_req > ctx) ctx = ctx_req;
    if (ctx > 65536) ctx = 65536;
    if (cache_mb > 0) ark_cache_set_budget(&m, (size_t)cache_mb * 1024u * 1024u);
    ark_fwd_t *fwd = ark_fwd_new(&m, ctx, 0);
    if (!fwd) {
        printf("{\"event\":\"error\",\"message\":\"forward alloc failed\"}\n");
        ark_model_close(&m);
        free(prompt);
        return 1;
    }
    if (hops > 0) ark_fwd_set_hops(fwd, hops);
    hops = fwd->active_hops;
    int32_t *out = (int32_t *)calloc((size_t)(max_new > 0 ? max_new : 1), sizeof(int32_t));
    int *tk = (int *)calloc((size_t)(np + max_new + 1), sizeof(int));
    int *tt = (int *)calloc((size_t)(np + max_new + 1), sizeof(int));
    int n = 0;
    rc = ark_generate(&m, fwd, prompt, np, max_new, temp, top_k, out, &n, tk, tt, seed);
    if (rc != 0) {
        printf("{\"event\":\"error\",\"message\":\"generation failed\",\"code\":%d}\n", rc);
    } else {
        printf("{\"event\":\"generated\",\"tokens\":[");
        for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", (int)out[i]);
        printf("],\"prompt_len\":%d,\"ram_mb\":%.1f,\"loops\":%u,\"hops\":%d,\"trace\":[",
               np, ark_rss_mb(), m.hdr.cur_loops, fwd->active_hops);
        if (want_trace) {
            for (int i = 0; i < np; ++i)
                printf("%s{\"retained\":%d,\"total\":%d}", i ? "," : "", tk[i], tt[i]);
        }
        printf("]}\n");
    }

    ark_fwd_free(fwd);
    free(out);
    free(tk);
    free(tt);
    free(prompt);
    ark_model_close(&m);
    return rc == 0 ? 0 : 1;
}

static void usage(void)
{
    printf("ArkForge core %s\n", ARK_VERSION);
    printf("usage:\n");
    printf("  arkforge-core create --out FILE --preset tiny|pocket|potato|deep [--vocab N]\n");
    printf("  arkforge-core info --model FILE\n");
    printf("  arkforge-core expand --model FILE --loops N\n");
    printf("  arkforge-core train --model FILE --tokens FILE --steps N [--ctx N] [--loops N]\n");
    printf("  arkforge-core generate --model FILE --prompt-tokens \"1,2,3\" [--max-tokens N] [--ctx N]\n");
}

int main(int argc, char **argv)
{
    if (argc < 2) { usage(); return 1; }
    if (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "version") == 0) {
        printf("%s\n", ARK_VERSION);
        return 0;
    }
    if (strcmp(argv[1], "create") == 0) return ark_cmd_create(argc, argv);
    if (strcmp(argv[1], "info") == 0) return ark_cmd_info(argc, argv);
    if (strcmp(argv[1], "expand") == 0) return ark_cmd_expand(argc, argv);
    if (strcmp(argv[1], "repack") == 0) return ark_cmd_repack(argc, argv);
    if (strcmp(argv[1], "train") == 0) return ark_cmd_train(argc, argv);
    if (strcmp(argv[1], "generate") == 0) return ark_cmd_generate(argc, argv);
    usage();
    return 1;
}

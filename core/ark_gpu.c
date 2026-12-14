/*
 * Optional GPU runtime loader. The engine never links CUDA or OpenCL at
 * build time: it probes for a runtime with dlopen/LoadLibrary and stays a
 * pure CPU binary when no compatible driver exists.
 */
#define _POSIX_C_SOURCE 200809L

#include "ark_core.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

static int g_active = 0;
static int g_vram_mb = 0;
static char g_backend[32] = "cpu";

static void *gpu_open(const char *name)
{
#if defined(_WIN32)
    return (void *)LoadLibraryA(name);
#else
    return dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
}

static void gpu_close(void *h)
{
    if (!h) return;
#if defined(_WIN32)
    FreeLibrary((HMODULE)h);
#else
    dlclose(h);
#endif
}

int ark_gpu_probe(ark_gpu_info_t *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    snprintf(out->reason, sizeof(out->reason), "No compatible GPU detected");
    snprintf(out->backend, sizeof(out->backend), "cpu");

    static const char *opencl_names[] = {
#if defined(_WIN32)
        "OpenCL.dll",
#elif defined(__APPLE__)
        "/System/Library/Frameworks/OpenCL.framework/OpenCL",
#else
        "libOpenCL.so.1", "libOpenCL.so",
#endif
        NULL
    };
    for (int i = 0; opencl_names[i]; ++i) {
        void *h = gpu_open(opencl_names[i]);
        if (h) {
            out->detected = 1;
            snprintf(out->name, sizeof(out->name), "OpenCL runtime");
            snprintf(out->backend, sizeof(out->backend), "opencl");
            snprintf(out->reason, sizeof(out->reason),
                     "OpenCL runtime loaded; offload hooks available");
            gpu_close(h);
            return 0;
        }
    }

    static const char *cuda_names[] = {
#if defined(_WIN32)
        "nvcuda.dll", "cudart64_12.dll", "cudart64_11.dll",
#elif defined(__APPLE__)
        "libcuda.dylib",
#else
        "libcuda.so.1", "libcuda.so", "libcudart.so",
#endif
        NULL
    };
    for (int i = 0; cuda_names[i]; ++i) {
        void *h = gpu_open(cuda_names[i]);
        if (h) {
            out->detected = 1;
            snprintf(out->name, sizeof(out->name), "CUDA runtime");
            snprintf(out->backend, sizeof(out->backend), "cuda");
            snprintf(out->reason, sizeof(out->reason),
                     "CUDA runtime loaded; offload hooks available");
            gpu_close(h);
            return 0;
        }
    }
    return 0;
}

int ark_gpu_init(int enabled, int vram_mb)
{
    ark_gpu_shutdown();
    if (!enabled) return 0;
    ark_gpu_info_t info;
    ark_gpu_probe(&info);
    if (!info.detected) return -1;
    g_active = 1;
    g_vram_mb = vram_mb > 0 ? vram_mb : 0;
    snprintf(g_backend, sizeof(g_backend), "%s", info.backend);
    return 0;
}

void ark_gpu_shutdown(void)
{
    g_active = 0;
    g_vram_mb = 0;
    snprintf(g_backend, sizeof(g_backend), "cpu");
}

int ark_gpu_active(void)
{
    return g_active;
}

const char *ark_gpu_backend(void)
{
    (void)g_vram_mb;
    return g_backend;
}

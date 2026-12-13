/*
 * vram_balloon.cu - Physical CUDA VRAM cap helper for dual-GPU low-VRAM simulation.
 *
 * Allocates the excess free VRAM on GPU 0 and GPU 1 via cudaMalloc() so dual
 * 24 GB cards (e.g. Quadro P6000 / Tesla P40) physically expose only the target
 * free MiB per card (default: 11050 MiB, matching 2x GTX 1080 Ti 11,264 MiB).
 *
 * Build:
 *   nvcc -O2 -arch=sm_61 tools/vram_balloon.cu -o bin/vram_balloon
 *
 * Usage:
 *   ./bin/vram_balloon [target_free_gpu0_mib] [target_free_gpu1_mib]
 *   ./bin/vram_balloon 11050 11050
 */

#include <cuda_runtime.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;

static void handle_sig(int) {
    g_stop = 1;
}

int main(int argc, char **argv) {
    long long target_mib[2] = {11050, 11050};
    if (argc >= 2) target_mib[0] = std::atoll(argv[1]);
    if (argc >= 3) target_mib[1] = std::atoll(argv[2]);

    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count < 2) {
        std::fprintf(stderr, "vram_balloon: expected >=2 GPUs, got %d (%s)\n",
                     dev_count, cudaGetErrorString(err));
        return 1;
    }

    std::signal(SIGTERM, handle_sig);
    std::signal(SIGINT, handle_sig);

    void *ptrs[2] = {nullptr, nullptr};
    for (int d = 0; d < 2; ++d) {
        err = cudaSetDevice(d);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "vram_balloon: cudaSetDevice(%d) failed: %s\n",
                         d, cudaGetErrorString(err));
            return 1;
        }
        size_t fr = 0, tot = 0;
        err = cudaMemGetInfo(&fr, &tot);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "vram_balloon: cudaMemGetInfo(%d) failed: %s\n",
                         d, cudaGetErrorString(err));
            return 1;
        }
        size_t target_bytes = static_cast<size_t>(target_mib[d]) * 1024ULL * 1024ULL;
        size_t alloc_bytes = (fr > target_bytes) ? (fr - target_bytes) : 0ULL;
        if (alloc_bytes > 0) {
            err = cudaMalloc(&ptrs[d], alloc_bytes);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "vram_balloon: cudaMalloc(%d, %zu MiB) failed: %s\n",
                             d, alloc_bytes >> 20, cudaGetErrorString(err));
                return 1;
            }
        }
        size_t fr_after = 0;
        cudaMemGetInfo(&fr_after, &tot);
        std::printf("GPU %d: total=%zu MiB, free_before=%zu MiB, balloon=%zu MiB, free_after=%zu MiB\n",
                    d, tot >> 20, fr >> 20, alloc_bytes >> 20, fr_after >> 20);
    }
    std::fflush(stdout);

    while (!g_stop) {
        pause();
    }

    for (int d = 0; d < 2; ++d) {
        if (ptrs[d]) {
            cudaSetDevice(d);
            cudaFree(ptrs[d]);
        }
    }
    std::printf("vram_balloon: released allocations and exiting cleanly.\n");
    std::fflush(stdout);
    return 0;
}

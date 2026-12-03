// Standalone CUDA C++17 HBM2e + Pairwise NVLink/PCIe P2P Bandwidth Micro-Probe.
//
// Build:
//   nvcc -O3 -std=c++17 cuda/probe_nvlink_p2p.cu -o probe_nvlink_p2p
//
// Run (single GPU safe mode):
//   CUDA_VISIBLE_DEVICES=0 ./probe_nvlink_p2p
//
// Run (multi-GPU P2P matrix on idle GPUs):
//   ./probe_nvlink_p2p --p2p

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err));                   \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

__global__ void stream_copy_f4(const float4* __restrict__ src,
                               float4* __restrict__ dst,
                               size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

static void benchmark_single_gpu(int dev) {
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU %d: %s | SMs=%d | HBM=%.0f MiB | MemClock=%d kHz | Bus=%d-bit\n",
                dev, prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0),
                prop.memoryClockRate, prop.memoryBusWidth);

    const size_t hbm_bytes = 256ULL * 1024 * 1024;
    const size_t n_f4 = hbm_bytes / sizeof(float4);
    float4 *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, hbm_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, hbm_bytes));
    CUDA_CHECK(cudaMemset(d_a, 1, hbm_bytes));

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    stream_copy_f4<<<1024, 256>>>(d_a, d_b, n_f4);
    CUDA_CHECK(cudaDeviceSynchronize());

    const int iters = 20;
    CUDA_CHECK(cudaEventRecord(ev_s));
    for (int i = 0; i < iters; ++i) {
        stream_copy_f4<<<1024, 256>>>(d_a, d_b, n_f4);
    }
    CUDA_CHECK(cudaEventRecord(ev_e));
    CUDA_CHECK(cudaEventSynchronize(ev_e));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    const double hbm_gbps = (2.0 * static_cast<double>(hbm_bytes) * iters) / (ms * 1e6);
    std::printf("  HBM2e D2D float4 copy (256 MiB x %d): %.2f GB/s\n", iters, hbm_gbps);

    const size_t pcie_bytes = 128ULL * 1024 * 1024;
    void* h_buf = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_buf, pcie_bytes));

    CUDA_CHECK(cudaEventRecord(ev_s));
    for (int i = 0; i < 10; ++i) {
        CUDA_CHECK(cudaMemcpy(d_a, h_buf, pcie_bytes, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaEventRecord(ev_e));
    CUDA_CHECK(cudaEventSynchronize(ev_e));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    std::printf("  PCIe Pinned H2D (128 MiB x 10)      : %.2f GB/s\n",
                (static_cast<double>(pcie_bytes) * 10.0) / (ms * 1e6));

    CUDA_CHECK(cudaEventRecord(ev_s));
    for (int i = 0; i < 10; ++i) {
        CUDA_CHECK(cudaMemcpy(h_buf, d_a, pcie_bytes, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(ev_e));
    CUDA_CHECK(cudaEventSynchronize(ev_e));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    std::printf("  PCIe Pinned D2H (128 MiB x 10)      : %.2f GB/s\n",
                (static_cast<double>(pcie_bytes) * 10.0) / (ms * 1e6));

    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    CUDA_CHECK(cudaFreeHost(h_buf));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
}

static void benchmark_p2p_matrix(int count) {
    const size_t bytes = 128ULL * 1024 * 1024;
    std::vector<void*> bufs(count, nullptr);
    for (int i = 0; i < count; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_CHECK(cudaMalloc(&bufs[i], bytes));
        CUDA_CHECK(cudaMemset(bufs[i], i + 1, bytes));
    }

    std::printf("\nPairwise Unidirectional P2P Bandwidth Matrix (GB/s, 128 MiB):\n      ");
    for (int j = 0; j < count; ++j) std::printf("  GPU%-2d ", j);
    std::printf("\n");

    for (int i = 0; i < count; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        cudaEvent_t s, e;
        CUDA_CHECK(cudaEventCreate(&s));
        CUDA_CHECK(cudaEventCreate(&e));

        std::printf("GPU%-2d ", i);
        for (int j = 0; j < count; ++j) {
            if (i == j) {
                std::printf("   --   ");
                continue;
            }
            int can_access = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, i, j));
            if (can_access) {
                cudaError_t pe = cudaDeviceEnablePeerAccess(j, 0);
                if (pe != cudaErrorPeerAccessAlreadyEnabled) {
                    CUDA_CHECK(pe);
                }
            }
            CUDA_CHECK(cudaMemcpyPeer(bufs[j], j, bufs[i], i, bytes));
            CUDA_CHECK(cudaDeviceSynchronize());

            const int iters = 10;
            CUDA_CHECK(cudaEventRecord(s));
            for (int k = 0; k < iters; ++k) {
                CUDA_CHECK(cudaMemcpyPeer(bufs[j], j, bufs[i], i, bytes));
            }
            CUDA_CHECK(cudaEventRecord(e));
            CUDA_CHECK(cudaEventSynchronize(e));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
            double gbps = (static_cast<double>(bytes) * iters) / (ms * 1e6);
            std::printf("%6.1f  ", gbps);
        }
        std::printf("\n");
        CUDA_CHECK(cudaEventDestroy(s));
        CUDA_CHECK(cudaEventDestroy(e));
    }

    for (int i = 0; i < count; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_CHECK(cudaFree(bufs[i]));
    }
}

int main(int argc, char** argv) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::fprintf(stderr, "No CUDA GPUs detected.\n");
        return 1;
    }

    bool run_p2p = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--p2p") == 0) run_p2p = true;
    }

    benchmark_single_gpu(0);
    if (run_p2p && count > 1) {
        benchmark_p2p_matrix(count);
    }
    return 0;
}

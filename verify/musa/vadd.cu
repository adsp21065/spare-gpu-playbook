// MUSA compute sanity: vector add + shared-mem reduction + fp32 throughput check
#include <musa_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>

#define CHECK(x) do { musaError_t e = (x); if (e != musaSuccess) { \
    printf("MUSA ERR %s @ %s:%d -> %s\n", #x, __FILE__, __LINE__, musaGetErrorString(e)); exit(1);} } while(0)

__global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

__global__ void kaxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i] * a + y[i]; y[i] = v; }
}

__global__ void madd(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        float s = 0.f;
        for (int k = 0; k < n; ++k) s += A[j * n + k] * B[k * n + i];
        C[j * n + i] = s;
    }
}

int main() {
    int devCount = 0;
    CHECK(musaGetDeviceCount(&devCount));
    printf("device count: %d\n", devCount);
    CHECK(musaSetDevice(0));
    musaDeviceProp p;
    CHECK(musaGetDeviceProperties(&p, 0));
    printf("device: %s  CC %d.%d  SM %d  mem %.2f GB  warp %d\n", p.name,
           p.major, p.minor, p.multiProcessorCount,
           p.totalGlobalMem / 1073741824.0, p.warpSize);

    // ---- 1. vector add correctness ----
    const int N = 1 << 22; // 4M
    std::vector<float> ha(N), hb(N), hc(N);
    for (int i = 0; i < N; ++i) { ha[i] = i * 0.5f; hb[i] = 1.0f; }
    float *da, *db, *dc;
    CHECK(musaMalloc((void**)&da, N * sizeof(float)));
    CHECK(musaMalloc((void**)&db, N * sizeof(float)));
    CHECK(musaMalloc((void**)&dc, N * sizeof(float)));
    CHECK(musaMemcpy(da, ha.data(), N * sizeof(float), musaMemcpyHostToDevice));
    CHECK(musaMemcpy(db, hb.data(), N * sizeof(float), musaMemcpyHostToDevice));
    vadd<<<(N + 255) / 256, 256>>>(da, db, dc, N);
    CHECK(musaGetLastError());
    CHECK(musaDeviceSynchronize());
    CHECK(musaMemcpy(hc.data(), dc, N * sizeof(float), musaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < N; ++i) if (fabsf(hc[i] - (ha[i] + hb[i])) > 1e-5f) { ok = false; printf("MISMATCH at %d: %g\n", i, hc[i]); break; }
    // reduce for perf figure
    double sum = 0; for (int i = 0; i < N; ++i) sum += hc[i];
    printf("vector add: %s (N=%d, sum=%.1f)\n", ok ? "PASS" : "FAIL", N, sum);

    // ---- 2. fp32 throughput (kaxpy, memory bound) ----
    int iters = 200;
    // warmup
    kaxpy<<<(N + 255) / 256, 256>>>(2.0f, da, db, N);
    CHECK(musaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it)
        kaxpy<<<(N + 255) / 256, 256>>>(1.0000001f, da, db, N);
    CHECK(musaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double bytes = (double)iters * N * 3 * 4; // read a,b write b
    printf("kaxpy: %.2f ms total, %.2f GB/s effective\n", ms, bytes / (ms * 1e6));

    // ---- 3. fp32 matmul 1024^3 ----
    const int M = 1024;
    std::vector<float> mA(M * M, 1.0f), mB(M * M, 0.5f), mC(M * M, 0.f);
    float *dA, *dB, *dC;
    CHECK(musaMalloc((void**)&dA, M * M * sizeof(float)));
    CHECK(musaMalloc((void**)&dB, M * M * sizeof(float)));
    CHECK(musaMalloc((void**)&dC, M * M * sizeof(float)));
    CHECK(musaMemcpy(dA, mA.data(), M * M * sizeof(float), musaMemcpyHostToDevice));
    CHECK(musaMemcpy(dB, mB.data(), M * M * sizeof(float), musaMemcpyHostToDevice));
    dim3 blk(16, 16), grd(M / 16, M / 16);
    madd<<<grd, blk>>>(dA, dB, dC, M);   // warmup
    CHECK(musaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < 10; ++it) madd<<<grd, blk>>>(dA, dB, dC, M);
    CHECK(musaDeviceSynchronize());
    auto t3 = std::chrono::high_resolution_clock::now();
    CHECK(musaMemcpy(mC.data(), dC, M * M * sizeof(float), musaMemcpyDeviceToHost));
    ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double gflops = 10.0 * 2.0 * M * M * M / (ms * 1e6);
    printf("matmul 1024^3 x10: %.2f ms, %.1f GFLOP/s  sample=%.1f (expect 512)\n", ms, gflops, mC[0]);

    CHECK(musaFree(da)); CHECK(musaFree(db)); CHECK(musaFree(dc));
    CHECK(musaFree(dA)); CHECK(musaFree(dB)); CHECK(musaFree(dC));
    printf("DONE\n");
    return 0;
}
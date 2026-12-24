// Test mublasGemmStridedBatchedEx at the size ggml uses for ViT attention:
//  m=n=6400, k=80, batch=16, f32 (output = 2.62 GB).
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <cmath>
#include <vector>

int main() {
    const int m = 6400, n = 6400, k = 80, batch = 16;
    size_t szA = (size_t)m * k * batch;
    size_t szB = (size_t)k * n * batch;
    size_t szC = (size_t)m * n * batch;
    printf("sizes: A=%.1f MB  B=%.1f MB  C=%.1f MB\n",
           szA * 4 / 1e6, szB * 4 / 1e6, szC * 4 / 1e6);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    musaError_t e;
    e = musaMalloc(&dA, szA * 4); printf("malloc A: %d %s\n", (int)e, musaGetErrorString(e));
    e = musaMalloc(&dB, szB * 4); printf("malloc B: %d %s\n", (int)e, musaGetErrorString(e));
    e = musaMalloc(&dC, szC * 4); printf("malloc C: %d %s\n", (int)e, musaGetErrorString(e));
    if (e != 0) return 1;

    std::vector<float> hA(szA, 1.0f), hB(szB, 1.0f);
    musaMemcpy(dA, hA.data(), szA * 4, musaMemcpyHostToDevice);
    musaMemcpy(dB, hB.data(), szB * 4, musaMemcpyHostToDevice);
    e = musaMemset(dC, 0, szC * 4); printf("memset C: %d\n", (int)e);

    mublasHandle_t h; mublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    mublasStatus_t st = mublasGemmStridedBatchedEx(
        h, MUBLAS_OP_T, MUBLAS_OP_N, m, n, k,
        &alpha, dA, MUSA_R_32F, m, (long long)m * k,
        dB, MUSA_R_32F, k, (long long)k * n,
        &beta, dC, MUSA_R_32F, m, (long long)m * n, batch,
        MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT_TENSOR_OP);
    printf("status = %d\n", (int)st);
    e = musaDeviceSynchronize(); printf("sync: %d %s\n", (int)e, musaGetErrorString(e));

    // expected: all sums = k = 80 per element
    std::vector<float> hC(1 << 20);
    // check several batches and offsets
    for (int b : {0, 1, 7, 15}) {
        size_t off = (size_t)b * m * n;
        musaMemcpy(hC.data(), dC + off, hC.size() * 4, musaMemcpyDeviceToHost);
        double s = 0; int nan = 0;
        for (size_t i = 0; i < 4096; i++) {
            if (std::isnan(hC[i])) nan++;
            s += hC[i];
        }
        // also tail of the batch
        musaMemcpy(hC.data(), dC + off + (size_t)m * n - 4096, 4096 * 4, musaMemcpyDeviceToHost);
        int nan2 = 0; double s2 = 0;
        for (int i = 0; i < 4096; i++) { if (std::isnan(hC[i])) nan2++; s2 += hC[i]; }
        printf("batch %2d: head avg=%.3f nan=%d | tail avg=%.3f nan=%d\n",
               b, s / 4096, nan, s2 / 4096, nan2);
    }
    return 0;
}
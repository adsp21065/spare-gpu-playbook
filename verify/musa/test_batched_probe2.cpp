// Inspect what mublasGemmStridedBatchedEx actually writes.
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <cmath>
#include <vector>

static void probe(int m, int n, int k, int batch, mublasGemmAlgo_t algo) {
    size_t szA = (size_t)m * k * batch;
    size_t szB = (size_t)k * n * batch;
    size_t szC = (size_t)m * n * batch;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    musaMalloc(&dA, szA * 4); musaMalloc(&dB, szB * 4); musaMalloc(&dC, szC * 4);
    std::vector<float> hA(szA, 1.0f), hB(szB, 1.0f);
    musaMemcpy(dA, hA.data(), szA * 4, musaMemcpyHostToDevice);
    musaMemcpy(dB, hB.data(), szB * 4, musaMemcpyHostToDevice);
    musaMemset(dC, 0, szC * 4);
    mublasHandle_t h; mublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    mublasStatus_t st = mublasGemmStridedBatchedEx(
        h, MUBLAS_OP_T, MUBLAS_OP_N, m, n, k,
        &alpha, dA, MUSA_R_32F, m, (long long)m * k,
        dB, MUSA_R_32F, k, (long long)k * n,
        &beta, dC, MUSA_R_32F, m, (long long)m * n, batch,
        MUBLAS_COMPUTE_32F, algo);
    musaError_t e = musaDeviceSynchronize();
    printf("m=%d n=%d k=%d batch=%d algo=%d -> status=%d sync=%d(%s)\n",
           m, n, k, batch, (int)algo, (int)st, (int)e, musaGetErrorString(e));
    if (e == 0) {
        for (int b = 0; b < batch; b += (batch > 2 ? batch / 2 : 1)) {
            std::vector<float> buf(8);
            musaMemcpy(buf.data(), dC + (size_t)b * m * n, 32, musaMemcpyDeviceToHost);
            printf("  batch %2d first8:", b);
            for (float f : buf) printf(" %g", f);
            printf("\n");
        }
    }
    musaFree(dA); musaFree(dB); musaFree(dC); mublasDestroy(h);
}

int main() {
    probe(6400, 6400, 80, 1, MUBLAS_GEMM_DEFAULT_TENSOR_OP);
    probe(6400, 6400, 80, 2, MUBLAS_GEMM_DEFAULT_TENSOR_OP);
    probe(6400, 6400, 80, 16, MUBLAS_GEMM_DEFAULT);
    return 0;
}
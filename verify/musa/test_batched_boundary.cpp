// Find the size boundary where mublasGemmStridedBatchedEx breaks.
// All inputs 1.0 -> every output element should be k.
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <cmath>
#include <vector>

static int run(int m, int n, int k, int batch) {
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
        MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT_TENSOR_OP);
    musaError_t e = musaDeviceSynchronize();
    float v = 0; int nan = 0;
    if (e == 0) {
        musaMemcpy(&v, dC + szC - 1, 4, musaMemcpyDeviceToHost);
        if (std::isnan(v)) nan = 1;
    }
    printf("m=%d n=%d k=%d batch=%2d  C=%.2f GB  status=%d  sync=%d(%s)  last=%.1f nan=%d\n",
           m, n, k, batch, szC * 4 / 1e9, (int)st, (int)e, musaGetErrorString(e), v, nan);
    bool ok = (e == 0 && fabsf(v - k) < 1e-3f);
    musaFree(dA); musaFree(dB); musaFree(dC); mublasDestroy(h);
    return ok ? 0 : 1;
}

int main() {
    for (int b : {1, 4, 6, 8, 12, 16}) {
        run(6400, 6400, 80, b);
    }
    return 0;
}
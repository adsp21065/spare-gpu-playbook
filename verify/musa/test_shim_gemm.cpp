// Verify that the mublas_cshim mublasGemmEx forwarder computes A*B correctly.
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <vector>
#include <cmath>

extern "C" mublasStatus_t mublasGemmEx(void *handle, mublasOperation_t transa, mublasOperation_t transb,
                                       int m, int n, int k, const void *alpha,
                                       const void *a, musaDataType_t a_type, int lda,
                                       const void *b, musaDataType_t b_type, int ldb,
                                       const void *beta, void *c, musaDataType_t c_type, int ldc,
                                       mublasComputeType_t compute_type, mublasGemmAlgo_t algo);

int main() {
    const int M = 4, N = 4, K = 8;
    std::vector<float> hA(M*K), hB(K*N), hC(M*N, 0.f), ref(M*N, 0.f);
    for (int i = 0; i < M*K; ++i) hA[i] = float(i % 7) * 0.5f;
    for (int i = 0; i < K*N; ++i) hB[i] = float((i*3) % 5) * 0.25f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j)
            for (int p = 0; p < K; ++p) ref[i*N+j] += hA[i*K+p] * hB[p*N+j];

    float *dA, *dB, *dC;
    musaMalloc(&dA, M*K*4); musaMalloc(&dB, K*N*4); musaMalloc(&dC, M*N*4);
    musaMemcpy(dA, hA.data(), M*K*4, musaMemcpyHostToDevice);
    musaMemcpy(dB, hB.data(), K*N*4, musaMemcpyHostToDevice);
    musaMemset(dC, 0, M*N*4);

    mublasHandle_t h; mublasCreate(&h);
    float alpha = 1.f, beta = 0.f;
    mublasStatus_t st = mublasGemmEx((void*)h, MUBLAS_OP_N, MUBLAS_OP_N, M, N, K,
                                     &alpha, dA, MUSA_R_32F, K, dB, MUSA_R_32F, N,
                                     &beta, dC, MUSA_R_32F, N, MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT);
    printf("status = %d\n", (int)st);
    musaMemcpy(hC.data(), dC, M*N*4, musaMemcpyDeviceToHost);
    double err = 0;
    for (int i = 0; i < M*N; ++i) err = std::max(err, (double)std::fabs(hC[i]-ref[i]));
    printf("max abs err = %g\n", err);
    printf("got[0..3] = %g %g %g %g\n", hC[0], hC[1], hC[2], hC[3]);
    printf("ref[0..3] = %g %g %g %g\n", ref[0], ref[1], ref[2], ref[3]);
    return 0;
}
// Compare: direct ::mublasGemmEx (C++ header inline wrapper) vs mublasSgemm vs shim.
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <vector>
#include <cmath>

static void check(const char * tag, mublasStatus_t st) {
    printf("%-28s status=%d\n", tag, (int)st);
}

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

    mublasHandle_t h; 
    check("mublasCreate", mublasCreate(&h));
    float alpha = 1.f, beta = 0.f;

    // baseline: mublasSgemm (column major, M N K)
    check("mublasSgemm", mublasSgemm(h, MUBLAS_OP_N, MUBLAS_OP_N, M, N, K,
                                     &alpha, dA, M, dB, K, &beta, dC, M));
    std::vector<float> hC2(M*N, 0.f);
    musaMemcpy(hC2.data(), dC, M*N*4, musaMemcpyDeviceToHost);
    printf("  Sgemm got[0..3]=%g %g %g %g (col-major ref would be %g %g %g %g)\n",
           hC2[0], hC2[1], hC2[2], hC2[3], ref[0], ref[4], ref[8], ref[12]);

    musaMemset(dC, 0, M*N*4);
    // direct GemmEx, MUSA signature
    check("mublasGemmEx(direct)", mublasGemmEx(h, MUBLAS_OP_N, MUBLAS_OP_N, M, N, K,
                                              &alpha, dA, MUSA_R_32F, K, dB, MUSA_R_32F, N,
                                              &beta, dC, MUSA_R_32F, N,
                                              MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT));
    musaMemcpy(hC2.data(), dC, M*N*4, musaMemcpyDeviceToHost);
    printf("  GemmEx got[0..3]=%g %g %g %g\n", hC2[0], hC2[1], hC2[2], hC2[3]);
    printf("  ref   [0..3]=%g %g %g %g\n", ref[0], ref[1], ref[2], ref[3]);
    return 0;
}
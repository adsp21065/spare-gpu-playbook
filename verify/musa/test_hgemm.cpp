// Probe fp16 GEMM paths on MUSA 4.3: mublasHgemm vs GemmEx, and stride-batched f32.
#include <musa_runtime.h>
#include <mublas.h>
#include <musa_fp16.h>
#include <cstdio>
#include <vector>
#include <cmath>

int main() {
    const int M = 64, N = 64, K = 64;
    std::vector<__half> hA(M*K), hB(K*N), hC(M*N);
    for (int i = 0; i < M*K; ++i) hA[i] = __float2half(float(i % 5) * 0.1f);
    for (int i = 0; i < K*N; ++i) hB[i] = __float2half(float(i % 3) * 0.2f);
    std::vector<float> ref(M*N, 0.f);
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j)
        for (int p = 0; p < K; ++p) ref[i*N+j] += __half2float(hA[i*K+p]) * __half2float(hB[p*N+j]);

    __half *dA, *dB, *dC;
    musaMalloc(&dA, M*K*2); musaMalloc(&dB, K*N*2); musaMalloc(&dC, M*N*2);
    musaMemcpy(dA, hA.data(), M*K*2, musaMemcpyHostToDevice);
    musaMemcpy(dB, hB.data(), K*N*2, musaMemcpyHostToDevice);
    musaMemset(dC, 0, M*N*2);
    mublasHandle_t h; mublasCreate(&h);
    __half alpha = __float2half(1.f), beta = __float2half(0.f);

    mublasStatus_t st = mublasHgemm(h, MUBLAS_OP_N, MUBLAS_OP_N, M, N, K,
                                    &alpha, dA, M, dB, K, &beta, dC, M);
    printf("mublasHgemm  status=%d\n", (int)st);
    std::vector<__half> hC2(M*N);
    musaMemcpy(hC2.data(), dC, M*N*2, musaMemcpyDeviceToHost);
    double err = 0;
    for (int i = 0; i < M*N; ++i) err = std::max(err, (double)std::fabs(__half2float(hC2[i]) - ref[i]));
    printf("  max err = %g (got[0..2]=%g %g %g ref=%g %g %g)\n", err,
           __half2float(hC2[0]), __half2float(hC2[1]), __half2float(hC2[2]),
           ref[0], ref[1], ref[2]);

    // strided batched f32
    float *dAf, *dBf, *dCf;
    musaMalloc(&dAf, 64*64*4*2); musaMalloc(&dBf, 64*64*4*2); musaMalloc(&dCf, 64*64*4*2);
    musaMemset(dAf, 0, 64*64*4*2); musaMemset(dBf, 0, 64*64*4*2); musaMemset(dCf, 0, 64*64*4*2);
    float af = 1.f, bf = 0.f;
    st = mublasGemmStridedBatchedEx(h, MUBLAS_OP_N, MUBLAS_OP_N, 64, 64, 64,
                                    &af, dAf, MUSA_R_32F, 64, 64*64,
                                    dBf, MUSA_R_32F, 64, 64*64,
                                    &bf, dCf, MUSA_R_32F, 64, 64*64, 2,
                                    MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT);
    printf("GemmStridedBatchedEx f32 status=%d\n", (int)st);
    return 0;
}
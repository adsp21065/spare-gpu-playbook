// Probe why mublasGemmEx returns MUBLAS_STATUS_INVALID_SIZE (4).
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <vector>

static void try_ex(int M, int N, int K, musaDataType_t dt, mublasComputeType_t ct,
                   const char * tag, mublasHandle_t h, float * dA, float * dB, float * dC) {
    float alpha = 1.f, beta = 0.f;
    mublasStatus_t st = mublasGemmEx(h, MUBLAS_OP_N, MUBLAS_OP_N, M, N, K,
                                     &alpha, dA, dt, K, dB, dt, N,
                                     &beta, dC, dt, N, ct, MUBLAS_GEMM_DEFAULT);
    printf("%-40s status=%d\n", tag, (int)st);
}

int main() {
    float *dA, *dB, *dC;
    musaMalloc(&dA, 64*64*4); musaMalloc(&dB, 64*64*4); musaMalloc(&dC, 64*64*4);
    musaMemset(dA, 0, 64*64*4); musaMemset(dB, 0, 64*64*4); musaMemset(dC, 0, 64*64*4);
    mublasHandle_t h; mublasCreate(&h);

    try_ex(4, 4, 8, MUSA_R_32F, MUBLAS_COMPUTE_32F, "4x4x8 f32 COMPUTE_32F", h, dA, dB, dC);
    try_ex(16, 16, 16, MUSA_R_32F, MUBLAS_COMPUTE_32F, "16x16x16 f32 COMPUTE_32F", h, dA, dB, dC);
    try_ex(64, 64, 64, MUSA_R_32F, MUBLAS_COMPUTE_32F, "64x64x64 f32 COMPUTE_32F", h, dA, dB, dC);
    try_ex(64, 64, 64, MUSA_R_32F, MUBLAS_COMPUTE_32F_FAST_TF32, "64^3 f32 FAST_TF32", h, dA, dB, dC);

    // 16F path
    __half2 *unused = nullptr; (void)unused;
    mublasStatus_t st = mublasGemmEx(h, MUBLAS_OP_N, MUBLAS_OP_N, 64, 64, 64,
                                     &(const float&)*(new float(1.f)),
                                     dA, MUSA_R_16F, 64, dB, MUSA_R_16F, 64,
                                     &(const float&)*(new float(0.f)),
                                     dC, MUSA_R_16F, 64, MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT);
    printf("%-40s status=%d\n", "64^3 f16 COMPUTE_32F", (int)st);
    st = mublasGemmEx(h, MUBLAS_OP_N, MUBLAS_OP_N, 64, 64, 64,
                      &(const float&)*(new float(1.f)),
                      dA, MUSA_R_16F, 64, dB, MUSA_R_16F, 64,
                      &(const float&)*(new float(0.f)),
                      dC, MUSA_R_16F, 64, MUBLAS_COMPUTE_16F, MUBLAS_GEMM_DEFAULT);
    printf("%-40s status=%d\n", "64^3 f16 COMPUTE_16F", (int)st);

    // pointer mode / math mode query
    mublasMath_t mm; mublasGetMathMode(h, &mm);
    printf("math mode = %d\n", (int)mm);
    return 0;
}
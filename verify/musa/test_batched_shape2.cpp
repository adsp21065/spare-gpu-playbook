// Test the second failing shape: m=80,n=8208,k=8208,batch=16 f32 strided batched GEMM.
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdlib>

static float frand() { return (float)(rand() % 1000) / 1000.0f - 0.5f; }

static void run(int m, int n, int k, int batch, mublasGemmAlgo_t algo) {
    size_t szA = (size_t)m * k * batch;   // A is k x m column-major with OP_T -> m x k
    size_t szB = (size_t)k * n * batch;
    size_t szC = (size_t)m * n * batch;
    std::vector<float> hA(szA), hB(szB), hC(szC);
    for (auto & x : hA) x = frand();
    for (auto & x : hB) x = frand();
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    musaMalloc(&dA, szA * 4); musaMalloc(&dB, szB * 4); musaMalloc(&dC, szC * 4);
    musaMemcpy(dA, hA.data(), szA * 4, musaMemcpyHostToDevice);
    musaMemcpy(dB, hB.data(), szB * 4, musaMemcpyHostToDevice);
    mublasHandle_t h; mublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    mublasStatus_t st = mublasGemmStridedBatchedEx(
        h, MUBLAS_OP_T, MUBLAS_OP_N, m, n, k,
        &alpha, dA, MUSA_R_32F, k, (long long)k * m,
        dB, MUSA_R_32F, k, (long long)k * n,
        &beta, dC, MUSA_R_32F, m, (long long)m * n, batch,
        MUBLAS_COMPUTE_32F, algo);
    musaError_t e = musaDeviceSynchronize();
    musaMemcpy(hC.data(), dC, szC * 4, musaMemcpyDeviceToHost);
    // reference for batch 0, element (0,0) = sum_j hA[b][j*...]  -- with OP_T: C(m,n)=sum_k A(k,m)*B(k,n)
    // A stored column-major with lda=m: A(k,m) = hA[m + k*m] = hA[k*m + m_idx]
    // B stored col-major ldb=k: B(k,n) = hB[k + n*k]
    int nan = 0;
    for (size_t i = 0; i < hC.size(); i++) if (std::isnan(hC[i])) nan++;
    double err = 0; int checked = 0;
    for (int b = 0; b < batch; b++) {
        for (int j = 0; j < std::min(n, 200); j += 37) {
            for (int i = 0; i < std::min(m, 80); i += 13) {
                double ref = 0;
                for (int t = 0; t < k; t++)
                    ref += (double)hA[b * (size_t)m * k + i * k + t] *
                           (double)hB[b * (size_t)k * n + j * k + t];
                double got = hC[b * (size_t)m * n + j * m + i];
                err = std::max(err, std::fabs(got - ref));
                checked++;
            }
        }
    }
    printf("m=%d n=%d k=%d batch=%d algo=%d C=%.1fMB status=%d sync=%d nan=%d maxerr=%.4g (checked %d)\n",
           m, n, k, batch, (int)algo, szC * 4 / 1e6, (int)st, (int)e, nan, err, checked);
    musaFree(dA); musaFree(dB); musaFree(dC); mublasDestroy(h);
}

int main() {
    for (int b : {1,2,3,4,5,6,7,8,10,12,14,16}) run(80, 8208, 8208, b, MUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
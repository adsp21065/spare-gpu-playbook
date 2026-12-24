// muBLAS SGEMM peak check
#include <musa_runtime.h>
#include <mublas.h>
#include <cstdio>
#include <vector>
#include <chrono>

#define CK(x) do{ musaError_t e=(x); if(e!=musaSuccess){printf("E %s %d %s\n",#x,__LINE__,musaGetErrorString(e));return 1;} }while(0)

int main() {
    CK(musaSetDevice(0));
    mublasHandle_t h; mublasCreate(&h);
    const int M = 4096;
    std::vector<float> A(M*M, 1.0f), B(M*M, 0.5f), C(M*M, 0.f);
    float *dA,*dB,*dC;
    CK(musaMalloc((void**)&dA,(size_t)M*M*4)); CK(musaMalloc((void**)&dB,(size_t)M*M*4)); CK(musaMalloc((void**)&dC,(size_t)M*M*4));
    CK(musaMemcpy(dA,A.data(),(size_t)M*M*4,musaMemcpyHostToDevice));
    CK(musaMemcpy(dB,B.data(),(size_t)M*M*4,musaMemcpyHostToDevice));
    float alpha=1.f, beta=0.f;
    mublasSgemm(h, MUBLAS_OP_N, MUBLAS_OP_N, M, M, M, &alpha, dA, M, dB, M, &beta, dC, M);
    CK(musaDeviceSynchronize());
    auto t0=std::chrono::high_resolution_clock::now();
    int it=5;
    for(int i=0;i<it;i++) mublasSgemm(h, MUBLAS_OP_N, MUBLAS_OP_N, M, M, M, &alpha, dA, M, dB, M, &beta, dC, M);
    CK(musaDeviceSynchronize());
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    double gf=it*2.0*M*M*M/(ms*1e6);
    printf("mublas sgemm %dx%d x%d: %.1f ms total, %.1f GFLOP/s (%.2f TFLOPS)\n",M,M,it,ms,gf,gf/1000);
    CK(musaMemcpy(C.data(),dC,(size_t)M*M*4,musaMemcpyDeviceToHost));
    printf("sample C[0]=%.1f (expect 2048)\n", C[0]);
    return 0;
}
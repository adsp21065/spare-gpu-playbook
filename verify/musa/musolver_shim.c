#include <musolverDn.h>
#include <stdio.h>

extern "C" {

musolverStatus_t MUSOLVERAPI musolverSgetrf(musolverDnHandle_t handle, const int m, const int n, float* A, const int lda, float* buffer, int* ipiv, int* info)
{
    return musolverDnSgetrf(handle, m, n, A, lda, buffer, ipiv, info);
}

musolverStatus_t MUSOLVERAPI musolverSgetrf_bufferSize(musolverDnHandle_t handle, const int m, const int n, float* A, const int lda, int* buffersize)
{
    return musolverDnSgetrf_bufferSize(handle, m, n, A, lda, buffersize);
}

musolverStatus_t MUSOLVERAPI musolverSgetrs(musolverDnHandle_t handle, const mublasOperation_t trans, const int n, const int nrhs, float* A, const int lda, const int* ipiv, float* B, const int ldb, int* devInfo)
{
    return musolverDnSgetrs(handle, trans, n, nrhs, A, lda, ipiv, B, ldb, devInfo);
}

musolverStatus_t MUSOLVERAPI musolverSpotrfBatched(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, float* const A[], const int lda, int* info, const int batch_count)
{
    return musolverDnSpotrfBatched(handle, uplo, n, A, lda, info, batch_count);
}

musolverStatus_t MUSOLVERAPI musolverSpotrs(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, const int nrhs, float* A, const int lda, float* B, const int ldb, int* devInfo)
{
    return musolverDnSpotrs(handle, uplo, n, nrhs, A, lda, B, ldb, devInfo);
}

musolverStatus_t MUSOLVERAPI musolverDgetrf(musolverDnHandle_t handle, const int m, const int n, double* A, const int lda, double* buffer, int* ipiv, int* info)
{
    return musolverDnDgetrf(handle, m, n, A, lda, buffer, ipiv, info);
}

musolverStatus_t MUSOLVERAPI musolverDgetrf_bufferSize(musolverDnHandle_t handle, const int m, const int n, double* A, const int lda, int* buffersize)
{
    return musolverDnDgetrf_bufferSize(handle, m, n, A, lda, buffersize);
}

musolverStatus_t MUSOLVERAPI musolverDgetrs(musolverDnHandle_t handle, const mublasOperation_t trans, const int n, const int nrhs, double* A, const int lda, const int* ipiv, double* B, const int ldb, int* devInfo)
{
    return musolverDnDgetrs(handle, trans, n, nrhs, A, lda, ipiv, B, ldb, devInfo);
}

musolverStatus_t MUSOLVERAPI musolverDpotrfBatched(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, double* const A[], const int lda, int* info, const int batch_count)
{
    return musolverDnDpotrfBatched(handle, uplo, n, A, lda, info, batch_count);
}

musolverStatus_t MUSOLVERAPI musolverDpotrs(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, const int nrhs, double* A, const int lda, double* B, const int ldb, int* devInfo)
{
    return musolverDnDpotrs(handle, uplo, n, nrhs, A, lda, B, ldb, devInfo);
}

musolverStatus_t MUSOLVERAPI musolverCgetrf(musolverDnHandle_t handle, const int m, const int n, muComplex* A, const int lda, muComplex* buffer, int* ipiv, int* info)
{
    return musolverDnCgetrf(handle, m, n, A, lda, buffer, ipiv, info);
}

musolverStatus_t MUSOLVERAPI musolverCgetrf_bufferSize(musolverDnHandle_t handle, const int m, const int n, muComplex* A, const int lda, int* buffersize)
{
    return musolverDnCgetrf_bufferSize(handle, m, n, A, lda, buffersize);
}

musolverStatus_t MUSOLVERAPI musolverCgetrs(musolverDnHandle_t handle, const mublasOperation_t trans, const int n, const int nrhs, muComplex* A, const int lda, const int* ipiv, muComplex* B, const int ldb, int* devInfo)
{
    return musolverDnCgetrs(handle, trans, n, nrhs, A, lda, ipiv, B, ldb, devInfo);
}

musolverStatus_t MUSOLVERAPI musolverCpotrfBatched(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, muComplex* const A[], const int lda, int* info, const int batch_count)
{
    return musolverDnCpotrfBatched(handle, uplo, n, A, lda, info, batch_count);
}

musolverStatus_t MUSOLVERAPI musolverCpotrs(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, const int nrhs, muComplex* A, const int lda, muComplex* B, const int ldb, int* devInfo)
{
    return musolverDnCpotrs(handle, uplo, n, nrhs, A, lda, B, ldb, devInfo);
}

musolverStatus_t MUSOLVERAPI musolverZgetrf(musolverDnHandle_t handle, const int m, const int n, muDoubleComplex* A, const int lda, muDoubleComplex* buffer, int* ipiv, int* info)
{
    return musolverDnZgetrf(handle, m, n, A, lda, buffer, ipiv, info);
}

musolverStatus_t MUSOLVERAPI musolverZgetrf_bufferSize(musolverDnHandle_t handle, const int m, const int n, muDoubleComplex* A, const int lda, int* buffersize)
{
    return musolverDnZgetrf_bufferSize(handle, m, n, A, lda, buffersize);
}

musolverStatus_t MUSOLVERAPI musolverZgetrs(musolverDnHandle_t handle, const mublasOperation_t trans, const int n, const int nrhs, muDoubleComplex* A, const int lda, const int* ipiv, muDoubleComplex* B, const int ldb, int* devInfo)
{
    return musolverDnZgetrs(handle, trans, n, nrhs, A, lda, ipiv, B, ldb, devInfo);
}

musolverStatus_t MUSOLVERAPI musolverZpotrfBatched(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, muDoubleComplex* const A[], const int lda, int* info, const int batch_count)
{
    return musolverDnZpotrfBatched(handle, uplo, n, A, lda, info, batch_count);
}

musolverStatus_t MUSOLVERAPI musolverZpotrs(musolverDnHandle_t handle, const mublasFillMode_t uplo, const int n, const int nrhs, muDoubleComplex* A, const int lda, muDoubleComplex* B, const int ldb, int* devInfo)
{
    return musolverDnZpotrs(handle, uplo, n, nrhs, A, lda, B, ldb, devInfo);
}

}

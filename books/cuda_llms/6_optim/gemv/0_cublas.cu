#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, status); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

int main() {
    int M = 16384;
    int N = 8192;

    float *hA = (float*)malloc(M * N * sizeof(float));
    float *hx = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < M * N; ++i) {
        hA[i] = static_cast<float>(i);
    }
    for (int i = 0; i < N; ++i) {
        hx[i] = static_cast<float>(i);
    }

    float *A, *x, *y;
    cudaMalloc(&A, M * N * sizeof(float));
    cudaMalloc(&x, N * sizeof(float));
    cudaMalloc(&y, M * sizeof(float));
    cudaMemcpy(A, hA, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(x, hx, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(y, 0, M * sizeof(float));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // cuBLAS is column-major: our row-major (M x N) A is a column-major (N x M) matrix,
    // so y = A * x becomes a transposed gemv with lda = N
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_T, N, M, &alpha, A, N, x, 1, &beta, y, 1));
    cudaDeviceSynchronize();

    CUBLAS_CHECK(cublasDestroy(handle));

    free(hA);
    free(hx);
    cudaFree(A);
    cudaFree(x);
    cudaFree(y);
    
    return 0;
}

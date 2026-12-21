#include <cuda_runtime.h>
#include <cstdlib>

__global__ void gemv(float* A, float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < N; ++col) {
            sum += A[row * N + col] * x[col];
        }
        y[row] = sum;
    }
}

int main() {
    int M = 16384;
    int N = 8192;
    int threadsPerBlock = 128;
    int blocksPerGrid = (M + threadsPerBlock - 1) / threadsPerBlock;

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

    gemv<<<blocksPerGrid, threadsPerBlock>>>(A, x, y, M, N);
    cudaDeviceSynchronize();

    free(hA);
    free(hx);
    cudaFree(A);
    cudaFree(x);
    cudaFree(y);
    
    return 0;
}

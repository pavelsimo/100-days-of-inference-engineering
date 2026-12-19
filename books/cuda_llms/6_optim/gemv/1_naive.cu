#include <cuda_runtime.h>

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
    int M = 1024;
    int N = 1024;
    int threadsPerBlock = 256;
    int blocksPerGrid = (M + threadsPerBlock - 1) / threadsPerBlock;

    float *A, *x, *y;
    cudaMalloc(&A, M * N * sizeof(float));
    cudaMalloc(&x, N * sizeof(float));
    cudaMalloc(&y, M * sizeof(float));
    cudaMemset(y, 0, M * sizeof(float));

    for (int i = 0; i < M * N; ++i) {
        A[i] = static_cast<float>(i);
    }
    for (int i = 0; i < N; ++i) {
        x[i] = static_cast<float>(i);
    }

    gemv<<<blocksPerGrid, threadsPerBlock>>>(A, x, y, M, N);
    cudaDeviceSynchronize();

    cudaFree(A);
    cudaFree(x);
    cudaFree(y);
    
    return 0;
}
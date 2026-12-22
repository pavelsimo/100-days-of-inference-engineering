#include <cuda_runtime.h>
#include <cassert>
#include <cstdlib>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void gemv(float* A, float* x, float* y, int M, int N) {
    assert(blockDim.x == warpSize);

    int row = blockIdx.x;
    if (row >= M) {
        return;
    }
    
    int tid = threadIdx.x;
    float partial_sum = 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        partial_sum += A[row * N + col] * x[col];
    }

    float sum = warp_reduce_sum(partial_sum);
    if (tid == 0) {
        y[row] = sum;
    }
}

int main() {
    int M = 16384;
    int N = 8192;

    float *hA = (float*)malloc(M * N * sizeof(float));
    float *hx = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < M * N; ++i) {
        hA[i] = (float)i;
    }
    for (int i = 0; i < N; ++i) {
        hx[i] = (float)i;
    }

    float *A, *x, *y;
    cudaMalloc(&A, M * N * sizeof(float));
    cudaMalloc(&x, N * sizeof(float));
    cudaMalloc(&y, M * sizeof(float));
    cudaMemcpy(A, hA, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(x, hx, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(y, 0, M * sizeof(float));

    gemv<<<M, 32>>>(A, x, y, M, N);
    cudaDeviceSynchronize();

    free(hA);
    free(hx);
    cudaFree(A);
    cudaFree(x);
    cudaFree(y);
    
    return 0;
}
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float warp_sums[32];
    const int lane      = threadIdx.x % warpSize;
    const int warp_id   = threadIdx.x / warpSize;
    const int num_warps = blockDim.x / warpSize;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void gemv(float* __restrict__ A, float* __restrict__ x, float* __restrict__ y, int M, int N) {
    int row = blockIdx.x;
    if (row >= M) {
        return;
    }
    
    int tid = threadIdx.x;
    const int n4 = N / 4;
    float4* A4 = reinterpret_cast<float4*>(A + row * N);
    float4* x4 = reinterpret_cast<float4*>(x);

    float partial_sum = 0.0f;
    for (int col = tid; col < n4; col += blockDim.x) {
        float4 a = A4[col];
        float4 b = x4[col];
        partial_sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }

    float sum = block_reduce_sum(partial_sum);
    if (tid == 0) {
        y[row] = sum;
    }
}

int main() {
    int M = 16384;
    int N = 8192;
    int threadsPerBlock = 64;

    float *hA = (float*)malloc(M * N * sizeof(float));
    float *hx = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < M * N; ++i) {
        hA[i] = (float)i;
    }
    for (int i = 0; i < N; ++i) {
        hx[i] = (float)i;
    }

    float *A, *x, *y;
    CUDA_CHECK(cudaMalloc(&A, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y, M * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(A, hA, M * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x, hx, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(y, 0, M * sizeof(float)));

    gemv<<<M, threadsPerBlock>>>(A, x, y, M, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    free(hA);
    free(hx);
    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    
    return 0;
}
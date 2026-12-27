#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float warp_maxes[32];
    const int lane      = threadIdx.x % warpSize;
    const int warp_id   = threadIdx.x / warpSize;
    const int num_warps = blockDim.x / warpSize;

    val = warp_reduce_max(val);
    if (lane == 0) {
        warp_maxes[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps) ? warp_maxes[lane] : -INFINITY;
        val = warp_reduce_max(val);
        if (lane == 0) {
            warp_maxes[0] = val;
        }
    }
    __syncthreads();
    return warp_maxes[0];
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
        if (lane == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

__global__ void softmax(float* logits, float* probs, int M, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) {
        return;
    }

    const int N4 = N / 4;
    float thread_max = -INFINITY;
    float thread_sum = 0.0f;
    float4 *logits_vec = reinterpret_cast<float4*>(logits + row * N);
    float4 *probs_vec = reinterpret_cast<float4*>(probs + row * N);
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 val = logits_vec[i];
        float vec_max = fmaxf(fmaxf(val.x, val.y), fmaxf(val.z, val.w));
        if (vec_max > thread_max) {
            thread_sum *= expf(thread_max - vec_max);
            thread_max = vec_max;
        }
        thread_sum += expf(val.x - thread_max);
        thread_sum += expf(val.y - thread_max);
        thread_sum += expf(val.z - thread_max);
        thread_sum += expf(val.w - thread_max);
    }

    float row_max = block_reduce_max(thread_max);
    float row_sum = block_reduce_sum(thread_sum * expf(thread_max - row_max));
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 val = logits_vec[i];
        float4 res;
        res.x = expf(val.x - row_max) / row_sum;
        res.y = expf(val.y - row_max) / row_sum;
        res.z = expf(val.z - row_max) / row_sum;
        res.w = expf(val.w - row_max) / row_sum;
        probs_vec[i] = res;
    }
}

int main() {
    int M = 16384;
    int N = 8192;
    int threadsPerBlock = 1024;
    int blocksPerGrid = M;

    float *h_logits = (float*)malloc(M * N * sizeof(float));
    for (int i = 0; i < M * N; ++i) {
        h_logits[i] = static_cast<float>(i % 10);
    }

    float *logits, *probs;
    cudaMalloc(&logits, M * N * sizeof(float));
    cudaMalloc(&probs, M * N * sizeof(float));
    cudaMemcpy(logits, h_logits, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(probs, 0, M * N * sizeof(float));

    softmax<<<blocksPerGrid, threadsPerBlock>>>(logits, probs, M, N);
    cudaDeviceSynchronize();

    free(h_logits);
    cudaFree(logits);
    cudaFree(probs);

    return 0;
}

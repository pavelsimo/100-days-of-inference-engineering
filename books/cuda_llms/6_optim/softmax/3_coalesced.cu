#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

__global__ void softmax(float* logits, float* probs, int M, int N) {
    __shared__ float smem[1024];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) {
        return;
    }

    float *logits_row = logits + row * N;
    float *probs_row = probs + row * N;
    float thread_max = -INFINITY;
    float thread_sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float val = logits_row[i];
        if (val > thread_max) {
            thread_sum = thread_sum * expf(thread_max - val);
            thread_max = val;
        }
        thread_sum += expf(val - thread_max);
    }

    smem[tid] = thread_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }

    float row_max = smem[0];
    __syncthreads();

    smem[tid] = thread_sum * expf(thread_max - row_max);
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }

    float row_sum = smem[0];
    __syncthreads();
    for (int i = tid; i < N; i += blockDim.x) {
        probs_row[i] = expf(logits_row[i] - row_max) / row_sum;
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

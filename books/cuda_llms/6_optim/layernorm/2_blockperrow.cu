#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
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

__global__ void row_mean(
    float* __restrict__ output_mean,
    const float* __restrict__ input,
    int N, int C
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row < N) {
        const float* input_row = input + row * C;

        float sum = 0.0f;
        for (int col = tid; col < C; col += blockDim.x) {
            sum += input_row[col];
        }

        sum = block_reduce_sum(sum);
        if (tid == 0) {
            output_mean[row] = sum / C;
        }
    }
}

__global__ void row_rstd(
    float* __restrict__ output_rstd,
    const float* __restrict__ output_mean,
    const float* __restrict__ input,
    int N, int C
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float eps = 1e-5f;

    if (row < N) {
        const float* input_row = input + row * C;
        float mean = output_mean[row];

        float sq_sum = 0.0f;
        for (int col = tid; col < C; col += blockDim.x) {
            float diff = input_row[col] - mean;
            sq_sum += diff * diff;
        }

        sq_sum = block_reduce_sum(sq_sum);
        if (tid == 0) {
            float var = sq_sum / C;
            output_rstd[row] = 1.0f / sqrtf(var + eps);
        }
    }
}

__global__ void layernorm(
    float* __restrict__ output,
    const float* __restrict__ output_mean,
    const float* __restrict__ output_rstd,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int N, int C
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < C) {
        float norm = (input[row * C + col] - output_mean[row]) * output_rstd[row];
        output[row * C + col] = norm * weight[col] + bias[col];
    }
}

int main() {
    int N = 16384;
    int C = 8192;
    int threadsPerBlock = 256;
    int blocksPerGrid = N;

    dim3 threads(16, 16);
    dim3 grid((C + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    float *h_input = (float*)malloc(N * C * sizeof(float));
    float *h_weight = (float*)malloc(C * sizeof(float));
    float *h_bias = (float*)malloc(C * sizeof(float));
    for (int i = 0; i < N * C; ++i) {
        h_input[i] = static_cast<float>(i % 10);
    }
    for (int i = 0; i < C; ++i) {
        h_weight[i] = 1.0f;
        h_bias[i] = 0.0f;
    }

    float *input, *weight, *bias, *output, *output_mean, *output_rstd;
    CUDA_CHECK(cudaMalloc(&input, N * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&weight, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&bias, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&output, N * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&output_mean, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&output_rstd, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(input, h_input, N * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(weight, h_weight, C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(bias, h_bias, C * sizeof(float), cudaMemcpyHostToDevice));

    row_mean<<<blocksPerGrid, threadsPerBlock>>>(output_mean, input, N, C);
    row_rstd<<<blocksPerGrid, threadsPerBlock>>>(output_rstd, output_mean, input, N, C);
    layernorm<<<grid, threads>>>(output, output_mean, output_rstd, input, weight, bias, N, C);
    CUDA_CHECK(cudaDeviceSynchronize());

    free(h_input);
    free(h_weight);
    free(h_bias);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(weight));
    CUDA_CHECK(cudaFree(bias));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(output_mean));
    CUDA_CHECK(cudaFree(output_rstd));

    return 0;
}

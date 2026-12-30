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

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void layernorm(
    float* __restrict__ output,
    float* __restrict__ output_mean,
    float* __restrict__ output_rstd,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int N, int C
) {
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int num_warps = blockDim.x / WARP_SIZE;
    
    int row = blockIdx.x * num_warps + warp_id;
    float eps = 1e-5f;
    if (row < N) {
        const float* input_row = input + row * C;
        float* output_row = output + row * C;

        // mean calculation
        float sum = 0.0f;
        for (int col = lane_id; col < C; col += WARP_SIZE) {
            sum += input_row[col];
        }
        sum = warp_reduce_sum(sum);
        float mean = __shfl_sync(0xffffffff, sum, 0) / C;

        // variance calculation
        float sq_sum = 0.0f;
        for (int col = lane_id; col < C; col += WARP_SIZE) {
            float diff = input_row[col] - mean;
            sq_sum += diff * diff;
        }
        sq_sum = warp_reduce_sum(sq_sum);
        float var = __shfl_sync(0xffffffff, sq_sum, 0) / C;

        // normalization
        float rstd = rsqrtf(var + eps);
        for (int col = lane_id; col < C; col += WARP_SIZE) {
            float norm = (input_row[col] - mean) * rstd;
            output_row[col] = norm * weight[col] + bias[col];
        }

        if (lane_id == 0) {
            output_mean[row] = mean;
            output_rstd[row] = rstd;
        }
    }
}

int main() {
    int N = 16384;
    int C = 8192;
    int warps_per_block = 4;
    dim3 block_size(warps_per_block * WARP_SIZE);
    dim3 grid_size((N + warps_per_block - 1) / warps_per_block);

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

    layernorm<<<grid_size, block_size>>>(output, output_mean, output_rstd, input, weight, bias, N, C);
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

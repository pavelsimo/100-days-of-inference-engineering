#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

__global__ void topk(
    const float* __restrict__ scores,
    float* __restrict__ values,
    int* __restrict__ indices,
    bool* __restrict__ selected,
    int N, int K
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    
    for (int k = 0; k < K; ++k) {
        float max_val = -INFINITY;
        int max_idx = -1;

        for (int i = 0; i < N; ++i) {
            if (!selected[i] && scores[i] > max_val) {
                max_val = scores[i];
                max_idx = i;
            }
        }

        if (max_idx >= 0) {
            selected[max_idx] = true;
            values[k] = max_val;
            indices[k] = max_idx;
        }
    }
}

int main() {
    int N = 8192;
    int K = 8;

    float *h_scores = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) {
        h_scores[i] = static_cast<float>(i);
    }

    float *scores, *values;
    int *indices;
    bool *selected;
    cudaMalloc(&scores, N * sizeof(float));
    cudaMalloc(&values, K * sizeof(float));
    cudaMalloc(&indices, K * sizeof(int));
    cudaMalloc(&selected, N * sizeof(bool));
    cudaMemcpy(scores, h_scores, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(values, 0, K * sizeof(float));
    cudaMemset(indices, -1, K * sizeof(int));
    cudaMemset(selected, 0, N * sizeof(bool));

    topk<<<1, 1>>>(scores, values, indices, selected, N, K);
    cudaDeviceSynchronize();

    free(h_scores);
    cudaFree(scores);
    cudaFree(values);
    cudaFree(indices);
    cudaFree(selected);

    return 0;
}

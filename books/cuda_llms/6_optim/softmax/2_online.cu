#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

__global__ void softmax(float* logits, float* probs, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M) {
        float max_val = -INFINITY;
        float sum = 0.0f;
        for (int col = 0; col < N; ++col) {
            int i = row * N + col;
            float val = logits[i];
            if (val > max_val) {
                sum = sum * expf(max_val - val);
                max_val = val;
            }
            sum += expf(val - max_val);
        }

        for (int col = 0; col < N; ++col) {
            int i = row * N + col;
            probs[i] = expf(logits[i] - max_val) / sum;
        }
    }
}

int main() {
    int M = 16384;
    int N = 8192;
    int threadsPerBlock = 128;
    int blocksPerGrid = (M + threadsPerBlock - 1) / threadsPerBlock;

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

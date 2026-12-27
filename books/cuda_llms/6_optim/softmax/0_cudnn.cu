#include <cudnn.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDNN_CHECK(call) \
    do { \
        cudnnStatus_t status = call; \
        if (status != CUDNN_STATUS_SUCCESS) { \
            fprintf(stderr, "cuDNN error at %s:%d: %s\n", __FILE__, __LINE__, cudnnGetErrorString(status)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

int main() {
    int M = 16384;
    int N = 8192;

    float *h_logits = (float*)malloc(M * N * sizeof(float));
    for (int i = 0; i < M * N; ++i) {
        h_logits[i] = static_cast<float>(i % 10);
    }

    float *logits, *probs;
    cudaMalloc(&logits, M * N * sizeof(float));
    cudaMalloc(&probs, M * N * sizeof(float));
    cudaMemcpy(logits, h_logits, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(probs, 0, M * N * sizeof(float));

    cudnnHandle_t handle;
    CUDNN_CHECK(cudnnCreate(&handle));

    cudnnTensorDescriptor_t desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, M, N, 1, 1));
    
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnSoftmaxForward(handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_INSTANCE,
                                    &alpha, desc, logits, &beta, desc, probs));
    cudaDeviceSynchronize();

    CUDNN_CHECK(cudnnDestroyTensorDescriptor(desc));
    CUDNN_CHECK(cudnnDestroy(handle));

    free(h_logits);
    cudaFree(logits);
    cudaFree(probs);

    return 0;
}

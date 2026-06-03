#include <stdio.h>
#include <cuda_runtime.h>
#include <unistd.h>

// Kernel function to perform floating-point operations
__global__ void testMaxFlopsKernel1(float *pData, long int nRepeats, int nElements, float v1, float v2) {
    // 获取 SM ID
    uint sm_id;

    asm("mov.u32 %0, %smid;" : "=r"(sm_id) );

    // 打印线程索引和 SM ID
    printf("testMaxFlopsKernel1 Thread (%d, %d, %d) in block (%d, %d, %d) is on SM %d\n",
           threadIdx.x, threadIdx.y, threadIdx.z,
           blockIdx.x, blockIdx.y, blockIdx.z,
           sm_id);

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // printf("%d\n", tid);

    float s = pData[tid * nElements], s2 = 10.0f - s, s3 = 9.0f - s, s4 = 9.0f - s2;

    for (int i = 0; i < nRepeats; i++) {
        s = v1 - s * v2;
        s2 = v1 - s * v2;
        s3 = v1 - s2 * v2;
        s4 = v1 - s3 * v2;

        s = (s > 4096.0f) ? 0.0f : s;
    }

    for (int i = 0; i < nElements; i++) {
        pData[tid * nElements + i] = ((s + s2) + (s3 + s4));
    }
    pData[tid] = ((s + s2) + (s3 + s4));
}

int main(int argc, char **argv) {
    int nElements = 1000;
    int threadXNum = 1000;
    int blockXNum = 1;
    int n = threadXNum * blockXNum * nElements;         // Number of elements
    long int nRepeats = 100000000;  // Number of repetitions in the kernel
    float v1 = 3.14f, v2 = 1.59f; // Values for computation

    size_t size = n * sizeof(float);
    float *h_pData = (float *)malloc(size); // Host data
    float *d_pData; // Device data

    // Initialize host data
    for (int i = 0; i < n; i++) {
        h_pData[i] = static_cast<float>(i);
    }
    
    // Allocate device memory
    cudaError_t err = cudaMalloc((void **)&d_pData, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory - %s\n", cudaGetErrorString(err));
        return EXIT_FAILURE;
    }
    
    // Copy data from host to device
    err = cudaMemcpy(d_pData, h_pData, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy data from host to device - %s\n", cudaGetErrorString(err));
        cudaFree(d_pData);
        return EXIT_FAILURE;
    }
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Launch kernel with appropriate block and grid sizes
    dim3 blockSize(threadXNum, 1, 1); // Number of threads per block
    dim3 gridSize(blockXNum, 1, 1); // Number of blocks
    
    // Record the start event
    cudaEventRecord(start, 0);

    testMaxFlopsKernel1<<<gridSize, blockSize>>>(d_pData, nRepeats, nElements, v1, v2);

    cudaEventRecord(stop, 0);
    
    // Wait for the stop event to complete
    cudaEventSynchronize(stop);

    // Calculate elapsed time
    float elapsedTime;
    cudaEventElapsedTime(&elapsedTime, start, stop);
    
    // Destroy CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Check for kernel launch errors
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch kernel - %s\n", cudaGetErrorString(err));
        cudaFree(d_pData);
        return EXIT_FAILURE;
    }

    // Copy results back from device to host
    err = cudaMemcpy(h_pData, d_pData, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy data from device to host - %s\n", cudaGetErrorString(err));
        cudaFree(d_pData);
        return EXIT_FAILURE;
    }

    // Print some of the results
    for (int i = 0; i < 1; i++) {
        printf("h_pData[%d] = %f\n", i, h_pData[i]);
    }

    // Free device memory
    cudaFree(d_pData);

    // Free host memory
    free(h_pData);

    printf("Elapsed time: %f ms\n", elapsedTime);

    return 0;
}
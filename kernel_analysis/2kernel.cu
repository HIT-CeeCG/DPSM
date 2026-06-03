#include <stdio.h>
#include <cuda_runtime.h>
#include <unistd.h>
#include <chrono>
#include <thread>

__global__ void kernelX(cudaDeviceProp prop){
    uint sm_id;

    asm("mov.u32 %0, %smid;" : "=r"(sm_id) );

    long long start_clock = clock64();
    // 10ms
    long long target_cycles = sm_id * 1000 * 1000 * 18*2;

    while (clock64() - start_clock < target_cycles) {
        __asm volatile("mov.u32 %0, %0;" : "+r"(sm_id));
    }

    if(threadIdx.x == 0){
        long long elapsed_cycles = clock64() - start_clock;
        // ms
        double time = elapsed_cycles/prop.clockRate;
        printf("XBlock %d is running on SM %u, execution time: %f ms, elapsed_cycles %lld\n",
            blockIdx.x, sm_id, time, elapsed_cycles);
    }

    
}

__global__ void kernelY(cudaDeviceProp prop){
    uint sm_id;

    asm("mov.u32 %0, %smid;" : "=r"(sm_id) );

    long long start_clock = clock64();
    // 10ms
    long long target_cycles = sm_id * 1000 * 1000 * 18 *2;

    while (clock64() - start_clock < target_cycles) {
        __asm volatile("mov.u32 %0, %0;" : "+r"(sm_id));
    }

    if(threadIdx.x == 0){
        long long elapsed_cycles = clock64() - start_clock;
        // ms
        float time = (float)elapsed_cycles/prop.clockRate;
        printf("YBlock %d is running on SM %u, execution time: %f ms\n",
            blockIdx.x, sm_id, time);
    }

    
}

int main(int argc, char **argv){

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);  // 获取设备 0 的属性

    // 输出 GPU 时钟频率（以 kHz 为单位）
    printf("GPU Clock Rate: %.2f GHz\n", prop.clockRate * 1e-6f);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaStream_t streamX, streamY;
    cudaStreamCreate(&streamX);
    cudaStreamCreate(&streamY);

    dim3 xblock(32, 1, 1);
    dim3 xgrid(84,1,1);

    dim3 yblock(32, 1, 1);
    dim3 ygrid(3,1,1);

    cudaEventRecord(start);
    kernelX<<<xgrid, xblock,0,streamX>>>(prop);

    // 等待 10 毫秒
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    kernelY<<<ygrid, yblock, 0, streamY>>>(prop);
    cudaEventRecord(stop);

    cudaDeviceSynchronize();

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
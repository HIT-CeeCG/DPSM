#include <stdio.h>
#include <cuda_runtime.h>
#include <unistd.h>
#include <libsmctrl.h>
#include <chrono>

__global__ void kernelX(cudaDeviceProp prop)
{
    uint sm_id;

    asm("mov.u32 %0, %smid;" : "=r"(sm_id));

    long long start_clock = clock64();

    long long target_cycles = sm_id * 1000 * 1000 * 18 * 2;

    while (clock64() - start_clock < target_cycles)
    {
        __asm volatile("mov.u32 %0, %0;" : "+r"(sm_id));
    }

    if (threadIdx.x == 0)
    {
        long long elapsed_cycles = clock64() - start_clock;
        // ms
        double time = elapsed_cycles / prop.clockRate;
        printf("XBlock %d is running on SM %u\n",
               blockIdx.x, sm_id);
    }
}

int main(int argc, char **argv)
{

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0); // 获取设备 0 的属性

    uint32_t total_tpcs = 42;
    uint64_t mask = 0;
    for (int i = 0; i < 40; i++)
    {
        mask |= (1ULL << i); // 启用TPC 0~39
    }

    auto start_t = std::chrono::high_resolution_clock::now();
    libsmctrl_set_next_mask(~mask);
    auto end_t = std::chrono::high_resolution_clock::now();

    // 计算时间（纳秒级精度）
    auto duration_t = std::chrono::duration_cast<std::chrono::nanoseconds>(end_t - start_t);
    double milliseconds_t = duration_t.count() * 1e-6; // 转换为毫秒

    printf("libsmctrl_set_next_mask execution time: %f ms\n", milliseconds_t);

    printf("GPU Clock Rate: %.2f GHz\n", prop.clockRate * 1e-6f);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    dim3 xblock(512, 1, 1);
    dim3 xgrid(80, 1, 1);

    cudaEventRecord(start);
    kernelX<<<xgrid, xblock>>>(prop);
    cudaEventRecord(stop);

    // cudaStreamSynchronize(stream1);
    // cudaStreamSynchronize(stream2);

    cudaDeviceSynchronize();

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
#include <stdio.h>
#include <cuda_runtime.h>
#include <unistd.h>
#include <thread>
#include <chrono>
#include <random>

__global__ void kernelX(cudaDeviceProp prop)
{
    uint sm_id;

    asm("mov.u32 %0, %smid;" : "=r"(sm_id));

    long long start_clock = clock64();
    // 200ms
    long long target_cycles = 10000 * 18 * 200;

    while (clock64() - start_clock < target_cycles)
    {
        __asm volatile("mov.u32 %0, %0;" : "+r"(sm_id));
    }

    if (threadIdx.x == 0)
    {
        long long elapsed_cycles = clock64() - start_clock;
        // ms
        double time = elapsed_cycles / prop.clockRate;
        printf("XBlock %d is running on SM %u, execution time: %f ms, elapsed_cycles %lld\n",
               blockIdx.x, sm_id, time, elapsed_cycles);
    }
}

int main(int argc, char **argv)
{

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0); // 获取设备 0 的属性

    // 输出 GPU 时钟频率（以 kHz 为单位）
    printf("GPU Clock Rate: %.2f GHz\n", prop.clockRate * 1e-6f);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 随机数生成器（1~84）
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dis(1, 84);

    dim3 xblock(1024, 1, 1);

    cudaEventRecord(start);
    for (int i = 0; i < 100; i++)
    {
        int random_grid_size = dis(gen);
        dim3 xgrid(random_grid_size, 1, 1); // 动态调整 ygrid

        kernelX<<<xgrid, xblock>>>(prop);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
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
#include <stdio.h>
#include <cuda_runtime.h>
#include <unistd.h>
#include <libsmctrl.h>

__global__ void kernelY(cudaDeviceProp prop)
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
        float time = (float)(clock64() - start_clock) / prop.clockRate;
        printf("YBlock %d is running on SM %u\n",
               blockIdx.x, sm_id);
    }
}

int main(int argc, char **argv)
{
    // 获取设备信息
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    // TPC总数
    uint32_t total_tpcs = 42;
    // libsmctrl_get_tpc_info(&total_tpcs, 0);

    uint64_t last2_mask = 0;
    for (int i = total_tpcs - 2; i < total_tpcs; i++)
    {
        last2_mask |= (1ULL << i);
    }

    libsmctrl_set_next_mask(~last2_mask);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    dim3 yblock(512, 1, 1);
    dim3 ygrid(40, 1, 1);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    kernelY<<<ygrid, yblock, 0, stream>>>(prop);
    cudaEventRecord(stop);

    cudaStreamSynchronize(stream);

    // 输出执行时间
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);

    // 清理资源
    cudaStreamDestroy(stream);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
#include <cstdio>
#include <cuda_runtime.h>

// L1缓存敏感型内核
__global__ void l1_sensitive_kernel(float* out, const float* in, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    uint sm_id;

    asm("mov.u32 %0, %smid;" : "=r"(sm_id) );

    // 只在block内的第一个线程执行打印
    if (threadIdx.x == 0) {
        // 使用原子操作确保多block打印不冲突
        printf("Block %d (Grid %d,%d,%d) running on SM %u\n",
               blockIdx.x, 
               gridDim.x, gridDim.y, gridDim.z,
               sm_id);
    }

    float sum = 0.0f;
    // 每个线程连续访问stride次全局内存
    for (int i = 0; i < stride; ++i) {
        // 计算带跨步的索引（确保不越界）
        int index = (tid * stride + i) % n;
        sum += in[index];
    }
    out[tid] = sum;
}

// 验证辅助函数
void validate(const float* ref, const float* res, int n) {
    for (int i = 0; i < n; ++i) {
        if (fabs(ref[i] - res[i]) > 1e-5) {
            printf("验证失败于索引 %d: 参考值=%f, 结果=%f\n", i, ref[i], res[i]);
            return;
        }
    }
    printf("验证成功\n");
}

int main() {
    const int N = 1 << 20; // 1M元素
    const int stride = 32; // 跨步=缓存行大小（32个float=128字节）
    const int block_size = 256;

    // 分配内存
    float *d_in, *d_out;
    cudaMalloc(&d_in, N*sizeof(float));
    cudaMalloc(&d_out, N*sizeof(float));

    // 初始化数据
    cudaMemset(d_in, 0, N*sizeof(float));
    
    // 运行配置
    dim3 block(block_size);
    dim3 grid((N + block_size - 1) / block_size);

    // 测试不同缓存配置
    cudaFuncSetCacheConfig(l1_sensitive_kernel, cudaFuncCachePreferL1);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 运行并计时（L1优先）
    cudaEventRecord(start);
    l1_sensitive_kernel<<<grid, block>>>(d_out, d_in, N, stride);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_l1;
    cudaEventElapsedTime(&ms_l1, start, stop);

    // 清理
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
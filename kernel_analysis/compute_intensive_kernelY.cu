#include <cuda_runtime.h>
#include <iostream>

// 矩阵乘法核函数（计算密集型）
__global__ void matrixMulKernelY(float* C, const float* A, const float* B, int N) {
    __shared__ float sA[32][32];
    __shared__ float sB[32][32];
    uint sm_id;

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    asm("mov.u32 %0, %smid;" : "=r"(sm_id) );
    
     // 非目标SM直接退出
    if(sm_id != 81 && sm_id != 83 && sm_id != 79 && sm_id != 77) return;
    
    int row = by * blockDim.y + ty;
    int col = bx * blockDim.x + tx;
    
    float sum = 0.0f;
    
    for (int tile = 0; tile < N/32; ++tile) {
        // 将数据加载到共享内存
        sA[ty][tx] = A[row * N + (tile * 32 + tx)];
        sB[ty][tx] = B[(tile * 32 + ty) * N + col];
        __syncthreads();
        
        // 计算Tile内的累加
        for (int k = 0; k < 32; ++k) {
            sum += sA[ty][k] * sB[k][tx];
        }
        __syncthreads();
    }
    
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }

    if(threadIdx.x == 0 && threadIdx.y == 0){
        printf("YBlock %d is running on SM %u\n",
            blockIdx.x, sm_id);
    }
}

// 辅助函数：验证结果
bool verify(const float* ref, const float* res, int size) {
    for (int i = 0; i < size; ++i) {
        if (fabs(ref[i] - res[i]) > 1e-3) {
            printf("验证失败于索引 %d: 参考值=%.4f, 结果=%.4f\n", i, ref[i], res[i]);
            return false;
        }
    }
    return true;
}

int main() {
    const int N = 1024;    // 矩阵维度
    const int bytes = N * N * sizeof(float);
    
    // 分配内存
    float *h_A = new float[N*N];
    float *h_B = new float[N*N];
    float *h_C = new float[N*N];
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    // 初始化数据
    for (int i = 0; i < N*N; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 1.0f;
    }

    // 拷贝数据到设备
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    // 核函数配置
    dim3 block(32, 32);    // 1024 threads/block
    dim3 grid(84,1,1);

    // 执行核函数
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    for(int i = 0;i<100;i++){
        matrixMulKernelY<<<grid, block>>>(d_C, d_A, d_B, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // 拷贝结果回主机
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    // 验证结果
    bool correct = true;
    #ifdef DEBUG
    float* ref = new float[N*N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            ref[i*N+j] = N;  // 1*1的累加N次
    
    correct = verify(ref, h_C, N*N);
    delete[] ref;
    #endif

    // 输出性能
    printf("矩阵大小: %d x %d\n", N, N);
    printf("计算时间: %.3f ms\n", milliseconds);
    printf("理论计算量: %.2f TFLOPs\n", 
        2.0 * N * N * N / (milliseconds * 1e9)); // 每次乘加算2次浮点操作

    // 清理资源
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    return correct ? 0 : 1;
}
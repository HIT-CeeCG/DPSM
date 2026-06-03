#ifndef CUDA_TASKS_H
#define CUDA_TASKS_H

#include <cuda_runtime.h>
#include <sys/types.h>

#define SOCKET_PATH "/tmp/cuda_task_socket"
#define MSG_KEY 12345
#define SHM_KEY 12345
#define SHM_SIZE (2 * 1024 * 1024)

// 任务类型枚举
enum TaskType
{
    MEMORY_COPY,
    MEMORY_ALLOC,
    STREAM_SYNC,
    MODULE_LOADING_MODE,
    DEVICE_PROPERTIES,
    STREAM_CAPTURE,
    KERNEL_LAUNCH
};

// CUDA任务结构体
struct CUDATask
{
    TaskType task_type;
    size_t count;
    void *dst, *src;
    cudaMemcpyKind kind;
    cudaStream_t stream;
    pid_t sender_pid;
    cudaStreamCaptureStatus capture_status;
    int device;
    size_t size;
    dim3 gridDim;
    dim3 blockDim;
    size_t sharedMem;
    void **args;
    int shm_id;
};

struct TimeRecord
{
    pid_t sender_pid; // 训练任务pid
    int kernel_sum;   // 上一时间片内该任务发射的kernel总数
    long thread_sum;  // 上一时间片内该任务发射的kernel所用线程总数
    float unified_speed;
    float complete_rate;
};

void sendTaskToScheduler(const CUDATask &task);

int getMQ();

void resetMQ();

void receiveTask(int msgid, CUDATask *cuda_task);

void sendTask(int msgid, const CUDATask &task);

bool receiveRecord(int msgid, TimeRecord *time_record);

void sendRecord(int msgid, const TimeRecord &time_record);

#endif

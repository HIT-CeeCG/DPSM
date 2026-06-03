
#include <cstring>
#include <sys/shm.h>
#include <unistd.h>
#include <sys/types.h>
#include "cuda_interceptor.h"
#include "cuda_task.cu"
#include "ctl_info.h"

int create_shared_memory()
{
    int shm_id = shmget(IPC_PRIVATE, SHM_SIZE, IPC_CREAT | 0666);
    if (shm_id < 0)
    {
        perror("shmget failed");
        return -1;
    }
    return shm_id;
}

void write_to_shared_memory(int shm_id, int value)
{
    void *shm_ptr = shmat(shm_id, NULL, 0);
    if (shm_ptr == (void *)-1)
    {
        perror("shmat failed");
        return;
    }
    memcpy(shm_ptr, &value, sizeof(int));
    shmdt(shm_ptr);
}

void write_to_shared_memory_ctl_info(int shm_id, const ctl_info& ctl)
{
    void *shm_ptr = shmat(shm_id, NULL, 0);
    if (shm_ptr == (void *)-1) {
        perror("shmat failed");
        return;
    }

    // 将 ctl_info 结构体写入共享内存
    memcpy(shm_ptr, &ctl, sizeof(ctl_info));

    // 断开共享内存连接
    shmdt(shm_ptr);
}

int read_from_shared_memory(int shm_id)
{
    void *shm_ptr = shmat(shm_id, NULL, 0);
    if (shm_ptr == (void *)-1)
    {
        perror("shmat failed");
        return -1;
    }
    int value;
    memcpy(&value, shm_ptr, sizeof(int));
    shmdt(shm_ptr);
    return value;
}

void read_from_shared_memory_ctlifo(int shm_id, ctl_info& ctl) {
    void *shm_ptr = shmat(shm_id, NULL, 0);
    if (shm_ptr == (void *)-1) {
        perror("shmat failed");
        return;
    }

    // 将共享内存中的数据复制到 ctl_info 结构体
    memcpy(&ctl, shm_ptr, sizeof(ctl_info));

    // 断开共享内存连接
    shmdt(shm_ptr);
}

void destroySharedMemory(int shm_id)
{
    // if (shmdt(nullptr) == -1)
    // {
    //     perror("shmdt failed");
    // }

    if (shmctl(shm_id, IPC_RMID, nullptr) == -1)
    {
        perror("shmctl IPC_RMID failed");
    }
    // std::cout << "Shared memory destroyed." << std::endl;
}

void intercept(const std::string &function_name, CUDATask &task){
    // 创建共享内存并初始化
    // int shm_id = create_shared_memory();
    // if (shm_id == -1)
    // {
    //     return;
    // }

    // task.shm_id = shm_id;
    
    // write_to_shared_memory(shm_id, 0);

    int msgid = getMQ();
    sendTask(msgid,task);

    // struct timespec req = {0, 1000};

    // std::cout << "[" << function_name << "] Waiting for task signal..." << std::endl;

    // while (true)
    // {
    //     int status = read_from_shared_memory(shm_id);

    //     if (status == 0)  // 阻塞
    //     {
    //         // std::cout << "[" << function_name << "] Waiting..." << std::endl;
    //         if (nanosleep(&req, nullptr) < 0)
    //         {
    //             if (errno == EINTR)
    //             {
    //                 // std::cout << "[" << function_name << "] Interrupted by signal, exiting..." << std::endl;
    //                 break;
    //             }
    //             perror("nanosleep");
    //             break;
    //         }
    //     }
    //     else if (status == 1)  // 继续执行
    //     {
    //         // std::cout << "[" << function_name << "] Signal received, continuing..." << std::endl;
    //         break;
    //     }
    //     else  // 等待自定义时间
    //     {
    //         req.tv_nsec = status;
    //         // std::cout << "[" << function_name << "] Waiting for " << status << " nanoseconds..." << std::endl;
    //         if (nanosleep(&req, nullptr) < 0)
    //         {
    //             if (errno == EINTR)
    //             {
    //                 // std::cout << "[" << function_name << "] Interrupted by signal, exiting..." << std::endl;
    //                 break;
    //             }
    //             perror("nanosleep");
    //             break;
    //         }
    //     }
    // }

    // destroySharedMemory(shm_id);
}

void interceptRecord(TimeRecord &time_record){
    int msgid = getMQ();
    sendRecord(msgid,time_record);
}
#ifndef CTL_INFO_H
#define CTL_INFO_H
#include <sys/types.h>
#include <unistd.h>
#include <cstring>
#include <unistd.h>
#include <chrono>

#define MAX_PIDS 100

struct pid_info
{
    pid_t pid;
    long wait_time_us; // 等待时间，单位：微秒
    int tpc_limit;     // 使用的tpc数量
    size_t shm_usage;  // 使用的共享内存大小（字节）

    // 构造函数
    pid_info() : pid(0), wait_time_us(0), tpc_limit(0), shm_usage(0) {}
    pid_info(pid_t p, long wait, int c, size_t shm)
        : pid(p), wait_time_us(wait), tpc_limit(c), shm_usage(shm) {}
};

// 定义 ctl_info 结构体
struct ctl_info
{
    pid_info pid_info_list[MAX_PIDS]; // 存储最大支持的 PID 数量
    int num_pids;                     // 当前的 PID 数量

    ctl_info() : num_pids(0) {}

    // 添加PID的信息到字典
    void add_info(pid_t pid, long wait_time, int tpcs, size_t shm_size)
    {
        if (num_pids < MAX_PIDS)
        {
            pid_info_list[num_pids++] = pid_info(pid, wait_time, tpcs, shm_size);
        }
    }

    bool update_info(pid_t pid, long wait_time, int tpcs, size_t shm_size)
    {
        for (auto &info : pid_info_list)
        {
            if (info.pid == pid)
            {
                // 找到PID后更新信息
                info.wait_time_us = wait_time;
                info.tpc_limit = tpcs;
                info.shm_usage = shm_size;
                return true; // 成功更新
            }
        }
        return false; // 没有找到对应的PID
    }

    // 获取PID对应的等待时间
    std::chrono::microseconds get_wait_time(pid_t pid)
    {
        for (auto &info : pid_info_list)
        {
            if (info.pid == pid)
            {
                return std::chrono::microseconds(info.wait_time_us);
            }
        }
        return std::chrono::microseconds(0); // 如果未找到
    }

    // 获取PID使用的计算核心数量
    double get_tpcs(pid_t pid)
    {
        for (auto &info : pid_info_list)
        {
            if (info.pid == pid)
            {
                return info.tpc_limit;
            }
        }
        return 0; // 如果未找到
    }

    // 获取PID使用的共享内存大小
    size_t get_shm_usage(pid_t pid)
    {
        for (auto &info : pid_info_list)
        {
            if (info.pid == pid)
            {
                return info.shm_usage;
            }
        }
        return 0; // 如果未找到
    }

    // 打印控制信息
    void print_info()
    {
        std::cout << "Control Info:" << std::endl;
        for (int i = 0; i < num_pids; ++i)
        {
            std::cout << "PID: " << pid_info_list[i].pid
                      << " Wait Time: " << pid_info_list[i].wait_time_us << " microseconds"
                      << " SMs: " << pid_info_list[i].tpc_limit
                      << " Shared Memory Usage: " << pid_info_list[i].shm_usage << " bytes"
                      << std::endl;
        }
    }
};

#endif // CTL_INFO_H
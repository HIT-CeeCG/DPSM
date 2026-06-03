#include <iostream>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <pwd.h>
#include <unistd.h>
#include <cstring>

int main() {
    // 获取当前进程的 PID
    pid_t pid = getpid();
    std::cout << "Current PID: " << pid << std::endl;
    // 1. 加载自定义共享库
    struct passwd *pw = getpwuid(getuid());
    char *homedir = pw->pw_dir;
    const char* lib_path = "/GPU-Sharing/cuda-capture/libcuda_interceptor.so";

    // 使用 dlopen 加载库
    void* klib = dlopen(strcat(homedir, lib_path), RTLD_NOW | RTLD_GLOBAL);
    if (!klib) {
        std::cerr << "Error: " << dlerror() << std::endl;
        return -1;
    }
    std::cout << "Custom library loaded successfully." << std::endl;

    // 2. CUDA 操作
    const int size = 1024;  // 定义要分配的内存大小（1024个整数）
    int *host_data = new int[size];  // 在主机（CPU）内存中分配一个大小为1024的整数数组
    int *device_data;  // 声明一个指向设备（GPU）内存的指针
    
    // 初始化主机数据
    std::cout << "Initializing host data..." << std::endl;
    for (int i = 0; i < size; i++) {
        host_data[i] = i;  // 将数组中的每个元素初始化为其索引值
    }
    std::cout << "Host data initialized." << std::endl;

    // 分配设备内存
    cudaError_t err = cudaMalloc((void**)&device_data, size * sizeof(int));  
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc failed: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }
    std::cout << "Device memory allocated." << std::endl;

    // 将数据从主机复制到设备
    std::cout << "Before cudaMemcpy: Copying data from host to device..." << std::endl;
    err = cudaMemcpy(device_data, host_data, size * sizeof(int), cudaMemcpyHostToDevice);
    std::cout << "After cudaMemcpy: Data copied to device." << std::endl;
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy HostToDevice failed: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    // 将数据从设备复制回主机
    std::cout << "Before cudaMemcpy: Copying data from device to host..." << std::endl;
    err = cudaMemcpy(host_data, device_data, size * sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << "After cudaMemcpy: Data copied back to host." << std::endl;
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy DeviceToHost failed: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    // 打印一些数据，验证复制是否成功
    std::cout << "First 10 elements after memcpy from device to host:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << host_data[i] << " ";
    }
    std::cout << std::endl;

    // 清理资源
    std::cout << "Cleaning up resources..." << std::endl;
    delete[] host_data;
    cudaFree(device_data);
    std::cout << "Resources cleaned up." << std::endl;

    return 0;
}

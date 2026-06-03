#include <iostream>
#include <cuda_runtime.h>
#include <nv_decode.h>
#include <dlfcn.h>
#include <cuda.h>
// #include <cublas.h>
#include <cublas_v2.h>
#include <cstring>
#include <sys/un.h>
#include <signal.h>
#include <errno.h>
#include <unistd.h>
#include <sys/shm.h>
#include "cuda_task.cu"
#include "cuda_interceptor.cu"
#include "influxdb_dao.cu"
#include "ctl_info.h"
#include <fstream>
#include <regex>
#include <stdexcept>
#include <iomanip>
#include <sstream>
#include <filesystem>
#include <chrono>
#include <thread>
#include <deque>
#include <libsmctrl.h>

#include <atomic>
#include <queue>
#include <mutex>
#include <condition_variable>

#define SOCKET_PATH "/tmp/cuda_task_socket"
#define THREADS_PER_SM 1536
#define LOCAL_SM_NUM 84

extern "C" CUresult cuModuleGetLoadingMode(CUmoduleLoadingMode *mode);

void writeToCsv(const struct TimeRecord *record)
{
    const char *filename = "./time_records.csv";

    // 检查文件是否存在，如果不存在则写入表头
    FILE *file = fopen(filename, "r");
    if (file == NULL)
    {
        file = fopen(filename, "w");
        if (file != NULL)
        {
            fprintf(file, "Timestamp,Sender PID,Kernel Sum,Thread Sum,Unified Speed,Complete Rate\n");
            fclose(file);
        }
    }
    else
    {
        fclose(file);
    }

    // 以追加模式打开文件
    file = fopen(filename, "a");
    if (file == NULL)
    {
        perror("Failed to open CSV file");
        return;
    }

    // 获取当前时间戳
    time_t now = time(NULL);
    struct tm *tm_info = localtime(&now);
    char timestamp[20];
    strftime(timestamp, 20, "%Y-%m-%d %H:%M:%S", tm_info);

    // 写入记录数据
    fprintf(file, "%s,%d,%d,%ld,%.2f,%.2f\n",
            timestamp,
            record->sender_pid,
            record->kernel_sum,
            record->thread_sum,
            record->unified_speed,
            record->complete_rate);

    fclose(file);
}

// typedef cudaError_t (*cudaMemcpy_t)(void *dst, const void *src, size_t count, cudaMemcpyKind kind);
// cudaMemcpy_t original_cudaMemcpy = nullptr;

// cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, cudaMemcpyKind kind)
// {
//     if (original_cudaMemcpy == nullptr)
//     {
//         original_cudaMemcpy = (cudaMemcpy_t)dlsym(RTLD_NEXT, "cudaMemcpy");
//         if (!original_cudaMemcpy)
//         {
//             std::cerr << "[cudaMemcpy] error: " << dlerror() << std::endl;
//             return cudaErrorUnknown;
//         }
//     }

//     CUDATask task;
//     task.task_type = MEMORY_COPY;
//     task.dst = dst;
//     task.src = const_cast<void *>(src);
//     task.count = count;
//     task.kind = kind;
//     task.sender_pid = getpid();

//     sendTaskToScheduler(task);

//     // std::cout << "Waiting for task to be ready..." << std::endl;
//     // while (!taskReady) {
//     //     sleep(1);
//     // }

//     // taskReady = 0;

//     std::cout << "[cudaMemcpy] copied " << count << " bytes, direction: "
//               << (kind == cudaMemcpyHostToDevice ? "HostToDevice" : (kind == cudaMemcpyDeviceToHost ? "DeviceToHost" : "Other")) << std::endl;

//     return original_cudaMemcpy(dst, src, count, kind);
// }

typedef cudaError_t (*cudaMemcpyAsync_t)(void *dst, const void *src, size_t count, cudaMemcpyKind kind, cudaStream_t stream);
cudaMemcpyAsync_t original_cudaMemcpyAsync = nullptr;

// cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t count, cudaMemcpyKind kind, cudaStream_t stream)
// {
//     if (original_cudaMemcpyAsync == nullptr)
//     {
//         original_cudaMemcpyAsync = (cudaMemcpyAsync_t)dlsym(RTLD_NEXT, "cudaMemcpyAsync");
//         if (!original_cudaMemcpyAsync)
//         {
//             std::cerr << "[cudaMemcpyAsync] error: " << dlerror() << std::endl;
//             return cudaErrorUnknown;
//         }
//     }

//     CUDATask task;
//     task.task_type = MEMORY_COPY;
//     task.dst = dst;
//     task.src = const_cast<void *>(src);
//     task.count = count;
//     task.kind = kind;
//     task.stream = stream;
//     task.sender_pid = getpid();

//     sendTaskToScheduler(task);

//     std::cout << "[cudaMemcpyAsync] copied " << count << " bytes, direction: "
//               << (kind == cudaMemcpyHostToDevice ? "HostToDevice" : (kind == cudaMemcpyDeviceToHost ? "DeviceToHost" : "Other")) << std::endl;

//     return original_cudaMemcpyAsync(dst, src, count, kind, stream);
// }

typedef cudaError_t (*cudaMalloc_t)(void **devPtr, size_t size);
cudaMalloc_t original_cudaMalloc = nullptr;

// todo 编译出错

// cudaError_t cudaMalloc(void **devPtr, size_t size)
// {
//     if (original_cudaMalloc == nullptr)
//     {
//         original_cudaMalloc = (cudaMalloc_t)dlsym(RTLD_NEXT, "cudaMalloc");
//         if (!original_cudaMalloc)
//         {
//             std::cerr << "[cudaMalloc] error: " << dlerror() << std::endl;
//             return cudaErrorUnknown;
//         }
//     }

//     CUDATask task = {MEMORY_ALLOC, size, nullptr, nullptr, cudaMemcpyHostToDevice, nullptr, getpid()};
//     sendTaskToScheduler(task);

//     std::cout << "[cudaMalloc] allocated " << size << " bytes" << std::endl;

//     return original_cudaMalloc(devPtr, size);
// }

typedef cudaError_t (*cudaStreamSynchronize_t)(cudaStream_t stream);
cudaStreamSynchronize_t original_cudaStreamSynchronize = nullptr;

// cudaError_t cudaStreamSynchronize(cudaStream_t stream)
// {
//     if (original_cudaStreamSynchronize == nullptr)
//     {
//         original_cudaStreamSynchronize = (cudaStreamSynchronize_t)dlsym(RTLD_NEXT, "cudaStreamSynchronize");
//         if (!original_cudaStreamSynchronize)
//         {
//             std::cerr << "[cudaStreamSynchronize] error: " << dlerror() << std::endl;
//             return cudaErrorUnknown;
//         }
//     }

//     CUDATask task = {STREAM_SYNC, 0, nullptr, nullptr, cudaMemcpyHostToDevice, stream, getpid()};
//     sendTaskToScheduler(task);

//     std::cout << "[cudaStreamSynchronize] synchronizing stream: " << stream << std::endl;

//     return original_cudaStreamSynchronize(stream);
// }

// // todo can't capture
// typedef CUresult (*cuModuleGetLoadingMode_t)(CUmoduleLoadingMode *mode);
// cuModuleGetLoadingMode_t original_cuModuleGetLoadingMode = nullptr;

// CUresult cuModuleGetLoadingMode(CUmoduleLoadingMode *mode)
// {
//     if (original_cuModuleGetLoadingMode == nullptr)
//     {
//         original_cuModuleGetLoadingMode = (cuModuleGetLoadingMode_t)dlsym(RTLD_NEXT, "cuModuleGetLoadingMode");
//         if (!original_cuModuleGetLoadingMode)
//         {
//             std::cerr << "[cuModuleGetLoadingMode] error: " << dlerror() << std::endl;
//             return CUDA_ERROR_UNKNOWN;
//         }
//     }

//     CUresult result = original_cuModuleGetLoadingMode(mode);

//     CUDATask task = {MODULE_LOADING_MODE, 0, nullptr, nullptr, cudaMemcpyHostToDevice, nullptr, getpid()};
//     sendTaskToScheduler(task);

//     std::cout << "[cuModuleGetLoadingMode] mode: " << (mode ? *mode : -1) << ", result: " << result << std::endl;

//     return result;
// }

// typedef cudaError_t (*cudaGetDeviceProperties_t)(cudaDeviceProp *prop, int device);
// cudaGetDeviceProperties_t original_cudaGetDeviceProperties_v2 = nullptr;

// cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp *prop, int device)
// {
//     if (original_cudaGetDeviceProperties_v2 == nullptr)
//     {
//         original_cudaGetDeviceProperties_v2 = (cudaGetDeviceProperties_t)dlsym(RTLD_NEXT, "cudaGetDeviceProperties_v2");
//         if (!original_cudaGetDeviceProperties_v2)
//         {
//             std::cerr << "[cudaGetDeviceProperties_v2] error: " << dlerror() << std::endl;
//             return cudaErrorUnknown;
//         }
//     }

//     cudaError_t result = original_cudaGetDeviceProperties_v2(prop, device);

//     CUDATask task = {DEVICE_PROPERTIES, 0, nullptr, nullptr, cudaMemcpyHostToDevice, nullptr, getpid()};
//     sendTaskToScheduler(task);

//     std::cout << "[cudaGetDeviceProperties_v2] device: " << device
//               << ", result: " << (result == cudaSuccess ? "success" : "error")
//               << std::endl;

//     return result;
// }

// typedef cudaError_t (*cudaStreamIsCapturing_t)(cudaStream_t stream, cudaStreamCaptureStatus *pCaptureStatus);
// cudaStreamIsCapturing_t original_cudaStreamIsCapturing = nullptr;

// cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus *pCaptureStatus)
// {
//     if (original_cudaStreamIsCapturing == nullptr)
//     {
//         original_cudaStreamIsCapturing = (cudaStreamIsCapturing_t)dlsym(RTLD_NEXT, "cudaStreamIsCapturing");
//         if (!original_cudaStreamIsCapturing)
//         {
//             std::cerr << "[cudaStreamIsCapturing] error: " << dlerror() << std::endl;
//             return cudaErrorUnknown;
//         }
//     }

//     cudaError_t result = original_cudaStreamIsCapturing(stream, pCaptureStatus);

//     CUDATask task = {STREAM_CAPTURE, 0, nullptr, nullptr, cudaMemcpyHostToDevice, stream, getpid(), *pCaptureStatus};
//     sendTaskToScheduler(task);

//     if (result == cudaSuccess)
//     {
//         std::cout << "[cudaStreamIsCapturing] stream capture status: "
//                   << (*pCaptureStatus == cudaStreamCaptureStatusNone ? "None" : *pCaptureStatus == cudaStreamCaptureStatusActive    ? "Active"
//                                                                             : *pCaptureStatus == cudaStreamCaptureStatusInvalidated ? "Invalidated"
//                                                                                                                                     : "Unknown")
//                   << std::endl;
//     }
//     else
//     {
//         std::cerr << "[cudaStreamIsCapturing] error: " << cudaGetErrorString(result) << std::endl;
//     }

//     return result;
// }

// Atomic flag to track if thread creation is needed (once per process)
std::atomic<bool> thread_created(false);
std::atomic<bool> stream_created(false);
cudaStream_t limit_stream;

// Queue to store tasks
std::deque<CUDATask> task_queue;
std::mutex queue_mutex;
std::chrono::microseconds wait_time;
int wait_time_int;
int tpc_limit;

ctl_info ctl;
float complete_rate = 0.0f;
float speed = 0.0f;

float parse_training_log()
{

    const std::string log_path = "./log.log";
    static std::ifstream log_file; // 静态变量，保持文件流状态
    static std::streampos last_pos = 0;

    try
    {
        // 1. 检查文件是否已经打开，如果未打开则初始化
        if (!log_file.is_open())
        {
            log_file.open(log_path);
            if (!log_file)
            {
                std::cerr << "Failed to open log file: " << log_path << std::endl;
                return -1.0f;
            }
            log_file.seekg(0, std::ios::end); // 首次打开时定位到末尾
            last_pos = log_file.tellg();
            return 0.0f; // 第一次无数据可读
        }

        // 2. 检查文件是否被截断（例如日志轮转）
        log_file.seekg(0, std::ios::end);
        std::streampos current_size = log_file.tellg();
        if (current_size < last_pos)
        {
            // 文件被清空或覆盖，重置指针
            log_file.clear();
            log_file.seekg(0);
            last_pos = 0;
        }
        else
        {
            // 定位到上次读取位置
            log_file.seekg(last_pos);
        }

        // 3. 实时读取新增内容
        int current_epoch = 0, total_epochs = 1;
        int current_step = 0, total_steps = 1;
        static float last_complete_rate = 0.0f;
        std::string line;

        // 4. 循环读取所有新行
        while (std::getline(log_file, line))
        {
            last_pos = log_file.tellg(); // 更新读取位置

            // 5. 正则匹配
            std::regex epoch_regex(R"(Epoch \[(\d+)\/(\d+)\])");
            std::regex step_regex(R"(Step \[(\d+)\/(\d+)\])");
            std::smatch match;

            // std::cout << line << std::endl;

            if (std::regex_search(line, match, epoch_regex))
            {
                current_epoch = std::stoi(match[1]);
                total_epochs = std::stoi(match[2]);
            }

            if (std::regex_search(line, match, step_regex))
            {
                current_step = std::stoi(match[1]);
                total_steps = std::stoi(match[2]);
            }

            // std::cout << current_epoch << current_step << std::endl;
        }

        // 6. 清除可能的 EOF 状态
        if (log_file.eof())
        {
            log_file.clear(); // 清除 EOF 标志
        }

        // 7. 计算进度和速度
        if (total_epochs <= 0 || total_steps <= 0)
        {
            throw std::runtime_error("Invalid epoch/step values");
        }

        float new_complete_rate = (current_epoch - 1 + static_cast<float>(current_step) / total_steps) / total_epochs;
        if (new_complete_rate > last_complete_rate)
        {
            speed = new_complete_rate - last_complete_rate;
            last_complete_rate = new_complete_rate;
            complete_rate = new_complete_rate;
        }
        std::cout << " complete_rate " << complete_rate << std::endl;

        return speed;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        log_file.close(); // 发生异常时关闭文件流
        return -1.0f;
    }
}

// Function to process tasks (running in the background thread)
void *intercept_thread(void *arg)
{
    using namespace std::chrono;

    int empty_checks = 0;
    // bool task_sent = false;
    const int max_empty_checks = 10000;
    TimeRecord time_record;
    time_record.sender_pid = getpid();
    time_record.kernel_sum = 0;
    time_record.thread_sum = 0L;

    // 获取当前时间作为开始时间
    auto last_time = std::chrono::steady_clock::now();

    // while (true) {
    //     if (!task_queue.empty()) {
    //         // Task is available in the queue
    //         CUDATask task = task_queue.front();
    //         task_queue.pop_front();
    //         // Call intercept to send task details
    //         intercept("cudaLaunchKernel", task);
    //         empty_checks = 0;
    //         task_sent = true;
    //     }else {
    //         empty_checks++;
    //         if (task_sent && empty_checks >= max_empty_checks) {
    //             std::cout << "[intercept_thread] Empty checks exceeded limit. Exiting thread." << std::endl;
    //             break;
    //         }
    //         std::this_thread::sleep_for(microseconds(1));
    //     }
    // }
    while (true)
    {
        auto current_time = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = current_time - last_time;

        // 每0.5s发送一次数据
        if (elapsed.count() >= 0.5)
        {
            last_time = current_time;
            time_record.unified_speed = parse_training_log();
            // std::cout << complete_rate << std::endl;
            time_record.complete_rate = complete_rate;
            interceptRecord(time_record);
            // writeToInfluxDB(time_record);
            writeToCsv(&time_record);
            time_record.kernel_sum = 0;
            time_record.thread_sum = 0;
            // std::this_thread::sleep_for(microseconds(1000));
        }
        if (!task_queue.empty())
        {
            CUDATask task = task_queue.front();

            // todo: 并发安全问题
            std::lock_guard<std::mutex> lock(queue_mutex);
            task_queue.pop_front();
            time_record.kernel_sum++;
            time_record.thread_sum += task.gridDim.x * task.gridDim.y * task.gridDim.z * task.blockDim.x * task.blockDim.y * task.blockDim.z;
        }
        else
        {
            empty_checks++;
            if (empty_checks >= max_empty_checks)
            {
                std::cout << "[intercept_thread] Empty checks exceeded limit. Exiting thread." << std::endl;
                break;
            }
            std::this_thread::sleep_for(microseconds(100000));
        }
    }

    std::cout << "[intercept_thread] Exiting thread." << std::endl;
    return nullptr;
}

// Function to fetch info
void *fetch_info(void *arg)
{
    int shm_id = getSHM();
    if (shm_id == -1)
    {
        return nullptr;
    }

    int pid = getpid();

    while (true)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100)); // 每隔 100ms检查一次共享内存

        // 从共享内存读取 ctl_info
        read_from_shared_memory_ctlifo(shm_id, ctl);
        // ctl.print_info();
        if (ctl.get_wait_time(pid) == std::chrono::microseconds(-1))
        {
            std::cout << "[fetch_info] eixt" << std::endl;
            break;
        }
        wait_time = ctl.get_wait_time(pid);
        wait_time_int = wait_time.count();
        tpc_limit = ctl.get_tpcs(pid);

        uint64_t mask = 0;
        for (int i = 42 - tpc_limit; i < 42; i++)
        {
            mask |= (1ULL << i);
        }
        libsmctrl_set_stream_mask(limit_stream, ~mask);

        // std::cout <<"wait_time " <<wait_time.count() <<"sms "<<sms << std::endl;
    }
    return nullptr;
}

int smCalculate(dim3 gridDim, dim3 blockDim)
{
    // todo defination
    int expect_sm_usage = 0;

    long task_threads = gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;

    expect_sm_usage = task_threads / (THREADS_PER_SM * LOCAL_SM_NUM);

    return expect_sm_usage;
}

int limit_stream_sent = 0;

// Define function pointer type for cudaLaunchKernel
typedef cudaError_t (*cudaLaunchKernel_t)(const void *func, dim3 gridDim, dim3 blockDim,
                                          void **args, size_t sharedMem, cudaStream_t stream);

// Define a global function pointer for the original cudaLaunchKernel
cudaLaunchKernel_t original_cudaLaunchKernel = nullptr;

cudaError_t cudaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim,
                             void **args, size_t sharedMem, cudaStream_t stream)
{

    // Load the original function if it's not already loaded
    if (original_cudaLaunchKernel == nullptr)
    {
        original_cudaLaunchKernel = (cudaLaunchKernel_t)dlsym(RTLD_NEXT, "cudaLaunchKernel");
        if (!original_cudaLaunchKernel)
        {
            std::cerr << "[cudaLaunchKernel] error: " << dlerror() << std::endl;
            return cudaErrorUnknown;
        }
    }

    // Pointer to hold the kernel name
    // const char* kernel_name = nullptr;

    // cudaError_t err = cudaFuncGetName(&kernel_name,func);
    // if (err != cudaSuccess)
    // {
    //     std::cerr << "[cudaLaunchKernel] cudaFuncGetName failed: " << cudaGetErrorString(err) << std::endl;
    //     return err;
    // }

    // // Demangle the function name for human-readable output
    // size_t length = 0;
    // int status = 0;
    // const char* demangled_name = __cu_demangle(kernel_name, 0, &length, &status);

    // Create a task to send to the scheduler
    CUDATask task;
    task.task_type = KERNEL_LAUNCH;
    task.gridDim = gridDim;
    task.blockDim = blockDim;
    task.sharedMem = sharedMem;
    task.stream = stream;
    task.sender_pid = getpid();
    task.args = args;

    // std::cout << "[cudaLaunchKernel] task details: "
    //           << "Task Type: KERNEL_LAUNCH, "
    //           << "Function: " << demangled_name << ", "
    //           << "Grid Dim: (" << gridDim.x << ", " << gridDim.y << ", " << gridDim.z << "), "
    //           << "Block Dim: (" << blockDim.x << ", " << blockDim.y << ", " << blockDim.z << "), "
    //           << "Shared Memory: " << sharedMem << " bytes, "
    //           << "Stream: " << stream << ", "
    //           << "Sender PID: " << task.sender_pid
    //           << std::endl;

    // intercept("cudaLaunchKernel",task);

    // If the thread hasn't been created yet, create it
    // test:Elapsed time in microseconds: 120 microseconds

    if (!stream_created.load())
    {
        stream_created.store(true);
        cudaStreamCreate(&limit_stream);
    }

    if (!thread_created.load())
    {
        thread_created.store(true);

        pthread_t thread_sender;
        int ret = pthread_create(&thread_sender, nullptr, intercept_thread, nullptr);
        if (ret != 0)
        {
            std::cerr << "[cudaLaunchKernel] Failed to create thread for intercept: " << strerror(ret) << std::endl;
            return cudaErrorUnknown;
        }
        pthread_detach(thread_sender); // Detach the thread so it can clean up after itself
        pthread_t thread_fetcher;
        int res = pthread_create(&thread_fetcher, nullptr, fetch_info, nullptr);
        if (res != 0)
        {
            std::cerr << "[cudaLaunchKernel] Failed to create thread for fetch_info: " << strerror(ret) << std::endl;
            return cudaErrorUnknown;
        }
        pthread_detach(thread_fetcher);
    }

    // Add the task to the queue for processing by the intercept thread
    {
        std::lock_guard<std::mutex> lock(queue_mutex);
        task_queue.push_back(task);
    }

    // std::cout << "Waiting for " << wait_time.count() << " microseconds." << std::endl;
    // auto duration_in_microseconds = std::chrono::microseconds(duration);
    // struct timespec req;
    // req.tv_sec = std::chrono::duration_cast<std::chrono::seconds>(duration_in_microseconds).count();
    // req.tv_nsec = std::chrono::duration_cast<std::chrono::nanoseconds>(duration_in_microseconds).count() % 1000000000;
    // int ret = nanosleep(&req, nullptr);
    // if (ret != 0) {
    //     std::cerr << "nanosleep failed" << std::endl;
    // }
    if (wait_time_int != 0)
    {
        if (gridDim.x * gridDim.y * gridDim.z <= tpc_limit * 2)
        {
            cudaError_t res = original_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, limit_stream);
            limit_stream_sent = 1;
            return res;
        }
        if (limit_stream_sent == 1)
        {
            cudaStreamSynchronize(limit_stream);
            limit_stream_sent = 0;
        }
        else
        {
            auto duration = wait_time_int;
            usleep(duration);
        }
    }

    cudaError_t res = original_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);

    return res;
}

// Define the type for the cublasSgemm_v2 function
// typedef cublasStatus_t (*cublasSgemm_v2_t)(cublasHandle_t handle,
//                                             cublasOperation_t transa,
//                                             cublasOperation_t transb,
//                                             int m, int n, int k,
//                                             const float *alpha,
//                                             const float *A, int lda,
//                                             const float *B, int ldb,
//                                             const float *beta,
//                                             float *C, int ldc);

// // Store the original function pointer
// cublasSgemm_v2_t original_cublasSgemm_v2 = nullptr;

// cublasStatus_t cublasSgemm_v2(cublasHandle_t handle,
//                               cublasOperation_t transa,
//                               cublasOperation_t transb,
//                               int m, int n, int k,
//                               const float *alpha,
//                               const float *A, int lda,
//                               const float *B, int ldb,
//                               const float *beta,
//                               float *C, int ldc)
// {
//     // Load the original function using dlsym
//     if (!original_cublasSgemm_v2)
//     {
//         original_cublasSgemm_v2 = (cublasSgemm_v2_t)dlsym(RTLD_NEXT, "cublasSgemm_v2");
//         if (!original_cublasSgemm_v2)
//         {
//             std::cerr << "Error loading cublasSgemm_v2: " << dlerror() << std::endl;
//             return CUBLAS_STATUS_INTERNAL_ERROR;
//         }
//     }

//     std::cout << "Intercepted cublasSgemm_v2" << std::endl;

//     std::cout << "m = " << m << ", n = " << n << ", k = " << k << std::endl;

//     return original_cublasSgemm_v2(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
// }

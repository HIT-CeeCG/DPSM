#include <iostream>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <cuda_runtime.h>
#include <signal.h>
// #include <curl/curl.h>
#include <httplib.h>
#include <xlsxwriter.h>
#include <map>
#include <vector>
#include <queue>
#include <deque>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <sys/shm.h>
#include <thread>
#include "cuda_task.cu"
#include "cuda_interceptor.cu"
#include "../monitor/metrics-query.h"
#include <cmath>
#include <ctime>
#include <iostream>
#include <vector>
#include <algorithm>
#include <limits>

#define PRIORITY_METHOD 1

std::map<pid_t, std::queue<TimeRecord>> record_by_pid;
std::map<pid_t, std::deque<TimeRecord>> recent_record_by_pid;
std::map<pid_t, int> priority_by_pid;
std::map<pid_t, float> score_by_pid;
std::map<pid_t, std::time_t> startTime_by_pid;
std::map<pid_t, std::time_t> endTime_by_pid;
std::map<pid_t, float> unified_speed_by_pid;
std::map<pid_t, float> complete_rate_by_pid;
std::map<pid_t, long> topSpeed_by_pid;
std::vector<int> endTimes;

void write_2_csv_complete(pid_t pid);
std::string time_to_string(std::time_t timestamp);

// 执行命令行并返回输出结果的函数
std::string exec_command(const char *cmd)
{
    std::array<char, 128> buffer;
    std::string result;
    std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(cmd, "r"), pclose);
    if (!pipe)
    {
        throw std::runtime_error("popen() failed!");
    }
    while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr)
    {
        result += buffer.data();
    }
    return result;
}

// 获取GPU 0的利用率，返回int
int get_gpu0_utilization()
{
    // 调用nvidia-smi命令获取GPU 0的利用率
    std::string output = exec_command("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0");

    // 移除所有空格和换行符
    output.erase(std::remove_if(output.begin(), output.end(), ::isspace), output.end());

    if (output.empty())
    {
        throw std::runtime_error("Failed to get GPU 0 utilization: No output from nvidia-smi");
    }

    try
    {
        return std::stoi(output);
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error("Failed to parse GPU 0 utilization: " + std::string(e.what()));
    }
}

std::string getTaskTypeName(TaskType type)
{
    switch (type)
    {
    case MEMORY_COPY:
        return "MEMORY_COPY";
    case MEMORY_ALLOC:
        return "MEMORY_ALLOC";
    case STREAM_SYNC:
        return "STREAM_SYNC";
    case MODULE_LOADING_MODE:
        return "MODULE_LOADING_MODE";
    case DEVICE_PROPERTIES:
        return "DEVICE_PROPERTIES";
    case STREAM_CAPTURE:
        return "STREAM_CAPTURE";
    case KERNEL_LAUNCH:
        return "KERNEL_LAUNCH";
    default:
        return "UNKNOWN";
    }
}

bool is_pid_exists(int pid)
{
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "ps -p %d > /dev/null", pid);

    // 执行 ps 命令，检查返回值来判断进程是否存在
    int ret = system(cmd);

    return (ret == 0); // 返回 0 表示进程存在
}

// 清理无效的 PID（进程已退出）
void cleanup_invalid_pids()
{
    for (auto it = priority_by_pid.begin(); it != priority_by_pid.end();)
    {
        pid_t current_pid = it->first;
        if (!is_pid_exists(current_pid))
        {
            // 记录已完成
            write_2_csv_complete(current_pid);

            // 清理所有相关数据结构
            record_by_pid.erase(current_pid);
            recent_record_by_pid.erase(current_pid);
            startTime_by_pid.erase(current_pid);
            endTime_by_pid.erase(current_pid);
            unified_speed_by_pid.erase(current_pid);
            complete_rate_by_pid.erase(current_pid);
            score_by_pid.erase(current_pid);
            it = priority_by_pid.erase(it); // 从优先级队列删除
        }
        else
        {
            ++it;
        }
    }
}

// 优先级计算
// float priority_score(int pid)
// {
//     constexpr float a = 0.5;

//     // 获取当前时间和DDL时间
//     std::time_t current_time = std::time(nullptr);
//     std::time_t ddl_time = endTime_by_pid[pid];
//     std::time_t start_time = startTime_by_pid[pid];
//     float ddl_remaining = static_cast<float>(ddl_time - current_time);
//     float time_used = static_cast<float>(current_time - start_time);

//     // 检查DDL剩余时间是否合法
//     if (ddl_remaining <= 0)
//     {
//         std::cerr << "Warning: DDL时间已过或为零!" << std::endl;
//         return -1.0f;
//     }

//     // 获取完成率和统一速率（均值）
//     float complete_rate = std::clamp(complete_rate_by_pid[pid], 0.0f, 1.0f);
//     float sum = 0.0f;
//     int count = 0;
//     for (size_t i = 0; i < recent_record_by_pid[pid].size(); ++i)
//     {
//         count++;
//         sum += recent_record_by_pid[pid][i].unified_speed;
//         // 计算后5个时间片
//         if (count < 5)
//         {
//             continue;
//         }
//         else
//         {
//             break;
//         }
//     }
//     float unified_speed_ave = sum / count;
//     float remaining_work = 1.0f - complete_rate;

//     // 检查统一速率是否合法
//     if (unified_speed_ave <= 0)
//     {
//         std::cerr << "Error: 统一速率必须为正!" << std::endl;
//         return -1.0f;
//     }

//     float expect_time = remaining_work / unified_speed_ave;

//     // 计算各部分
//     float term1 = a * (time_used / ddl_remaining);

//     float term2 = (1 - a) * (remaining_work / unified_speed_ave);
//     float score = term1 + term2;

//     std::cout << "pid: " << pid << " term1: " << term1 << " term2: " << term2 << std::endl;
//     return score;
// }

float priority_score(int pid)
{
    constexpr float a = 0.9; // 可调参数，控制剩余时间和缓冲时间权重
    constexpr float epsilon = 1e-6;

    // 获取时间信息
    std::time_t current_time = std::time(nullptr);
    std::time_t ddl_time = endTime_by_pid[pid];
    float ddl_remaining = static_cast<float>(ddl_time - current_time);

    // DDL检查
    if (ddl_remaining <= 0)
    {
        std::cerr << "Warning: DDL时间已过或为零!" << std::endl;
        return -1.0f;
    }

    // 计算预期时间和缓冲时间
    float complete_rate = std::clamp(complete_rate_by_pid[pid], 0.0f, 1.0f);
    // float complete_rate = std::clamp(complete_rate_by_pid[pid], 0.0f, 1.0f);
    float sum = 0.0f;
    int count = 0;
    for (size_t i = 0; i < recent_record_by_pid[pid].size(); ++i)
    {
        count++;
        sum += recent_record_by_pid[pid][i].unified_speed;
    }
    float unified_speed_ave = sum / count;
    // float unified_speed_ave = /* 计算近期的平均速率 */;
    float expect_time = (1.0f - complete_rate) / unified_speed_ave;

    std::time_t latest_start = ddl_time - static_cast<std::time_t>(expect_time);
    float buffer_time = static_cast<float>(latest_start - current_time);

    float term1 = a * (1.0f / (ddl_remaining + epsilon));
    float term2 = (1 - a) * (1.0f / (buffer_time + epsilon));
    float score = term1 + term2;

    // 输出中间值（调试用）
    std::cout << "pid: " << pid << " | "
              << "DDL剩余时间: " << ddl_remaining << " | "
              << "缓冲时间: " << buffer_time << " | "
              << "term1 (DDL紧迫性): " << term1 << " | "
              << "term2 (缓冲紧迫性): " << term2 << " | "
              << "score: " << score << std::endl;

    // // 处理必须立即执行的情况
    // if (buffer_time <= 0)
    //     return std::numeric_limits<float>::max();

    return score;
}

float priority_score_percent(pid_t pid)
{
    constexpr float epsilon = 1e-6f;

    std::time_t current_time = std::time(nullptr);

    if (endTime_by_pid.find(pid) == endTime_by_pid.end() ||
        complete_rate_by_pid.find(pid) == complete_rate_by_pid.end() ||
        recent_record_by_pid.find(pid) == recent_record_by_pid.end())
    {
        std::cerr << "Error: PID " << pid << " 数据不完整!" << std::endl;
        return -1.0f;
    }

    std::time_t ddl_time = endTime_by_pid[pid];
    float ddl_remaining = static_cast<float>(ddl_time - current_time);
    if (ddl_remaining <= 0)
    {
        std::cerr << "Warning: PID " << pid << " 的 DDL 已过期!" << std::endl;
        return -1.0f;
    }
    float complete_rate = std::clamp(complete_rate_by_pid[pid], 0.0f, 1.0f);

    float unified_speed_ave;
    if (unified_speed_by_pid.find(pid) != unified_speed_by_pid.end())
    {
        unified_speed_ave = unified_speed_by_pid[pid];
    }
    else
    {
        auto &records = recent_record_by_pid[pid];
        if (records.empty())
        {
            std::cerr << "Error: PID " << pid << " 无速度记录!" << std::endl;
            return -1.0f;
        }
        float sum_speed = 0.0f;
        for (const auto &record : records)
            sum_speed += record.unified_speed;
        unified_speed_ave = sum_speed / records.size();
    }

    float expect_time = (1.0f - complete_rate) / (unified_speed_ave + epsilon);
    std::time_t latest_start = ddl_time - static_cast<std::time_t>(expect_time);
    float buffer_time = static_cast<float>(latest_start - current_time);

    float sum_all_ddl = 0.0f;
    float sum_all_buffer = 0.0f;
    int valid_pids = 0;

    for (const auto &entry : endTime_by_pid)
    {
        pid_t other_pid = entry.first;
        if (other_pid == pid)
            continue;

        if (complete_rate_by_pid.find(other_pid) == complete_rate_by_pid.end() ||
            recent_record_by_pid.find(other_pid) == recent_record_by_pid.end())
        {
            continue;
        }

        std::time_t other_ddl_time = entry.second;
        float other_ddl_remaining = static_cast<float>(other_ddl_time - current_time);
        if (other_ddl_remaining <= 0)
            continue;

        float other_complete_rate = std::clamp(complete_rate_by_pid[other_pid], 0.0f, 1.0f);
        float other_unified_speed_ave;
        if (unified_speed_by_pid.find(other_pid) != unified_speed_by_pid.end())
        {
            other_unified_speed_ave = unified_speed_by_pid[other_pid];
        }
        else
        {
            auto &other_records = recent_record_by_pid[other_pid];
            if (other_records.empty())
                continue;
            float other_sum_speed = 0.0f;
            for (const auto &record : other_records)
                other_sum_speed += record.unified_speed;
            other_unified_speed_ave = other_sum_speed / other_records.size();
        }

        float other_expect_time = (1.0f - other_complete_rate) / (other_unified_speed_ave + epsilon);
        std::time_t other_latest_start = other_ddl_time - static_cast<std::time_t>(other_expect_time);
        float other_buffer_time = static_cast<float>(other_latest_start - current_time);

        sum_all_ddl += other_ddl_remaining;
        sum_all_buffer += other_buffer_time;
        valid_pids++;
    }

    sum_all_ddl += ddl_remaining;
    sum_all_buffer += buffer_time;
    valid_pids++;

    float ddl_percent = (sum_all_ddl > epsilon) ? (ddl_remaining / sum_all_ddl) : 0.0f;
    float buffer_percent = (sum_all_buffer > epsilon) ? (buffer_time / sum_all_buffer) : 0.0f;

    float score = 1.0f / (ddl_percent + epsilon);

    std::cout << "[PID " << pid << "] "
              << "DDL剩余: " << ddl_remaining << "s (" << ddl_percent * 100 << "%), "
              << "缓冲时间: " << buffer_time << "s (" << buffer_percent * 100 << "%), "
              << "分数: " << score << std::endl;

    if (buffer_time > 10)
    {
        score = 0.1;
    }

    return score;
}

// float priority_score(int pid)
// {
//     // 获取时间参数
//     std::time_t current_time = std::time(nullptr);
//     std::time_t ddl_time = endTime_by_pid[pid];
//     std::time_t start_time = startTime_by_pid[pid];
//     const float ddl_remaining = std::max(static_cast<float>(ddl_time - current_time), 0.0f);
//     const float total_duration = static_cast<float>(ddl_time - start_time);

//     // 异常处理
//     if (ddl_remaining == 0)
//         return std::numeric_limits<float>::max(); // 立即处理超时任务
//     if (total_duration <= 0)
//         return -1.0f;

//     // 计算时间紧迫性
//     const float time_ratio = ddl_remaining / total_duration;
//     const float time_pressure = 1.0f / (ddl_remaining + 1); // 剩余时间越少压力越大

//     // 强化时间主导的权重计算（S型曲线）
//     const float dynamic_weight = 0.7f + 0.3f * (1 - std::pow(time_ratio, 0.5f));

//     // 工作因子计算（仅作为次要因素）
//     const float complete_rate = std::clamp(complete_rate_by_pid[pid], 0.0f, 1.0f);
//     const float remaining_work = 1.0f - complete_rate;
//     float work_pressure = 0.0f;

//     if (auto &records = recent_record_by_pid[pid]; !records.empty())
//     {
//         // 取最后3个有效记录
//         const size_t start_idx = records.size() > 3 ? records.size() - 3 : 0;
//         float valid_speed_sum = 0.0f;
//         int valid_count = 0;

//         for (size_t i = start_idx; i < records.size(); ++i)
//         {
//             if (records[i].unified_speed > 0)
//             {
//                 valid_speed_sum += records[i].unified_speed;
//                 valid_count++;
//             }
//         }

//         if (valid_count > 0)
//         {
//             const float avg_speed = valid_speed_sum / valid_count;
//             work_pressure = remaining_work / (avg_speed * 3600); // 标准化为小时工作量
//         }
//     }

//     // 最终优先级计算（时间主导）
//     const float score = dynamic_weight * time_pressure * 100 + // 时间因子放大
//                         (1 - dynamic_weight) * work_pressure;

//     std::cout << "PID:" << pid
//               << " Time权重:" << dynamic_weight
//               << " Time因子:" << dynamic_weight * time_pressure * 100
//               << " Work因子:" << (1 - dynamic_weight) * work_pressure
//               << std::endl;
//     return score;
// }

float priority_score_with_random(float base)
{
    // 设置随机数生成器
    static std::random_device rd;
    static std::mt19937 gen(rd());

    // 定义正态分布，均值为0，标准差为base的30%
    std::normal_distribution<float> dist(0.0f, base * 0.3f);

    // 生成随机扰动
    float perturbation = dist(gen);

    // 确保扰动不超过±30%的范围（可选）
    perturbation = std::max(-base * 0.3f, std::min(base * 0.3f, perturbation));

    // 返回基础值加上扰动
    return base + perturbation;
}

std::string escape_json(const std::string &s)
{
    std::ostringstream o;
    for (auto c = s.cbegin(); c != s.cend(); c++)
    {
        switch (*c)
        {
        case '"':
            o << "\\\"";
            break;
        case '\\':
            o << "\\\\";
            break;
        case '\b':
            o << "\\b";
            break;
        case '\f':
            o << "\\f";
            break;
        case '\n':
            o << "\\n";
            break;
        case '\r':
            o << "\\r";
            break;
        case '\t':
            o << "\\t";
            break;
        default:
            if ('\x00' <= *c && *c <= '\x1f')
            {
                o << "\\u"
                  << std::hex << std::setw(4) << std::setfill('0') << (int)*c;
            }
            else
            {
                o << *c;
            }
        }
    }
    return o.str();
}

void request_LSTM_prediction()
{
    // 1. 构建包含所有PID数据的JSON数组
    std::stringstream json_payload;
    json_payload << "[";

    bool first_entry = true;
    for (const auto &entry : priority_by_pid)
    {
        pid_t pid = entry.first;

        // 如果不是第一个条目，添加逗号分隔
        if (!first_entry)
        {
            json_payload << ",";
        }
        first_entry = false;

        // 提取数据
        std::string start_time = time_to_string(startTime_by_pid[pid]);
        std::string end_time = time_to_string(endTime_by_pid[pid]);

        // 构建单个PID的JSON对象
        json_payload << "{"
                     << "\"PID\": \"" << pid << "\", "
                     << "\"Timestamp\": \"" << escape_json(time_to_string(time(0))) << "\", "
                     << "\"UnifiedSpeed\": " << unified_speed_by_pid[pid] << ", "
                     << "\"CompleteRate\": " << complete_rate_by_pid[pid] << ", "
                     << "\"StartTime\": \"" << escape_json(start_time) << "\", "
                     << "\"EndTime\": \"" << escape_json(end_time) << "\""
                     << "}";
    }
    json_payload << "]";

    // 2. 创建HTTP客户端
    httplib::Client cli("http://192.168.77.2:5000");

    // 打印即将发送的请求内容
    std::cout << "====== 请求内容 ======\n";
    std::cout << "URL: http://192.168.77.2:5000/predict\n";
    std::cout << "Headers:\n";
    std::cout << "  Content-Type: application/json\n";
    std::cout << "Body:\n"
              << json_payload.str() << "\n";
    std::cout << "=====================\n";

    // 3. 发送POST请求
    auto res = cli.Post("/predict", json_payload.str(), "application/json");
    // 4. 处理响应并更新优先级
    if (res && res->status == 200)
    {
        try
        {
            // 简单解析JSON响应（实际项目中应使用JSON库）
            std::string body = res->body;
            size_t start_pos = body.find("\"results\":[") + 10;
            size_t end_pos = body.rfind("]");

            if (start_pos != std::string::npos && end_pos != std::string::npos)
            {
                std::string results_str = body.substr(start_pos, end_pos - start_pos + 1);

                // 分割每个PID的结果
                size_t pos = 0;
                while ((pos = results_str.find("{\"PID\":", pos)) != std::string::npos)
                {
                    // 提取PID
                    size_t pid_start = results_str.find("\"", pos + 7) + 1;
                    size_t pid_end = results_str.find("\"", pid_start);
                    pid_t pid = std::stoi(results_str.substr(pid_start, pid_end - pid_start));

                    // 提取优先级
                    size_t pri_start = results_str.find("\"predicted_priority\":", pid_end) + 21;
                    size_t pri_end = results_str.find_first_of(",}", pri_start);
                    int priority = std::stoi(results_str.substr(pri_start, pri_end - pri_start));

                    // 更新映射
                    priority_by_pid[pid] = priority;

                    // 移动到下一个结果
                    pos = pri_end;
                }

                std::cout << "成功更新 " << priority_by_pid.size() << " 个PID的优先级" << std::endl;
            }
        }
        catch (const std::exception &e)
        {
            std::cerr << "解析响应失败: " << e.what() << std::endl;
        }
    }
    else
    {
        std::cerr << "请求失败: " << (res ? res->status : -1) << std::endl;
    }
}

// 更新优先队列
void update_priority_queue()
{
    cleanup_invalid_pids();
    int priority = 1;
    switch (PRIORITY_METHOD)
    {
    case 0:
        // for (auto it = priority_by_pid.begin(); it != priority_by_pid.end();)
        // {
        //     count++;
        //     pid_t current_pid = it->first;
        //     if (!is_pid_exists(current_pid))
        //     {
        //         it = priority_by_pid.erase(it);
        //     }
        //     else
        //     {
        //         priority_by_pid[current_pid] = count;
        //         ++it;
        //     }
        // }
        // break;

        // 方法 0: 按插入顺序分配优先级（FIFO）
        for (auto &entry : priority_by_pid)
        {
            entry.second = priority++;
        }
        break;
    case 1:
    {
        // 方法 1: 按评分分配优先级（得分越高，优先级数值越低）
        std::vector<std::pair<pid_t, float>> sorted_pids;
        for (const auto &entry : priority_by_pid)
        {
            pid_t pid = entry.first;
            float score = priority_score_percent(pid); // 计算评分
            score_by_pid[pid] = score;
            if (score >= 0)
            { // 忽略无效评分
                sorted_pids.emplace_back(pid, score);
            }
        }

        // 按评分降序排序（评分高的在前）
        std::sort(sorted_pids.begin(), sorted_pids.end(),
                  [](const auto &a, const auto &b)
                  {
                      return a.second > b.second;
                  });

        for (const auto &pair : sorted_pids)
        {
            priority_by_pid[pair.first] = priority++;
        }
        break;
    }
    case 2:
    {
        request_LSTM_prediction();
    }
    case 3:
    {
        std::vector<std::pair<pid_t, float>> sorted_pids;
        for (const auto &entry : priority_by_pid)
        {
            pid_t pid = entry.first;
            float score = priority_score_with_random(pid); // 计算评分增加扰动
            score_by_pid[pid] = score;
            if (score >= 0)
            { // 忽略无效评分
                sorted_pids.emplace_back(pid, score);
            }
        }

        // 按评分降序排序（评分高的在前）
        std::sort(sorted_pids.begin(), sorted_pids.end(),
                  [](const auto &a, const auto &b)
                  {
                      return a.second > b.second;
                  });

        for (const auto &pair : sorted_pids)
        {
            priority_by_pid[pair.first] = priority++;
        }
        break;
    }
    default:
        for (auto &entry : priority_by_pid)
        {
            entry.second = priority++;
        }
        break;
    }
}

void add_2_priority_queue(int pid)
{
    if (priority_by_pid.find(pid) == priority_by_pid.end())
    {
        priority_by_pid[pid] = -1;
    }
    update_priority_queue();
}

void printTimeRecord(const TimeRecord &record)
{
    std::cout << "  Kernel Sum: " << record.kernel_sum
              << ", Thread Sum: " << record.thread_sum << std::endl;
}

void printRecentRecords(const std::map<pid_t, std::deque<TimeRecord>> &recent_record_by_pid)
{
    for (const auto &entry : recent_record_by_pid)
    {
        pid_t pid = entry.first;                              // 获取 pid
        const std::deque<TimeRecord> &records = entry.second; // 获取 deque

        std::cout << "PID: " << pid << std::endl;
        for (const auto &record : records)
        {
            printTimeRecord(record); // 打印每个 TimeRecord
        }
        std::cout << "---------------------" << std::endl;
    }
}

// 时间戳转字符串（格式：YYYY-MM-DD HH:MM:SS）
std::string time_to_string(std::time_t timestamp)
{
    struct tm *timeinfo;
    char buffer[20];
    timeinfo = std::localtime(&timestamp);
    strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", timeinfo);
    return std::string(buffer);
}

// 写入CSV函数
void write_2_csv(pid_t pid)
{
    // 检查PID是否在所有map中存在
    if (!priority_by_pid.count(pid) ||
        !startTime_by_pid.count(pid) ||
        !endTime_by_pid.count(pid) ||
        !unified_speed_by_pid.count(pid) ||
        !complete_rate_by_pid.count(pid) ||
        !score_by_pid.count(pid))
    {
        std::cerr << "PID " << pid << " data incomplete, skip writing." << std::endl;
        return;
    }

    // 打开文件（追加模式）
    const std::string filename = "./process_data.csv";
    std::ofstream outfile;
    outfile.open(filename, std::ios::app); // 追加模式

    // 如果文件为空，写入表头
    if (std::filesystem::exists(filename) && std::filesystem::file_size(filename) == 0)
    {
        outfile << "PID,Priority,StartTime,EndTime,UnifiedSpeed,CompleteRate,Timestamp,Score\n";
    }

    // 提取数据
    int priority = priority_by_pid[pid];
    std::string start_time = time_to_string(startTime_by_pid[pid]);
    std::string end_time = time_to_string(endTime_by_pid[pid]);
    float speed = unified_speed_by_pid[pid];
    float rate = complete_rate_by_pid[pid];
    float score = score_by_pid[pid];

    // 获取当前时间戳
    time_t now = time(0);
    std::string timestamp = time_to_string(now);

    // 写入数据
    outfile << pid << ","
            << priority << ","
            << "\"" << start_time << "\","
            << "\"" << end_time << "\","
            << std::fixed << std::setprecision(6) << speed << ","
            << std::fixed << std::setprecision(6) << rate << ","
            << "\"" << timestamp << "\","
            << std::fixed << std::setprecision(6) << score << "\n";

    outfile.close();
}

void write_2_csv_complete(pid_t pid)
{
    // 打开文件（追加模式）
    const std::string filename = "./process_data.csv";
    std::ofstream outfile;
    outfile.open(filename, std::ios::app); // 追加模式
    // 如果文件为空，写入表头
    if (std::filesystem::exists(filename) && std::filesystem::file_size(filename) == 0)
    {
        outfile << "PID,Priority,StartTime,EndTime,UnifiedSpeed,CompleteRate,Timestamp,Score\n";
    }
    // 提取数据
    int priority = -1;
    std::string start_time = time_to_string(startTime_by_pid[pid]);
    std::string end_time = time_to_string(endTime_by_pid[pid]);
    float speed = 0.0f;
    float rate = 100.0f;
    // 获取当前时间戳
    time_t now = time(0);
    std::string timestamp = time_to_string(now);

    // 写入数据
    outfile << pid << ","
            << priority << ","
            << "\"" << start_time << "\","
            << "\"" << end_time << "\","
            << std::fixed << std::setprecision(6) << speed << ","
            << std::fixed << std::setprecision(6) << rate << ","
            << "\"" << timestamp << "\","
            << std::fixed << std::setprecision(6) << 0.0 << "\n";

    outfile.close();
}

void receiveAndQueueRecord(int msgid)
{
    TimeRecord time_record;
    // todo 先用index赋值endtime
    int index = 0;
    while (true)
    {
        receiveRecord(msgid, &time_record);
        if (time_record.sender_pid != 0)
        {
            // std::cout << "[receiveRecord] i:"<<i<<std::endl;

            // 如果是一个新任务，新建缓存队列、计算队列和优先级
            // todo: 结合平台对endTime赋值
            if (record_by_pid.find(time_record.sender_pid) == record_by_pid.end())
            {
                // 缓存队列和计算队列
                record_by_pid[time_record.sender_pid] = std::queue<TimeRecord>();
                recent_record_by_pid[time_record.sender_pid] = std::deque<TimeRecord>();
                add_2_priority_queue(time_record.sender_pid);
                // 获取新任务的开始时间
                auto now = std::chrono::system_clock::now();
                std::time_t timestamp = std::chrono::system_clock::to_time_t(now);
                startTime_by_pid[time_record.sender_pid] = timestamp;

                int end_time = (index < endTimes.size()) ? endTimes[index] : 5000;
                endTime_by_pid[time_record.sender_pid] = startTime_by_pid[time_record.sender_pid] + endTimes[index];
                std::cout << "index " << index << " endtime " << endTimes[index] << std::endl;
                index++;
            }
            unified_speed_by_pid[time_record.sender_pid] = time_record.unified_speed;
            complete_rate_by_pid[time_record.sender_pid] = time_record.complete_rate;
            // 只进缓存队列
            record_by_pid[time_record.sender_pid].push(time_record);
            std::cout << " complete_rate " << time_record.complete_rate << " unified_speed " << time_record.unified_speed << std::endl;
        }
        // 100ms
        std::this_thread::sleep_for(std::chrono::microseconds(100000));
    }
}

void processRecord(const TimeRecord &time_record, long &total_thread_num)
{
    // std::cout << "[processTask] kernel_sum: " << time_record.kernel_sum << std::endl;
    // std::cout << "[processTask] thread_sum: " << time_record.thread_sum << std::endl;
    total_thread_num += time_record.thread_sum;
}

void slowDecrease(int &delay)
{
    if (delay >= 10)
    {
        delay -= delay / 10;
    }
    else if (delay > 0)
    {
        delay -= 1;
    }
}

void slowIncrease(int &delay)
{
    if (delay >= 10)
    {
        delay += delay / 10;
    }
    else if (delay > 0)
    {
        delay += 1;
    }
}

void quickDecrease(int &delay)
{
    delay /= 2;
}

void quickIncrease(int &delay)
{
    if (delay != 0)
    {
        delay *= 2;
    }
    else
    {
        delay += 1;
    }
}

// 计算pid 10个时间片内的平均速率
long avege_speed_10(int pid)
{
    long sum = 0;
    int count = 0;
    for (size_t i = 0; i < recent_record_by_pid[pid].size(); ++i)
    {
        count++;
        sum += recent_record_by_pid[pid][i].thread_sum;
        // 最多计算10个时间片
        if (count == 10)
        {
            break;
        }
    }
    // std::cout << "sum " << sum << " count " << count << std::endl;
    if (count > 0)
    {
        return sum / count;
    }
    else
    {
        return sum;
    }
}

// 计算pid 5个时间片内的平均速率
long avege_speed_5(int pid)
{
    long sum = 0;
    int count = 0;
    for (size_t i = 0; i < recent_record_by_pid[pid].size(); ++i)
    {
        if (i < 5)
        {
            continue;
        }
        else
        {
            count++;
            sum += recent_record_by_pid[pid][i].thread_sum;
        }
    }
    // std::cout << "sum " << sum << " count " << count << std::endl;
    if (count > 0)
    {
        return sum / count;
    }
    else
    {
        return sum;
    }
}

long last_speed(int pid)
{
    if (!recent_record_by_pid[pid].empty())
    {
        return recent_record_by_pid[pid].back().thread_sum; // 使用 back() 方法
    }
    else
    {
        return 0; // 或处理空值的逻辑
    }
}

// 计算低优先级的delay变化策略
int IncreaseOrDecrease(int hp_pid)
{
    long ave_speed_10 = avege_speed_10(hp_pid);
    long ave_speed_5 = avege_speed_5(hp_pid);
    long l_speed = last_speed(hp_pid);
    int gpu_util = get_gpu0_utilization();
    if (topSpeed_by_pid.find(hp_pid) == topSpeed_by_pid.end())
    {
        topSpeed_by_pid[hp_pid] = l_speed;
    }

    if (ave_speed_5 == 0)
    {
        ave_speed_5 = l_speed;
    }

    // 更新topspeed
    if (l_speed > topSpeed_by_pid[hp_pid])
    {
        topSpeed_by_pid[hp_pid] = l_speed;
    }

    std::cout << "topSpeed " << topSpeed_by_pid[hp_pid] << " lspeed " << l_speed << std::endl;

    // if (l_speed == 0)
    // {
    //     return 3;
    // }

    if (gpu_util < 80)
    {
        return 0;
    }

    if ((double(topSpeed_by_pid[hp_pid]) - double(l_speed)) / double(topSpeed_by_pid[hp_pid]) >= 0.2)
    {
        return 1;
    }

    // std::cout << "hp_pid " << hp_pid << " avege_speed_10 " << ave_speed_10 << " ave_speed_5 " << ave_speed_5 << " last_speed " << l_speed << std::endl;
    if (ave_speed_10 > l_speed && ave_speed_10 > ave_speed_5 && ave_speed_5 > l_speed)
    {
        // 速度降低超过一定阈值 / 和top speed比较
        // std::cout << "topSpeed " << topSpeed << std::endl;
        return 1;
    }
    else if (ave_speed_10 > l_speed)
    {
        // std::cout << "sincrease" << std::endl;
        return 2;
    }
    else
    {
        // std::cout << "decrease" << std::endl;
        return 0;
    }
}

void processQueue(int shmid)
{
    int delay = 30;
    int tpc_limit = 16;
    int hp_pid = 0;
    // long count = 0;
    // 每次循环开启新的时间片
    while (true)
    {

        // 获取GPU物理信息
        // std::map<std::string, std::string> gpu_info = metrics_query();
        // 目前需要SMOCC
        // std::string key = "SMOCC";
        // std::string SMOCC_str = gpu_info[key];
        // double SMOCC = std::stod(SMOCC_str);
        // std::cout <<"SMOCC "<< SMOCC << std::endl;
        ctl_info control_info;
        // 遍历所有的pid对应的任务队列
        pid_t pid;
        long total_thread_num;
        // if (count % 10 == 0)
        // {
        //     update_priority_queue();
        // }
        update_priority_queue();
        for (auto &entry : priority_by_pid)
        {
            pid = entry.first;
            std::queue<TimeRecord> &record_queue = record_by_pid[pid];
            TimeRecord time_record;

            // 记录运行数据
            write_2_csv(pid);

            // 如果队列不为空，则取出任务处理
            while (!record_queue.empty())
            {
                time_record = record_queue.front();
                record_queue.pop();
                // 如果计算队列不满10个时间片的数据直接push，如果满了10个就push一个pop一个time_record
                recent_record_by_pid[pid].push_back(time_record);
                if (recent_record_by_pid[pid].size() > 10)
                {
                    recent_record_by_pid[pid].pop_front();
                }
                processRecord(time_record, total_thread_num); // 处理任务
            }
            if (priority_by_pid[pid] == 1)
            {
                // 如果是高优先级
                control_info.add_info(pid, 0, 0, 0);
                if (hp_pid != pid)
                {
                    // 高优先级更改，更新delay
                    delay = 30;
                    tpc_limit = 16;
                    hp_pid = pid;
                }
            }
            else
            {
                int decision = IncreaseOrDecrease(hp_pid);
                // printRecentRecords(recent_record_by_pid);
                if (decision == 1)
                {
                    if (delay < 600)
                    {
                        quickIncrease(delay);
                    }
                    else
                    {
                        slowIncrease(delay);
                    }
                    if (tpc_limit > 4)
                    {
                        tpc_limit -= 1;
                    }
                }
                else if (decision == 2)
                {
                    slowIncrease(delay);
                    if (tpc_limit > 4)
                    {
                        tpc_limit -= 1;
                    }
                }
                else if (decision == 3)
                {
                    quickDecrease(delay);
                    if (tpc_limit < 26)
                    {
                        tpc_limit += 1;
                    }
                }
                else
                {
                    slowDecrease(delay);
                    if (tpc_limit < 26)
                    {
                        tpc_limit += 1;
                    }
                }
                // control_info.add_info(pid, delay, SMOCC, 0);
                control_info.add_info(pid, delay, tpc_limit, 0);
            }
        }
        write_to_shared_memory_ctl_info(shmid, control_info);
        control_info.print_info();
        // std::cout << "total thread num " << total_thread_num << std::endl;
        total_thread_num = 0;
        std::this_thread::sleep_for(std::chrono::microseconds(500000));
    }
}

void handleExitSignal(int signal)
{
    std::cout << "Caught signal " << signal << ", exit." << std::endl;
    exit(0);
}

int main(int argc, char *argv[])
{

    // 处理命令行参数
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <end_time1> [end_time2 ...]" << std::endl;
        return 1;
    }

    // 将参数转换为整数并存入 vector
    for (int i = 1; i < argc; ++i)
    {
        try
        {
            endTimes.push_back(std::stoi(argv[i]));
        }
        catch (const std::exception &e)
        {
            std::cerr << "Invalid end time: " << argv[i] << std::endl;
            return 1;
        }
    }

    pid_t main_pid = getppid(); // 获取父进程PID，即主进程
    signal(SIGINT, handleExitSignal);

    std::cout << "Scheduler waiting for tasks..." << std::endl;

    resetMQ();

    int msgid = getMQ();

    resetSHM();

    int shmid = getSHM();

    std::cout << "Message Queue ID: " << msgid << std::endl;
    std::cout << "SHM ID: " << shmid << std::endl;

    // while (true)
    // {

    //     CUDATask task;
    //     receiveTask(msgid,&task);

    //     std::cout << "Received task, processing..." << std::endl;
    //     processTask(task);
    //     std::cout << "Task submitted by process PID: " << task.sender_pid << std::endl;
    //     std::cout << "Received task of type: " << getTaskTypeName(task.task_type) << std::endl;
    // }

    std::thread receiver_thread(receiveAndQueueRecord, msgid);

    std::thread processor_thread(processQueue, shmid);

    // 等待线程结束
    receiver_thread.join();
    processor_thread.join();

    return 0;
}

// test

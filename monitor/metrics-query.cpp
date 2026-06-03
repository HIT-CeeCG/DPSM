#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <memory>
#include <nlohmann/json.hpp>

#include <sstream>

#include <chrono>

using json = nlohmann::json;

std::string run_dcgmi_command() {
    // 使用 dcgmi dmon 命令获取 GPU 数据
    std::string command = "dcgmi dmon -i 0 -e 1002,1003,1005,1011,1012,1009,1010 -d 1 -c 1";
    std::array<char, 128> buffer;
    std::string result = "";
    std::shared_ptr<FILE> pipe(popen(command.c_str(), "r"), fclose);
    
    if (!pipe) {
        throw std::runtime_error("popen failed!");
    }

    while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
        result += buffer.data();
    }

    return result;
}

std::map<std::string, std::string> parse_gpu_data(const std::string& raw_data) {
    std::map<std::string, std::string> gpu_data;

    // 解析 raw_data 输出
    std::istringstream stream(raw_data);
    std::string line;

    while (std::getline(stream, line)) {
        // 忽略非 GPU 数据行
        if (line.find("GPU") == std::string::npos) continue;

        // 分割行数据
        std::istringstream line_stream(line);
        std::string gpu_id;
        double SMACT, SMOCC, DRAMA, NVLTX, NVLRX, PCITX, PCIRX;

        line_stream >> gpu_id >> SMACT >> SMOCC >> DRAMA >> NVLTX >> NVLRX >> PCITX >> PCIRX;

        // 存储数据到 map
        gpu_data["gpu_id"] = gpu_id;
        gpu_data["SMACT"] = std::to_string(SMACT);
        gpu_data["SMOCC"] = std::to_string(SMOCC);
        gpu_data["DRAMA"] = std::to_string(DRAMA);
        gpu_data["NVLTX"] = std::to_string(NVLTX);
        gpu_data["NVLRX"] = std::to_string(NVLRX);
        gpu_data["PCITX"] = std::to_string(PCITX);
        gpu_data["PCIRX"] = std::to_string(PCIRX);
    }

    return gpu_data;
}

std::map<std::string, std::string> metrics_query() {
    std::map<std::string, std::string> gpu_data;
    try {
        auto start = std::chrono::high_resolution_clock::now();

        std::string raw_data = run_dcgmi_command();
        // std::cout<< raw_data << std::endl;
        std::map<std::string, std::string> gpu_data = parse_gpu_data(raw_data);

        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> duration = end - start;

        // std::cout << "Execution time: " << duration.count() << " seconds" << std::endl;
        
        // std::cout << "GPU Data:" << std::endl;
        // for (const auto& entry : gpu_data) {
        //     std::cout << entry.first << ": " << entry.second << std::endl;
        // }

        return gpu_data;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return std::map<std::string, std::string>();
    }

}

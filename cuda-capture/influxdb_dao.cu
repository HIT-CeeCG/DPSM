#include <curl/curl.h>
#include <nlohmann/json.hpp>
#include <unistd.h>
#include <fmt/format.h>

#include "cuda_task.cu"

constexpr auto INFLUXDB_URL = "http://localhost:8086";
constexpr auto INFLUXDB_DATABASE = "time_record";

static size_t WriteCallback(void* /*contents*/, size_t size, size_t nmemb, void* /*userp*/) {
    return size * nmemb;
}

int getProcessID() {
    #ifdef _WIN32
        return static_cast<int>(GetCurrentProcessId());
    #else
        return static_cast<int>(getpid());
    #endif
}

void writeToInfluxDB(const TimeRecord& record) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "CURL初始化失败" << std::endl;
        return;
    }

    // 构造Line Protocol数据格式
    auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    
        std::string data = fmt::format(
            "cuda_metrics pid={},kernel_sum={},thread_sum={} {}",
            getProcessID(),
            record.kernel_sum,
            record.thread_sum,
            timestamp
        );
    // // 设置CURL选项
    // std::string url = fmt::format(
    //     "{}/api/v2/write?bucket={}&precision=ns",
    //     INFLUXDB_URL,
    //     INFLUXDB_BUCKET
    // );

    // 设置v1版本API地址
    std::string url = fmt::format(
        "{}/write?db={}",
        INFLUXDB_URL,
        INFLUXDB_DATABASE
    );
    
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: text/plain; charset=utf-8");
    headers = curl_slist_append(headers, "Accept: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, data.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);

    // 执行请求
    CURLcode res = curl_easy_perform(curl);
    if (res != CURLE_OK) {
        std::cerr << "CURL请求失败: " << curl_easy_strerror(res) << std::endl;
    }

    // 清理
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
}

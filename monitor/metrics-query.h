#ifndef METRICS_QUERY_H
#define METRICS_QUERY_H

#include <iostream>
#include <map>
#include <string>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

std::string run_dcgmi_command();

// metrics_query 函数声明
std::map<std::string, std::string> metrics_query();

#endif // METRICS_QUERY_H

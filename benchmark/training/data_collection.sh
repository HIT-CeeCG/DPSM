#!/bin/bash

max_concurrent=4

input_file="all_concurrent_combinations.csv"
execution_log="/home/yongfuzhen/GPU-Sharing/benchmark/training/execution.log"  # 执行记录文件
ddl_coefficients=(1.15 1.7 2.0 3.0)  # DDL计算系数

declare -A dict=(
    ["MobileNet"]="/home/yongfuzhen/GPU-Sharing/benchmark/training/MobileNet"
    ["ShuffleNet"]="/home/yongfuzhen/GPU-Sharing/benchmark/training/ShuffleNet"
    ["ResNet50"]="/home/yongfuzhen/GPU-Sharing/benchmark/training/ResNet50"
    ["ResNet101"]="/home/yongfuzhen/GPU-Sharing/benchmark/training/ResNet101"
    ["Bert"]="/home/yongfuzhen/GPU-Sharing/benchmark/training/bert"
)

if ! command -v jq &> /dev/null; then
    echo "正在安装jq..."
    sudo apt-get install -y jq
fi

# 初始化执行记录文件
if [ ! -f "$execution_log" ]; then
    touch "$execution_log"
fi

# 检查是否已执行过相同配置
has_been_executed() {
    local model=$1
    local batch=$2
    local epoch=$3
    
    # 检查记录文件中是否已有相同配置
    grep -q "Model: $model, Batch: $batch, Epoch: $epoch" "$execution_log"
    return $?
}

extract_time() {
    local model=$1
    local log_path="${dict[$model]}/log.log"
    
    if [[ ! -f "$log_path" ]]; then
        echo "Error: Log file not found for model $model"
        return 1
    fi

    # Extract the Time value from the last log entry
    time_value=$(grep "Total training time:" "$log_path" | tail -n 1 | awk -F 'Total training time: ' '{print $2}' | awk '{print $1}')
    echo "$time_value"
}


# 记录执行信息
log_execution() {
    local model=$1
    local batch=$2
    local epoch=$3
    local extracted_time=$(extract_time "$model")
    echo "Model: $model, Batch: $batch, Epoch: $epoch, Time: $extracted_time" >> "$execution_log"
}

# 处理单个模型的函数
do_single_model() {
    local model=$1
    local batch=$2
    local epoch=$3
    
    echo "  - $model start"
    model_path="${dict[$model]}"
    
    if [ -z "$model_path" ]; then
        echo "错误: 未找到模型 $model 的路径"
        return 1
    fi
    
    if [ -d "$model_path" ]; then
        echo "    进入目录: $model_path"
        cd "$model_path" || { echo "无法进入目录 $model_path"; return 1; }
        
        if [ -z "$batch" ] || [ -z "$epoch" ]; then
            echo "    错误: 未找到$model的batch_size或epochs配置"
            cd - > /dev/null
            return 1
        fi
        
        echo "    参数: batch_size=$batch, epochs=$epoch"
        
        # 检查是否已执行过相同配置
        if has_been_executed "$model" "$batch" "$epoch"; then
            echo "    跳过: 相同配置已执行过"
            cd - > /dev/null
            return 0
        fi
        
        # 执行训练命令
        echo "    执行: python train.py --batch_size $batch --epochs $epoch"
        python train.py --batch_size "$batch" --epochs "$epoch" > /dev/null 2>&1
        
        # 记录执行信息
        log_execution "$model" "$batch" "$epoch"
        
        cd - > /dev/null
    else
        echo "    警告: 目录不存在 - $model_path"
        return 1
    fi
    
    return 0
}

# 检查是否已执行过相同配置
has_been_executed_combo() {
    local -n models=$1
    local -n batch_map_1=$2
    local -n epoch_map_1=$3
    
    # 构建模型列表模式
    local model_pattern="{"
    for model in "${models[@]}"; do
        model_pattern+="$model,"
    done
    model_pattern="${model_pattern%,}}"

    # 构建批次列表模式
    local batch_pattern="{"
    for model in "${models[@]}"; do
        batch_pattern+="${batch_map_1[$model]},"
    done
    batch_pattern="${batch_pattern%,}}"

    # 构建epoch列表模式
    local epoch_pattern="{"
    for model in "${models[@]}"; do
        epoch_pattern+="${epoch_map_1[$model]},"
    done
    epoch_pattern="${epoch_pattern%,}}"

    # 组合完整匹配模式
    local full_pattern="Combo Models: $model_pattern, Batches: $batch_pattern, Epochs: $epoch_pattern"

    # 检查日志文件
    grep -qF "$full_pattern" "$execution_log"
    return $?
}


# 记录执行信息
log_execution_combo() {
    local -n models_log=$1
    local -n batch_map_log=$2
    local -n epoch_map_log=$3
    
    # 准备各部分数据
    local model_list=""
    local batch_list=""
    local epoch_list=""
    local time_list=""
    
    # 收集每个模型的信息
    for model_log in "${models_log[@]}"; do
        local batch_log=${batch_map_log["$model_log"]}
        local epoch_log=${epoch_map_log["$model_log"]}
        local extracted_time=$(extract_time "$model_log")
        
        model_list+="${model_list:+,}$model_log"
        batch_list+="${batch_list:+,}$batch_log"
        epoch_list+="${epoch_list:+,}$epoch_log"
        time_list+="${time_list:+,}$extracted_time"
    done
    
    # 写入单行格式
    echo "Combo Models: {$model_list}, Batches: {$batch_list}, Epochs: {$epoch_list}, Times: {$time_list}" >> "$execution_log"
}

do_single_model_in_combo(){
    local model=$1
    local batch=$2
    local epoch=$3
    
    echo "  - $model start"
    model_path="${dict[$model]}"
    
    if [ -z "$model_path" ]; then
        echo "错误: 未找到模型 $model 的路径"
        return 1
    fi
    
    if [ -d "$model_path" ]; then
        echo "    进入目录: $model_path"
        cd "$model_path" || { echo "无法进入目录 $model_path"; return 1; }
        
        if [ -z "$batch" ] || [ -z "$epoch" ]; then
            echo "    错误: 未找到$model的batch_size或epochs配置"
            cd - > /dev/null
            return 1
        fi
        
        echo "    参数: batch_size=$batch, epochs=$epoch"
                
        # 执行训练命令
        echo "    执行: python train.py --batch_size $batch --epochs $epoch"
        python train.py --batch_size "$batch" --epochs "$epoch" > /dev/null 2>&1
        
        cd - > /dev/null
    else
        echo "    警告: 目录不存在 - $model_path"
        return 1
    fi
    
    return 0
}

# 并发执行模型组合的函数
do_combo_model() {
    local -n models_ref=$1  # 传入模型数组的引用
    local -n batch_map_ref=$2  # 传入batch_size映射的引用
    local -n epoch_map_ref=$3  # 传入epoch映射的引用
    local pids=()  # 存储后台进程ID
    local count=0  # 当前并发计数
    # 检查是否已执行过相同配置
    if has_been_executed_combo models_ref batch_map_ref epoch_map_ref; then
        echo "    跳过: 相同配置已执行过"
        cd - > /dev/null
        return 0
    fi

    
    for model in "${models_ref[@]}"; do
        # 获取当前模型的batch_size和epochs
        current_batch=${batch_map_ref["$model"]}
        current_epoch=${epoch_map_ref["$model"]}
        
        # 调用处理单个模型的函数（后台执行）
        do_single_model_in_combo "$model" "$current_batch" "$current_epoch" &
        pids+=($!)
        ((count++))
        
        # 控制并发数
        if (( count % max_concurrent == 0 )); then
            wait  # 等待当前批次完成
        fi
    done
    
    # 等待所有后台进程完成
    wait "${pids[@]}"
    log_execution_combo models_ref batch_map_ref epoch_map_ref
}

# 检查是否已执行过相同配置
has_been_executed_combo_scheduler() {
    local -n models=$1
    local -n batch_map_1=$2
    local -n epoch_map_1=$3
    local -n ddl_args_1=$3
    
    # 构建模型列表模式
    local model_pattern="{"
    for model in "${models[@]}"; do
        model_pattern+="$model,"
    done
    model_pattern="${model_pattern%,}}"

    # 构建批次列表模式
    local batch_pattern="{"
    for model in "${models[@]}"; do
        batch_pattern+="${batch_map_1[$model]},"
    done
    batch_pattern="${batch_pattern%,}}"

    # 构建epoch列表模式
    local epoch_pattern="{"
    for model in "${models[@]}"; do
        epoch_pattern+="${epoch_map_1[$model]},"
    done
    epoch_pattern="${epoch_pattern%,}}"

    # 构建DDL参数模式
    local ddl_pattern="{"
    for ddl in "${ddl_args_1[@]}"; do
        ddl_pattern+="$ddl,"
    done
    ddl_pattern="${ddl_pattern%,}}"

    # 组合完整匹配模式
    local full_pattern="Scheduler Models: $model_pattern, Batches: $batch_pattern, Epochs: $epoch_pattern"

    # 检查日志文件
    grep -qF "$full_pattern" "$execution_log"
    return $?

}


# 记录执行信息
log_execution_combo_scheduler() {
    local -n models_log=$1
    local -n batch_map_log=$2
    local -n epoch_map_log=$3
    local -n ddl_args_log=$4
    
    # 准备各部分数据
    local model_list=""
    local batch_list=""
    local epoch_list=""
    local time_list=""
    local ddl_list=""
    
    # 收集每个模型的信息
    for model_log in "${models_log[@]}"; do
        local batch_log=${batch_map_log["$model_log"]}
        local epoch_log=${epoch_map_log["$model_log"]}
        local extracted_time=$(extract_time "$model_log")
        
        model_list+="${model_list:+,}$model_log"
        batch_list+="${batch_list:+,}$batch_log"
        epoch_list+="${epoch_list:+,}$epoch_log"
        time_list+="${time_list:+,}$extracted_time"
    done

    # 收集DDL参数
    for ddl in "${ddl_args_log[@]}"; do
        ddl_list+="${ddl_list:+,}$ddl"
    done
    
    # 写入单行格式
    echo "Scheduler Models: {$model_list}, Batches: {$batch_list}, Epochs: {$epoch_list}, Times: {$time_list}, DDL: {$ddl_list}" >> "$execution_log"
}

do_single_model_in_combo_with_scheduler(){
    local model=$1
    local batch=$2
    local epoch=$3
    
    echo "  - $model start"
    model_path="${dict[$model]}"
    
    if [ -z "$model_path" ]; then
        echo "错误: 未找到模型 $model 的路径"
        return 1
    fi
    
    if [ -d "$model_path" ]; then
        echo "    进入目录: $model_path"
        cd "$model_path" || { echo "无法进入目录 $model_path"; return 1; }
        
        if [ -z "$batch" ] || [ -z "$epoch" ]; then
            echo "    错误: 未找到$model的batch_size或epochs配置"
            cd - > /dev/null
            return 1
        fi
        
        echo "    参数: batch_size=$batch, epochs=$epoch"
                
        # 执行训练命令
        echo "    执行: LD_PRELOAD=/home/yongfuzhen/GPU-Sharing/cuda-capture/libcuda_intercept_lib.so python train.py --batch_size $batch --epochs $epoch"
        LD_PRELOAD=/home/yongfuzhen/GPU-Sharing/cuda-capture/libcuda_intercept_lib.so python train.py --batch_size "$batch" --epochs "$epoch" > /dev/null 2>&1
        
        cd - > /dev/null
    else
        echo "    警告: 目录不存在 - $model_path"
        return 1
    fi
    
    return 0
}

# 从执行记录中获取基础执行时间（秒）
get_base_execution_time() {
    local model=$1
    local batch=$2
    local epoch=$3
    
     # 从日志中提取时间数值（单位：秒）
    #echo "Get base time Model: $model, Batch: $batch, Epoch: $epoch"
    local time_value=$(grep "Model: $model, Batch: $batch, Epoch: $epoch" "$execution_log" | \
        tail -1 | awk -F'Time: ' '{print $2}')
    
    if [ -z "$time_value" ]; then
        echo "警告: 未找到$model的基础执行时间，使用默认值3600秒" >&2
        echo 3600  # 默认1小时
    else
        echo "$time_value"
    fi
}

calculate_ddl() {
    local -n input_models=$1
    local -n input_batch_map=$2
    local -n input_epoch_map=$3
    
    declare -A ddl_durations  # 存储每个模型的DDL时长
    local ddl_args=()         # 存储DDL时长参数
    
    local model_count=${#input_models[@]}
    
    # 1. 首先选择前model_count个系数
    local selected_coeffs=("${ddl_coefficients[@]:0:$model_count}")
    
    # 2. 随机打乱这些选中的系数
    # selected_coeffs=($(shuf -e "${selected_coeffs[@]}"))
    
    # 3. 为每个模型计算DDL时长
    for ((i=0; i<model_count; i++)); do
        local model=${input_models[$i]}
        local batch=${input_batch_map["$model"]}
        local epoch=${input_epoch_map["$model"]}
        local coeff=${selected_coeffs[$i]}
        
        # 获取基础执行时间（秒）
        local base_time=$(get_base_execution_time "$model" "$batch" "$epoch")
        
        # 计算DDL时长 = 基础时间 × 系数
        local ddl_duration=$(echo "$base_time * $coeff" | bc)
        ddl_durations["$model"]=$ddl_duration
        ddl_args+=("$ddl_duration")
        
        # echo "    $model: 基础时间=${base_time}s, 系数=${coeff}, DDL时长=${ddl_duration}秒"
    done
    
    # 返回DDL时长数组
    echo "${ddl_args[@]}"
}

do_combo_model_with_scheduler() {
    local -n models_ref=$1
    local -n batch_map_ref=$2
    local -n epoch_map_ref=$3
    
    local ddl_args=($(calculate_ddl models_ref batch_map_ref epoch_map_ref))

    # 检查是否已执行过相同配置
    if has_been_executed_combo_scheduler models_ref batch_map_ref epoch_map_ref ddl_args; then
        echo "    跳过: 相同配置已执行过"
        cd - > /dev/null
        return 0
    fi
    
    # 进入调度目录
    local scheduler_dir="/home/yongfuzhen/GPU-Sharing/cuda-capture"
    cd "$scheduler_dir" || { echo "无法进入调度目录 $scheduler_dir"; return 1; }
    
    echo "启动调度器，DDL参数: ${ddl_args[*]}"
    # 启动调度器并传递DDL参数
    ./cuda_scheduler "${ddl_args[@]}" > /dev/null 2>&1 &
    # ./cuda_scheduler "${ddl_args[@]}" &
    local scheduler_pid=$!
    
    cd - > /dev/null
    
    local pids=()  # 存储后台进程ID
    local count=0  # 当前并发计数
    
    for model in "${models_ref[@]}"; do
        # 获取当前模型的batch_size和epochs
        current_batch=${batch_map_ref["$model"]}
        current_epoch=${epoch_map_ref["$model"]}
        
        # 调用处理单个模型的函数（后台执行）
        do_single_model_in_combo_with_scheduler "$model" "$current_batch" "$current_epoch" &
        pids+=($!)
        ((count++))
        
        # 控制并发数
        if (( count % max_concurrent == 0 )); then
            wait  # 等待当前批次完成
        fi

        sleep 10
    done
    
    # 等待所有后台进程完成
    wait "${pids[@]}"
    sleep 1
    kill "$scheduler_pid" 2>/dev/null
    wait "$scheduler_pid" 2>/dev/null  # 等待进程真正结束
    log_execution_combo_scheduler models_ref batch_map_ref epoch_map_ref ddl_args
}


# 处理CSV行的函数
process_csv_line() {
    local line="$1"
    
    # 提取模型组合（第一个字段）
    models=$(echo "$line" | awk -F',' '{print $1}')
    
    # 提取并修复batch_sizes JSON
    batch_sizes=$(echo "$line" | awk -F'"' '{print $2}' | sed "s/'/\"/g")
    
    # 提取并修复epochs JSON
    epochs=$(echo "$line" | awk -F'"' '{print $4}' | sed "s/'/\"/g")
    
    echo "模型组合: $models"

    # 显示配置信息
    echo "Batch Sizes:"
    echo "$batch_sizes" | jq -r 'to_entries[] | "  \(.key): \(.value)"'
    
    echo "Epochs:"
    echo "$epochs" | jq -r 'to_entries[] | "  \(.key): \(.value)"'
    
    echo "------------------------"
    
    # 将JSON转换为Bash关联数组
    declare -A batch_map
    while IFS="=" read -r key value; do
        batch_map["$key"]=$value
    done < <(echo "$batch_sizes" | jq -r 'to_entries[] | "\(.key)=\(.value)"')
    
    declare -A epoch_map
    while IFS="=" read -r key value; do
        epoch_map["$key"]=$value
    done < <(echo "$epochs" | jq -r 'to_entries[] | "\(.key)=\(.value)"')
    
    # 分割模型组合并执行训练
    IFS='+' read -ra model_array <<< "$models"

    # 单独执行测试
    for model in "${model_array[@]}"; do
        # 获取当前模型的batch_size和epochs
        current_batch=${batch_map["$model"]}
        current_epoch=${epoch_map["$model"]}
        
        # 调用处理单个模型的函数
        do_single_model "$model" "$current_batch" "$current_epoch"
    done
    # 并发执行测试
    do_combo_model model_array batch_map epoch_map

    # 并发调度测试
    do_combo_model_with_scheduler model_array batch_map epoch_map
    
}

# 读取文件并处理每一行
tail -n +2 "$input_file" | while IFS= read -r line; do
    process_csv_line "$line"
done
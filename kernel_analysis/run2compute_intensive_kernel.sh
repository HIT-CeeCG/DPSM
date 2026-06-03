#!/bin/bash

# 日志文件路径
LOG_DIR="./compute_logs"
mkdir -p "$LOG_DIR"  # 确保日志目录存在

# 获取当前最大的 ID 标号
latest_id=$(ls "$LOG_DIR" | grep -E '^log_[0-9]+\.txt$' | sed 's/log_\([0-9]\+\)\.txt/\1/' | sort -n | tail -1)
if [ -z "$latest_id" ]; then
  latest_id=0
fi

# 递增 ID 标号
new_id=$((latest_id + 1))

# 定义日志文件名
LOG_FILE="$LOG_DIR/log_${new_id}.txt"

# 启动 kernelX，并将输出重定向到日志文件
./compute_intensive_kernelX >> "$LOG_FILE" 2>&1  &

# 启动 kernelY，并将输出追加到同一个日志文件
./compute_intensive_kernelY >> "$LOG_FILE" 2>&1

echo "运行完成，日志已保存到: $LOG_FILE"
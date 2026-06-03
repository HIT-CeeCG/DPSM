import subprocess
import csv
import time
from datetime import datetime
import argparse

def get_gpu0_utilization():
    """获取 GPU0 的利用率数据"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True
        )
        # 提取 GPU0 的数据（index=0）
        for line in result.stdout.strip().split('\n'):
            if line.startswith('0,'):
                return line.split(',')[1].strip()
        return None
    except Exception as e:
        print(f"Error running nvidia-smi: {e}")
        return None

def write_to_csv(filename, data):
    """将数据追加到 CSV 文件"""
    with open(filename, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(data)

def monitor_gpu0(output_file, interval_sec=2):
    """定时监控 GPU0 的利用率"""
    # 初始化 CSV 文件（如果不存在）
    try:
        with open(output_file, 'x', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["timestamp", "gpu_index", "utilization_percent"])
    except FileExistsError:
        pass

    print(f"Monitoring GPU0 utilization. Saving to {output_file}. Press Ctrl+C to stop.")
    try:
        while True:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            utilization = get_gpu0_utilization()
            if utilization is not None:
                write_to_csv(output_file, [timestamp, "0", utilization])
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor GPU0 utilization using nvidia-smi")
    parser.add_argument("--output", default="gpu_utiliazton.csv", help="Output CSV file path")
    parser.add_argument("--interval", type=int, default=1, help="Polling interval in seconds")
    args = parser.parse_args()

    monitor_gpu0(args.output, args.interval)
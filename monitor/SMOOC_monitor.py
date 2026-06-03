import subprocess
import time
import csv
from datetime import datetime

def get_smooc_data():
    try:
        # 执行dcgmi命令并捕获输出
        result = subprocess.run(['dcgmi', 'dmon', '-i', '0', '-e', '1003', '-d', '1', '-c', '1'], 
                              capture_output=True, text=True, check=True)
        
        # 解析输出获取SMOOC值
        lines = result.stdout.strip().split('\n')
        
        # 调试输出
        print("Raw command output:")
        for line in lines:
            print(line)
        
        # 根据提供的格式解析数据
        if len(lines) >= 3:
            # 第三行包含GPU和SMOCC值
            gpu_line = lines[2].strip()
            parts = gpu_line.split()
            if len(parts) >= 3:
                return parts[2]  # 返回SMOCC值
        return None
    except subprocess.CalledProcessError as e:
        print(f"Error executing dcgmi command: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None

def main():
    csv_file = 'smooc_data.csv'
    header = ['Timestamp', 'SMOOC']
    
    # 创建CSV文件并写入表头
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
    
    print(f"Starting SMOOC monitoring. Data will be saved to {csv_file}")
    print("Press Ctrl+C to stop...")
    
    try:
        while True:
            # 获取当前时间戳
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # 获取SMOOC数据
            smooc = get_smooc_data()
            
            if smooc is not None:
                # 写入CSV文件
                with open(csv_file, mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([timestamp, smooc])
                
                print(f"[{timestamp}] SMOOC: {smooc}")
            else:
                print(f"[{timestamp}] Warning: No valid SMOOC data found")
                # 写入空值以保持时间序列完整
                with open(csv_file, mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([timestamp, 'N/A'])
            
            # 等待1秒
            time.sleep(1)
    
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user")

if __name__ == '__main__':
    main()
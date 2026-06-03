import subprocess
from influxdb import InfluxDBClient
import time

# 设置 InfluxDB 客户端连接参数
influxdb_host = 'localhost'
influxdb_port = 8086
influxdb_database = 'mydb'

# 创建 InfluxDB 客户端
client = InfluxDBClient(host=influxdb_host, port=influxdb_port)
client.switch_database(influxdb_database)

def collect_gpu_data():
    result = subprocess.run(
        ["dcgmi", "dmon", "-i", "0", "-e", "1002,1003,1005,1011,1012,1009,1010", "-d", "1", "-c", "1"], 
        stdout=subprocess.PIPE
    )
    
    output = result.stdout.decode('utf-8')
    
    data = {}
    lines = output.splitlines()
    for line in lines[2:]:
        fields = line.split()
        
        if len(fields) > 1 and fields[0] == 'GPU':  # 确保是 GPU 行
            data['gpu_id'] = fields[0]  # GPU ID (例如 'GPU 0')
            data['SMACT'] = float(fields[1])  # SMACT 数据
            data['SMOCC'] = float(fields[2])  # SMOCC 数据
            data['DRAMA'] = float(fields[3])  # DRAMA 数据
            data['NVLTX'] = float(fields[4])  # NVLTX 数据
            data['NVLRX'] = float(fields[5])  # NVLRX 数据
            data['PCITX'] = float(fields[6])  # PCITX 数据
            data['PCIRX'] = float(fields[7])  # PCIRX 数据
    
    return data

def write_to_influxdb(data):
    json_body = [
        {
            "measurement": "gpu_metrics",
            "tags": {
                "gpu_id": "0"
            },
            "fields": data
        }
    ]
    client.write_points(json_body)

def main():
    
    interval = 0.1
    
    while True:

        start_time = time.time()
        
        data = collect_gpu_data()

        timestamp = time.time()
        
        write_to_influxdb(data)
        
        print(f"Timestamp: {timestamp} \t Data written to InfluxDB:", data)

        elapsed_time = time.time() - start_time
        sleep_time = max(0, interval - elapsed_time)
        time.sleep(sleep_time)
        
if __name__ == '__main__':
    main()

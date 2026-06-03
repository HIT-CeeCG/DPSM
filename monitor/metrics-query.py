import sys
import json
from influxdb import InfluxDBClient

# 设置 InfluxDB 连接参数
influxdb_host = 'localhost'
influxdb_port = 8086
influxdb_database = 'mydb'

def query_influxdb():
    # 创建 InfluxDB 客户端
    client = InfluxDBClient(host=influxdb_host, port=influxdb_port)
    client.switch_database(influxdb_database)

    # 查询语句
    query = '''
        SELECT * FROM "gpu_metrics"
        WHERE "gpu_id" = 'GPU'
        ORDER BY time DESC
        LIMIT 1
    '''
    # 执行查询
    tables = client.query(query)

    # 提取并格式化结果
    result = {}
    for table in tables:
        for record in table:
            result["time"] = record['time']  # 存储时间字段
            result["SMACT"] = record.get('SMACT', None)
            result["SMOCC"] = record.get('SMOCC', None)
            result["DRAMA"] = record.get('DRAMA', None)
            result["NVLTX"] = record.get('NVLTX', None)
            result["NVLRX"] = record.get('NVLRX', None)
            result["PCITX"] = record.get('PCITX', None)
            result["PCIRX"] = record.get('PCIRX', None)
    
    return result

if __name__ == "__main__":
    result = query_influxdb()
    
    # 将结果输出到标准输出
    print(json.dumps(result, indent=4))
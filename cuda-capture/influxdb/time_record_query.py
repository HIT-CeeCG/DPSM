from influxdb import InfluxDBClient
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from datetime import datetime, timedelta, timezone

# InfluxDB配置
INFLUXDB_HOST = 'localhost'
INFLUXDB_PORT = 8086
INFLUXDB_DB = 'time_record'

def query_influxdb(pids=None, time_seconds=60, chart=False, list_pids=False):
    """查询InfluxDB并返回数据"""
    
    # 连接数据库
    client = InfluxDBClient(host=INFLUXDB_HOST, port=INFLUXDB_PORT, database=INFLUXDB_DB)
    
    # 列出所有PID
    if list_pids:
        # 计算时间范围（UTC时间）
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(seconds=time_seconds)
        
        # 构造查询语句
        query = f"""
        SELECT DISTINCT(pid) FROM cuda_metrics
        WHERE time > '{start_time.isoformat()}' AND time <= '{end_time.isoformat()}'
        ORDER BY time DESC
        """
        
        # 执行查询
        result = client.query(query)
        pids = [int(point['distinct']) for point in result.get_points('cuda_metrics')]  # 确保pid为int
        
        if not pids:
            print(f"最近{time_seconds}秒内未找到任何PID！")
            return
        
        print(f"\n最近{time_seconds}秒内的所有PID：")
        print(", ".join(map(str, pids)))
        return
    
    # 构建查询条件
    pid_filter = ""
    if pids:
        if isinstance(pids, list):
            pid_list = ",".join([f"'{pid}'" for pid in pids])
            pid_filter = f" AND pid IN ({pid_list})"
        else:
            pid_filter = f" AND pid = '{pids}'"
    
    # 计算时间范围（UTC时间）
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(seconds=time_seconds)
    
    # 构造查询语句
    query = f"""
    SELECT * FROM cuda_metrics
    WHERE time > '{start_time.isoformat()}' AND time <= '{end_time.isoformat()}'
    {pid_filter}
    ORDER BY time DESC
    """
    
    # 执行查询
    result = client.query(query)
    
    # 转换为Pandas DataFrame
    data = pd.DataFrame(result.get_points('cuda_metrics'))
    
    if data.empty:
        print("未查询到数据！")
        return
    
    # 处理时间格式（转换为中国时区）
    data['time'] = pd.to_datetime(data['time'], utc=True)    # 直接解析为UTC时区
    data['time'] = data['time'].dt.tz_convert('Asia/Shanghai')  # 转换为中国时区
    data.set_index('time', inplace=True)
    
    # 确保数值为整数
    data['thread_sum'] = data['thread_sum'].astype(int)
    data['kernel_sum'] = data['kernel_sum'].astype(int)
    data['pid'] = data['pid'].astype(int)  # 确保pid为int
    
    # 打印数据（显示中国时区时间）
    print(f"\n查询结果（最近{time_seconds}秒）:")
    print(data[['pid', 'kernel_sum', 'thread_sum']])
    
    # 生成图表
    if chart:
        plot_data(data, pids, time_seconds)

def plot_data(data, pids, time_seconds):
    """可视化数据（自动使用中国时区）"""
    
    plt.figure(figsize=(12, 6))
    
    # 按PID分组绘制
    for pid in data['pid'].unique():
        pid_data = data[data['pid'] == pid]
        
        plt.subplot(2, 1, 1)
        plt.plot(
            pid_data.index,  # 已经是中国时区，无需再转换
            pid_data['kernel_sum'], 
            label=f'PID {int(pid)}',  # 确保pid为int
            marker='o'
        )
        
        plt.subplot(2, 1, 2)
        plt.plot(
            pid_data.index,  # 已经是中国时区
            pid_data['thread_sum'],
            label=f'PID {int(pid)}',  # 确保pid为int
            marker='o'
        )

    # 设置图表格式
    plt.subplot(2, 1, 1)
    plt.title(f'CUDA Metrics - Last {time_seconds} Seconds (Asia/Shanghai)')
    plt.ylabel('Kernel Sum')
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.ylabel('Thread Sum (Integer)')
    plt.xlabel('Local Time (Asia/Shanghai)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('cuda_metrics.png')
    print("\n图表已保存为 cuda_metrics.png")

if __name__ == "__main__":
    # 配置命令行参数
    parser = argparse.ArgumentParser(description='InfluxDB CUDA Metrics Query Tool')
    parser.add_argument('-p', '--pids', nargs='+', help='要查询的PID列表')
    parser.add_argument('-t', '--time', type=int, default=60, 
                       help='查询时间范围（秒）')
    parser.add_argument('--chart', action='store_true',
                       help='生成可视化图表')
    parser.add_argument('-lp', '--list-pids', action='store_true',
                       help='列出所有PID')
    
    args = parser.parse_args()
    
    # 执行查询
    query_influxdb(
        pids=args.pids,
        time_seconds=args.time,
        chart=args.chart,
        list_pids=args.list_pids
    )
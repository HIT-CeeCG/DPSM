import pandas as pd
import matplotlib.pyplot as plt

# 读取 Excel 文件
filename = './cuda_tasks.xlsx'
df = pd.read_excel(filename)

timestamps = df['Timestamp']

time_window = 100

# 将时间戳除以时间窗口的大小，然后向下取整，这样就能将时间戳分到相应的区间中
df['TimeBin'] = (timestamps // time_window) * time_window

# 统计每个时间区间内的任务数量
task_count_by_time_bin = df.groupby('TimeBin').size()

# 打印结果
print(task_count_by_time_bin)

# 画折线图
plt.figure(figsize=(10, 6))
task_count_by_time_bin.plot(kind='line', marker='o', color='b')  # 使用折线图并加上数据点
plt.xlabel('Time (micos)')
plt.ylabel('Number of Tasks')
plt.title('Task Frequency by Time Window')
plt.grid(True)
plt.tight_layout()

# 保存为 jpg 文件
plt.savefig('task_frequency_line_chart.jpg', format='jpg')

# 显示图形
plt.show()

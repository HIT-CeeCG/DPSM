import matplotlib.pyplot as plt
import numpy as np

# 数据准备
categories = ["Schedule" ,"Schedule with TPC Limit"]
dark_values = [ 64.10 ,63.88]    # 深色柱子的值（单位：秒）
light_values = [ 60.23 , 42.66 ]   # 浅色柱子的值（单位：秒）

# 颜色定义
dark_color = '#1f77b4'   # 深蓝色
light_color = '#ff7f0e'   # 橙色（与深蓝色形成对比）

# 创建图形
fig, ax = plt.subplots(figsize=(10, 6))

# 设置柱状图参数
bar_width = 0.1
# x = np.arange(len(categories))
x = np.array([0.3,0.6])

# 绘制并排柱状图
bars1 = ax.bar(x - bar_width/2, dark_values, bar_width, 
               label='ResNet50 (high_priority)', color=dark_color)
bars2 = ax.bar(x + bar_width/2, light_values, bar_width, 
               label='Bert (low_priority)', color=light_color)

# 添加数据标签
def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom',
                color='black', fontsize=10)

add_labels(bars1)
add_labels(bars2)

# 设置图表标题和标签
ax.set_ylabel('Execution Time(s)', fontsize=12)
ax.set_xlabel('Execution Method', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(categories)

# 添加图例
ax.legend(loc='upper right')

# 调整y轴范围（考虑两组数据的最大值）
# max_value = max(max(dark_values), max(light_values))
max_value = max(light_values)
ax.set_ylim(0, max_value * 1.2)

# 显示网格线
ax.grid(axis='y', linestyle='--', alpha=0.7)

# 调整布局
plt.tight_layout()

# 显示图表
plt.show()

# 保存图表（可选）
fig.savefig('execution_time_comparison_side_by_side.png', dpi=300, bbox_inches='tight')

# import matplotlib.pyplot as plt
# import numpy as np

# # 数据准备
# categories = ["Exclusive" ,"Concurrent","MPS","GPU Sharing"]
# dark_values = [ 1, 0.54,0.71,0.89]
# light_values = [1 ,0.5 ,0.51, 0.22]

# # 颜色定义
# dark_color = '#1f77b4'   # 深蓝色
# light_color = '#1f77b4'   # 深蓝

# # 创建图形
# fig, ax = plt.subplots(figsize=(10, 6))

# # 设置柱状图参数
# bar_width = 0.1
# x = np.arange(len(categories))

# # 绘制并排柱状图
# # bars1 = ax.bar(x - bar_width/2, dark_values, bar_width, 
# #                label='Bert (high_priority)', color=dark_color)
# bars2 = ax.bar(x, light_values, bar_width, 
#                label='Deadline Finish Rate', color=light_color)

# # 添加数据标签
# def add_labels(bars):
#     for bar in bars:
#         height = bar.get_height()
#         ax.text(bar.get_x() + bar.get_width()/2., height,
#                 f'{height:.2f}', ha='center', va='bottom',
#                 color='black', fontsize=10)

# # add_labels(bars1)
# add_labels(bars2)

# # 设置图表标题和标签
# ax.set_ylabel('Deadline Finish Rate(%)', fontsize=12)
# ax.set_xlabel('Execution Method', fontsize=12)
# ax.set_xticks(x)
# ax.set_xticklabels(categories)

# # 添加图例
# ax.legend(loc='upper right')

# # 调整y轴范围（考虑两组数据的最大值）
# # max_value = max(max(dark_values), max(light_values))
# max_value = max(light_values)
# ax.set_ylim(0, max_value * 1.2)

# # 显示网格线
# ax.grid(axis='y', linestyle='--', alpha=0.7)

# # 调整布局
# plt.tight_layout()

# # 显示图表
# plt.show()

# # 保存图表（可选）
# fig.savefig('execution_time_comparison_side_by_side.png', dpi=300, bbox_inches='tight')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
import matplotlib.colors as mcolors  # 导入颜色模块

# 数据准备
categories = ["Exclusive", "Concurrent", "MPS", "GPU Sharing"]
base_values = [1.0, 0.55, 0.71, 0.89]        # 下层柱子（基础性能）
gain_values = [2.0, 1.04, 1.22, 1.08]       # 上层柱子（性能增益）

# 定义四个类别的颜色（保持与原图一致）
category_colors = {
    "Exclusive": "#1f77b4",     # 蓝色
    "Concurrent": "#2ca02c",    # 绿色
    "MPS": "#d62728",           # 红色
    "GPU Sharing": "#7f7f7f"    # 灰色
}

# 创建图形
fig, ax = plt.subplots(figsize=(10, 6))

# 设置柱状图参数
bar_width = 0.6        # 柱子宽度      # 上下柱子间距
x = np.arange(len(categories))  # 主类别位置

# 绘制双层柱状图
for i, (category, base, gain) in enumerate(zip(categories, base_values, gain_values)):
    # 下层柱子（基础性能）
    ax.bar(x[i], base, bar_width,
           color=category_colors[category],  # 使用mcolors
           edgecolor=category_colors[category], linewidth=1)
    
    # 上层柱子（性能增益）
    ax.bar(x[i], gain, bar_width,
           color=mcolors.to_rgba(category_colors[category], alpha=0.4),
           edgecolor=category_colors[category], linewidth=1)

# 设置坐标轴
ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.set_ylabel("Performance Metric", fontsize=12)
ax.set_xlabel("Execution Method", fontsize=12)
ax.set_ylim(0, 2.2)

# 创建自定义图例
legend_elements = [
    Patch(facecolor=category_colors["Exclusive"], label="Exclusive"),
    Patch(facecolor=category_colors["Concurrent"], label="Concurrent"),
    Patch(facecolor=category_colors["MPS"], label="MPS"),
    Patch(facecolor=category_colors["GPU Sharing"], label="GPU Sharing"),
]
ax.legend(handles=legend_elements, loc="upper right")

# 添加辅助网格线
ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# 保存图表
fig.savefig("vertical_stacked_comparison.png", dpi=300, bbox_inches="tight")
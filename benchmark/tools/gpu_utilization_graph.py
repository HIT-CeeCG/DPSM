import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# 配置参数
CSV_FILES = "./*.csv"  # 通配符匹配多个CSV文件
OUTPUT_IMAGE = "gpu_utilization_by_index.pdf"  # 输出PDF文件路径
COLOR_LIST = [
    '#1f77b4',  # 蓝色
    '#2ca02c',  # 绿色
    '#d62728',  # 红色
    '#ff7f0e',  # 橙色
    '#9467bd',  # 紫色
    '#8c564b',  # 棕色
    '#e377c2',  # 粉色
    '#7f7f7f',  # 灰色
    '#bcbd22',  # 黄绿色
    '#17becf'   # 青色
]  # Tableau经典10色

def load_and_plot(csv_files):
    """从CSV文件加载数据并绘制折线图（X轴为行号）"""
    plt.figure(figsize=(12, 6))
    
    # 对文件排序确保颜色分配一致
    for i, file in enumerate(sorted(csv_files)):
        # 从文件名提取图例名称（不带扩展名）
        legend_label = os.path.splitext(os.path.basename(file))[0]
        
        try:
            # 读取CSV文件
            df = pd.read_csv(file)
            
            # 生成行号作为X轴（从0开始）
            x_values = range(len(df))
            
            # 绘制单条折线（使用固定颜色）
            plt.plot(x_values, 
                     df['utilization_percent'], 
                     color=COLOR_LIST[i % len(COLOR_LIST)],  # 循环使用颜色
                     marker='o', 
                     markersize=4,
                     linestyle='-',
                     linewidth=1.5,
                     alpha=0.7,
                     label=legend_label)
            
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    # 设置图形样式
    plt.xlabel("Executed Time (s)", fontsize=12)
    plt.ylabel("GPU Utilization (%)", fontsize=12)
    plt.ylim(0, 100)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 添加图例
    plt.legend(loc='lower right', framealpha=1, fontsize=16)
    
    # 调整布局并保存为PDF
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches='tight', format='pdf')
    print(f"Plot saved to {OUTPUT_IMAGE}")
    plt.show()

if __name__ == "__main__":
    # 获取所有CSV文件（自动排序）
    csv_files = sorted(glob.glob(CSV_FILES))
    if not csv_files:
        print(f"No CSV files found matching: {CSV_FILES}")
    else:
        print(f"Found {len(csv_files)} CSV files to plot:")
        for f in csv_files:
            print(f" - {f}")
        load_and_plot(csv_files)
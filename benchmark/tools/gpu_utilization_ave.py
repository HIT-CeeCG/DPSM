import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# 配置参数
CSV_FILES = "./*.csv"  # 通配符匹配多个CSV文件
OUTPUT_IMAGE = "gpu_utilization_avg.pdf"  # 输出PDF文件路径
WINDOW_SIZE = 120  # 计算移动平均的窗口大小（秒）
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

def calculate_moving_average(df, window_size=WINDOW_SIZE):
    """计算移动平均值"""
    df['GPU_Utilization_Avg'] = df['utilization_percent'].rolling(window=window_size, min_periods=1).mean()
    return df

def load_and_plot(csv_files):
    """从CSV文件加载数据并绘制均值曲线"""
    plt.figure(figsize=(14, 7))
    
    # 对文件排序确保颜色分配一致
    for i, file in enumerate(sorted(csv_files)):
        # 从文件名提取图例名称（不带扩展名）
        legend_label = os.path.splitext(os.path.basename(file))[0]
        
        try:
            # 读取CSV文件
            df = pd.read_csv(file)
            
            # 计算移动平均值
            df = calculate_moving_average(df)
            
            # 生成行号作为X轴（从0开始）
            x_values = range(len(df))
            
            # 绘制移动平均线（使用固定颜色）
            plt.plot(x_values, 
                     df['GPU_Utilization_Avg'], 
                     color=COLOR_LIST[i % len(COLOR_LIST)],  # 循环使用颜色
                     linestyle='-',
                     linewidth=1.2,
                     alpha=0.9,
                     label=f'{legend_label}')
            
            # 计算并打印整体平均值
            overall_avg = df['utilization_percent'].mean()
            print(f"{legend_label}: Overall Avg = {overall_avg:.3f}")
            
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    # 设置图形样式
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("GPU Utilization Avg Value (%)", fontsize=12)
    plt.ylim(0, 100)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 添加图例（自动调整位置避免重叠）
    plt.legend(loc='best', framealpha=1, fontsize=16)
    
    # 调整布局并保存为PDF
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches='tight', format='pdf')
    print(f"\nPlot saved to {OUTPUT_IMAGE}")
    plt.show()

if __name__ == "__main__":
    # 获取所有CSV文件（自动排序）
    csv_files = sorted(glob.glob(CSV_FILES))
    if not csv_files:
        print(f"No CSV files found matching: {CSV_FILES}")
    else:
        print(f"Found {len(csv_files)} CSV files to process:")
        for f in csv_files:
            print(f" - {f}")
        print("\nCalculating averages...")
        load_and_plot(csv_files)
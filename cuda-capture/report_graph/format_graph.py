import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LogNorm
from scipy.interpolate import griddata

# 数据生成 - 增加点数
a, epsilon = 0.9, 1e-5
ddl = np.linspace(1, 1000, 200)  # 点数从100增加到200
buffer = np.linspace(1, 1000, 200)
D, B = np.meshgrid(ddl, buffer)
score = a * (1 / (D + epsilon)) + (1 - a) * (1 / (B + epsilon))
score = np.minimum(score, 1)

# 插值处理
points = np.vstack([D.ravel(), B.ravel()]).T
values = score.ravel()
grid_x, grid_y = np.mgrid[1:1000:300j, 1:1000:300j]  # 更高分辨率的网格
grid_z = griddata(points, values, (grid_x, grid_y), method='cubic')

# 绘图设置
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# 使用插值后的数据绘图
surf = ax.plot_surface(grid_x, grid_y, grid_z, 
                      cmap='plasma', 
                      norm=LogNorm(vmin=1e-2, vmax=1),
                      rstride=1, 
                      cstride=1,
                      alpha=0.9, 
                      linewidth=0.1,
                      antialiased=True)

# 坐标轴标签
ax.set_xlabel('ddl_remaining', fontsize=12)
ax.set_ylabel('buffer_time', fontsize=12)
ax.set_zlabel('score', fontsize=12)
plt.title('Score Visualization', fontsize=14)

# 颜色条设置
cbar = plt.colorbar(surf, label='Score', shrink=0.6, aspect=10)
cbar.set_ticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1])
cbar.set_ticklabels(['0.01', '0.02', '0.05', '0.1', '0.2', '0.5', '1'])

# 视角调整
ax.view_init(elev=20, azim=45)

plt.tight_layout()
plt.savefig('high_res_3d_plot.png', dpi=600, bbox_inches='tight')
plt.show()
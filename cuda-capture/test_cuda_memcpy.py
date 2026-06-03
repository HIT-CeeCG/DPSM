from ctypes import cdll, c_void_p, c_size_t, c_int, byref

# 加载 CUDA 库
sched_lib = cdll.LoadLibrary("./libcuda_interceptor.so")

# 设置使用 GPU 设备 0
sched_lib.cudaSetDevice.argtypes = [c_int]
sched_lib.cudaSetDevice.restype = c_int
result = sched_lib.cudaSetDevice(0)  # 设置为 GPU 设备 0
if result != 0:
    print(f"[python]cudaSetDevice failed with error code {result}.")
    exit(1)

# 定义 CUDA 函数的原型
sched_lib.cudaMalloc.argtypes = [c_void_p, c_size_t]
sched_lib.cudaMalloc.restype = c_int

sched_lib.cudaMemcpy.argtypes = [
    c_void_p,  # 目标地址
    c_void_p,  # 源地址
    c_size_t,  # 数据大小
    c_int      # 复制方向标志
]
sched_lib.cudaMemcpy.restype = c_int

sched_lib.cudaFree.argtypes = [c_void_p]
sched_lib.cudaFree.restype = c_int

dev_dst = c_void_p()  # 设备目标内存指针
size = 256 * 4

# 分配内存
result = sched_lib.cudaMalloc(byref(dev_dst), c_size_t(size))
if result != 0:
    print(f"[python]cudaMalloc (dev_dst) failed with error code {result}.")
    exit(1)

# 创建源数据并拷贝到设备
src = (c_int * 256)(*range(256))  # 初始化源数组
result = sched_lib.cudaMemcpy(dev_dst, byref(src), c_size_t(size), c_int(1))  # 从主机到设备
if result != 0:
    print(f"[python]cudaMemcpy (src to dev_src) failed with error code {result}.")
    exit(1)

# 创建目标数组并从设备复制数据
dst = (c_int * 256)()  # 目标数组
result = sched_lib.cudaMemcpy(byref(dst), dev_dst, c_size_t(size), c_int(2))  # 从设备到主机
if result != 0:
    print(f"[python]cudaMemcpy (dev_dst to dst) failed with error code {result}.")
    exit(1)

# 输出目标数组的前 10 个值
print("[python]dst 数组前 10 个值：")
print(list(dst[:10]))

# 释放设备内存
sched_lib.cudaFree(dev_dst)

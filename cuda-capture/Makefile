CUDAINCLUDE=/usr/local/cuda-12.2/include/
CUDALIB=/usr/local/cuda-12.2/lib64

build:
	g++ -o test_cuda_memcpy test_cuda_memcpy.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart -ldl -lfmt -lcurl
	nvcc -std=c++17 -Xcompiler -fPIC -shared -o libcuda_intercept_lib.so cuda_intercept_lib.cu -lcuda -ldl -lcudart -lcufilt -lfmt -lcurl  -I/data/yongfuzhen/GPU-Sharing/kernel_analysis/libsmctrl -L/data/yongfuzhen/GPU-Sharing/kernel_analysis/libsmctrl -lsmctrl -lcuda
	nvcc -std=c++17 -Xcompiler -fPIC -shared -o libcuda_intercept_lib.so cuda_intercept_lib.cu -I/usr/local/cuda-11.2/include -L/usr/local/cuda-11.2/lib64 -lcuda -ldl -lcudart -lcuda

test:
#	./test_cuda_memcpy
# todo file path
	sudo LD_PRELOAD=/data/yongfuzhen/GPU-Sharing/cuda-capture/libcuda_intercept_lib.so python /data/yongfuzhen/GPU-Sharing/benchmark/training/bert/train_bert.py

# todo not working with Makefile
intercept:
	export LD_PRELOAD=/data/yongfuzhen/GPU-Sharing/cuda-capture/libcuda_intercept_lib.so
# todo error
profiling:
# sudo nsys profile -t cuda --gpu-metrics-device=0 --gpu-metrics-frequency=10000 --force-overwrite=true python ../baseline/training/train_resnet50.py
	sudo LD_PRELOAD=/data/yongfuzhen/GPU-Sharing/cuda-capture/libcuda_intercept_lib.so nsys profile -t cuda --gpu-metrics-device=0 --gpu-metrics-frequency=10000 --force-overwrite=true python /data/yongfuzhen/GPU-Sharing/baseline/training/train_resnet50.py
multiprofiling:
	sudo nsys profile -t cuda --gpu-metrics-device=0 --gpu-metrics-frequency=10000 --force-overwrite=true python /data/yongfuzhen/GPU-Sharing/baseline/training/run_multiple.py
multiprofiling_1:
	sudo LD_PRELOAD=/data/yongfuzhen/GPU-Sharing/cuda-capture/libcuda_intercept_lib.so nsys profile -t cuda --gpu-metrics-device=0 --gpu-metrics-frequency=10000 --force-overwrite=true python /data/yongfuzhen/GPU-Sharing/baseline/training/run_multiple.py
scheduler:
	g++ -std=c++17 -o cuda_scheduler cuda_scheduler.cpp ../monitor/metrics-query.cpp -lcuda -lxlsxwriter -pthread -lcurl
	# ./cuda_scheduler
dockerbert:

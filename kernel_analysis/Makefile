l1-intensive:
	nvcc -o l1_intensive_kernel l1_intensive_kernel.cu -arch=sm_86 -O3
	# ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum ./l1_intensive_kernel
	ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum ./l1_intensive_kernel
compute_intensive:
	nvcc -o compute_intensive_kernelX compute_intensive_kernelX.cu -O3 -arch=sm_86
	nvcc -o compute_intensive_kernelY compute_intensive_kernelY.cu -O3 -arch=sm_86
	# ncu --target-processes all --kernel-id ::matrixMulKernel:1 \
    # --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
	# sm__throughput.avg.pct_of_peak_sustained_elapsed \
    ./compute_intensive_kernel
place:
	nvcc -o kernelX kernelX.cu -arch=sm_86 -O3 -I/home/yongfuzhen/GPU-Sharing/kernel_analysis/libsmctrl -L/home/yongfuzhen/GPU-Sharing/kernel_analysis/libsmctrl -lsmctrl -lcuda
	nvcc -o kernelY kernelY.cu -arch=sm_86 -O3 -I/home/yongfuzhen/GPU-Sharing/kernel_analysis/libsmctrl -L/home/yongfuzhen/GPU-Sharing/kernel_analysis/libsmctrl -lsmctrl -lcuda
	# nsys profile  --stats=true bash run2kernel.sh 

2kernel:
	nvcc -o 2kernel 2kernel.cu -arch=sm_86 -O3

same_expired:
	nvcc -o Longlast_kernelX Longlast_kernelX.cu -arch=sm_86 -O3
	nvcc -o Longlast_kernelY Longlast_kernelY.cu -arch=sm_86 -O3
	bash run2longlastkernel.sh
	# nsys profile --stats=true bash run2longlastkernel.sh
	#./Longlast_kernelX & ./Longlast_kernelY
	# nsys profile  --stats=true ./Longlast_kernelX & ./Longlast_kernelY
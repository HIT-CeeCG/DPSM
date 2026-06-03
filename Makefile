mid:
	cd ./cuda_capture
	./cuda_scheduler

	cd ../benchmark/training/bert
	python ./train_bert.py
	python ./train_LSTM.py
	python /home/yongfuzhen/GPU-Sharing/benchmark/training/bert/run_multiple.py
	LD_PRELOAD=/home/yongfuzhen/GPU-Sharing/cuda-capture/libcuda_intercept_lib.so python /home/yongfuzhen/GPU-Sharing/benchmark/training/bert/run_multiple.py
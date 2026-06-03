sudo docker run -d \
  -v /home/yongfuzhen/GPU-Sharing/benchmark/training:/workspace/training \
  -v /dev/shm:/dev/shm \
  --gpus all \
  --name test \
  tgs_test:v0.1 \
  tail -f /dev/null

sudo docker exec -it test /bin/bash
#ifndef CUDA_INTERCEPTOR_H
#define CUDA_INTERCEPTOR_H

#include <sys/shm.h>
#include <iostream>

// #define SHM_SIZE sizeof(int)

int create_shared_memory();

void write_to_shared_memory(int shm_id, int value);

int read_from_shared_memory(int shm_id);

void destroySharedMemory(int shm_id);

void intercept(const std::string &function_name,const CUDATask &task);

#endif // CUDA_INTERCEPTOR_H

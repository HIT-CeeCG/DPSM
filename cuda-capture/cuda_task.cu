#ifndef CUDA_TASKS_CU
#define CUDA_TASKS_CU

#include <sys/socket.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <iostream>
#include <cstring>
#include "cuda_task.h"

int getMQ()
{
    int msgid = msgget(MSG_KEY, 0666 | IPC_CREAT);
    if (msgid == -1) {
        perror("msgget failed");
        return -1;
    }
    return msgid;
}

int getSHM() {
    int shmid = shmget(SHM_KEY, SHM_SIZE, 0666 | IPC_CREAT);
    
    if (shmid == -1) {
        perror("shmget failed");
        return -1;
    }

    return shmid;
}

void resetMQ()
{
    int msgid = msgget(MSG_KEY, 0666);
    if (msgid == -1) {
        perror("msgget failed");
        return;
    }

    if (msgctl(msgid, IPC_RMID, nullptr) == -1) {
        perror("msgctl failed");
    } else {
        std::cout << "Message Queue reset successfully!" << std::endl;
    }
}

void resetSHM() {
    int shmid = shmget(SHM_KEY, SHM_SIZE, 0666);
    if (shmid == -1) {
        perror("shmget failed");
        return;
    }

    if (shmctl(shmid, IPC_RMID, nullptr) == -1) {
        perror("shmctl failed");
    } else {
        std::cout << "Shared memory reset successfully!" << std::endl;
    }
}

void receiveTask(int msgid,CUDATask* cuda_task)
{
    // std::cout << "[receiveTask] Waiting to receive task from message queue..." << std::endl;
    // struct CUDATask cuda_task;
    if (msgrcv(msgid, cuda_task, sizeof(*cuda_task), 0, 0) == -1) {
            perror("msgrcv failed");
            // return {};
    }
    // std::cout << "Sender PID: " << cuda_task->sender_pid
    //           << std::endl;
    // return cuda_task;
}

void sendTask(int msgid,const CUDATask &task)
{
    // std::cout << "[sendTask] Task size: " << sizeof(task) << " bytes" << std::endl;

    if (msgsnd(msgid, &task, sizeof(task), 0) == -1) {
        perror("msgsnd failed");
    }
}

bool receiveRecord(int msgid,TimeRecord* time_record)
{

    if (msgrcv(msgid, time_record, sizeof(*time_record), 0, 0) == -1) {
            perror("msgrcv failed");
        return false;
    }
    return true;

}

void sendRecord(int msgid,const TimeRecord &time_record)
{

    if (msgsnd(msgid, &time_record, sizeof(time_record), 0) == -1) {
        perror("msgsnd failed");
    }
}

#endif
# **DPSM — Fine-Grained GPU Resource Management (README)**

**DPSM** (Dynamic Priority and Scheduling Management) is a prototype GPU scheduling system that provides fine-grained, QoS-aware GPU sharing for concurrent deep-learning workloads.

It combines microsecond-level kernel launch rate control, a QoS-driven dynamic priority model, and TPC-level (Texture Processor Cluster) resource allocation via kernel interception — all implemented nonintrusively on top of NVIDIA MPS. 

## **Key ideas / Features**

-   **Kernel interception (LD_PRELOAD)**: intercept cudaLaunchKernel and related runtime calls to inspect and control kernel launches at runtime (no changes required to user PyTorch code). 
-   **Microsecond-level rate control**: time-sliced, TCP-like four-level adjustment (fast/slow increase & decrease) that dynamically delays low-priority kernel launches to protect high-priority jobs. 
-   **QoS-driven dynamic priority scoring**: computes an importance score from completion rate, execution speed and deadlines to rank tasks in real time. 
-   **TPC-level fine-grained allocation**: uses a dual-stream + TPC mask mechanism so small kernels can be directed to specific (high-index) TPCs (TPC Limit stream), improving isolation and throughput for high-priority tasks. 

## **Highlights (paper results)**

-   **Deadline Finishing Rate (DFR)**: DPSM achieves **70.37% DFR**, outperforming NVIDIA MPS and prior TGS approaches in the paper’s experiments. 
-   **Throughput / QoS tradeoff**: DPSM achieves a balanced overall normalized throughput (~1.08) while maintaining high-priority throughput (~0.89), better protecting urgent jobs vs naive concurrent execution or MPS. 
-   **Hardware efficiency**: reported GPU utilization ~85% and SM occupancy (SMOOC) ≈ 0.421 in their testbed. 
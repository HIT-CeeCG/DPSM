import os
import logging
import subprocess
import threading
from datetime import datetime
from concurrent_log_handler import ConcurrentRotatingFileHandler

def setup_global_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger('GlobalLogger')
    logger.setLevel(logging.INFO)

    handler = ConcurrentRotatingFileHandler(
        filename=os.path.join(log_dir, "combined.log"),
        mode='a',
        maxBytes=20 * 1024 * 1024,
        backupCount=10,
        encoding='utf-8'
    )

    formatter = logging.Formatter(
        '%(asctime)s [PID %(process)d] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    return logger

def log_stream(process, stream_type, logger):
    """修正版本：移除.decode()调用"""
    stream = process.stderr if stream_type == "STDERR" else process.stdout
    for line in iter(stream.readline, ''):  # 注意这里改为空字符串终止符
        logger.info(f"[{stream_type}] {line.strip()}")

def run_script(script_path, logger):
    process = subprocess.Popen(
        ["python", script_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,          # 启用文本模式
        encoding='utf-8',   # 明确指定编码
        bufsize=1           # 行缓冲模式
    )

    threads = []
    for stream_type in ["STDOUT", "STDERR"]:
        t = threading.Thread(
            target=log_stream,
            args=(process, stream_type, logger),
            daemon=True
        )
        t.start()
        threads.append(t)
    
    return process, threads

if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"./logs/combined_{timestamp}"
    
    global_logger = setup_global_logger(log_dir)
    global_logger.info("========== Logging System Started ==========")

    scripts = [
        "/home/yongfuzhen/GPU-Sharing/benchmark/training/MobileNet/train_MobileNet.py",
        "/home/yongfuzhen/GPU-Sharing/benchmark/training/ResNet50/train_ResNet50.py",
    ]

    processes = []
    for script in scripts:
        global_logger.info(f"Starting script: {script}")
        proc, threads = run_script(script, global_logger)
        processes.append((proc, threads))

    for proc, threads in processes:
        proc.wait()
        for t in threads:
            t.join()
        global_logger.info(f"Process {proc.pid} exited with code {proc.returncode}")

    global_logger.info("========== All Processes Completed ==========")
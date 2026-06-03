from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from stable_baselines3 import PPO  # 修改模型加载方式
import joblib
import os
import threading
import time
from collections import defaultdict
import atexit
from datetime import datetime, timedelta
from scipy.stats import rankdata

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 进程内数据存储
history_store = defaultdict(list)
last_access = {}  # 记录最后访问时间
store_lock = threading.Lock()  # 线程锁

app = Flask(__name__)

def generate_priority(predictions):
    """将预测分数转换为优先级排名"""
    return rankdata(predictions, method='dense').astype(int)

def cleanup_thread(interval=300, max_idle=3600):
    """定期清理过期历史数据"""
    while True:
        time.sleep(interval)
        now = datetime.now()
        with store_lock:
            # 清理超过最大空闲时间的数据
            to_delete = [pid for pid, t in last_access.items() 
                        if (now - t).total_seconds() > max_idle]
            for pid in to_delete:
                del history_store[pid]
                del last_access[pid]
                print(f"清理过期PID: {pid}")

# 修改模型加载方式
def load_rl_model(model_path):
    try:
        return PPO.load(model_path)
    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        raise

# 全局加载资源
MODEL = load_rl_model("/home/yongfuzhen/GPU-Sharing/cuda-capture/rl_priority_model.zip")  # 修改模型路径
SCALER = joblib.load("priority_scaler.pkl")  # 确保使用正确的归一化器
WINDOW_SIZE = 10  # 与训练时保持一致
FEATURES = [
    'UnifiedSpeed', 'CompleteRate', 'time_elapsed',
    'time_remaining', 'progress_ratio', 'speed_diff', 'acceleration'
]

def preprocess_input(data):
    """实时数据预处理（与训练时完全一致）"""
    df = pd.DataFrame([data])
    time_cols = ['StartTime', 'EndTime', 'Timestamp']
    for col in time_cols:
        df[col] = pd.to_datetime(df[col], format='%Y-%m-%d %H:%M:%S')
    
    # 计算时间特征
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['StartTime'] = pd.to_datetime(df['StartTime'])
    df['time_elapsed'] = (df['Timestamp'] - df['StartTime']).dt.total_seconds()
    df['time_remaining'] = (df['EndTime'] - df['Timestamp']).dt.total_seconds()
    df['progress_ratio'] = df['time_elapsed'] / (df['time_remaining'] + 1e-6)
    
    # 计算动态特征
    df['speed_diff'] = df['UnifiedSpeed'].diff().fillna(0)
    df['acceleration'] = df['speed_diff'].diff().fillna(0)
    
    # 选择特征并归一化
    X = df[FEATURES].values
    return SCALER.transform(X)

def start_cleanup_thread():
    """启动清理线程"""
    thread = threading.Thread(
        target=cleanup_thread,
        daemon=True
    )
    thread.start()
    return thread

# 应用启动时初始化
cleanup_thread = start_cleanup_thread()

@app.route('/predict', methods=['POST'])
def predict():
    try:
        start_time = time.time()
        print(f"\n=== 收到批量请求 @ {datetime.now().isoformat()} ===")
        
        input_list = request.json
        if not isinstance(input_list, list):
            input_list = [input_list]
            
        print(f"[输入数据] 收到 {len(input_list)} 条PID数据")
        
        if not input_list:
            return jsonify({"status": "error", "error": "Empty request"}), 400

        results = []
        for input_data in input_list:
            pid = str(input_data.get('PID', ''))
            if not pid:
                print(f"[跳过] 缺少PID字段的记录")
                continue
                
            try:
                # 数据预处理
                new_point = preprocess_input(input_data)
                
                # 更新历史数据
                with store_lock:
                    last_access[pid] = datetime.now()
                    history = history_store.get(pid, [])
                    
                    if not history:
                        history = [np.zeros(len(FEATURES))] * (WINDOW_SIZE - 1)
                    
                    if len(history) >= WINDOW_SIZE:
                        history = history[-(WINDOW_SIZE-1):]
                    
                    history.append(new_point[0])
                    history_store[pid] = history
                
                # RL模型预测（适配新模型输入）
                sequence = np.array(history[-WINDOW_SIZE:])
                action, _ = MODEL.predict(sequence.reshape(1, WINDOW_SIZE, len(FEATURES)))
                priority = int(action[0] + 1)  # 动作0对应优先级1
                
                results.append({
                    "PID": pid,
                    "predicted_priority": priority
                })
                
            except Exception as e:
                print(f"[处理PID {pid} 出错] {str(e)}")
                results.append({
                    "PID": pid,
                    "error": str(e)
                })
        
        return jsonify({
            "status": "success",
            "results": results,
            "processing_time_ms": (time.time()-start_time)*1000
        })
        
    except Exception as e:
        print(f"[批量处理异常] {str(e)}")
        return jsonify({
            "status": "error",
            "error": str(e)
        }), 500

@atexit.register
def cleanup_on_exit():
    print("应用关闭，清理历史数据...")
    history_store.clear()
    last_access.clear()

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, threaded=True)
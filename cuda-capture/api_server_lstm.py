from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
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

history_store = defaultdict(list)
last_access = {}
store_lock = threading.Lock()

app = Flask(__name__)   

def generate_priority(predictions):
    return rankdata(predictions, method='dense').astype(int)

def cleanup_thread(interval=300, max_idle=3600):
    while True:
        time.sleep(interval)
        now = datetime.now()
        with store_lock:
            to_delete = [pid for pid, t in last_access.items() 
                        if (now - t).total_seconds() > max_idle]
            for pid in to_delete:
                del history_store[pid]
                del last_access[pid]
                print(f"清理过期PID: {pid}")

def load_model_safely(model_path):
    try:
        return load_model(model_path, compile=False)
    except TypeError:
        try:
            return load_model(
                model_path,
                custom_objects={
                    'mse': MeanSquaredError(),
                    'mean_squared_error': MeanSquaredError(),
                    'MSE': MeanSquaredError()
                },
                compile=False
            )
        except Exception as e:
            print(f"加载失败: {str(e)}")
            model = tf.keras.models.clone_model(load_model(model_path, compile=False))
            model.compile(optimizer='adam', loss=MeanSquaredError())
            return model

MODEL = load_model_safely("/home/yongfuzhen/GPU-Sharing/cuda-capture/lstm_score_model.h5")
SCALER = joblib.load("scaler.pkl")
WINDOW_SIZE = 15
FEATURES = [
    'UnifiedSpeed', 'CompleteRate', 'time_elapsed',
    'time_remaining', 'progress_ratio', 'speed_diff', 'acceleration'
]

def preprocess_input(data):
    df = pd.DataFrame([data])
    time_cols = ['StartTime', 'EndTime', 'Timestamp']
    for col in time_cols:
        df[col] = pd.to_datetime(df[col], format='%Y-%m-%d %H:%M:%S')
    
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['StartTime'] = pd.to_datetime(df['StartTime'])
    df['time_elapsed'] = (df['Timestamp'] - df['StartTime']).dt.total_seconds()
    df['time_remaining'] = (df['EndTime'] - df['Timestamp']).dt.total_seconds()
    df['progress_ratio'] = df['time_elapsed'] / (df['time_remaining'] + 1e-6)
    
    df['speed_diff'] = df['UnifiedSpeed'].diff().fillna(0)
    df['acceleration'] = df['speed_diff'].diff().fillna(0)
    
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
                
                # 预测
                sequence = np.array(history[-WINDOW_SIZE:])
                sequence = np.expand_dims(sequence, axis=0)
                prediction = MODEL.predict(sequence)[0][0]
                
                results.append({
                    "PID": pid,
                    "predicted_value": float(prediction)
                })
                
            except Exception as e:
                print(f"[处理PID {pid} 出错] {str(e)}")
                results.append({
                    "PID": pid,
                    "error": str(e)
                })
        
        # 批量生成优先级排名
        if results:
            valid_preds = [r for r in results if "predicted_value" in r]
            if valid_preds:
                pred_values = [r["predicted_value"] for r in valid_preds]
                priorities = generate_priority(np.array(pred_values))
                
                # 合并结果
                result_map = {r["PID"]: r for r in results}
                for i, pid in enumerate([r["PID"] for r in valid_preds]):
                    result_map[pid]["predicted_priority"] = int(priorities[i])
        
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
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import joblib
from scipy.stats import rankdata

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

def preprocess_data(df):
    # 处理时间列
    time_cols = ['StartTime', 'EndTime', 'Timestamp']
    for col in time_cols:
        df[col] = pd.to_datetime(df[col], format='%Y-%m-%d %H:%M:%S', errors='coerce')
    
    df = df.dropna(subset=time_cols)
    
    # 处理Score列
    df['Score'] = pd.to_numeric(df['Score'], errors='coerce')
    df = df.dropna(subset=['Score'])
    
    df['time_elapsed'] = (df['Timestamp'] - df['StartTime']).dt.total_seconds()
    df['time_remaining'] = (df['EndTime'] - df['Timestamp']).dt.total_seconds()
    df['progress_ratio'] = df['time_elapsed'] / (df['time_remaining'] + 1e-6)
    
    df['speed_diff'] = df.groupby('PID')['UnifiedSpeed'].transform(lambda x: x.diff().fillna(0))
    df['acceleration'] = df.groupby('PID')['speed_diff'].transform(lambda x: x.diff().fillna(0))
    
    # 特征列
    features = [
        'UnifiedSpeed', 'CompleteRate', 'time_elapsed',
        'time_remaining', 'progress_ratio', 'speed_diff', 'acceleration'
    ]
    return df[features], df['Score']

def create_pid_sequences(df, features, target, window_size=15):
    """生成分组序列数据"""
    sequences = []
    labels = []
    
    for pid, group in df.groupby('PID'):
        pid_data = group[features].values
        pid_target = group[target].values
        
        if len(pid_data) < window_size:
            continue
            
        for i in range(window_size, len(pid_data)):
            sequences.append(pid_data[i-window_size:i])
            labels.append(pid_target[i-1])
            
    return np.array(sequences), np.array(labels)

def build_regression_model(input_shape):
    model = Sequential([
        Masking(mask_value=0., input_shape=input_shape),
        LSTM(64, return_sequences=False),
        Dense(32, activation='relu'),
        Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    return model

if __name__ == "__main__":
    WINDOW_SIZE = 10
    MODEL_PATH = "lstm_score_model.h5"
    SCALER_PATH = "score_scaler.pkl"

    df = pd.read_csv("/home/yongfuzhen/GPU-Sharing/cuda-capture/process_data (3).csv")
    
    features, y = preprocess_data(df)
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(features)
    joblib.dump(scaler, SCALER_PATH)
    
    processed_df = df[['PID']].copy()
    processed_df[features.columns] = X_scaled
    processed_df['Score'] = y.values
    
    sequences, labels = create_pid_sequences(
        processed_df,
        features=features.columns.tolist(),
        target='Score',
        window_size=WINDOW_SIZE
    )
    
    model = build_regression_model((WINDOW_SIZE, len(features.columns)))
    
    model.fit(
        sequences,
        labels,
        epochs=30,
        batch_size=64,
        validation_split=0.2,
        verbose=1
    )
    
    model.save(MODEL_PATH, save_format="tf")
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import gym
from gym import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# 禁用GPU（确保与您原有设置一致）
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# --------------------------
# 数据预处理（保持原有逻辑）
# --------------------------
def preprocess_data(df):
    time_cols = ['StartTime', 'EndTime', 'Timestamp']
    for col in time_cols:
        df[col] = pd.to_datetime(df[col], format='%Y-%m-%d %H:%M:%S', errors='coerce')
    
    df = df.dropna(subset=time_cols)
    
    df['time_elapsed'] = (df['Timestamp'] - df['StartTime']).dt.total_seconds()
    df['time_remaining'] = (df['EndTime'] - df['Timestamp']).dt.total_seconds()
    df['progress_ratio'] = df['time_elapsed'] / (df['time_remaining'] + 1e-6)
    
    df['speed_diff'] = df.groupby('PID')['UnifiedSpeed'].transform(lambda x: x.diff().fillna(0))
    df['acceleration'] = df.groupby('PID')['speed_diff'].transform(lambda x: x.diff().fillna(0))
    
    features = [
        'UnifiedSpeed', 'CompleteRate', 'time_elapsed',
        'time_remaining', 'progress_ratio', 'speed_diff', 'acceleration'
    ]
    return df[features], df['Priority']

# --------------------------
# 自定义Gym环境
# --------------------------
class TaskSchedulingEnv(gym.Env):
    def __init__(self, df, feature_columns, window_size=10):
        super(TaskSchedulingEnv, self).__init__()
        self.df = df
        self.feature_columns = list(feature_columns)  # 确保转换为列表
        self.window_size = window_size
        
        # 定义状态空间（与预处理后的特征一致）
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(window_size, len(self.feature_columns)),
            dtype=np.float32
        )
        
        # 定义动作空间（优先级1~10）
        self.action_space = spaces.Discrete(10)
        
        # 创建特征名称到索引的映射
        self.feature_index = {name: idx for idx, name in enumerate(self.feature_columns)}
        
        # 初始化环境状态
        self.valid_pids = df['PID'].unique()
        self.current_pid = None
        self.current_sequence = None
        self.current_step = 0
        self.max_steps = 100  # 单个episode最大步数

    def reset(self):
        # 随机选择一个任务序列
        self.current_pid = np.random.choice(self.valid_pids)
        pid_data = self.df[self.df['PID'] == self.current_pid][self.feature_columns].values
        
        # 确保序列足够长
        assert len(pid_data) >= self.window_size, f"PID {self.current_pid} has insufficient data"
        
        self.current_sequence = pid_data
        self.current_step = self.window_size  # 从第window_size步开始
        
        return self._get_observation()

    def _get_observation(self):
        # 返回当前时间窗口的状态
        return self.current_sequence[self.current_step - self.window_size : self.current_step]

    def step(self, action):
        # 执行动作（action范围0~9，映射到优先级1~10）
        assigned_priority = action + 1
        
        # 获取当前任务状态
        current_state = self.current_sequence[self.current_step - 1]
        
        # 使用预存的索引获取特征值
        time_remaining = current_state[self.feature_index['time_remaining']]
        progress_ratio = current_state[self.feature_index['progress_ratio']]
        speed = current_state[self.feature_index['UnifiedSpeed']]
        
        # 计算奖励和终止条件
        done = False
        reward = 0.0
        
        if time_remaining <= 0:
            # 任务超时
            reward = -100.0
            done = True
        elif progress_ratio >= 1.0:
            # 任务完成
            reward = 1.0 + 0.5 * speed  # 速度越快奖励越高
            done = True
        else:
            # 进度奖励（鼓励提高速度）
            reward = 0.01 * speed * assigned_priority  # 优先级越高奖励系数越大
        
        # 更新状态
        self.current_step += 1
        next_state = self._get_observation() if not done else None
        
        # 检查episode是否超长
        if self.current_step >= len(self.current_sequence):
            done = True
        
        return next_state, reward, done, {
            'assigned_priority': assigned_priority,
            'time_remaining': time_remaining,
            'progress': progress_ratio
        }

# --------------------------
# 自定义LSTM特征提取器
# --------------------------
class LSTMFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=64, lstm_hidden_size=64):
        super().__init__(observation_space, features_dim)
        self.lstm = nn.LSTM(
            input_size=observation_space.shape[-1],  # 自动获取特征维度
            hidden_size=lstm_hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.linear = nn.Linear(lstm_hidden_size, features_dim)
        
    def forward(self, observations):
        lstm_out, _ = self.lstm(observations)
        last_out = lstm_out[:, -1, :]  # 取最后一个时间步
        return torch.relu(self.linear(last_out))

# --------------------------
# 主训练流程
# --------------------------
if __name__ == "__main__":
    # 参数配置
    WINDOW_SIZE = 10
    MODEL_PATH = "rl_priority_model"
    SCALER_PATH = "priority_scaler.pkl"
    TRAIN_EPISODES = 100000
    
    # 1. 数据加载与预处理
    df = pd.read_csv("/home/yongfuzhen/GPU-Sharing/cuda-capture/process_data (1).csv")
    print("原始数据列名:", df.columns.tolist())
    
    features, y = preprocess_data(df)
    feature_columns = features.columns.tolist()  # 获取特征名称列表
    print("预处理后特征:", feature_columns)
    
    # 归一化处理
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(features)
    processed_df = df[['PID']].copy()
    processed_df[feature_columns] = X_scaled
    
    # 保存归一化器
    joblib.dump(scaler, SCALER_PATH)
    
    # 2. 创建强化学习环境
    env = TaskSchedulingEnv(
        df=processed_df,
        feature_columns=feature_columns,  # 传递特征名称列表
        window_size=WINDOW_SIZE
    )
    
    # 3. 定义策略网络参数
    policy_kwargs = {
        "features_extractor_class": LSTMFeatureExtractor,
        "features_extractor_kwargs": {
            "features_dim": 64,
            "lstm_hidden_size": 64
        },
        "net_arch": [dict(pi=[64], vf=[64])]
    }
    
    # 4. 初始化PPO模型
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        tensorboard_log="./tensorboard_logs/"
    )
    
    # 5. 添加评估回调
    eval_callback = EvalCallback(
        env,
        best_model_save_path="./best_model/",
        log_path="./logs/",
        eval_freq=5000,
        deterministic=True,
        render=False
    )
    
    # 6. 训练模型
    print("开始训练...")
    model.learn(
        total_timesteps=TRAIN_EPISODES,
        callback=eval_callback,
        progress_bar=True
    )
    
    # 7. 保存模型
    model.save(MODEL_PATH)
    print(f"训练完成，模型已保存到 {MODEL_PATH}")
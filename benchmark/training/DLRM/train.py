import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import mean_squared_error

# 设备配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 超参数配置（适配MovieLens）
config = {
    "batch_size": 4096,
    "num_epochs": 20,
    "learning_rate": 0.001,
    "embedding_dim": 16,
    "mlp_dims": [256, 128, 64],
    "dropout_rate": 0.2,
    "num_numerical": 0,  # MovieLens无数值特征
    "categorical_sizes": [69878, 10677],  # 用户和电影的数量（需根据实际数据调整）
    "amp_enabled": True
}

# 自定义数据集类
class MovieLensDataset(Dataset):
    def __init__(self, users, movies, ratings):
        self.users = torch.LongTensor(users)
        self.movies = torch.LongTensor(movies)
        self.ratings = torch.FloatTensor(ratings)
    
    def __len__(self):
        return len(self.ratings)
    
    def __getitem__(self, idx):
        return {
            'user': self.users[idx],
            'movie': self.movies[idx],
            'rating': self.ratings[idx]
        }

# 数据预处理（适配MovieLens）
def preprocess_data(file_path):
    # 加载ratings.dat文件
    data = pd.read_csv(file_path, sep='::', engine='python', 
                       names=['user_id', 'movie_id', 'rating', 'timestamp'])
    
    # 编码用户和电影ID（从0开始）
    user_encoder = LabelEncoder()
    movie_encoder = LabelEncoder()
    data['user_id'] = user_encoder.fit_transform(data['user_id'])
    data['movie_id'] = movie_encoder.fit_transform(data['movie_id'])
    
    # 归一化评分（1-5缩放到0-1）
    ratings = data['rating'].values / 5.0
    
    return data['user_id'].values, data['movie_id'].values, ratings

# DLRM模型架构（修改为评分预测）
class DLRM(nn.Module):
    def __init__(self):
        super(DLRM, self).__init__()
        self.user_embed = nn.Embedding(config['categorical_sizes'][0], config['embedding_dim'])
        self.movie_embed = nn.Embedding(config['categorical_sizes'][1], config['embedding_dim'])
        
        # 顶部MLP：输入维度改为33（16+16+1）
        self.top_mlp = nn.Sequential(
            nn.Linear(33, 128),  # 关键修改：输入维度从48改为33
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, user, movie):
        user_embed = self.user_embed(user)  # shape: (batch_size, 16)
        movie_embed = self.movie_embed(movie)  # shape: (batch_size, 16)
        
        # 特征交互（点积后保持维度）
        interaction = torch.sum(user_embed * movie_embed, dim=1, keepdim=True)  # shape: (batch_size, 1)
        
        # 拼接所有特征
        combined = torch.cat([user_embed, movie_embed, interaction], dim=1)  # shape: (batch_size, 33)
        
        # 输出评分（0-1范围）
        output = self.top_mlp(combined).squeeze()  # shape: (batch_size,)
        return torch.sigmoid(output)

# 初始化模型
model = DLRM().to(device)
optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
criterion = nn.MSELoss()  # 回归任务用MSE损失
scaler = GradScaler(enabled=config['amp_enabled'])

# 训练函数（改用RMSE评估）
def train_model(model, train_loader, val_loader, num_epochs):
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for batch in tqdm(train_loader, desc="Training"):
            user = batch['user'].to(device)
            movie = batch['movie'].to(device)
            rating = batch['rating'].to(device)
            
            optimizer.zero_grad()
            
            with autocast(enabled=config['amp_enabled']):
                outputs = model(user, movie)
                loss = criterion(outputs, rating)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        
        print(f"Epoch {epoch+1}: Train Loss = {train_loss/len(train_loader):.4f}, Val RMSE = {val_loss/len(val_loader):.4f}")

# 加载数据
users, movies, ratings = preprocess_data('/home/yongfuzhen/GPU-Sharing/benchmark/training/DLRM/ml-10M100K/ratings.dat')
train_u, val_u, train_m, val_m, train_r, val_r = train_test_split(
    users, movies, ratings, test_size=0.2, random_state=42
)

# 创建DataLoader
train_dataset = MovieLensDataset(train_u, train_m, train_r)
val_dataset = MovieLensDataset(val_u, val_m, val_r)
train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)

# 启动训练
trained_model = train_model(model, train_loader, val_loader, config['num_epochs'])
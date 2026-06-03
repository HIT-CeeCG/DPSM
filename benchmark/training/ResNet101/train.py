import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import math
import logging
import time
import argparse
import sys

# 测试用
parser = argparse.ArgumentParser(description='Train')
parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
args = parser.parse_args()


# 配置日志
logging.basicConfig(
    filename='./log.log',  # 日志文件名
    filemode='w',            # 覆盖模式 ('w' 表示覆盖，'a' 表示追加)
    level=logging.INFO,      # 日志级别
    format='%(asctime)s - %(message)s'  # 日志格式
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 超参数配置（针对ResNet-101优化）
config = {
    "batch_size": args.batch_size,
    "num_epochs": args.epochs,
    "base_lr": 3e-4,           # 初始学习率
    "warmup_epochs": 5,        # 学习率预热阶段
    "weight_decay": 2e-4,      # 更强的权重衰减
    "num_classes": 5,
    "pretrained": True,
    "freeze_blocks": 5,        # 冻结前5个基础块
    "amp_enabled": True,
    "grad_clip": 1.0,          # 梯度裁剪阈值
    "label_smoothing": 0.1     # 新增标签平滑正则
}

# 数据增强（更激进的增强策略）
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(45),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2)
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# 数据集加载（保持结构一致性）
dataset = datasets.ImageFolder('../ShuffleNet/flowers-recognition/flowers', transform=data_transforms['train'])
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                         shuffle=True, num_workers=8, pin_memory=True, 
                         persistent_workers=True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                       shuffle=False, num_workers=4)

# 构建ResNet-101模型（带冻结策略）
def build_resnet101(num_classes=5):
    model = models.resnet101(pretrained=config['pretrained'])
    
    # 精细化冻结策略（基于block层级）
    if config['freeze_blocks'] > 0:
        frozen_layers = []
        for block_num in range(1, config['freeze_blocks']+1):
            frozen_layers.extend([f'layer{block_num}', f'conv1', 'bn1'])
            
        for name, param in model.named_parameters():
            if any(layer in name for layer in frozen_layers):
                param.requires_grad = False
    
    # 分类头增强（添加批量归一化）
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes)
    )
    
    # 权重初始化（仅全连接层）
    for m in model.fc.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            nn.init.constant_(m.bias, 0)
    
    return model.to(device)

model = build_resnet101(config['num_classes'])

# 优化器配置（带学习率预热）
optimizer = optim.SGD(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=config['base_lr'],
    momentum=0.9,
    weight_decay=config['weight_decay']
)

# 学习率调度（带预热的cosine退火）
def lr_lambda(epoch):
    if epoch < config['warmup_epochs']:
        return (epoch + 1) / config['warmup_epochs']
    else:
        ratio = (epoch - config['warmup_epochs']) / (config['num_epochs'] - config['warmup_epochs'])
        return 0.5 * (1 + math.cos(math.pi * ratio))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
criterion = nn.CrossEntropyLoss(label_smoothing=config['label_smoothing'])
scaler = GradScaler(enabled=config['amp_enabled'])

# 增强型训练循环
def train_model(model, criterion, optimizer, scheduler, num_epochs):
    best_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'lr': []}

    for epoch in range(num_epochs):
        logging.info(f'Epoch {epoch+1}/{num_epochs}')
        logging.info('-' * 10)
        
        # 训练阶段
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(train_loader, desc="Training",disable=True)

        for step, (inputs, labels) in enumerate(progress_bar):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            
            with autocast(enabled=config['amp_enabled']):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            if config['grad_clip'] > 0:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), config['grad_clip'])
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            if step % 1 == 0:  # 每1个step输出一次
                logging.info(f'Epoch [{epoch+1}/{num_epochs}], Step [{step}/{len(train_loader)}], Loss: {loss.item():.4f}')

            progress_bar.set_postfix(loss=loss.item())

        # 学习率调整
        scheduler.step()
    
    return model

start_time = time.time()  # 记录训练开始时间

logging.info(f'====== Epoch {args.epochs} BatchSize {args.batch_size} ======')

# 启动训练
trained_model = train_model(model, criterion, optimizer, scheduler, config['num_epochs'])

end_time = time.time()    # 记录训练结束时间

total_time = end_time - start_time

logging.info(f"Total training time: {total_time:.2f} seconds")

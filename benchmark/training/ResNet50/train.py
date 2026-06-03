import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import logging
import time

import argparse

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

# 设备配置
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# 超参数配置
config = {
    "batch_size": args.batch_size,
    "num_epochs": args.epochs,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,      # 增加L2正则化
    "num_classes": 5,
    "pretrained": True,
    "freeze_blocks": 4,       # 冻结前4个基础块
    "amp_enabled": True        # 启用混合精度训练
}

# 数据增强（添加更多针对ResNet的增强）
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

dataset = datasets.ImageFolder('../ShuffleNet/flowers-recognition/flowers', transform=data_transforms['train'])
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                         shuffle=True, num_workers=8, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                       shuffle=False, num_workers=4)

# 构建ResNet-50模型（支持部分冻结）
def build_resnet50(num_classes=5):
    model = models.resnet50(pretrained=config['pretrained'])
    
    # 冻结指定层（参考论文微调策略）
    if config['freeze_blocks'] > 0:
        layer_names = [f'layer{k}' for k in range(1, config['freeze_blocks']+1)]
        for name, param in model.named_parameters():
            if any(layer in name for layer in layer_names):
                param.requires_grad = False
    
    # 修改最后一层（保持与之前脚本统一结构）
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),  # 增大Dropout率防止过拟合
        nn.Linear(in_features, num_classes)
    )
    return model.to(device)

model = build_resnet50(config['num_classes'])

# 定义优化策略（使用SGD更适合ResNet）
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=config['learning_rate'],
    momentum=0.9,
    weight_decay=config['weight_decay']
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['num_epochs'])

# 混合精度训练组件
scaler = GradScaler(enabled=config['amp_enabled'])

# 增强型训练函数
def train_model(model, criterion, optimizer, scheduler, num_epochs):
    best_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(num_epochs):
        logging.info(f'Epoch {epoch+1}/{num_epochs}')
        logging.info('-' * 10)

        # 训练阶段（添加混合精度支持）
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for step, (inputs, labels) in enumerate(tqdm(train_loader, desc="Training",disable=True)):
        # for inputs, labels in tqdm(train_loader, desc="Training",disable=True):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            
            with autocast(enabled=config['amp_enabled']):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            # 输出当前 step
            if step % 1 == 0:  # 每1个step输出一次
                logging.info(f'Epoch [{epoch+1}/{num_epochs}], Step [{step}/{len(train_loader)}], Loss: {loss.item():.4f}')

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc)

        # # 验证阶段
        # model.eval()
        # val_running_loss = 0.0
        # val_running_corrects = 0

        # with torch.no_grad():
        #     for inputs, labels in tqdm(val_loader, desc="Validation",disable=True):
        #         inputs = inputs.to(device)
        #         labels = labels.to(device)

        #         outputs = model(inputs)
        #         loss = criterion(outputs, labels)
        #         _, preds = torch.max(outputs, 1)

        #         val_running_loss += loss.item() * inputs.size(0)
        #         val_running_corrects += torch.sum(preds == labels.data)

        # val_epoch_loss = val_running_loss / len(val_dataset)
        # val_epoch_acc = val_running_corrects.double() / len(val_dataset)
        # history['val_loss'].append(val_epoch_loss)
        # history['val_acc'].append(val_epoch_acc)

        # 学习率调整
        scheduler.step()

        # 保存最佳模型（添加完整状态保存）
        # if val_epoch_acc > best_acc:
        #     best_acc = val_epoch_acc
        #     torch.save({
        #         'epoch': epoch,
        #         'arch': 'resnet50',
        #         'model_state_dict': model.state_dict(),
        #         'optimizer_state_dict': optimizer.state_dict(),
        #         'scheduler_state_dict': scheduler.state_dict(),
        #         'best_acc': best_acc
        #     }, 'outputs/resnet50_best.pth')

        logging.info(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        # print(f'Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}\n')

    return model

start_time = time.time()  # 记录训练开始时间

logging.info(f'====== Epoch {args.epochs} BatchSize {args.batch_size} ======')

# 启动训练
trained_model = train_model(model, criterion, optimizer, scheduler, config['num_epochs'])

end_time = time.time()    # 记录训练结束时间

total_time = end_time - start_time

logging.info(f"Total training time: {total_time:.2f} seconds")
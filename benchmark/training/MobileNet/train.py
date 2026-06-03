import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import logging
import time

import argparse

# 测试用
parser = argparse.ArgumentParser(description='Train')
parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
args = parser.parse_args()

# 配置日志
logging.basicConfig(
    filename='/home/yongfuzhen/GPU-Sharing/benchmark/training/MobileNet/log.log',  # 日志文件名
    filemode='w',            # 覆盖模式 ('w' 表示覆盖，'a' 表示追加)
    level=logging.INFO,      # 日志级别
    format='%(asctime)s - %(message)s'  # 日志格式
)

# 设备配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 超参数设置
config = {
    "batch_size": args.batch_size,
    "num_epochs": args.epochs,
    "learning_rate": 0.0001,
    "num_classes": 5,        # 花卉数据集类别数
    "pretrained": True,       # 使用ImageNet预训练权重
    "freeze_backbone": True  # 冻结特征提取层
}

# 数据增强与标准化
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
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

# 加载数据集
dataset = datasets.ImageFolder('/home/yongfuzhen/GPU-Sharing/benchmark/training/ShuffleNet/flowers-recognition/flowers', transform=data_transforms['train'])
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                         shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                       shuffle=False, num_workers=4)

# 构建MobileNetV2模型
def build_mobilenet(num_classes=5):
    # 加载预训练模型
    model = models.mobilenet_v2(pretrained=config['pretrained'])
    
    if config['freeze_backbone']:
        for param in model.features.parameters():
            param.requires_grad = False
    
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes)
    )
    return model.to(device)

model = build_mobilenet(config['num_classes'])

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),  # 仅优化可训练参数
    lr=config['learning_rate']
)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# 训练函数
def train_model(model, criterion, optimizer, scheduler, num_epochs):
    best_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(num_epochs):
        logging.info(f'Epoch {epoch+1}/{num_epochs}')
        logging.info('-' * 10)

        # 训练阶段
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for step, (inputs, labels) in enumerate(tqdm(train_loader, desc="Training",disable=True)):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            loss.backward()
            optimizer.step()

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
        #     for step, (inputs, labels) in enumerate(tqdm(val_loader, desc="Validation", disable=True)):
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

        scheduler.step()

        # if val_epoch_acc > best_acc:
        #     best_acc = val_epoch_acc
        #     torch.save({
        #         'epoch': epoch,
        #         'model_state_dict': model.state_dict(),
        #         'optimizer_state_dict': optimizer.state_dict(),
        #     }, 'outputs/best_model.pth')

        logging.info(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        # logging.info(f'Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}\n')

    return model

start_time = time.time()  # 记录训练开始时间

logging.info(f'====== Epoch {args.epochs} BatchSize {args.batch_size} ======')

trained_model = train_model(model, criterion, optimizer, scheduler, config['num_epochs'])

end_time = time.time()    # 记录训练结束时间

total_time = end_time - start_time

logging.info(f"Total training time: {total_time:.2f} seconds")
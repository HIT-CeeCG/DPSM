import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import logging
import time
import argparse

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 测试用
parser = argparse.ArgumentParser(description='Train')
parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
args = parser.parse_args()

# 配置日志
logging.basicConfig(
    filename='/home/yongfuzhen/GPU-Sharing/benchmark/training/ShuffleNet/log.log',  # 日志文件名
    filemode='w',            # 覆盖模式 ('w' 表示覆盖，'a' 表示追加)
    level=logging.INFO,      # 日志级别
    format='%(asctime)s - %(message)s'  # 日志格式
)

# 超参数设置
config = {
    "batch_size": args.batch_size,
    "num_epochs": args.epochs,
    "learning_rate": 0.001,
    "num_classes": 5,
    "model_size": "1.0x"
}

data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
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

dataset = datasets.ImageFolder('/home/yongfuzhen/GPU-Sharing/benchmark/training/ShuffleNet/flowers-recognition/flowers', transform=data_transforms['train'])
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)

def build_shufflenet(num_classes=5, pretrained=True):
    model = models.shufflenet_v2_x1_0(pretrained=pretrained)
    
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes)
    )
    return model.to(device)

model = build_shufflenet(config['num_classes'])

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

def train_model(model, criterion, optimizer, scheduler, num_epochs):
    # best_acc = 0.0
    # history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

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

        # epoch_loss = running_loss / len(train_dataset)
        # epoch_acc = running_corrects.double() / len(train_dataset)
        # history['train_loss'].append(epoch_loss)
        # history['train_acc'].append(epoch_acc)

            if step % 1 == 0:  # 每1个step输出一次
                    logging.info(f'Epoch [{epoch+1}/{num_epochs}], Step [{step}/{len(train_loader)}], Loss: {loss.item():.4f}')

        # model.eval()
        # val_running_loss = 0.0
        # val_running_corrects = 0

        # with torch.no_grad():
        #     for inputs, labels in tqdm(val_loader, desc="Validation"):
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
        #         'loss': criterion,
        #     }, 'outputs/best_model.pth')

        # print(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        # print(f'Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}\n')
    
    return model

start_time = time.time()  # 记录训练开始时间

logging.info(f'====== Epoch {args.epochs} BatchSize {args.batch_size} ======')

# 启动训练
trained_model = train_model(model, criterion, optimizer, scheduler, config['num_epochs'])

end_time = time.time()    # 记录训练结束时间

total_time = end_time - start_time

logging.info(f"Total training time: {total_time:.2f} seconds")
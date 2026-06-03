import torch
import os
from torch import nn, optim
import torchvision.transforms as transforms
from torchvision import datasets
from torchvision import models
from torch.utils.data import DataLoader

import time

# 使用本地数据集的路径
def main():

    start_time = time.perf_counter()  # 使用 perf_counter() 记录开始时间，精度更高
    
    batchsz = 64
    
    # 设置本地数据集路径
    data_dir = './data/cifar-10-python'

    cifar_train = datasets.CIFAR10(data_dir, train=True, transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ]), download=False)
    cifar_train = DataLoader(cifar_train, batch_size=batchsz, shuffle=True)

    cifar_test = datasets.CIFAR10(data_dir, train=False, transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ]), download=False)
    cifar_test = DataLoader(cifar_test, batch_size=1, shuffle=True)

    x, label = next(iter(cifar_train))
    print('x:', x.shape, 'label:', label.shape)

    device = torch.device('cuda:0')
    model = models.resnet18().to(device)
    print(*list(model.children())[-3:-2])

    criteon = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print(next(iter(cifar_test))[0].shape)

    for epoch in range(1):
        model.train()

        for batchidx, (x, label) in enumerate(cifar_train):
            x, label = x.to(device), label.to(device)

            logits = model(x)
            loss = criteon(logits, label)

            # backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print("epoch:", epoch, "index:", batchidx)
            if batchidx>100:
                break
        print(epoch, 'loss:', loss.item())

        # 保存模型
        save_dir = "model2"
        os.makedirs(save_dir, exist_ok=True)
        torch.save(model, os.path.join(save_dir, "test.pth"))
        torch.save(model.state_dict(), os.path.join(save_dir, "test2.pth"))

    end_time = time.perf_counter()  # 使用 perf_counter() 记录结束时间
    total_time = end_time - start_time  # 计算总耗时
    print(f"Total execution time: {total_time:.6f} seconds")  # 输出执行时间，精确到微秒

if __name__ == '__main__':
    main()

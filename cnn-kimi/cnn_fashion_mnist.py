#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 PyTorch 的 CNN 图像分类项目 - FashionMNIST
端到端训练与评测脚本
"""

import os
import time
import warnings

# 配置 Hugging Face 镜像（国内下载加速）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

# 忽略警告
warnings.filterwarnings('ignore')

# 设置随机种子保证可复现
torch.manual_seed(42)
np.random.seed(42)

# 硬件配置：仅限 CPU
device = torch.device("cpu")
print(f"使用设备: {device}")

# ==================== 超参数配置 ====================
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 3  # 控制训练轮数，确保10分钟内完成
NUM_CLASSES = 10
SUBSET_SIZE = 5000  # 使用子集加速训练

# FashionMNIST 类别名称
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


# ==================== 数据模块 ====================
def get_data_loaders():
    """
    加载并预处理 FashionMNIST 数据集
    包含：自动下载、标准化处理、DataLoader 设置
    """
    # 数据预处理：转换为 Tensor 并标准化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # FashionMNIST 单通道标准化
    ])

    print("正在下载/加载 FashionMNIST 数据集...")

    # 训练集
    train_dataset = datasets.FashionMNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    # 测试集
    test_dataset = datasets.FashionMNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # 使用子集加速训练（确保10分钟内完成）
    train_indices = np.random.choice(len(train_dataset), SUBSET_SIZE, replace=False)
    test_indices = np.random.choice(len(test_dataset), SUBSET_SIZE // 5, replace=False)

    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)

    # DataLoader 设置
    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Windows 下设为 0 避免多进程问题
        pin_memory=False
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print(f"训练集大小: {len(train_subset)}")
    print(f"测试集大小: {len(test_subset)}")

    return train_loader, test_loader


# ==================== 模型架构 ====================
class CNN(nn.Module):
    """
    经典 CNN 架构
    包含：2个卷积层 + 池化层 + 3个全连接层
    """

    def __init__(self, num_classes=10):
        super(CNN, self).__init__()

        # 第一个卷积块：1通道 -> 32通道
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 28x28 -> 14x14
        )

        # 第二个卷积块：32通道 -> 64通道
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 14x14 -> 7x7
        )

        # Dropout 防止过拟合
        self.dropout = nn.Dropout(0.5)

        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ==================== 训练模块 ====================
def train_model(model, train_loader, criterion, optimizer, epochs):
    """
    模型训练循环
    实时打印每轮的 Loss 和准确率
    """
    model.train()
    print("\n" + "=" * 50)
    print("开始训练...")
    print("=" * 50)

    for epoch in range(epochs):
        epoch_start = time.time()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # 前向传播
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # 每 50 个 batch 打印一次进度
            if (batch_idx + 1) % 50 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}], "
                      f"Batch [{batch_idx + 1}/{len(train_loader)}], "
                      f"Loss: {loss.item():.4f}")

        # 计算 epoch 级别的统计
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        epoch_time = time.time() - epoch_start

        print(f"\nEpoch [{epoch + 1}/{epochs}] 完成:")
        print(f"  - 平均 Loss: {epoch_loss:.4f}")
        print(f"  - 训练准确率: {epoch_acc:.2f}%")
        print(f"  - 耗时: {epoch_time:.2f} 秒")
        print("-" * 50)

    print("训练完成！")
    return model


# ==================== 评测模块 ====================
def evaluate_model(model, test_loader):
    """
    模型评测
    计算测试集准确率和生成分类报告
    """
    model.eval()
    all_preds = []
    all_labels = []

    print("\n" + "=" * 50)
    print("开始评测...")
    print("=" * 50)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算准确率
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"\n测试集准确率: {accuracy * 100:.2f}%")

    # 生成分类报告
    print("\n分类报告:")
    print("-" * 50)
    report = classification_report(
        all_labels,
        all_preds,
        target_names=CLASS_NAMES,
        digits=4
    )
    print(report)

    return accuracy, report


# ==================== 主函数 ====================
def main():
    """主函数：端到端流程"""
    total_start = time.time()

    print("=" * 60)
    print("CNN 图像分类项目 - FashionMNIST")
    print("=" * 60)

    # 1. 数据加载
    print("\n[1/4] 数据加载与预处理...")
    data_start = time.time()
    train_loader, test_loader = get_data_loaders()
    print(f"数据加载完成，耗时: {time.time() - data_start:.2f} 秒")

    # 2. 模型初始化
    print("\n[2/4] 模型初始化...")
    model = CNN(num_classes=NUM_CLASSES).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 3. 训练
    print("\n[3/4] 模型训练...")
    model = train_model(model, train_loader, criterion, optimizer, EPOCHS)

    # 4. 评测
    print("\n[4/4] 模型评测...")
    accuracy, report = evaluate_model(model, test_loader)

    # 总结
    total_time = time.time() - total_start
    print("\n" + "=" * 60)
    print("项目执行总结")
    print("=" * 60)
    print(f"总耗时: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")
    print(f"最终测试准确率: {accuracy * 100:.2f}%")
    print(f"训练数据量: {SUBSET_SIZE} 张")
    print(f"测试数据量: {SUBSET_SIZE // 5} 张")
    print(f"训练轮数: {EPOCHS}")
    print("=" * 60)

    # 保存模型
    model_path = 'cnn_fashion_mnist_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"\n模型已保存至: {model_path}")

    return accuracy


if __name__ == '__main__':
    main()


"""
==================== 运行指令 ====================

1. 激活 conda 环境:
   conda activate ai_env

2. 运行脚本:
   python cnn_fashion_mnist.py

或者使用完整路径:
   E:\Program\python\dogfooding\classic_neural_network\cnn-kimi> conda activate ai_env
   E:\Program\python\dogfooding\classic_neural_network\cnn-kimi> python cnn_fashion_mnist.py

=================================================
"""

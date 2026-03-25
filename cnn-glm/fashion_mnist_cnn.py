"""
FashionMNIST CNN 图像分类项目
基于 PyTorch 的端到端 CNN 图像分类项目
在普通 CPU 环境下 10 分钟内完成训练与评测
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import time
import random

device = torch.device("cpu")
print(f"使用设备: {device}")

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

BATCH_SIZE = 64
TRAIN_SUBSET_SIZE = 10000
TEST_SUBSET_SIZE = 2000
EPOCHS = 5
LEARNING_RATE = 0.001

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

print("=" * 60)
print("开始下载数据集...")
print("=" * 60)

train_dataset_full = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset_full = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

print(f"完整训练集大小: {len(train_dataset_full)}")
print(f"完整测试集大小: {len(test_dataset_full)}")

train_indices = random.sample(range(len(train_dataset_full)), TRAIN_SUBSET_SIZE)
test_indices = random.sample(range(len(test_dataset_full)), TEST_SUBSET_SIZE)

train_dataset = Subset(train_dataset_full, train_indices)
test_dataset = Subset(test_dataset_full, test_indices)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"训练子集大小: {len(train_dataset)}")
print(f"测试子集大小: {len(test_dataset)}")
print("数据加载完成！\n")


class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 10)
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        
        x = x.view(-1, 128 * 3 * 3)
        
        x = self.dropout1(self.relu(self.fc1(x)))
        x = self.dropout2(self.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x


print("=" * 60)
print("模型架构")
print("=" * 60)
model = FashionCNN().to(device)
print(model)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n总参数量: {total_params:,}")
print(f"可训练参数量: {trainable_params:,}\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        if (batch_idx + 1) % 30 == 0:
            print(f"  Batch [{batch_idx + 1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} "
                  f"Acc: {100 * correct / total:.2f}%")
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def evaluate(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    test_loss = running_loss / len(test_loader)
    test_acc = 100 * correct / total
    return test_loss, test_acc, all_predictions, all_labels


print("=" * 60)
print("开始训练")
print("=" * 60)
print(f"训练配置: Epochs={EPOCHS}, Batch Size={BATCH_SIZE}, LR={LEARNING_RATE}")
print(f"训练样本: {len(train_dataset)}, 测试样本: {len(test_dataset)}\n")

start_time = time.time()
train_losses = []
train_accs = []
test_losses = []
test_accs = []

for epoch in range(EPOCHS):
    epoch_start = time.time()
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("-" * 40)
    
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
    test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)
    
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_losses.append(test_loss)
    test_accs.append(test_acc)
    
    epoch_time = time.time() - epoch_start
    print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
    print(f"  测试 - Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%")
    print(f"  耗时: {epoch_time:.2f}秒\n")

total_time = time.time() - start_time
print("=" * 60)
print("训练完成!")
print("=" * 60)
print(f"总训练时间: {total_time:.2f}秒 ({total_time/60:.2f}分钟)\n")


print("=" * 60)
print("最终评估")
print("=" * 60)

final_test_loss, final_test_acc, all_predictions, all_labels = evaluate(
    model, test_loader, criterion, device
)

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

print(f"\n最终测试集准确率: {final_test_acc:.2f}%")
print(f"最终测试集损失: {final_test_loss:.4f}\n")

print("分类报告 (Classification Report):")
print("-" * 60)
report = classification_report(all_labels, all_predictions, 
                               target_names=class_names, digits=4)
print(report)

print("\n训练过程汇总:")
print("-" * 60)
print(f"{'Epoch':<8}{'Train Loss':<15}{'Train Acc':<15}{'Test Loss':<15}{'Test Acc':<15}")
print("-" * 60)
for i in range(EPOCHS):
    print(f"{i+1:<8}{train_losses[i]:<15.4f}{train_accs[i]:<15.2f}%"
          f"{test_losses[i]:<15.4f}{test_accs[i]:<15.2f}%")

print("\n" + "=" * 60)
print("项目运行总结")
print("=" * 60)
print(f"数据集: FashionMNIST (训练子集: {TRAIN_SUBSET_SIZE}, 测试子集: {TEST_SUBSET_SIZE})")
print(f"模型: 3层CNN + 3层全连接 (参数量: {total_params:,})")
print(f"训练轮数: {EPOCHS}")
print(f"最终测试准确率: {final_test_acc:.2f}%")
print(f"总运行时间: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
print("=" * 60)


"""
==========================================
运行指令
==========================================

在终端中执行以下命令：

1. 激活 conda 环境:
   conda activate ai_env

2. 运行脚本:
   python fashion_mnist_cnn.py

或者一行命令:
   conda activate ai_env && python fashion_mnist_cnn.py

==========================================
依赖安装（如需要）
==========================================

pip install torch torchvision scikit-learn numpy

==========================================
"""

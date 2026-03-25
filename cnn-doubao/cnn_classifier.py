import os
# Configure Hugging Face mirror for faster download in China
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report
import numpy as np
import time

# Set device to CPU explicitly
device = torch.device("cpu")
print(f"Using device: {device}")

# Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5
DATA_SUBSET_RATIO = 0.5  # Use 50% of data to speed up training
PRINT_INTERVAL = 100

# Data transformations with normalization
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
])

# Download and load FashionMNIST dataset
print("Loading FashionMNIST dataset...")
train_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# Create data subset to speed up training
train_size = len(train_dataset)
subset_train_size = int(train_size * DATA_SUBSET_RATIO)
train_indices = np.random.choice(train_size, subset_train_size, replace=False)
train_subset = Subset(train_dataset, train_indices)

test_size = len(test_dataset)
subset_test_size = int(test_size * DATA_SUBSET_RATIO)
test_indices = np.random.choice(test_size, subset_test_size, replace=False)
test_subset = Subset(test_dataset, test_indices)

# Create DataLoaders
train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0  # Set to 0 for CPU compatibility
)

test_loader = DataLoader(
    test_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(f"Training samples: {len(train_subset)}, Testing samples: {len(test_subset)}")

# Define CNN model
class CNNClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(CNNClassifier, self).__init__()
        # First convolutional layer
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Second convolutional layer
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Third convolutional layer (additional for better feature extraction)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc_layers(x)
        return x

# Initialize model, loss function, and optimizer
model = CNNClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training loop
print("\nStarting training...")
start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # Forward pass
        outputs = model(data)
        loss = criterion(outputs, target)
        
        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        train_loss += loss.item() * data.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
        
        # Print progress
        if batch_idx % PRINT_INTERVAL == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Step [{batch_idx}/{len(train_loader)}], '
                  f'Loss: {loss.item():.4f}')

    # Calculate epoch statistics
    epoch_loss = train_loss / len(train_subset)
    epoch_acc = 100 * correct / total
    print(f'\nEpoch {epoch+1} Summary: Average Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%\n')

# Calculate training time
training_time = time.time() - start_time
print(f"Training completed in {training_time:.2f} seconds")

# Evaluation on test set
print("\nEvaluating on test set...")
model.eval()
test_loss = 0.0
correct = 0
total = 0
all_targets = []
all_predictions = []

with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        outputs = model(data)
        loss = criterion(outputs, target)
        
        test_loss += loss.item() * data.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
        
        # Collect for classification report
        all_targets.extend(target.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

# Calculate test statistics
test_loss = test_loss / len(test_subset)
test_acc = 100 * correct / total

# FashionMNIST class labels
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Generate classification report
print("\n" + "="*60)
print("TEST SET RESULTS")
print("="*60)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.2f}%")
print("\nClassification Report:")
print(classification_report(all_targets, all_predictions, target_names=class_names))
print("="*60)

# Save the model
torch.save(model.state_dict(), 'fashion_mnist_cnn.pth')
print("\nModel saved as 'fashion_mnist_cnn.pth'")

"""
运行指令说明:
1. 激活conda环境:
   conda activate ai_env

2. 运行脚本:
   python cnn_classifier.py

注意:
- 脚本会自动下载FashionMNIST数据集到./data目录
- 模型权重会保存在当前目录为fashion_mnist_cnn.pth
- 使用50%的数据子集和5个epoch以确保在10分钟内完成训练
"""

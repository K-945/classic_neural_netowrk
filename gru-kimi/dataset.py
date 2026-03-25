"""
Dataset 和 DataLoader 封装模块
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class TimeSeriesDataset(Dataset):
    """时间序列数据集类"""
    
    def __init__(self, X, y):
        """
        Args:
            X: 输入序列，形状 (n_samples, seq_length)
            y: 目标序列，形状 (n_samples, pred_length)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_dataloaders(data, seq_length=50, pred_length=1, 
                       train_ratio=0.7, val_ratio=0.15,
                       batch_size=64, num_workers=0):
    """
    创建训练、验证和测试 DataLoader
    
    Args:
        data: 原始时间序列数据
        seq_length: 输入序列长度
        pred_length: 预测序列长度
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        batch_size: 批次大小
        num_workers: 数据加载线程数
    
    Returns:
        train_loader: 训练集 DataLoader
        val_loader: 验证集 DataLoader
        test_loader: 测试集 DataLoader
        train_size: 训练集大小
        val_size: 验证集大小
    """
    from data_generator import create_sequences
    
    # 创建序列
    X, y = create_sequences(data, seq_length, pred_length)
    
    # 划分数据集
    n_samples = len(X)
    train_size = int(n_samples * train_ratio)
    val_size = int(n_samples * val_ratio)
    test_size = n_samples - train_size - val_size
    
    # 分割数据
    X_train = X[:train_size]
    y_train = y[:train_size]
    
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]
    
    # 创建数据集
    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    test_dataset = TimeSeriesDataset(X_test, y_test)
    
    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,  # 训练集打乱
        num_workers=num_workers,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    return train_loader, val_loader, test_loader, train_size, val_size


if __name__ == "__main__":
    # 测试代码
    from data_generator import generate_time_series_data, MinMaxNormalizer
    
    # 生成数据
    raw_data = generate_time_series_data(n_samples=4000)
    
    # 归一化
    normalizer = MinMaxNormalizer()
    data = normalizer.fit_transform(raw_data)
    
    # 创建 DataLoader
    train_loader, val_loader, test_loader, train_size, val_size = create_dataloaders(
        data, seq_length=50, batch_size=64
    )
    
    print(f"训练集大小: {train_size}")
    print(f"验证集大小: {val_size}")
    print(f"测试集大小: {len(test_loader.dataset)}")
    
    # 测试一个批次
    for batch_X, batch_y in train_loader:
        print(f"批次输入形状: {batch_X.shape}")
        print(f"批次目标形状: {batch_y.shape}")
        break

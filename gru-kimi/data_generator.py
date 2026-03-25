"""
数据生成模块：生成带噪声的正弦波与余弦波组合数据
"""
import numpy as np
import torch


def generate_time_series_data(n_samples=4000, seq_length=50, noise_level=0.1, seed=42):
    """
    生成模拟时间序列数据（正弦波 + 余弦波 + 噪声）
    
    Args:
        n_samples: 总样本数
        seq_length: 序列长度
        noise_level: 噪声水平
        seed: 随机种子
    
    Returns:
        data: 生成的数据 (n_samples,)
    """
    np.random.seed(seed)
    
    # 生成时间轴
    t = np.linspace(0, n_samples * 0.1, n_samples)
    
    # 基础信号：正弦波 + 余弦波组合
    # 使用不同频率的组合使数据更复杂
    signal = (
        2.0 * np.sin(0.5 * t) +          # 低频正弦波
        1.0 * np.cos(1.0 * t) +          # 中频余弦波
        0.5 * np.sin(2.0 * t + np.pi/4)  # 高频正弦波，有相位偏移
    )
    
    # 添加趋势项
    trend = 0.001 * t
    
    # 添加高斯噪声
    noise = np.random.normal(0, noise_level, n_samples)
    
    # 组合信号
    data = signal + trend + noise
    
    return data.astype(np.float32)


def create_sequences(data, seq_length, pred_length=1):
    """
    将时间序列数据转换为输入序列和目标序列
    
    Args:
        data: 原始时间序列数据
        seq_length: 输入序列长度
        pred_length: 预测序列长度
    
    Returns:
        X: 输入序列 (n_samples, seq_length)
        y: 目标序列 (n_samples, pred_length)
    """
    X, y = [], []
    
    for i in range(len(data) - seq_length - pred_length + 1):
        # 输入序列
        seq_x = data[i:(i + seq_length)]
        # 目标值（下一个时间步）
        seq_y = data[i + seq_length:i + seq_length + pred_length]
        
        X.append(seq_x)
        y.append(seq_y)
    
    return np.array(X), np.array(y)


class MinMaxNormalizer:
    """Min-Max 归一化器"""
    
    def __init__(self):
        self.min_val = None
        self.max_val = None
    
    def fit(self, data):
        """计算归一化参数"""
        self.min_val = np.min(data)
        self.max_val = np.max(data)
        return self
    
    def transform(self, data):
        """归一化数据到 [0, 1] 范围"""
        if self.min_val is None or self.max_val is None:
            raise ValueError("请先调用 fit 方法")
        return (data - self.min_val) / (self.max_val - self.min_val + 1e-8)
    
    def inverse_transform(self, data):
        """反归一化数据"""
        if self.min_val is None or self.max_val is None:
            raise ValueError("请先调用 fit 方法")
        return data * (self.max_val - self.min_val) + self.min_val
    
    def fit_transform(self, data):
        """拟合并转换"""
        self.fit(data)
        return self.transform(data)


if __name__ == "__main__":
    # 测试数据生成
    data = generate_time_series_data(n_samples=4000)
    print(f"生成数据形状: {data.shape}")
    print(f"数据范围: [{data.min():.4f}, {data.max():.4f}]")
    
    # 测试序列创建
    X, y = create_sequences(data, seq_length=50)
    print(f"输入序列形状: {X.shape}")
    print(f"目标序列形状: {y.shape}")
    
    # 测试归一化
    normalizer = MinMaxNormalizer()
    data_normalized = normalizer.fit_transform(data)
    print(f"归一化后数据范围: [{data_normalized.min():.4f}, {data_normalized.max():.4f}]")

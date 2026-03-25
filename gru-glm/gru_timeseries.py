"""
GRU 时间序列预测项目
基于 PyTorch 实现多层 GRU 模型进行时间序列预测
运行环境: Conda 环境 ai_env
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import time
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def generate_time_series_data(n_samples=3000, seq_length=50):
    t = np.linspace(0, 100, n_samples + seq_length)
    sin_wave = np.sin(t)
    cos_wave = np.cos(t * 0.5)
    noise = np.random.normal(0, 0.1, len(t))
    data = 0.6 * sin_wave + 0.4 * cos_wave + noise
    return data.astype(np.float32)


class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_length):
        self.data = torch.FloatTensor(data)
        self.seq_length = seq_length
    
    def __len__(self):
        return len(self.data) - self.seq_length
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_length]
        y = self.data[idx + self.seq_length]
        return x.unsqueeze(-1), y


class GRUPredictor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1, dropout=0.2):
        super(GRUPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size)
        )
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        out, _ = self.gru(x, h0)
        out = self.fc(out[:, -1, :])
        return out


def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    
    print(f"{'Epoch':<8} {'Train Loss':<15} {'Val Loss':<15} {'Time(s)':<10}")
    print("-" * 50)
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs.squeeze(), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_x)
                val_loss += criterion(outputs.squeeze(), batch_y).item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            elapsed = time.time() - start_time
            print(f"{epoch+1:<8} {train_loss:<15.6f} {val_loss:<15.6f} {elapsed:<10.2f}")
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return train_losses, val_losses


def evaluate_model(model, test_loader, device):
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            predictions.extend(outputs.cpu().numpy().flatten())
            actuals.extend(batch_y.numpy().flatten())
    
    return np.array(predictions), np.array(actuals)


def plot_results(train_losses, val_losses, predictions, actuals, scaler):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(train_losses, label='训练损失', color='blue', linewidth=1.5)
    axes[0].plot(val_losses, label='验证损失', color='red', linewidth=1.5)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].set_title('训练与验证损失曲线', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    predictions_original = scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
    actuals_original = scaler.inverse_transform(actuals.reshape(-1, 1)).flatten()
    
    axes[1].plot(actuals_original, label='真实值', color='blue', linewidth=1, alpha=0.7)
    axes[1].plot(predictions_original, label='预测值', color='red', linewidth=1, alpha=0.7)
    axes[1].set_xlabel('样本索引', fontsize=12)
    axes[1].set_ylabel('值', fontsize=12)
    axes[1].set_title('测试集预测结果对比', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('gru_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    mse = np.mean((predictions_original - actuals_original) ** 2)
    mae = np.mean(np.abs(predictions_original - actuals_original))
    rmse = np.sqrt(mse)
    
    print("\n" + "=" * 50)
    print("测试集评估指标:")
    print(f"  MSE  (均方误差):     {mse:.6f}")
    print(f"  MAE  (平均绝对误差): {mae:.6f}")
    print(f"  RMSE (均方根误差):   {rmse:.6f}")
    print("=" * 50)


def main():
    set_seed(42)
    
    print("=" * 60)
    print("GRU 时间序列预测项目")
    print("=" * 60)
    
    CONFIG = {
        'n_samples': 3000,
        'seq_length': 50,
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.2,
        'batch_size': 64,
        'num_epochs': 40,
        'learning_rate': 0.001,
        'train_ratio': 0.7,
        'val_ratio': 0.15
    }
    
    print(f"\n配置参数:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print()
    
    device = torch.device('cpu')
    print(f"运行设备: {device}")
    
    print("\n[1/5] 生成时间序列数据...")
    raw_data = generate_time_series_data(CONFIG['n_samples'], CONFIG['seq_length'])
    print(f"  数据形状: {raw_data.shape}, 数据范围: [{raw_data.min():.4f}, {raw_data.max():.4f}]")
    
    print("\n[2/5] 数据预处理...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    normalized_data = scaler.fit_transform(raw_data.reshape(-1, 1)).flatten()
    
    train_size = int(len(normalized_data) * CONFIG['train_ratio'])
    val_size = int(len(normalized_data) * CONFIG['val_ratio'])
    
    train_data = normalized_data[:train_size]
    val_data = normalized_data[train_size:train_size + val_size]
    test_data = normalized_data[train_size + val_size:]
    
    print(f"  训练集: {len(train_data)} 样本")
    print(f"  验证集: {len(val_data)} 样本")
    print(f"  测试集: {len(test_data)} 样本")
    
    print("\n[3/5] 创建 DataLoader...")
    train_dataset = TimeSeriesDataset(train_data, CONFIG['seq_length'])
    val_dataset = TimeSeriesDataset(val_data, CONFIG['seq_length'])
    test_dataset = TimeSeriesDataset(test_data, CONFIG['seq_length'])
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    
    print(f"  训练批次数: {len(train_loader)}")
    print(f"  验证批次数: {len(val_loader)}")
    print(f"  测试批次数: {len(test_loader)}")
    
    print("\n[4/5] 构建并训练 GRU 模型...")
    model = GRUPredictor(
        input_size=1,
        hidden_size=CONFIG['hidden_size'],
        num_layers=CONFIG['num_layers'],
        output_size=1,
        dropout=CONFIG['dropout']
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print()
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, criterion, optimizer, 
        CONFIG['num_epochs'], device
    )
    
    print("\n[5/5] 模型评估与可视化...")
    predictions, actuals = evaluate_model(model, test_loader, device)
    plot_results(train_losses, val_losses, predictions, actuals, scaler)
    
    print("\n训练完成！结果图已保存为 'gru_results.png'")


if __name__ == "__main__":
    main()

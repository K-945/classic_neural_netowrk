"""
模型训练模块
"""
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import time


class Trainer:
    """GRU 模型训练器"""
    
    def __init__(self, model, device='cpu', learning_rate=0.001, 
                 weight_decay=1e-5, patience=10):
        """
        Args:
            model: GRU 模型实例
            device: 计算设备 ('cpu' 或 'cuda')
            learning_rate: 学习率
            weight_decay: 权重衰减（L2 正则化）
            patience: 早停耐心值
        """
        self.model = model.to(device)
        self.device = device
        self.patience = patience
        
        # 损失函数：均方误差（适合回归任务）
        self.criterion = nn.MSELoss()
        
        # 优化器：Adam
        self.optimizer = optim.Adam(
            model.parameters(), 
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # 学习率调度器：当验证损失不再下降时降低学习率
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=patience // 2,
            verbose=True
        )
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': []
        }
        
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.early_stop_counter = 0
    
    def train_epoch(self, train_loader):
        """训练一个 Epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)
        
        for batch_X, batch_y in train_loader:
            # 移动数据到设备
            batch_X = batch_X.unsqueeze(-1).to(self.device)  # (batch, seq) -> (batch, seq, 1)
            batch_y = batch_y.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            predictions = self.model(batch_X)
            loss = self.criterion(predictions, batch_y)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新参数
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self, val_loader):
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_loader)
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.unsqueeze(-1).to(self.device)
                batch_y = batch_y.to(self.device)
                
                predictions = self.model(batch_X)
                loss = self.criterion(predictions, batch_y)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(self, train_loader, val_loader, epochs=50, verbose=True):
        """
        训练模型
        
        Args:
            train_loader: 训练集 DataLoader
            val_loader: 验证集 DataLoader
            epochs: 训练轮数
            verbose: 是否显示进度
        
        Returns:
            history: 训练历史
        """
        print(f"开始训练，设备: {self.device}")
        print(f"总 Epoch 数: {epochs}")
        print("-" * 60)
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            
            # 验证
            val_loss = self.validate(val_loader)
            
            # 学习率调度
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rates'].append(current_lr)
            
            epoch_time = time.time() - epoch_start
            
            # 显示进度
            if verbose:
                print(f"Epoch [{epoch+1:3d}/{epochs:3d}] "
                      f"Train Loss: {train_loss:.6f} | "
                      f"Val Loss: {val_loss:.6f} | "
                      f"LR: {current_lr:.6f} | "
                      f"Time: {epoch_time:.2f}s")
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1
            
            # 早停检查
            if self.early_stop_counter >= self.patience:
                print(f"\n早停触发！验证损失 {self.patience} 轮未改善。")
                break
        
        total_time = time.time() - start_time
        print("-" * 60)
        print(f"训练完成！总耗时: {total_time:.2f}s")
        print(f"最佳验证损失: {self.best_val_loss:.6f}")
        
        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("已加载最佳模型权重")
        
        return self.history
    
    def save_model(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }, path)
        print(f"模型已保存到: {path}")
    
    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        print(f"模型已从 {path} 加载")


if __name__ == "__main__":
    # 测试训练器
    from model import GRUModel
    from dataset import create_dataloaders
    from data_generator import generate_time_series_data, MinMaxNormalizer
    
    # 生成数据
    raw_data = generate_time_series_data(n_samples=2000)
    normalizer = MinMaxNormalizer()
    data = normalizer.fit_transform(raw_data)
    
    # 创建 DataLoader
    train_loader, val_loader, test_loader, _, _ = create_dataloaders(
        data, seq_length=50, batch_size=32
    )
    
    # 创建模型
    model = GRUModel(input_size=1, hidden_size=32, num_layers=2, output_size=1)
    
    # 创建训练器
    trainer = Trainer(model, device='cpu', learning_rate=0.001)
    
    # 训练
    history = trainer.train(train_loader, val_loader, epochs=5)
    
    print("\n训练历史:")
    print(f"训练损失: {history['train_loss']}")
    print(f"验证损失: {history['val_loss']}")

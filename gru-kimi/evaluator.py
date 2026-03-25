"""
模型评估和可视化模块
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class Evaluator:
    """GRU 模型评估器"""
    
    def __init__(self, model, device='cpu'):
        """
        Args:
            model: 训练好的 GRU 模型
            device: 计算设备
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def predict(self, test_loader):
        """
        在测试集上进行预测
        
        Args:
            test_loader: 测试集 DataLoader
        
        Returns:
            predictions: 预测值
            actuals: 真实值
        """
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.unsqueeze(-1).to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_X)
                
                predictions.append(outputs.cpu().numpy())
                actuals.append(batch_y.cpu().numpy())
        
        predictions = np.concatenate(predictions, axis=0)
        actuals = np.concatenate(actuals, axis=0)
        
        return predictions, actuals
    
    def calculate_metrics(self, predictions, actuals):
        """
        计算评估指标
        
        Args:
            predictions: 预测值
            actuals: 真实值
        
        Returns:
            metrics: 评估指标字典
        """
        # 确保是一维数组
        predictions = predictions.flatten()
        actuals = actuals.flatten()
        
        mse = mean_squared_error(actuals, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actuals, predictions)
        r2 = r2_score(actuals, predictions)
        
        # 计算 MAPE（平均绝对百分比误差）
        mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-8))) * 100
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }
        
        return metrics
    
    def plot_loss_curve(self, history, save_path=None):
        """
        绘制损失函数曲线
        
        Args:
            history: 训练历史字典
            save_path: 图片保存路径
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        ax.plot(epochs, history['train_loss'], 'b-', label='训练损失', linewidth=2)
        ax.plot(epochs, history['val_loss'], 'r-', label='验证损失', linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss (MSE)', fontsize=12)
        ax.set_title('训练与验证损失曲线', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"损失曲线已保存到: {save_path}")
        
        return fig
    
    def plot_predictions(self, predictions, actuals, save_path=None, n_samples=200):
        """
        绘制预测结果与真实值对比图
        
        Args:
            predictions: 预测值
            actuals: 真实值
            save_path: 图片保存路径
            n_samples: 显示的样本数
        """
        predictions = predictions.flatten()
        actuals = actuals.flatten()
        
        # 限制显示的样本数
        if len(predictions) > n_samples:
            predictions = predictions[:n_samples]
            actuals = actuals[:n_samples]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        x = range(len(predictions))
        
        ax.plot(x, actuals, 'b-', label='真实值', linewidth=2, alpha=0.8)
        ax.plot(x, predictions, 'r--', label='预测值', linewidth=2, alpha=0.8)
        
        ax.set_xlabel('时间步', fontsize=12)
        ax.set_ylabel('数值', fontsize=12)
        ax.set_title('测试集预测结果对比', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"预测对比图已保存到: {save_path}")
        
        return fig
    
    def plot_scatter(self, predictions, actuals, save_path=None):
        """
        绘制预测值 vs 真实值散点图
        
        Args:
            predictions: 预测值
            actuals: 真实值
            save_path: 图片保存路径
        """
        predictions = predictions.flatten()
        actuals = actuals.flatten()
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # 散点图
        ax.scatter(actuals, predictions, alpha=0.5, s=20, c='blue', edgecolors='none')
        
        # 理想预测线（y=x）
        min_val = min(actuals.min(), predictions.min())
        max_val = max(actuals.max(), predictions.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测线')
        
        ax.set_xlabel('真实值', fontsize=12)
        ax.set_ylabel('预测值', fontsize=12)
        ax.set_title('预测值 vs 真实值散点图', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 设置等比例
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"散点图已保存到: {save_path}")
        
        return fig
    
    def plot_residuals(self, predictions, actuals, save_path=None):
        """
        绘制残差图
        
        Args:
            predictions: 预测值
            actuals: 真实值
            save_path: 图片保存路径
        """
        predictions = predictions.flatten()
        actuals = actuals.flatten()
        residuals = actuals - predictions
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 残差分布直方图
        axes[0].hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('残差', fontsize=12)
        axes[0].set_ylabel('频数', fontsize=12)
        axes[0].set_title('残差分布直方图', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # 残差 vs 预测值
        axes[1].scatter(predictions, residuals, alpha=0.5, s=20, c='green', edgecolors='none')
        axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('预测值', fontsize=12)
        axes[1].set_ylabel('残差', fontsize=12)
        axes[1].set_title('残差 vs 预测值', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"残差图已保存到: {save_path}")
        
        return fig
    
    def evaluate_and_plot(self, test_loader, history, normalizer=None, 
                          save_dir=None, show_plots=True):
        """
        完整评估并生成所有图表
        
        Args:
            test_loader: 测试集 DataLoader
            history: 训练历史
            normalizer: 归一化器（用于反归一化）
            save_dir: 图片保存目录
            show_plots: 是否显示图表
        
        Returns:
            metrics: 评估指标
        """
        # 预测
        predictions, actuals = self.predict(test_loader)
        
        # 反归一化（如果需要）
        if normalizer is not None:
            predictions = normalizer.inverse_transform(predictions)
            actuals = normalizer.inverse_transform(actuals)
        
        # 计算指标
        metrics = self.calculate_metrics(predictions, actuals)
        
        print("\n" + "=" * 60)
        print("模型评估结果")
        print("=" * 60)
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name:10s}: {metric_value:.6f}")
        print("=" * 60)
        
        # 生成图表
        import os
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # 1. 损失曲线
        self.plot_loss_curve(
            history, 
            save_path=os.path.join(save_dir, 'loss_curve.png') if save_dir else None
        )
        
        # 2. 预测对比图
        self.plot_predictions(
            predictions, actuals,
            save_path=os.path.join(save_dir, 'predictions.png') if save_dir else None
        )
        
        # 3. 散点图
        self.plot_scatter(
            predictions, actuals,
            save_path=os.path.join(save_dir, 'scatter.png') if save_dir else None
        )
        
        # 4. 残差图
        self.plot_residuals(
            predictions, actuals,
            save_path=os.path.join(save_dir, 'residuals.png') if save_dir else None
        )
        
        if show_plots:
            plt.show()
        
        return metrics


if __name__ == "__main__":
    # 测试评估器
    from model import GRUModel
    from dataset import create_dataloaders
    from data_generator import generate_time_series_data, MinMaxNormalizer
    from trainer import Trainer
    
    # 生成数据
    raw_data = generate_time_series_data(n_samples=2000)
    normalizer = MinMaxNormalizer()
    data = normalizer.fit_transform(raw_data)
    
    # 创建 DataLoader
    train_loader, val_loader, test_loader, _, _ = create_dataloaders(
        data, seq_length=50, batch_size=32
    )
    
    # 创建并训练模型
    model = GRUModel(input_size=1, hidden_size=32, num_layers=2, output_size=1)
    trainer = Trainer(model, device='cpu', learning_rate=0.001)
    history = trainer.train(train_loader, val_loader, epochs=5)
    
    # 评估
    evaluator = Evaluator(model, device='cpu')
    metrics = evaluator.evaluate_and_plot(
        test_loader, history, normalizer=normalizer, show_plots=False
    )

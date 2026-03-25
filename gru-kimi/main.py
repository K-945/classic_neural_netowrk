"""
GRU 时间序列预测主程序

运行环境：Conda 环境 ai_env
命令：python main.py
"""
import torch
import numpy as np
import random
import os
import argparse

from data_generator import generate_time_series_data, MinMaxNormalizer
from dataset import create_dataloaders
from model import GRUModel
from trainer import Trainer
from evaluator import Evaluator


def set_seed(seed=42):
    """设置随机种子以确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """获取可用的计算设备"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("使用 CPU")
    return device


def main(args):
    """主函数"""
    print("=" * 70)
    print("GRU 时间序列预测")
    print("=" * 70)
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 获取设备
    device = get_device()
    print(f"设备: {device}")
    print("-" * 70)
    
    # ==================== 1. 数据生成 ====================
    print("\n[1/5] 生成模拟数据...")
    raw_data = generate_time_series_data(
        n_samples=args.n_samples,
        seq_length=args.seq_length,
        noise_level=args.noise_level,
        seed=args.seed
    )
    print(f"  数据样本数: {len(raw_data)}")
    print(f"  数据范围: [{raw_data.min():.4f}, {raw_data.max():.4f}]")
    
    # ==================== 2. 数据预处理 ====================
    print("\n[2/5] 数据预处理...")
    normalizer = MinMaxNormalizer()
    data = normalizer.fit_transform(raw_data)
    print(f"  归一化后范围: [{data.min():.4f}, {data.max():.4f}]")
    
    # 创建 DataLoader
    train_loader, val_loader, test_loader, train_size, val_size = create_dataloaders(
        data=data,
        seq_length=args.seq_length,
        pred_length=args.pred_length,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        num_workers=0  # Windows 下建议设为 0
    )
    
    test_size = len(test_loader.dataset)
    print(f"  训练集: {train_size} 个序列")
    print(f"  验证集: {val_size} 个序列")
    print(f"  测试集: {test_size} 个序列")
    print(f"  批次大小: {args.batch_size}")
    
    # ==================== 3. 模型构建 ====================
    print("\n[3/5] 构建 GRU 模型...")
    model = GRUModel(
        input_size=args.input_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        output_size=args.output_size,
        dropout=args.dropout,
        bidirectional=args.bidirectional
    )
    
    # 打印模型信息
    model_info = model.get_model_info()
    print(f"  输入维度: {model_info['input_size']}")
    print(f"  隐藏层大小: {model_info['hidden_size']}")
    print(f"  GRU 层数: {model_info['num_layers']}")
    print(f"  输出维度: {model_info['output_size']}")
    print(f"  双向: {model_info['bidirectional']}")
    print(f"  总参数量: {model_info['total_params']:,}")
    print(f"  可训练参数量: {model_info['trainable_params']:,}")
    
    # ==================== 4. 模型训练 ====================
    print("\n[4/5] 开始训练...")
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience
    )
    
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        verbose=True
    )
    
    # 保存模型
    if args.save_model:
        os.makedirs('models', exist_ok=True)
        model_path = 'models/gru_model.pth'
        trainer.save_model(model_path)
    
    # ==================== 5. 模型评估 ====================
    print("\n[5/5] 模型评估...")
    evaluator = Evaluator(model=model, device=device)
    
    # 创建结果保存目录
    if args.save_results:
        os.makedirs('results', exist_ok=True)
        save_dir = 'results'
    else:
        save_dir = None
    
    metrics = evaluator.evaluate_and_plot(
        test_loader=test_loader,
        history=history,
        normalizer=normalizer,
        save_dir=save_dir,
        show_plots=args.show_plots
    )
    
    print("\n" + "=" * 70)
    print("预测完成！")
    print("=" * 70)
    
    return metrics


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='GRU 时间序列预测')
    
    # 数据参数
    parser.add_argument('--n_samples', type=int, default=4000,
                        help='数据样本数 (默认: 4000)')
    parser.add_argument('--seq_length', type=int, default=50,
                        help='输入序列长度 (默认: 50)')
    parser.add_argument('--pred_length', type=int, default=1,
                        help='预测序列长度 (默认: 1)')
    parser.add_argument('--noise_level', type=float, default=0.1,
                        help='噪声水平 (默认: 0.1)')
    
    # 数据划分参数
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='训练集比例 (默认: 0.7)')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='验证集比例 (默认: 0.15)')
    
    # 模型参数
    parser.add_argument('--input_size', type=int, default=1,
                        help='输入维度 (默认: 1)')
    parser.add_argument('--hidden_size', type=int, default=64,
                        help='GRU 隐藏层大小 (默认: 64)')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='GRU 层数 (默认: 2)')
    parser.add_argument('--output_size', type=int, default=1,
                        help='输出维度 (默认: 1)')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout 概率 (默认: 0.2)')
    parser.add_argument('--bidirectional', action='store_true',
                        help='使用双向 GRU')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小 (默认: 64)')
    parser.add_argument('--epochs', type=int, default=30,
                        help='训练轮数 (默认: 30)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='学习率 (默认: 0.001)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='权重衰减 (默认: 1e-5)')
    parser.add_argument('--patience', type=int, default=10,
                        help='早停耐心值 (默认: 10)')
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (默认: 42)')
    parser.add_argument('--save_model', action='store_true', default=True,
                        help='保存模型')
    parser.add_argument('--save_results', action='store_true', default=True,
                        help='保存结果图片')
    parser.add_argument('--show_plots', action='store_true', default=True,
                        help='显示图表')
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # 运行主程序
    metrics = main(args)

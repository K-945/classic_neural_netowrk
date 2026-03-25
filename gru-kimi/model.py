"""
多层 GRU 模型定义
"""
import torch
import torch.nn as nn


class GRUModel(nn.Module):
    """
    多层 GRU 时间序列预测模型
    
    结构：
    - 输入层
    - 多层 GRU 隐藏层
    - 全连接输出层
    """
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, 
                 output_size=1, dropout=0.2, bidirectional=False):
        """
        Args:
            input_size: 输入特征维度（单变量时间序列为1）
            hidden_size: GRU 隐藏层大小
            num_layers: GRU 层数
            output_size: 输出维度（单步预测为1）
            dropout: Dropout 概率（用于防止过拟合）
            bidirectional: 是否使用双向 GRU
        """
        super(GRUModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # GRU 层
        # batch_first=True 表示输入形状为 (batch, seq, feature)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,  # 只有多层时才使用 dropout
            bidirectional=bidirectional
        )
        
        # 全连接输出层
        # 将 GRU 的输出映射到预测值
        fc_input_size = hidden_size * self.num_directions
        self.fc = nn.Sequential(
            nn.Linear(fc_input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状 (batch_size, seq_length, input_size)
        
        Returns:
            output: 预测结果，形状 (batch_size, output_size)
        """
        # GRU 前向传播
        # gru_out: (batch_size, seq_length, hidden_size * num_directions)
        # hidden: (num_layers * num_directions, batch_size, hidden_size)
        gru_out, hidden = self.gru(x)
        
        # 取最后一个时间步的输出
        # last_output: (batch_size, hidden_size * num_directions)
        last_output = gru_out[:, -1, :]
        
        # 全连接层输出
        output = self.fc(last_output)
        
        return output
    
    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        info = {
            'input_size': 1,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'output_size': 1,
            'bidirectional': self.bidirectional,
            'total_params': total_params,
            'trainable_params': trainable_params
        }
        return info


if __name__ == "__main__":
    # 测试模型
    batch_size = 32
    seq_length = 50
    input_size = 1
    
    # 创建模型
    model = GRUModel(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=1,
        dropout=0.2,
        bidirectional=False
    )
    
    # 打印模型信息
    info = model.get_model_info()
    print("模型配置:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 测试前向传播
    x = torch.randn(batch_size, seq_length, input_size)
    output = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 测试双向 GRU
    model_bi = GRUModel(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=1,
        dropout=0.2,
        bidirectional=True
    )
    
    output_bi = model_bi(x)
    print(f"\n双向 GRU 输出形状: {output_bi.shape}")

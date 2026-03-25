"""
从零构建完整Transformer模型 - 纯PyTorch实现
任务: 字符级序列反转 (如: "abcde" -> "edcba")
硬件: CPU | 时间预算: < 10分钟
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import string
import time
from typing import Tuple, List

# 设置随机种子以确保可复现
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# =============================================================================
# 1. 位置编码 (Positional Encoding) - Sine/Cosine 实现
# =============================================================================
class PositionalEncoding(nn.Module):
    """
    经典的位置编码，使用正弦和余弦函数
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵 [max_len, d_model]
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        
        # 计算 div_term: 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )  # [d_model/2]
        
        # 应用正弦到偶数索引
        pe[:, 0::2] = torch.sin(position * div_term)
        # 应用余弦到奇数索引
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 添加batch维度并注册为buffer
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# =============================================================================
# 2. 多头注意力机制 (Multi-Head Attention)
# =============================================================================
class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制，包含Scaled Dot-Product Attention
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model必须能被n_heads整除"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 每个头的维度
        
        # 线性投影层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = np.sqrt(self.d_k)
    
    def scaled_dot_product_attention(
        self, 
        Q: torch.Tensor, 
        K: torch.Tensor, 
        V: torch.Tensor, 
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Scaled Dot-Product Attention
        Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V
        
        Q, K, V: [batch_size, n_heads, seq_len, d_k]
        mask: [batch_size, 1, 1, seq_len] 或 [batch_size, 1, seq_len, seq_len]
        """
        # 计算注意力分数: Q @ K^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # [batch, heads, seq, seq]
        
        # 应用mask (如果需要)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax获取注意力权重
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 加权求和
        output = torch.matmul(attn_weights, V)  # [batch, heads, seq, d_k]
        return output, attn_weights
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor, 
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        query, key, value: [batch_size, seq_len, d_model]
        mask: 可选的mask张量
        """
        batch_size = query.size(0)
        
        # 1. 线性投影并分头
        # [batch, seq, d_model] -> [batch, seq, heads, d_k] -> [batch, heads, seq, d_k]
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # 2. 应用Scaled Dot-Product Attention
        attn_output, _ = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 3. 拼接多头并线性投影
        # [batch, heads, seq, d_k] -> [batch, seq, heads, d_k] -> [batch, seq, d_model]
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        output = self.W_o(attn_output)
        
        return output


# =============================================================================
# 3. 前馈神经网络 (Feed Forward Network)
# =============================================================================
class FeedForward(nn.Module):
    """
    位置-wise 前馈网络
    FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


# =============================================================================
# 4. Transformer Encoder层
# =============================================================================
class EncoderLayer(nn.Module):
    """
    单个Encoder层: Multi-Head Attention + Feed Forward
    每个子层后都有残差连接和LayerNorm
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # 子层1: Multi-Head Self-Attention + 残差连接
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # 子层2: Feed Forward + 残差连接
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        
        return x


# =============================================================================
# 5. Transformer Decoder层
# =============================================================================
class DecoderLayer(nn.Module):
    """
    单个Decoder层:
    1. Masked Multi-Head Self-Attention
    2. Multi-Head Cross-Attention (Encoder-Decoder Attention)
    3. Feed Forward
    每个子层后都有残差连接和LayerNorm
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.masked_self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(
        self, 
        x: torch.Tensor, 
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        # 子层1: Masked Self-Attention + 残差连接
        attn_output = self.masked_self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # 子层2: Cross-Attention (Query来自decoder, Key/Value来自encoder)
        attn_output = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout2(attn_output))
        
        # 子层3: Feed Forward + 残差连接
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))
        
        return x


# =============================================================================
# 6. 完整的Transformer模型
# =============================================================================
class Transformer(nn.Module):
    """
    完整的Seq2Seq Transformer模型
    """
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_encoder_layers: int = 2,
        n_decoder_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 100,
        dropout: float = 0.1,
        pad_idx: int = 0
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        
        # Embedding层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Encoder层堆叠
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_encoder_layers)
        ])
        
        # Decoder层堆叠
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_decoder_layers)
        ])
        
        # 输出层
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """Xavier初始化"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """
        创建源序列的padding mask
        src: [batch_size, src_len]
        return: [batch_size, 1, 1, src_len]
        """
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """
        创建目标序列的mask (padding mask + causal mask)
        tgt: [batch_size, tgt_len]
        return: [batch_size, 1, tgt_len, tgt_len]
        """
        tgt_len = tgt.size(1)
        
        # Padding mask
        tgt_pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(3)  # [batch, 1, tgt_len, 1]
        
        # Causal mask (下三角矩阵)
        causal_mask = torch.tril(
            torch.ones(tgt_len, tgt_len, device=tgt.device)
        ).bool().unsqueeze(0).unsqueeze(0)  # [1, 1, tgt_len, tgt_len]
        
        # 组合mask
        tgt_mask = tgt_pad_mask & causal_mask  # [batch, 1, tgt_len, tgt_len]
        return tgt_mask
    
    def encode(self, src: torch.Tensor) -> torch.Tensor:
        """
        Encoder前向传播
        src: [batch_size, src_len]
        return: [batch_size, src_len, d_model]
        """
        # Embedding + 位置编码
        src_emb = self.src_embedding(src) * np.sqrt(self.d_model)
        src_emb = self.pos_encoding(src_emb)
        
        # 通过Encoder层
        src_mask = self.make_src_mask(src)
        x = src_emb
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        
        return x
    
    def decode(
        self, 
        tgt: torch.Tensor, 
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Decoder前向传播
        tgt: [batch_size, tgt_len]
        encoder_output: [batch_size, src_len, d_model]
        return: [batch_size, tgt_len, d_model]
        """
        # Embedding + 位置编码
        tgt_emb = self.tgt_embedding(tgt) * np.sqrt(self.d_model)
        tgt_emb = self.pos_encoding(tgt_emb)
        
        # 通过Decoder层
        tgt_mask = self.make_tgt_mask(tgt)
        x = tgt_emb
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        return x
    
    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        完整的前向传播
        src: [batch_size, src_len]
        tgt: [batch_size, tgt_len]
        return: [batch_size, tgt_len, tgt_vocab_size]
        """
        # Encode
        encoder_output = self.encode(src)
        src_mask = self.make_src_mask(src)
        
        # Decode
        decoder_output = self.decode(tgt, encoder_output, src_mask)
        
        # 输出投影
        output = self.output_layer(decoder_output)
        
        return output


# =============================================================================
# 7. 数据合成 - 字符级序列反转任务
# =============================================================================
class SequenceReversalDataset:
    """
    生成字符级序列反转的合成数据集
    例如: "abcde" -> "edcba"
    """
    def __init__(self, vocab_size: int = 26, max_len: int = 10, min_len: int = 3):
        # 词汇表: 0=PAD, 1=SOS, 2=EOS, 3-28=a-z
        self.pad_idx = 0
        self.sos_idx = 1
        self.eos_idx = 2
        self.vocab_offset = 3
        self.vocab_size = vocab_size + self.vocab_offset
        
        self.max_len = max_len
        self.min_len = min_len
        
        # 字符映射
        self.idx2char = {i + self.vocab_offset: c for i, c in enumerate(string.ascii_lowercase[:vocab_size])}
        self.char2idx = {c: i + self.vocab_offset for i, c in enumerate(string.ascii_lowercase[:vocab_size])}
    
    def generate_sample(self) -> Tuple[List[int], List[int]]:
        """生成单个样本"""
        # 随机序列长度
        seq_len = random.randint(self.min_len, self.max_len)
        
        # 生成随机字符序列
        chars = random.choices(string.ascii_lowercase[:self.vocab_size - self.vocab_offset], k=seq_len)
        
        # 源序列: SOS + chars + EOS
        src = [self.sos_idx] + [self.char2idx[c] for c in chars] + [self.eos_idx]
        
        # 目标序列: SOS + reversed(chars) + EOS
        tgt = [self.sos_idx] + [self.char2idx[c] for c in reversed(chars)] + [self.eos_idx]
        
        return src, tgt
    
    def generate_dataset(self, n_samples: int) -> List[Tuple[List[int], List[int]]]:
        """生成数据集"""
        return [self.generate_sample() for _ in range(n_samples)]
    
    def decode_sequence(self, indices: List[int]) -> str:
        """将索引序列解码为字符串"""
        chars = []
        for idx in indices:
            if idx == self.pad_idx:
                continue
            elif idx == self.sos_idx:
                continue
            elif idx == self.eos_idx:
                break
            else:
                chars.append(self.idx2char.get(idx, '?'))
        return ''.join(chars)
    
    def collate_fn(self, batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor]:
        """批处理函数，进行padding"""
        src_batch, tgt_batch = zip(*batch)
        
        # 找到最大长度
        max_src_len = max(len(s) for s in src_batch)
        max_tgt_len = max(len(t) for t in tgt_batch)
        
        # Padding
        src_padded = torch.full((len(src_batch), max_src_len), self.pad_idx, dtype=torch.long)
        tgt_padded = torch.full((len(tgt_batch), max_tgt_len), self.pad_idx, dtype=torch.long)
        
        for i, (s, t) in enumerate(zip(src_batch, tgt_batch)):
            src_padded[i, :len(s)] = torch.tensor(s)
            tgt_padded[i, :len(t)] = torch.tensor(t)
        
        return src_padded, tgt_padded


# =============================================================================
# 8. 训练和评测
# =============================================================================
def train_epoch(
    model: Transformer,
    dataloader: torch.utils.data.DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """训练一个epoch"""
    model.train()
    total_loss = 0
    n_batches = 0
    
    for src, tgt in dataloader:
        src, tgt = src.to(device), tgt.to(device)
        
        # 目标输入和输出 (teacher forcing)
        tgt_input = tgt[:, :-1]  # 去掉最后一个token
        tgt_output = tgt[:, 1:]  # 去掉第一个token (SOS)
        
        # 前向传播
        optimizer.zero_grad()
        output = model(src, tgt_input)  # [batch, tgt_len-1, vocab_size]
        
        # 计算损失
        output = output.reshape(-1, output.size(-1))
        tgt_output = tgt_output.reshape(-1)
        loss = criterion(output, tgt_output)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def evaluate(
    model: Transformer,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """评估模型"""
    model.eval()
    total_loss = 0
    n_batches = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for src, tgt in dataloader:
            src, tgt = src.to(device), tgt.to(device)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            output = model(src, tgt_input)
            
            # 计算损失
            output_flat = output.reshape(-1, output.size(-1))
            tgt_flat = tgt_output.reshape(-1)
            loss = criterion(output_flat, tgt_flat)
            total_loss += loss.item()
            
            # 计算准确率
            predictions = output.argmax(dim=-1)  # [batch, tgt_len-1]
            mask = tgt_output != model.pad_idx
            correct += ((predictions == tgt_output) & mask).sum().item()
            total += mask.sum().item()
            
            n_batches += 1
    
    avg_loss = total_loss / n_batches
    accuracy = correct / total if total > 0 else 0
    return avg_loss, accuracy


def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    max_len: int,
    device: torch.device
) -> torch.Tensor:
    """
    贪心解码生成序列
    """
    model.eval()
    batch_size = src.size(0)
    
    # 初始化解码输入为SOS
    tgt = torch.full((batch_size, 1), model.sos_idx, dtype=torch.long, device=device)
    
    with torch.no_grad():
        encoder_output = model.encode(src)
        src_mask = model.make_src_mask(src)
        
        for _ in range(max_len - 1):
            # 生成下一个token
            output = model.decode(tgt, encoder_output, src_mask)
            output = model.output_layer(output)
            
            # 取最后一个位置的预测
            next_token = output[:, -1, :].argmax(dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)
            
            # 如果全部生成EOS，提前停止
            if (next_token == model.eos_idx).all():
                break
    
    return tgt


def show_predictions(
    model: Transformer,
    dataset: SequenceReversalDataset,
    n_samples: int,
    device: torch.device
):
    """展示模型预测结果"""
    print("\n" + "="*60)
    print("推理结果展示")
    print("="*60)
    
    samples = [dataset.generate_sample() for _ in range(n_samples)]
    src_batch, tgt_batch = dataset.collate_fn(samples)
    src_batch = src_batch.to(device)
    
    # 贪心解码
    predictions = greedy_decode(model, src_batch, dataset.max_len + 2, device)
    
    for i in range(n_samples):
        src_str = dataset.decode_sequence(src_batch[i].cpu().tolist())
        tgt_str = dataset.decode_sequence(tgt_batch[i].cpu().tolist())
        pred_str = dataset.decode_sequence(predictions[i].cpu().tolist())
        
        status = "✓" if pred_str == tgt_str else "✗"
        print(f"\n样本 {i+1}:")
        print(f"  输入:  '{src_str}'")
        print(f"  目标:  '{tgt_str}'")
        print(f"  预测:  '{pred_str}' {status}")


# =============================================================================
# 9. 主函数
# =============================================================================
def main():
    print("="*60)
    print("从零构建Transformer - 字符级序列反转任务")
    print("="*60)
    
    # 超参数配置
    CONFIG = {
        'd_model': 64,
        'n_heads': 4,
        'n_encoder_layers': 2,
        'n_decoder_layers': 2,
        'd_ff': 256,
        'dropout': 0.1,
        'batch_size': 32,
        'epochs': 10,
        'lr': 0.001,
        'n_train': 3000,
        'n_test': 500,
        'max_seq_len': 12
    }
    
    print("\n超参数配置:")
    for k, v in CONFIG.items():
        print(f"  {k}: {v}")
    
    # 设备选择
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 初始化数据集
    print("\n[1/5] 生成合成数据...")
    dataset = SequenceReversalDataset(vocab_size=26, max_len=10, min_len=3)
    
    train_data = dataset.generate_dataset(CONFIG['n_train'])
    test_data = dataset.generate_dataset(CONFIG['n_test'])
    
    train_loader = torch.utils.data.DataLoader(
        train_data, 
        batch_size=CONFIG['batch_size'], 
        shuffle=True,
        collate_fn=dataset.collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        test_data, 
        batch_size=CONFIG['batch_size'],
        collate_fn=dataset.collate_fn
    )
    
    print(f"  训练样本: {len(train_data)}")
    print(f"  测试样本: {len(test_data)}")
    print(f"  词汇表大小: {dataset.vocab_size}")
    
    # 初始化模型
    print("\n[2/5] 构建Transformer模型...")
    model = Transformer(
        src_vocab_size=dataset.vocab_size,
        tgt_vocab_size=dataset.vocab_size,
        d_model=CONFIG['d_model'],
        n_heads=CONFIG['n_heads'],
        n_encoder_layers=CONFIG['n_encoder_layers'],
        n_decoder_layers=CONFIG['n_decoder_layers'],
        d_ff=CONFIG['d_ff'],
        max_len=CONFIG['max_seq_len'],
        dropout=CONFIG['dropout'],
        pad_idx=dataset.pad_idx
    ).to(device)
    
    # 设置模型的特殊token索引
    model.sos_idx = dataset.sos_idx
    model.eos_idx = dataset.eos_idx
    
    # 统计参数量
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型参数量: {n_params:,}")
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    criterion = nn.CrossEntropyLoss(ignore_index=dataset.pad_idx)
    
    # 训练循环
    print("\n[3/5] 开始训练...")
    start_time = time.time()
    
    train_losses = []
    test_losses = []
    test_accuracies = []
    
    for epoch in range(CONFIG['epochs']):
        epoch_start = time.time()
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)
        
        # 评估
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)
        
        epoch_time = time.time() - epoch_start
        
        print(f"  Epoch {epoch+1:2d}/{CONFIG['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Test Loss: {test_loss:.4f} | "
              f"Test Acc: {test_acc*100:.2f}% | "
              f"Time: {epoch_time:.2f}s")
    
    total_time = time.time() - start_time
    print(f"\n  训练完成! 总耗时: {total_time:.2f}s")
    
    # 绘制Loss趋势 (字符形式)
    print("\n[4/5] Loss趋势图 (字符形式):")
    print("-"*60)
    print("Train Loss:")
    plot_trend(train_losses, width=50, height=10)
    print("\nTest Accuracy (%):")
    plot_trend([acc*100 for acc in test_accuracies], width=50, height=10)
    
    # 最终评测
    print("\n[5/5] 最终评测...")
    final_loss, final_acc = evaluate(model, test_loader, criterion, device)
    print(f"  测试集 Loss: {final_loss:.4f}")
    print(f"  测试集准确率: {final_acc*100:.2f}%")
    
    # 展示推理结果
    show_predictions(model, dataset, n_samples=5, device=device)
    
    print("\n" + "="*60)
    print("任务完成!")
    print("="*60)
    print(f"\n总结:")
    print(f"  - 模型参数量: {n_params:,}")
    print(f"  - 训练样本数: {len(train_data)}")
    print(f"  - 训练轮数: {CONFIG['epochs']}")
    print(f"  - 总训练时间: {total_time:.2f}秒")
    print(f"  - 最终测试准确率: {final_acc*100:.2f}%")
    print(f"  - 初始Loss: {train_losses[0]:.4f} -> 最终Loss: {train_losses[-1]:.4f}")


def plot_trend(values: List[float], width: int = 50, height: int = 10):
    """
    使用ASCII字符绘制简单的趋势图
    """
    if not values:
        return
    
    min_val = min(values)
    max_val = max(values)
    val_range = max_val - min_val if max_val != min_val else 1
    
    # 创建网格
    grid = [[' ' for _ in range(width)] for _ in range(height)]
    
    # 绘制坐标轴
    for i in range(height):
        grid[i][0] = '│'
    for j in range(width):
        grid[height-1][j] = '─'
    grid[height-1][0] = '└'
    
    # 绘制数据点
    n_points = len(values)
    for i, val in enumerate(values):
        x = int(i * (width - 2) / max(n_points - 1, 1)) + 1
        y = height - 2 - int((val - min_val) / val_range * (height - 2))
        y = max(0, min(height - 2, y))
        grid[y][x] = '*'
    
    # 打印
    for row in grid:
        print('  ' + ''.join(row))
    
    # 打印数值范围
    print(f"  {min_val:.3f} {' '*(width-15)} {max_val:.3f}")


if __name__ == "__main__":
    main()

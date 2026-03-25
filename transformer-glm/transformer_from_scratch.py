"""
Transformer 从零实现 - 字符级序列反转任务
============================================
纯 PyTorch 实现，仅 CPU 运行，10分钟内完成全闭环

运行方式：python transformer_from_scratch.py
预期产出：训练 Loss 曲线、测试集准确率、样本推理对比
"""

import math
import random
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. Positional Encoding - Sine/Cosine 位置编码
# ============================================================
class PositionalEncoding(nn.Module):
    """
    经典的 Sine/Cosine 位置编码
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================================
# 2. Multi-Head Attention 模块
# ============================================================
class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    包含 Scaled Dot-Product Attention
    """
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def scaled_dot_product_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Scaled Dot-Product Attention
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
        """
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        output = torch.matmul(attn_weights, V)
        return output
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = query.size(0)
        
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(attn_output)
        
        return output


# ============================================================
# 3. Feed Forward Network
# ============================================================
class PositionwiseFeedForward(nn.Module):
    """
    前馈神经网络
    FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================
# 4. Transformer Encoder Layer
# ============================================================
class EncoderLayer(nn.Module):
    """
    Transformer Encoder 层
    包含 Multi-Head Self-Attention 和 Feed Forward
    """
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        attn_output = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        
        return x


# ============================================================
# 5. Transformer Decoder Layer
# ============================================================
class DecoderLayer(nn.Module):
    """
    Transformer Decoder 层
    包含 Masked Self-Attention, Cross-Attention 和 Feed Forward
    """
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout2(attn_output))
        
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_output))
        
        return x


# ============================================================
# 6. 完整的 Transformer 模型
# ============================================================
class Transformer(nn.Module):
    """
    完整的 Transformer 模型
    Seq2Seq 结构：Encoder + Decoder
    """
    
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 50,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        self._init_parameters()
    
    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def make_src_mask(self, src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        return (src != pad_idx).unsqueeze(1).unsqueeze(2)
    
    def make_tgt_mask(self, tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        batch_size, seq_len = tgt.size()
        tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
        
        tgt_sub_mask = torch.tril(torch.ones((seq_len, seq_len), device=tgt.device)).bool()
        
        tgt_mask = tgt_pad_mask & tgt_sub_mask
        return tgt_mask
    
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.encoder_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        
        return x
    
    def decode(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.decoder_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        for layer in self.decoder_layers:
            x = layer(x, enc_output, tgt_mask, src_mask)
        
        return x
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        pad_idx: int = 0
    ) -> torch.Tensor:
        src_mask = self.make_src_mask(src, pad_idx)
        tgt_mask = self.make_tgt_mask(tgt, pad_idx)
        
        enc_output = self.encode(src, src_mask)
        dec_output = self.decode(tgt, enc_output, tgt_mask, src_mask)
        
        output = self.fc_out(dec_output)
        return output


# ============================================================
# 7. 数据合成与处理
# ============================================================
class ReverseSequenceDataset(Dataset):
    """
    序列反转数据集
    输入：随机字符序列
    输出：反转后的序列
    """
    
    def __init__(
        self,
        n_samples: int,
        min_len: int = 3,
        max_len: int = 10,
        vocab: list = None
    ):
        self.n_samples = n_samples
        self.min_len = min_len
        self.max_len = max_len
        
        if vocab is None:
            self.vocab = ['<pad>', '<sos>', '<eos>'] + list('abcdefghijklmnopqrstuvwxyz0123456789')
        else:
            self.vocab = vocab
        
        self.char2idx = {c: i for i, c in enumerate(self.vocab)}
        self.idx2char = {i: c for i, c in enumerate(self.vocab)}
        
        self.pad_idx = self.char2idx['<pad>']
        self.sos_idx = self.char2idx['<sos>']
        self.eos_idx = self.char2idx['<eos>']
        
        self.data = self._generate_data()
    
    def _generate_data(self) -> list:
        data = []
        chars = self.vocab[3:]
        
        for _ in range(self.n_samples):
            seq_len = random.randint(self.min_len, self.max_len)
            seq = [random.choice(chars) for _ in range(seq_len)]
            
            src = [self.sos_idx] + [self.char2idx[c] for c in seq] + [self.eos_idx]
            tgt_input = [self.sos_idx] + [self.char2idx[c] for c in seq[::-1]] + [self.eos_idx]
            tgt_output = tgt_input[1:] + [self.pad_idx]
            
            data.append((src, tgt_input, tgt_output, seq, seq[::-1]))
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        src, tgt_input, tgt_output, src_str, tgt_str = self.data[idx]
        return (
            torch.tensor(src, dtype=torch.long),
            torch.tensor(tgt_input, dtype=torch.long),
            torch.tensor(tgt_output, dtype=torch.long),
            src_str,
            tgt_str
        )


def collate_fn(batch, pad_idx: int = 0):
    """
    批处理函数，进行 padding
    """
    src_seqs, tgt_input_seqs, tgt_output_seqs, src_strs, tgt_strs = zip(*batch)
    
    src_padded = torch.nn.utils.rnn.pad_sequence(src_seqs, batch_first=True, padding_value=pad_idx)
    tgt_input_padded = torch.nn.utils.rnn.pad_sequence(tgt_input_seqs, batch_first=True, padding_value=pad_idx)
    tgt_output_padded = torch.nn.utils.rnn.pad_sequence(tgt_output_seqs, batch_first=True, padding_value=pad_idx)
    
    return src_padded, tgt_input_padded, tgt_output_padded, src_strs, tgt_strs


# ============================================================
# 8. 训练与评测
# ============================================================
def train_epoch(
    model: Transformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    pad_idx: int = 0
) -> float:
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    
    for src, tgt_input, tgt_output, _, _ in dataloader:
        src = src.to(device)
        tgt_input = tgt_input.to(device)
        tgt_output = tgt_output.to(device)
        
        optimizer.zero_grad()
        
        output = model(src, tgt_input, pad_idx)
        
        output = output.view(-1, output.size(-1))
        tgt_output = tgt_output.view(-1)
        
        loss = criterion(output, tgt_output)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(
    model: Transformer,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pad_idx: int = 0
) -> Tuple[float, float, list]:
    """评测模型"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    samples = []
    
    with torch.no_grad():
        for src, tgt_input, tgt_output, src_strs, tgt_strs in dataloader:
            src = src.to(device)
            tgt_input = tgt_input.to(device)
            tgt_output = tgt_output.to(device)
            
            output = model(src, tgt_input, pad_idx)
            
            output_flat = output.view(-1, output.size(-1))
            tgt_output_flat = tgt_output.view(-1)
            
            loss = criterion(output_flat, tgt_output_flat)
            total_loss += loss.item()
            
            predictions = output.argmax(dim=-1)
            
            for i in range(len(src_strs)):
                pred_seq = predictions[i].cpu().numpy()
                tgt_seq = tgt_output[i].cpu().numpy()
                
                valid_mask = tgt_seq != pad_idx
                correct += (pred_seq[valid_mask] == tgt_seq[valid_mask]).sum().item()
                total += valid_mask.sum().item()
            
            if len(samples) < 3:
                for i in range(min(3 - len(samples), len(src_strs))):
                    pred_seq = predictions[i].cpu().numpy()
                    tgt_seq = tgt_output[i].cpu().numpy()
                    
                    pred_chars = []
                    for idx in pred_seq:
                        if idx == dataloader.dataset.eos_idx or idx == pad_idx:
                            break
                        if idx != dataloader.dataset.sos_idx:
                            pred_chars.append(dataloader.dataset.idx2char[idx])
                    
                    samples.append({
                        'input': ''.join(src_strs[i]),
                        'target': ''.join(tgt_strs[i]),
                        'prediction': ''.join(pred_chars)
                    })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total if total > 0 else 0
    
    return avg_loss, accuracy, samples


def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    max_len: int,
    sos_idx: int,
    eos_idx: int,
    pad_idx: int,
    device: torch.device
) -> torch.Tensor:
    """贪婪解码"""
    model.eval()
    
    src = src.to(device)
    src_mask = model.make_src_mask(src, pad_idx)
    enc_output = model.encode(src, src_mask)
    
    tgt = torch.tensor([[sos_idx]], dtype=torch.long, device=device)
    
    for _ in range(max_len):
        tgt_mask = model.make_tgt_mask(tgt, pad_idx)
        dec_output = model.decode(tgt, enc_output, tgt_mask, src_mask)
        output = model.fc_out(dec_output)
        
        next_token = output[:, -1, :].argmax(dim=-1, keepdim=True)
        tgt = torch.cat([tgt, next_token], dim=1)
        
        if next_token.item() == eos_idx:
            break
    
    return tgt


# ============================================================
# 9. 主函数
# ============================================================
def main():
    print("=" * 60)
    print("Transformer 从零实现 - 字符级序列反转任务")
    print("=" * 60)
    
    device = torch.device('cpu')
    print(f"\n设备: {device}")
    
    random.seed(42)
    torch.manual_seed(42)
    
    vocab = ['<pad>', '<sos>', '<eos>'] + list('abcdefghijklmnopqrstuvwxyz0123456789')
    vocab_size = len(vocab)
    pad_idx = 0
    sos_idx = 1
    eos_idx = 2
    
    print(f"词汇表大小: {vocab_size}")
    
    d_model = 128
    n_heads = 4
    n_layers = 2
    d_ff = 256
    dropout = 0.1
    batch_size = 32
    epochs = 8
    
    print(f"\n超参数配置:")
    print(f"  d_model: {d_model}")
    print(f"  n_heads: {n_heads}")
    print(f"  n_layers: {n_layers}")
    print(f"  d_ff: {d_ff}")
    print(f"  dropout: {dropout}")
    print(f"  batch_size: {batch_size}")
    print(f"  epochs: {epochs}")
    
    print("\n生成合成数据集...")
    train_dataset = ReverseSequenceDataset(n_samples=3000, min_len=3, max_len=8, vocab=vocab)
    test_dataset = ReverseSequenceDataset(n_samples=500, min_len=3, max_len=8, vocab=vocab)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_idx)
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_idx)
    )
    
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"测试集样本数: {len(test_dataset)}")
    
    print("\n构建 Transformer 模型...")
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_len=50,
        dropout=dropout
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {n_params:,}")
    
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    
    print("\n开始训练...")
    print("-" * 60)
    
    train_losses = []
    test_losses = []
    start_time = time.time()
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, pad_idx)
        test_loss, accuracy, _ = evaluate(model, test_loader, criterion, device, pad_idx)
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        
        scheduler.step()
        
        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {train_loss:.4f} | "
              f"Test Loss: {test_loss:.4f} | "
              f"Accuracy: {accuracy*100:.2f}%")
    
    training_time = time.time() - start_time
    print("-" * 60)
    print(f"训练完成! 总耗时: {training_time:.2f} 秒")
    
    print("\n" + "=" * 60)
    print("Loss 趋势图 (字符形式)")
    print("=" * 60)
    
    max_loss = max(max(train_losses), max(test_losses))
    scale = 20
    
    for i, (train_l, test_l) in enumerate(zip(train_losses, test_losses)):
        train_bar = '█' * int(train_l / max_loss * scale)
        test_bar = '░' * int(test_l / max_loss * scale)
        print(f"Epoch {i+1:2d} | Train: {train_bar} {train_l:.4f}")
        print(f"         | Test:  {test_bar} {test_l:.4f}")
    
    print("\n" + "=" * 60)
    print("最终评测结果")
    print("=" * 60)
    
    final_loss, final_accuracy, samples = evaluate(model, test_loader, criterion, device, pad_idx)
    
    print(f"\n测试集 Loss: {final_loss:.4f}")
    print(f"测试集准确率: {final_accuracy*100:.2f}%")
    
    print("\n随机样本推理对比:")
    print("-" * 60)
    for i, sample in enumerate(samples, 1):
        print(f"样本 {i}:")
        print(f"  输入序列:     {sample['input']}")
        print(f"  期望输出:     {sample['target']}")
        print(f"  模型预测:     {sample['prediction']}")
        match = "✓ 正确" if sample['prediction'] == sample['target'] else "✗ 错误"
        print(f"  结果:         {match}")
    
    print("\n" + "=" * 60)
    print("贪婪解码演示 (不使用 Teacher Forcing)")
    print("=" * 60)
    
    model.eval()
    with torch.no_grad():
        for i in range(3):
            src, tgt_input, tgt_output, src_str, tgt_str = test_dataset[i]
            src = src.unsqueeze(0).to(device)
            
            pred = greedy_decode(model, src, max_len=20, sos_idx=sos_idx, eos_idx=eos_idx, pad_idx=pad_idx, device=device)
            
            pred_chars = []
            for idx in pred[0].cpu().numpy():
                if idx == eos_idx or idx == pad_idx:
                    break
                if idx != sos_idx:
                    pred_chars.append(test_dataset.idx2char[idx])
            
            print(f"\n样本 {i+1}:")
            print(f"  输入:   {''.join(src_str)}")
            print(f"  期望:   {''.join(tgt_str)}")
            print(f"  预测:   {''.join(pred_chars)}")
    
    print("\n" + "=" * 60)
    print("任务完成!")
    print("=" * 60)
    print(f"\n总运行时间: {time.time() - start_time:.2f} 秒")
    print(f"模型参数量: {n_params:,}")
    print(f"最终测试准确率: {final_accuracy*100:.2f}%")


if __name__ == "__main__":
    main()

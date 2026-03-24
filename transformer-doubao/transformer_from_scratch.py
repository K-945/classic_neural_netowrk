import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import math
from torch.utils.data import Dataset, DataLoader
from collections import Counter

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Check if CUDA is available (but we'll use CPU as required)
device = torch.device("cpu")
print(f"Using device: {device}")

# =============================================================================
# 1. Core Transformer Modules Implementation
# =============================================================================

class PositionalEncoding(nn.Module):
    """
    Classic Sine/Cosine Positional Encoding as described in "Attention Is All You Need"
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)
        Returns:
            x + positional encoding
        """
        x = x + self.pe[:x.size(0), :]
        return x


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention with masking support
    """
    def __init__(self, temperature):
        super(ScaledDotProductAttention, self).__init__()
        self.temperature = temperature

    def forward(self, q, k, v, mask=None):
        """
        Args:
            q: Query tensor (batch_size, n_heads, seq_len, d_k)
            k: Key tensor (batch_size, n_heads, seq_len, d_k)
            v: Value tensor (batch_size, n_heads, seq_len, d_v)
            mask: Mask tensor (batch_size, 1, seq_len, seq_len)
        Returns:
            output: Attention output (batch_size, n_heads, seq_len, d_v)
            attn: Attention weights (batch_size, n_heads, seq_len, seq_len)
        """
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        
        attn = torch.softmax(attn, dim=-1)
        output = torch.matmul(attn, v)
        
        return output, attn


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module
    """
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(temperature=math.sqrt(self.d_k))

    def forward(self, q, k, v, mask=None):
        """
        Args:
            q: Query (seq_len, batch_size, d_model)
            k: Key (seq_len, batch_size, d_model)
            v: Value (seq_len, batch_size, d_model)
            mask: Mask (batch_size, 1, seq_len, seq_len)
        """
        batch_size = q.size(1)
        
        # Linear projections
        q = self.w_q(q).view(q.size(0), batch_size, self.n_heads, self.d_k).transpose(0, 1).transpose(1, 2)
        k = self.w_k(k).view(k.size(0), batch_size, self.n_heads, self.d_k).transpose(0, 1).transpose(1, 2)
        v = self.w_v(v).view(v.size(0), batch_size, self.n_heads, self.d_v).transpose(0, 1).transpose(1, 2)
        
        # Apply attention
        output, attn = self.attention(q, k, v, mask=mask)
        
        # Concatenate heads
        output = output.transpose(1, 2).transpose(0, 1).contiguous().view(output.size(2), batch_size, -1)
        output = self.fc(output)
        
        return output, attn


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    """
    def __init__(self, d_model, d_ff=256, dropout=0.1):
        super(FeedForward, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    """
    Single Encoder Layer with Multi-Head Self-Attention and Feed-Forward Network
    """
    def __init__(self, d_model, n_heads, d_ff=256, dropout=0.1):
        super(EncoderLayer, self).__init__()
        
        self.slf_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        """
        Args:
            x: Input tensor (seq_len, batch_size, d_model)
            src_mask: Source mask (batch_size, 1, seq_len, seq_len)
        """
        # Self-attention with residual connection and layer norm
        residual = x
        x, attn = self.slf_attn(x, x, x, mask=src_mask)
        x = self.dropout1(x)
        x = self.norm1(x + residual)
        
        # Feed-forward with residual connection and layer norm
        residual = x
        x = self.ffn(x)
        x = self.dropout2(x)
        x = self.norm2(x + residual)
        
        return x, attn


class DecoderLayer(nn.Module):
    """
    Single Decoder Layer with Masked Self-Attention, Encoder-Decoder Attention, and Feed-Forward Network
    """
    def __init__(self, d_model, n_heads, d_ff=256, dropout=0.1):
        super(DecoderLayer, self).__init__()
        
        self.slf_attn = MultiHeadAttention(d_model, n_heads)
        self.enc_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, dec_input, enc_output, src_mask=None, tgt_mask=None):
        """
        Args:
            dec_input: Decoder input (seq_len, batch_size, d_model)
            enc_output: Encoder output (seq_len, batch_size, d_model)
            src_mask: Source mask for encoder-decoder attention
            tgt_mask: Target mask for masked self-attention
        """
        # Masked self-attention
        residual = dec_input
        dec_output, dec_slf_attn = self.slf_attn(dec_input, dec_input, dec_input, mask=tgt_mask)
        dec_output = self.dropout1(dec_output)
        dec_output = self.norm1(dec_output + residual)
        
        # Encoder-decoder attention
        residual = dec_output
        dec_output, dec_enc_attn = self.enc_attn(dec_output, enc_output, enc_output, mask=src_mask)
        dec_output = self.dropout2(dec_output)
        dec_output = self.norm2(dec_output + residual)
        
        # Feed-forward
        residual = dec_output
        dec_output = self.ffn(dec_output)
        dec_output = self.dropout3(dec_output)
        dec_output = self.norm3(dec_output + residual)
        
        return dec_output, dec_slf_attn, dec_enc_attn


class Encoder(nn.Module):
    """
    Full Encoder with Embedding, Positional Encoding, and Multiple Encoder Layers
    """
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_seq_len, dropout=0.1):
        super(Encoder, self).__init__()
        
        self.d_model = d_model
        self.src_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_seq_len)
        
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, src_seq, src_mask=None):
        """
        Args:
            src_seq: Source sequence (batch_size, seq_len)
            src_mask: Source mask (batch_size, 1, 1, seq_len)
        """
        # Convert to (seq_len, batch_size) for positional encoding
        src_seq = src_seq.transpose(0, 1)
        
        # Embedding and positional encoding
        enc_output = self.src_emb(src_seq) * math.sqrt(self.d_model)
        enc_output = self.pos_enc(enc_output)
        enc_output = self.dropout(enc_output)
        
        # Pass through encoder layers
        for layer in self.layers:
            enc_output, _ = layer(enc_output, src_mask)
        
        return enc_output


class Decoder(nn.Module):
    """
    Full Decoder with Embedding, Positional Encoding, and Multiple Decoder Layers
    """
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_seq_len, dropout=0.1):
        super(Decoder, self).__init__()
        
        self.d_model = d_model
        self.tgt_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_seq_len)
        
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_seq, enc_output, src_mask=None, tgt_mask=None):
        """
        Args:
            tgt_seq: Target sequence (batch_size, seq_len)
            enc_output: Encoder output (seq_len, batch_size, d_model)
            src_mask: Source mask
            tgt_mask: Target mask
        """
        # Convert to (seq_len, batch_size)
        tgt_seq = tgt_seq.transpose(0, 1)
        
        # Embedding and positional encoding
        dec_output = self.tgt_emb(tgt_seq) * math.sqrt(self.d_model)
        dec_output = self.pos_enc(dec_output)
        dec_output = self.dropout(dec_output)
        
        # Pass through decoder layers
        for layer in self.layers:
            dec_output, _, _ = layer(dec_output, enc_output, src_mask, tgt_mask)
        
        return dec_output


class Transformer(nn.Module):
    """
    Complete Transformer Model for Seq2Seq Tasks
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=64, n_layers=2, 
                 n_heads=4, d_ff=256, max_seq_len=50, dropout=0.1, pad_idx=0):
        super(Transformer, self).__init__()
        
        self.pad_idx = pad_idx
        self.encoder = Encoder(src_vocab_size, d_model, n_layers, n_heads, d_ff, max_seq_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, n_layers, n_heads, d_ff, max_seq_len, dropout)
        self.fc = nn.Linear(d_model, tgt_vocab_size)

    def get_pad_mask(self, seq_q, seq_k):
        """Create padding mask"""
        batch_size, len_q = seq_q.size()
        batch_size, len_k = seq_k.size()
        pad_mask = seq_k.ne(self.pad_idx).unsqueeze(1).unsqueeze(2)
        pad_mask = pad_mask.expand(batch_size, 1, len_q, len_k)
        return pad_mask.to(device)

    def get_subsequent_mask(self, seq):
        """Create subsequent mask (for autoregressive decoding)"""
        batch_size, seq_len = seq.size()
        subsequent_mask = torch.triu(torch.ones((seq_len, seq_len), device=seq.device), diagonal=1)
        subsequent_mask = subsequent_mask.unsqueeze(0).unsqueeze(1).expand(batch_size, 1, seq_len, seq_len)
        return subsequent_mask.eq(0).to(device)

    def forward(self, src_seq, tgt_seq):
        """
        Args:
            src_seq: Source sequence (batch_size, src_seq_len)
            tgt_seq: Target sequence (batch_size, tgt_seq_len)
        """
        # Create masks
        src_self_mask = self.get_pad_mask(src_seq, src_seq)
        tgt_self_mask = self.get_pad_mask(tgt_seq, tgt_seq) & self.get_subsequent_mask(tgt_seq)
        src_tgt_mask = self.get_pad_mask(tgt_seq, src_seq)  # For encoder-decoder attention
        
        # Forward pass through encoder and decoder
        enc_output = self.encoder(src_seq, src_self_mask)
        dec_output = self.decoder(tgt_seq, enc_output, src_tgt_mask, tgt_self_mask)
        
        # Final projection
        output = self.fc(dec_output.transpose(0, 1))
        
        return output

    def predict(self, src_seq, max_len, start_symbol, end_symbol):
        """
        Generate prediction for a source sequence (inference mode)
        """
        batch_size = src_seq.size(0)
        
        # Encode source sequence
        src_self_mask = self.get_pad_mask(src_seq, src_seq)
        enc_output = self.encoder(src_seq, src_self_mask)
        
        # Initialize decoder input with start symbol
        tgt_seq = torch.full((batch_size, 1), start_symbol, dtype=torch.long, device=device)
        
        for _ in range(max_len):
            # Create masks for current target sequence
            tgt_self_mask = self.get_pad_mask(tgt_seq, tgt_seq) & self.get_subsequent_mask(tgt_seq)
            src_tgt_mask = self.get_pad_mask(tgt_seq, src_seq)  # For encoder-decoder attention
            
            # Decode
            dec_output = self.decoder(tgt_seq, enc_output, src_tgt_mask, tgt_self_mask)
            output = self.fc(dec_output.transpose(0, 1))
            
            # Get the most probable next token
            next_token = output[:, -1, :].argmax(dim=-1, keepdim=True)
            
            # Append to target sequence
            tgt_seq = torch.cat([tgt_seq, next_token], dim=1)
            
            # Early stopping if all sequences have end symbol
            if (next_token == end_symbol).all():
                break
        
        return tgt_seq


# =============================================================================
# 2. Synthetic Data Generation (Sequence Reversal Task)
# =============================================================================

def generate_vocabulary():
    """Generate vocabulary for character-level sequences"""
    # Use lowercase letters and digits for diversity
    chars = list('abcdefghijklmnopqrstuvwxyz0123456789')
    special_tokens = ['<PAD>', '<START>', '<END>']
    vocab = special_tokens + chars
    
    char2idx = {char: idx for idx, char in enumerate(vocab)}
    idx2char = {idx: char for idx, char in enumerate(vocab)}
    
    return char2idx, idx2char, len(vocab)


def generate_sequence_pair(char2idx, min_len=3, max_len=10):
    """Generate a single (source, target) sequence pair for reversal task"""
    chars = list('abcdefghijklmnopqrstuvwxyz0123456789')
    seq_len = random.randint(min_len, max_len)
    
    # Generate random source sequence
    source_chars = [random.choice(chars) for _ in range(seq_len)]
    target_chars = source_chars[::-1]  # Reverse the sequence
    
    # Convert to indices - ADD special tokens to source as well
    source = [char2idx['<START>']] + [char2idx[char] for char in source_chars] + [char2idx['<END>']]
    target = [char2idx['<START>']] + [char2idx[char] for char in target_chars] + [char2idx['<END>']]
    
    return source, target


def pad_sequence(seq, max_len, pad_value=0):
    """Pad sequence to max_len"""
    if len(seq) >= max_len:
        return seq[:max_len]
    return seq + [pad_value] * (max_len - len(seq))


class SequenceDataset(Dataset):
    """Custom Dataset for sequence pairs"""
    def __init__(self, data, char2idx, max_seq_len=15):
        self.data = data
        self.char2idx = char2idx
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        source, target = self.data[idx]
        
        # Pad sequences
        source_padded = pad_sequence(source, self.max_seq_len, self.char2idx['<PAD>'])
        target_padded = pad_sequence(target, self.max_seq_len + 2, self.char2idx['<PAD>'])  # +2 for START/END
        
        return (torch.tensor(source_padded, dtype=torch.long),
                torch.tensor(target_padded[:-1], dtype=torch.long),  # decoder input (exclude last token)
                torch.tensor(target_padded[1:], dtype=torch.long))   # target (exclude first token)


def generate_dataset(num_samples=3000, train_ratio=0.8):
    """Generate complete dataset"""
    char2idx, idx2char, vocab_size = generate_vocabulary()
    
    # Generate all samples
    all_data = []
    for _ in range(num_samples):
        source, target = generate_sequence_pair(char2idx)
        all_data.append((source, target))
    
    # Split into train and test
    split_idx = int(len(all_data) * train_ratio)
    train_data = all_data[:split_idx]
    test_data = all_data[split_idx:]
    
    # Create datasets
    max_seq_len = 15  # Slightly larger than max_len (10) to accommodate padding
    train_dataset = SequenceDataset(train_data, char2idx, max_seq_len)
    test_dataset = SequenceDataset(test_data, char2idx, max_seq_len)
    
    return train_dataset, test_dataset, char2idx, idx2char, vocab_size


# =============================================================================
# 3. Training and Evaluation Functions
# =============================================================================

def train(model, dataloader, criterion, optimizer, device):
    """Single training epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch_idx, (src, tgt_input, tgt_output) in enumerate(dataloader):
        src, tgt_input, tgt_output = src.to(device), tgt_input.to(device), tgt_output.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        output = model(src, tgt_input)
        
        # Calculate loss (flatten tensors)
        loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # Print progress every 10 batches
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}", end='\r')
    
    avg_loss = total_loss / num_batches
    return avg_loss


def evaluate(model, dataloader, criterion, device):
    """Evaluate model on test set"""
    model.eval()
    total_loss = 0
    num_batches = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for src, tgt_input, tgt_output in dataloader:
            src, tgt_input, tgt_output = src.to(device), tgt_input.to(device), tgt_output.to(device)
            
            output = model(src, tgt_input)
            loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
            
            total_loss += loss.item()
            num_batches += 1
            
            # Calculate accuracy (ignore padding)
            pred = output.argmax(dim=-1)
            mask = tgt_output.ne(0)  # Ignore padding tokens
            correct += ((pred == tgt_output) & mask).sum().item()
            total += mask.sum().item()
    
    avg_loss = total_loss / num_batches
    accuracy = correct / total if total > 0 else 0
    
    return avg_loss, accuracy


def print_sample_predictions(model, test_dataset, idx2char, num_samples=3):
    """Print sample predictions for qualitative evaluation"""
    model.eval()
    char2idx = {v: k for k, v in idx2char.items()}
    
    print("\n" + "="*60)
    print("Sample Predictions:")
    print("="*60)
    
    with torch.no_grad():
        for i in range(num_samples):
            # Get random sample
            idx = random.randint(0, len(test_dataset) - 1)
            src, _, _ = test_dataset[idx]
            src = src.unsqueeze(0).to(device)
            
            # Get ground truth - source_seq now includes <START> and <END>
            source_seq, target_seq = test_dataset.data[idx]
            # Calculate actual content length (excluding START and END tokens)
            seq_length = len(source_seq) - 2
            
            # Generate prediction with max_len matching input length
            pred_seq = model.predict(src, max_len=seq_length + 2, 
                                   start_symbol=char2idx['<START>'], 
                                   end_symbol=char2idx['<END>'])
            
            # Convert to characters - skip special tokens for source display
            source_str = ''.join([idx2char[idx] for idx in source_seq if idx not in [char2idx['<START>'], char2idx['<END>'], char2idx['<PAD>']]])
            target_str = ''.join([idx2char[idx] for idx in target_seq if idx not in [char2idx['<START>'], char2idx['<END>'], char2idx['<PAD>']]])
            
            # Process prediction
            pred_list = pred_seq[0].cpu().numpy().tolist()
            pred_chars = []
            for idx in pred_list:
                if idx == char2idx['<END>']:
                    break
                if idx not in [char2idx['<START>'], char2idx['<PAD>']]:
                    pred_chars.append(idx2char[idx])
            pred_str = ''.join(pred_chars)
            
            # Truncate prediction to expected length for fair comparison
            if len(pred_str) > len(target_str):
                pred_str = pred_str[:len(target_str)]
            
            print(f"\nSample {i+1}:")
            print(f"  Input:    {source_str}")
            print(f"  Expected: {target_str}")
            print(f"  Predicted: {pred_str}")
            print(f"  Match: {target_str == pred_str}")


def print_loss_trend(train_losses, test_losses):
    """Print loss trend in character-based visualization"""
    print("\n" + "="*60)
    print("Loss Trend (Training vs Test)")
    print("="*60)
    
    max_loss = max(max(train_losses), max(test_losses))
    min_loss = min(min(train_losses), min(test_losses))
    height = 15
    
    print(f"\nEpoch | Train Loss | Test Loss | Visualization")
    print("-" * 60)
    
    for epoch, (train_loss, test_loss) in enumerate(zip(train_losses, test_losses), 1):
        # Calculate bar lengths
        train_bar = int((train_loss - min_loss) / (max_loss - min_loss) * 20)
        test_bar = int((test_loss - min_loss) / (max_loss - min_loss) * 20)
        
        print(f"{epoch:5d} | {train_loss:10.4f} | {test_loss:9.4f} | {'#' * train_bar:20s} | {'#' * test_bar:20s}")


# =============================================================================
# 4. Main Execution
# =============================================================================

def main():
    # Configuration - optimized with special tokens in source
    config = {
        'd_model': 96,
        'n_layers': 3,
        'n_heads': 4,
        'd_ff': 384,
        'max_seq_len': 50,
        'dropout': 0.1,
        'batch_size': 32,
        'epochs': 20,  # Increased since model keeps improving
        'lr': 0.001,
        'num_samples': 4000
    }
    
    print("="*60)
    print("Transformer from Scratch - Sequence Reversal Task")
    print("="*60)
    print(f"\nConfiguration: {config}")
    
    # Step 1: Generate dataset
    print("\n[1/5] Generating dataset...")
    train_dataset, test_dataset, char2idx, idx2char, vocab_size = generate_dataset(
        num_samples=config['num_samples']
    )
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
    
    # Step 2: Initialize model
    print("\n[2/5] Initializing Transformer model...")
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=config['d_model'],
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        d_ff=config['d_ff'],
        max_seq_len=config['max_seq_len'],
        dropout=config['dropout'],
        pad_idx=char2idx['<PAD>']
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    # Step 3: Set up training
    criterion = nn.CrossEntropyLoss(ignore_index=char2idx['<PAD>'])
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2, factor=0.5, verbose=True)
    
    # Step 4: Training loop
    print("\n[3/5] Starting training...")
    train_losses = []
    test_losses = []
    test_accuracies = []
    
    for epoch in range(config['epochs']):
        print(f"\nEpoch {epoch + 1}/{config['epochs']}")
        
        # Train
        train_loss = train(model, train_loader, criterion, optimizer, device)
        
        # Evaluate
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(test_loss)
        
        # Store metrics
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)
        
        print(f"\n  Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
    
    # Step 5: Evaluation and results
    print("\n[4/5] Final Evaluation...")
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal Test Accuracy: {final_test_acc:.4f}")
    
    # Print loss trend
    print_loss_trend(train_losses, test_losses)
    
    # Print sample predictions
    print_sample_predictions(model, test_dataset, idx2char, num_samples=3)
    
    # Summary
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"\nFinal Results:")
    print(f"  Best Test Accuracy: {max(test_accuracies):.4f}")
    print(f"  Final Test Accuracy: {final_test_acc:.4f}")
    print(f"  Final Train Loss: {train_losses[-1]:.4f}")
    print(f"  Final Test Loss: {test_losses[-1]:.4f}")
    print("\n[5/5] Done!")


if __name__ == "__main__":
    main()
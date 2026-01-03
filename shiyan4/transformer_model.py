import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class PositionalEncoding(nn.Module):
    """
    正弦位置编码
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class RoPE(nn.Module):
    """
    旋转位置编码 (Rotary Position Embedding)
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        
        # 预计算旋转矩阵
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        # 生成旋转角度
        self.register_buffer('theta', position * div_term)
    
    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        将张量的后半部分旋转180度
        """
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        # 获取当前序列长度
        seq_len = x.shape[1]
        
        # 生成旋转矩阵
        theta = self.theta[:seq_len].repeat(1, 2).unsqueeze(0)  # [1, seq_len, d_model]
        
        # 应用旋转编码
        x_rope = x * torch.cos(theta) + self.rotate_half(x) * torch.sin(theta)
        
        return self.dropout(x_rope)

class LearnablePositionalEncoding(nn.Module):
    """
    可学习位置编码
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.randn(max_len, 1, d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(p=dropout)
    
    def scaled_dot_product_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        缩放点积注意力
        """
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        output = torch.matmul(attn_probs, v)
        return output, attn_probs
    
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将输入拆分为多个头
        """
        batch_size, seq_len, d_model = x.size()
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
    
    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将多个头的输出合并
        """
        batch_size, num_heads, seq_len, d_k = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: Query tensor, shape [batch_size, seq_len_q, d_model]
            k: Key tensor, shape [batch_size, seq_len_k, d_model]
            v: Value tensor, shape [batch_size, seq_len_v, d_model]
            mask: Optional mask tensor, shape [batch_size, 1, 1, seq_len_k] or [batch_size, 1, seq_len_q, seq_len_k]
        """
        # Linear projections
        q = self.W_q(q)
        k = self.W_k(k)
        v = self.W_v(v)
        
        # Split into multiple heads
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)
        
        # Apply attention
        attn_output, attn_probs = self.scaled_dot_product_attention(q, k, v, mask)
        
        # Combine heads
        output = self.combine_heads(attn_output)
        output = self.W_o(output)
        
        return output, attn_probs

class FeedForward(nn.Module):
    """
    前馈神经网络
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        return self.linear2(self.dropout(self.relu(self.linear1(x))))

class EncoderLayer(nn.Module):
    """
    Transformer编码器层
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor, shape [batch_size, seq_len, d_model]
            src_mask: Optional mask tensor, shape [batch_size, 1, 1, seq_len]
        """
        # Self-attention layer
        attn_output, _ = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # Feed forward layer
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        
        return x

class DecoderLayer(nn.Module):
    """
    Transformer解码器层
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor, enc_output: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor, shape [batch_size, seq_len, d_model]
            enc_output: Encoder output tensor, shape [batch_size, seq_len, d_model]
            tgt_mask: Optional target mask tensor, shape [batch_size, 1, seq_len, seq_len]
            src_mask: Optional source mask tensor, shape [batch_size, 1, 1, seq_len]
        """
        # Self-attention layer
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # Cross-attention layer
        cross_attn_output, _ = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # Feed forward layer
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))
        
        return x

class Transformer(nn.Module):
    """
    完整的Transformer模型
    """
    def __init__(self,
                 src_vocab_size: int,
                 tgt_vocab_size: int,
                 d_model: int = 512,
                 num_encoder_layers: int = 6,
                 num_decoder_layers: int = 6,
                 num_heads: int = 8,
                 d_ff: int = 2048,
                 dropout: float = 0.1,
                 pos_encoding_type: str = "sinusoidal"):
        """
        Args:
            pos_encoding_type: 位置编码类型，可选："sinusoidal", "rope", "learnable"
        """
        super().__init__()
        
        # Embedding layers
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # Position encoding
        if pos_encoding_type == "sinusoidal":
            self.src_pos_encoding = PositionalEncoding(d_model, dropout)
            self.tgt_pos_encoding = PositionalEncoding(d_model, dropout)
        elif pos_encoding_type == "rope":
            self.src_pos_encoding = RoPE(d_model, dropout)
            self.tgt_pos_encoding = RoPE(d_model, dropout)
        elif pos_encoding_type == "learnable":
            self.src_pos_encoding = LearnablePositionalEncoding(d_model, dropout)
            self.tgt_pos_encoding = LearnablePositionalEncoding(d_model, dropout)
        else:
            raise ValueError(f"Unknown pos_encoding_type: {pos_encoding_type}")
        
        # Encoder and Decoder layers
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_encoder_layers)
        ])
        
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_decoder_layers)
        ])
        
        # Output layer
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        self.d_model = d_model
        self.pos_encoding_type = pos_encoding_type
    
    def generate_mask(self, src: torch.Tensor, tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        生成掩码
        """
        batch_size, src_len = src.size()
        batch_size, tgt_len = tgt.size()
        
        # Source mask (to mask padding tokens)
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, src_len]
        
        # Target mask (to mask future tokens and padding)
        tgt_mask = (tgt != 0).unsqueeze(1).unsqueeze(3)  # [batch_size, 1, tgt_len, 1]
        
        # Add casual mask
        casual_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=src.device)).bool()  # [tgt_len, tgt_len]
        tgt_mask = tgt_mask & casual_mask  # [batch_size, 1, tgt_len, tgt_len]
        
        return src_mask, tgt_mask
    
    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: Source tensor, shape [batch_size, src_seq_len]
            tgt: Target tensor, shape [batch_size, tgt_seq_len]
        """
        # Generate masks
        src_mask, tgt_mask = self.generate_mask(src, tgt)
        
        # Source embedding and position encoding
        src_embedded = self.src_embedding(src) * math.sqrt(self.d_model)
        if self.pos_encoding_type == "rope":
            src_encoded = self.src_pos_encoding(src_embedded)
        else:
            src_encoded = self.src_pos_encoding(src_embedded.transpose(0, 1)).transpose(0, 1)
        
        # Target embedding and position encoding
        tgt_embedded = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        if self.pos_encoding_type == "rope":
            tgt_encoded = self.tgt_pos_encoding(tgt_embedded)
        else:
            tgt_encoded = self.tgt_pos_encoding(tgt_embedded.transpose(0, 1)).transpose(0, 1)
        
        # Encoder forward pass
        enc_output = src_encoded
        for enc_layer in self.encoder_layers:
            enc_output = enc_layer(enc_output, src_mask)
        
        # Decoder forward pass
        dec_output = tgt_encoded
        for dec_layer in self.decoder_layers:
            dec_output = dec_layer(dec_output, enc_output, tgt_mask, src_mask)
        
        # Output layer
        output = self.fc_out(dec_output)
        
        return output
    
    def count_parameters(self) -> int:
        """
        计算模型参数数量
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# 创建不同配置的Transformer模型
def create_transformer_model(
    src_vocab_size: int,
    tgt_vocab_size: int,
    pos_encoding_type: str = "sinusoidal",
    d_model: int = 512,
    num_encoder_layers: int = 6,
    num_decoder_layers: int = 6,
    num_heads: int = 8,
    d_ff: int = 2048,
    dropout: float = 0.1
) -> Transformer:
    """
    创建并返回Transformer模型
    """
    return Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        dropout=dropout,
        pos_encoding_type=pos_encoding_type
    )

if __name__ == "__main__":
    # 测试不同位置编码的Transformer模型
    src_vocab_size = 10000
    tgt_vocab_size = 10000
    
    print("Testing Transformer with sinusoidal positional encoding...")
    model1 = Transformer(src_vocab_size, tgt_vocab_size, pos_encoding_type="sinusoidal")
    print(f"Model 1 parameters: {model1.count_parameters()}")
    
    print("\nTesting Transformer with RoPE...")
    model2 = Transformer(src_vocab_size, tgt_vocab_size, pos_encoding_type="rope")
    print(f"Model 2 parameters: {model2.count_parameters()}")
    
    print("\nTesting Transformer with learnable positional encoding...")
    model3 = Transformer(src_vocab_size, tgt_vocab_size, pos_encoding_type="learnable")
    print(f"Model 3 parameters: {model3.count_parameters()}")
    
    # 测试前向传播
    src = torch.randint(1, src_vocab_size, (2, 10))
    tgt = torch.randint(1, tgt_vocab_size, (2, 8))
    
    output = model1(src, tgt[:, :-1])
    print(f"\nForward pass output shape: {output.shape}")
    print("All tests passed!")
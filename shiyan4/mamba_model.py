import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

class MambaSSM(nn.Module):
    """
    简化版Mamba状态空间模型层
    """
    def __init__(self, d_model: int, d_state: int = 16, expand_factor: int = 2):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        self.expand_factor = expand_factor
        self.d_inner = d_model * expand_factor
        
        # 输入投影层
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        
        # 门控层
        self.gate = nn.Linear(d_model, self.d_inner)
        
        # SSM参数
        self.A_log = nn.Parameter(torch.ones(self.d_inner) * -1.0)
        self.B = nn.Linear(self.d_inner, self.d_state)
        self.C = nn.Linear(self.d_state, self.d_inner)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        # 输出投影层
        self.out_proj = nn.Linear(self.d_inner, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.size()
        
        # 输入投影
        x_proj = self.in_proj(x)  # [batch_size, seq_len, 2*d_inner]
        x1, x2 = torch.split(x_proj, self.d_inner, dim=-1)
        
        # 门控
        gate = F.silu(self.gate(x))  # [batch_size, seq_len, d_inner]
        
        # SSM选择性扫描（简化版）
        A = -torch.exp(self.A_log)  # [d_inner]
        
        # 初始化状态
        s = torch.zeros(batch_size, self.d_state, self.d_inner, device=x.device)
        
        # 循环处理每个时间步
        y_list = []
        for t in range(seq_len):
            # 获取当前时间步的输入
            xt = x1[:, t, :]  # [batch_size, d_inner]
            
            # 更新状态
            s = s * A.unsqueeze(0).unsqueeze(0) + self.B(xt).unsqueeze(-1)  # [batch_size, d_state, d_inner]
            
            # 计算输出
            yt = (self.C(s.transpose(1, 2)) * xt.unsqueeze(1)).sum(dim=-1) + self.D * xt  # [batch_size, d_inner]
            y_list.append(yt)
        
        y = torch.stack(y_list, dim=1)  # [batch_size, seq_len, d_inner]
        
        # 应用门控
        y = y * gate  # [batch_size, seq_len, d_inner]
        
        # 输出投影
        y = self.out_proj(y)  # [batch_size, seq_len, d_model]
        
        return y

class MambaBlock(nn.Module):
    """
    Mamba模型块
    """
    def __init__(self, d_model: int, d_state: int = 16, expand_factor: int = 2, dropout: float = 0.1):
        super().__init__()
        
        self.norm = nn.LayerNorm(d_model)
        self.mamba_ssm = MambaSSM(d_model, d_state, expand_factor)
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        residual = x
        x = self.norm(x)
        x = self.mamba_ssm(x)
        x = self.dropout(x)
        return x + residual

class Mamba(nn.Module):
    """
    简化版Mamba模型
    """
    def __init__(self,
                 src_vocab_size: int,
                 tgt_vocab_size: int,
                 d_model: int = 512,
                 num_layers: int = 6,
                 d_state: int = 16,
                 expand_factor: int = 2,
                 dropout: float = 0.1):
        """
        Args:
            src_vocab_size: 源语言词汇表大小
            tgt_vocab_size: 目标语言词汇表大小
            d_model: 模型维度
            num_layers: 模型层数
            d_state: 状态空间维度
            expand_factor: 扩展因子
            dropout: dropout率
        """
        super().__init__()
        
        # 词嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 可学习位置编码
        self.pos_encoding = nn.Embedding(1024, d_model)  # 最大序列长度1024
        
        # Mamba块
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state, expand_factor, dropout) for _ in range(num_layers)
        ])
        
        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        self.d_model = d_model
    
    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: 源语言输入, shape [batch_size, src_seq_len]
            tgt: 目标语言输入, shape [batch_size, tgt_seq_len]
        """
        batch_size, src_seq_len = src.size()
        batch_size, tgt_seq_len = tgt.size()
        
        # 生成位置索引
        src_pos = torch.arange(0, src_seq_len, device=src.device).unsqueeze(0).expand(batch_size, -1)
        tgt_pos = torch.arange(0, tgt_seq_len, device=tgt.device).unsqueeze(0).expand(batch_size, -1)
        
        # 嵌入和位置编码
        src_embedded = self.src_embedding(src) + self.pos_encoding(src_pos)  # [batch_size, src_seq_len, d_model]
        tgt_embedded = self.tgt_embedding(tgt) + self.pos_encoding(tgt_pos)  # [batch_size, tgt_seq_len, d_model]
        
        # 将源语言和目标语言输入拼接
        x = torch.cat([src_embedded, tgt_embedded], dim=1)  # [batch_size, src_seq_len + tgt_seq_len, d_model]
        
        # 前向传播
        for layer in self.layers:
            x = layer(x)
        
        # 只取目标语言部分的输出
        x = x[:, src_seq_len:, :]  # [batch_size, tgt_seq_len, d_model]
        
        # 输出层
        output = self.fc_out(x)  # [batch_size, tgt_seq_len, tgt_vocab_size]
        
        return output
    
    def count_parameters(self) -> int:
        """
        计算模型参数数量
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# 创建Mamba模型
def create_mamba_model(
    src_vocab_size: int,
    tgt_vocab_size: int,
    d_model: int = 512,
    num_layers: int = 6,
    d_state: int = 16,
    expand_factor: int = 2,
    dropout: float = 0.1
) -> Mamba:
    """
    创建并返回Mamba模型
    """
    return Mamba(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        d_state=d_state,
        expand_factor=expand_factor,
        dropout=dropout
    )

if __name__ == "__main__":
    # 测试Mamba模型
    src_vocab_size = 10000
    tgt_vocab_size = 10000
    
    print("Testing Mamba model...")
    model = Mamba(src_vocab_size, tgt_vocab_size, d_model=256, num_layers=3)
    print(f"Mamba model parameters: {model.count_parameters()}")
    
    # 测试前向传播
    src = torch.randint(1, src_vocab_size, (2, 10))
    tgt = torch.randint(1, tgt_vocab_size, (2, 8))
    
    output = model(src, tgt[:, :-1])
    print(f"Forward pass output shape: {output.shape}")
    print("All tests passed!")
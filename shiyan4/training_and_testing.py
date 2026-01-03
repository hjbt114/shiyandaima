import torch
import torch.nn as nn
import torch.optim as optim
import json
import time
from typing import List, Dict, Tuple, Any
from tokenizers import BPETokenizer, SentencePieceTokenizer, SimpleTokenizer, create_tokenizers
from transformer_model import create_transformer_model
from mamba_model import create_mamba_model

# 训练参数
BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 0.0001

class DataLoader:
    """
    数据集加载器
    """
    def __init__(self, dataset: Dict[str, List[Dict[str, str]]], src_tokenizer, tgt_tokenizer, batch_size: int = 8):
        self.dataset = dataset
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.batch_size = batch_size
    
    def __len__(self):
        return len(self.dataset) // self.batch_size
    
    def __iter__(self):
        # 打乱数据
        import random
        random.shuffle(self.dataset)
        
        for i in range(0, len(self.dataset), self.batch_size):
            batch = self.dataset[i:i+self.batch_size]
            
            # 编码文本
            src_tokens = [self.src_tokenizer.encode(item['de']) for item in batch]
            tgt_tokens = [self.tgt_tokenizer.encode(item['en']) for item in batch]
            
            # 计算最大长度
            max_src_len = max(len(tokens) for tokens in src_tokens)
            max_tgt_len = max(len(tokens) for tokens in tgt_tokens)
            
            # 填充
            src_padded = []
            tgt_padded = []
            for src, tgt in zip(src_tokens, tgt_tokens):
                src_padded.append(src + [0] * (max_src_len - len(src)))
                tgt_padded.append(tgt + [0] * (max_tgt_len - len(tgt)))
            
            # 转换为tensor
            src_tensor = torch.tensor(src_padded, dtype=torch.long)
            tgt_tensor = torch.tensor(tgt_padded, dtype=torch.long)
            
            yield src_tensor, tgt_tensor

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 5,
    learning_rate: float = 0.0001,
    device: torch.device = torch.device('cpu')
) -> Dict[str, Any]:
    """
    训练模型
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_loss = float('inf')
    training_stats = {
        'training_time': 0.0,
        'final_loss': 0.0,
        'epoch_stats': []
    }
    
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        total_tokens = 0
        
        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            
            # 输入tgt[:, :-1]，输出tgt[:, 1:]
            output = model(src, tgt[:, :-1])
            
            # 计算损失
            loss = criterion(output.view(-1, output.size(-1)), tgt[:, 1:].reshape(-1))
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * tgt.shape[0]
            total_tokens += tgt.shape[0]
        
        avg_loss = epoch_loss / total_tokens
        
        # 验证
        val_loss = evaluate_model(model, val_loader, criterion, device)
        
        training_stats['epoch_stats'].append({
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'val_loss': val_loss
        })
        
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_loss:
            best_loss = val_loss
    
    training_time = time.time() - start_time
    training_stats['training_time'] = training_time
    training_stats['final_loss'] = best_loss
    
    print(f"Training completed in {training_time:.2f} seconds")
    print(f"Final validation loss: {best_loss:.4f}")
    
    return training_stats

def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """
    评估模型
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for src, tgt in data_loader:
            src, tgt = src.to(device), tgt.to(device)
            
            output = model(src, tgt[:, :-1])
            loss = criterion(output.view(-1, output.size(-1)), tgt[:, 1:].reshape(-1))
            
            total_loss += loss.item() * tgt.shape[0]
            total_tokens += tgt.shape[0]
    
    return total_loss / total_tokens

def test_model(
    model: nn.Module,
    test_loader: DataLoader,
    src_tokenizer,
    tgt_tokenizer,
    device: torch.device = torch.device('cpu')
) -> List[Dict[str, str]]:
    """
    测试模型并生成翻译结果
    """
    model.to(device)
    model.eval()
    
    results = []
    
    with torch.no_grad():
        for src, tgt in test_loader:
            src, tgt = src.to(device), tgt.to(device)
            
            # 生成翻译
            batch_size, seq_len = src.size()
            generated = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
            generated[:, 0] = 1  # <sos> token
            
            for i in range(seq_len - 1):
                output = model(src, generated)
                next_token = output[:, -1, :].argmax(dim=-1).unsqueeze(1)
                generated = torch.cat([generated, next_token], dim=1)
                
                # 检查是否生成了<eos> token
                if (next_token == 2).all():
                    break
            
            # 解码
            for i in range(batch_size):
                src_text = src_tokenizer.decode(src[i].cpu().numpy())
                tgt_text = tgt_tokenizer.decode(tgt[i].cpu().numpy())
                gen_text = tgt_tokenizer.decode(generated[i].cpu().numpy())
                
                results.append({
                    'source': src_text,
                    'target': tgt_text,
                    'generated': gen_text
                })
    
    return results

def load_dataset(dataset_path: str = 'wmt14_de_en.json') -> Dict[str, List[Dict[str, str]]]:
    """
    加载数据集
    """
    with open(dataset_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    print("Loading dataset...")
    dataset = load_dataset()
    
    print("Creating tokenizers...")
    bpe_tokenizer, sp_tokenizer, simple_tokenizer = create_tokenizers()
    
    # 选择设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 准备数据加载器
    train_loader = DataLoader(dataset['train'], bpe_tokenizer, bpe_tokenizer, batch_size=BATCH_SIZE)
    val_loader = DataLoader(dataset['test'], bpe_tokenizer, bpe_tokenizer, batch_size=BATCH_SIZE)
    test_loader = DataLoader(dataset['test'], bpe_tokenizer, bpe_tokenizer, batch_size=BATCH_SIZE)
    
    print("Creating model...")
    # 创建原始Transformer模型
    model = create_transformer_model(
        src_vocab_size=bpe_tokenizer.vocab_size,
        tgt_vocab_size=bpe_tokenizer.vocab_size,
        pos_encoding_type="sinusoidal"
    )
    
    print(f"Model parameters: {model.count_parameters()}")
    
    print("\nTraining model...")
    training_stats = train_model(model, train_loader, val_loader, EPOCHS, LEARNING_RATE, device)
    
    print("\nTesting model...")
    test_results = test_model(model, test_loader, bpe_tokenizer, bpe_tokenizer, device)
    
    # 保存结果
    with open('training_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'training_stats': training_stats,
            'test_results': test_results
        }, f, ensure_ascii=False, indent=2)
    
    print("\nResults saved to training_results.json")
    
    # 打印部分测试结果
    print("\nSample test results:")
    for i in range(min(3, len(test_results))):
        print(f"\nSource: {test_results[i]['source']}")
        print(f"Target: {test_results[i]['target']}")
        print(f"Generated: {test_results[i]['generated']}")

def run_experiment(
    model_type: str,
    pos_encoding: str = "sinusoidal",
    tokenizer_type: str = "bpe"
) -> Dict[str, Any]:
    """
    运行单个实验
    
    Args:
        model_type: 模型类型，可选："transformer", "mamba"
        pos_encoding: 位置编码类型，可选："sinusoidal", "rope", "learnable"
        tokenizer_type: 分词器类型，可选："bpe", "sentencepiece", "simple"
    
    Returns:
        实验结果
    """
    print(f"\n=== Running Experiment: {model_type} with {pos_encoding} and {tokenizer_type} ===")
    
    # 加载数据集
    dataset = load_dataset()
    
    # 创建分词器
    bpe_tokenizer, sp_tokenizer, simple_tokenizer = create_tokenizers()
    
    if tokenizer_type == "bpe":
        src_tokenizer = tgt_tokenizer = bpe_tokenizer
    elif tokenizer_type == "sentencepiece":
        src_tokenizer = tgt_tokenizer = sp_tokenizer
    elif tokenizer_type == "simple":
        src_tokenizer = tgt_tokenizer = simple_tokenizer
    else:
        raise ValueError(f"Unknown tokenizer_type: {tokenizer_type}")
    
    # 准备数据加载器
    train_loader = DataLoader(dataset['train'], src_tokenizer, tgt_tokenizer, batch_size=BATCH_SIZE)
    val_loader = DataLoader(dataset['test'], src_tokenizer, tgt_tokenizer, batch_size=BATCH_SIZE)
    
    # 选择设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    if model_type == "transformer":
        model = create_transformer_model(
            src_vocab_size=src_tokenizer.vocab_size if tokenizer_type != "sentencepiece" else src_tokenizer.tokenizer.vocab_size(),
            tgt_vocab_size=tgt_tokenizer.vocab_size if tokenizer_type != "sentencepiece" else tgt_tokenizer.tokenizer.vocab_size(),
            pos_encoding_type=pos_encoding
        )
    elif model_type == "mamba":
        model = create_mamba_model(
            src_vocab_size=src_tokenizer.vocab_size,
            tgt_vocab_size=tgt_tokenizer.vocab_size
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    print(f"Model parameters: {model.count_parameters()}")
    
    # 训练模型
    training_stats = train_model(model, train_loader, val_loader, EPOCHS, LEARNING_RATE, device)
    
    # 保存模型
    torch.save(model.state_dict(), f'{model_type}_{pos_encoding}_{tokenizer_type}_model.pth')
    
    return {
        'model_type': model_type,
        'pos_encoding': pos_encoding,
        'tokenizer_type': tokenizer_type,
        'parameters': model.count_parameters(),
        'training_stats': training_stats
    }

if __name__ == "__main__":
    main()
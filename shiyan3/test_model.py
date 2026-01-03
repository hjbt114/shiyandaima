import numpy as np
import sys
import os
from utils.data_loader import DataLoader
from models.min_gru import MinGRU
from models.mamba import Mamba

# 设置随机种子，确保结果可复现
np.random.seed(42)

def train_model(model, train_sequences, train_labels, epochs=100, learning_rate=0.001, seq_len=10):
    """
    训练模型
    
    参数：
    model: 要训练的模型对象
    train_sequences: 训练序列 (n_sequences, seq_len, input_size)
    train_labels: 训练标签 (n_sequences, output_size)
    epochs: 训练轮数
    learning_rate: 学习率
    seq_len: 序列长度
    """
    print(f"Training model for {epochs} epochs with learning rate {learning_rate}...")
    
    n_sequences, seq_len, input_size = train_sequences.shape
    output_size = train_labels.shape[1]
    batch_size = 32
    
    # 重塑为模型需要的形状 (n_batches, seq_len, input_size, batch_size)
    n_batches = n_sequences // batch_size
    train_sequences = train_sequences[:n_batches * batch_size].reshape(n_batches, seq_len, input_size, batch_size)
    train_labels = train_labels[:n_batches * batch_size].reshape(n_batches, 1, batch_size)
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        
        for batch in range(n_batches):
            # 获取当前批次
            x_seq = train_sequences[batch]
            y_seq = train_labels[batch]
            
            # 根据模型类型选择前向传播方法
            if hasattr(model, 'sequence_forward'):
                # MinGRU 模型
                h_prev = np.zeros((model.hidden_size, batch_size))
                output, h_seq = model.sequence_forward(x_seq, h_prev)
            else:
                # Mamba 模型
                output = model.forward(x_seq)
            
            # 计算损失 (MSE)
            loss = np.mean((output - y_seq) ** 2)
            epoch_loss += loss
            
            # 根据模型类型选择反向传播方法
            dy = 2 * (output - y_seq) / (seq_len * output_size * batch_size)  # 标准化梯度
            if hasattr(model, 'sequence_backward'):
                # MinGRU 模型
                dh_prev = np.zeros((model.hidden_size, batch_size))
                model.sequence_backward(dy, dh_prev)
            else:
                # Mamba 模型
                model.backward(dy)
            
            # 更新权重
            model.update(learning_rate)
            
            # 重置梯度
            model.reset_grads()
        
        # 打印每轮的损失
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.6f}")
    
    print("Training completed!")

def test_model(model, test_sequences, test_labels, seq_len=10):
    """
    测试模型
    
    参数：
    model: 要测试的模型对象
    test_sequences: 测试序列 (n_sequences, seq_len, input_size)
    test_labels: 测试标签 (n_sequences, output_size)
    seq_len: 序列长度
    
    返回：
    mse: 均方误差
    predictions: 模型预测结果
    """
    print("Testing model...")
    
    n_sequences, seq_len, input_size = test_sequences.shape
    output_size = test_labels.shape[1]
    batch_size = 32
    
    # 重塑为模型需要的形状 (n_batches, seq_len, input_size, batch_size)
    n_batches = n_sequences // batch_size
    test_sequences = test_sequences[:n_batches * batch_size].reshape(n_batches, seq_len, input_size, batch_size)
    test_labels = test_labels[:n_batches * batch_size].reshape(n_batches, 1, batch_size)
    
    predictions = []
    all_labels = []
    
    for batch in range(n_batches):
        # 获取当前批次
        x_seq = test_sequences[batch]
        y_seq = test_labels[batch]
        
        # 根据模型类型选择前向传播方法
        if hasattr(model, 'sequence_forward'):
            # MinGRU 模型
            h_prev = np.zeros((model.hidden_size, batch_size))
            output, h_seq = model.sequence_forward(x_seq, h_prev)
        else:
            # Mamba 模型
            output = model.forward(x_seq)
        
        predictions.append(output)
        all_labels.append(y_seq)
    
    # 合并预测结果和标签
    predictions = np.concatenate(predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # 计算MSE
    mse = np.mean((predictions - all_labels) ** 2)
    
    print(f"Test MSE: {mse:.6f}")
    
    return mse, predictions

def main():
    """
    主函数
    """
    # 1. 加载数据
    print("Loading data...")
    loader = DataLoader()
    data = loader.load_yahoo_stock(ticker='AAPL')
    
    # 2. 准备训练和测试数据
    seq_len = 10
    batch_size = 32
    
    # 使用更简单的数据处理方式
    scaled_data = data['data']
    
    # 创建训练集和测试集
    test_ratio = 0.2
    train_size = int(len(scaled_data) * (1 - test_ratio))
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size:]
    
    # 创建训练序列
    def create_sequences(data, seq_len, batch_size):
        X = []
        y = []
        
        for i in range(0, len(data) - seq_len, 1):
            X.append(data[i:i+seq_len])
            y.append(data[i+seq_len])
        
        X = np.array(X)
        y = np.array(y)
        
        # 只保留完整的批次
        n_batches = len(X) // batch_size
        X = X[:n_batches * batch_size]
        y = y[:n_batches * batch_size]
        
        # 重塑为模型需要的形状 (n_sequences, seq_len, input_size)
        X = X.reshape(-1, seq_len, 1)
        y = y.reshape(-1, 1)
        
        return X, y
    
    train_X, train_y = create_sequences(train_data, seq_len, batch_size)
    test_X, test_y = create_sequences(test_data, seq_len, batch_size)
    
    print(f"Train sequences shape: {train_X.shape}")
    print(f"Train labels shape: {train_y.shape}")
    print(f"Test sequences shape: {test_X.shape}")
    print(f"Test labels shape: {test_y.shape}")
    
    # 3. 初始化模型
    input_size = 1
    hidden_size = 256
    output_size = 1
    
    # 根据命令行参数选择模型
    model_type = 'min_gru'  # 默认模型
    if len(sys.argv) > 1:
        model_type = sys.argv[1].lower()
    
    print(f"Using {model_type.upper()} model...")
    
    # 初始化模型
    if model_type.lower() == 'min_gru':
        from models.min_gru import MinGRU
        model = MinGRU(input_size=input_size, hidden_size=hidden_size, output_size=output_size)
        print("Using MIN_GRU model...")
    elif model_type.lower() == 'mamba':
        from models.mamba import Mamba
        model = Mamba(input_size=input_size, hidden_size=hidden_size, output_size=output_size, state_size=hidden_size, kernel_size=4)
        print("Using MAMBA model...")
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        print("Available models: min_gru, mamba")
        return
    
    # 4. 训练模型
    train_model(model, train_X, train_y, epochs=10, learning_rate=0.005, seq_len=seq_len)
    
    # 5. 测试模型
    test_mse, predictions = test_model(model, test_X, test_y, seq_len=seq_len)
    
    # 6. 保存模型（可选）
    # np.save(f"{model_type}_model_weights.npy", model.__dict__)
    
    print("Experiment completed!")

if __name__ == "__main__":
    main()
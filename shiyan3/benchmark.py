import numpy as np
import time
from utils.data_loader import DataLoader
from models.min_gru import MinGRU
from models.mamba import Mamba

# 设置随机种子，确保结果可复现
np.random.seed(42)

def run_experiment(model_name, model_class, input_size, hidden_size, output_size, 
                   train_data, train_labels, test_data, test_labels, 
                   epochs=50, learning_rate=0.001, seq_len=10):
    """
    运行单个模型的实验并返回性能指标
    
    参数：
    model_name: 模型名称
    model_class: 模型类
    input_size: 输入大小
    hidden_size: 隐藏层大小
    output_size: 输出大小
    train_data: 训练数据
    train_labels: 训练标签
    test_data: 测试数据
    test_labels: 测试标签
    epochs: 训练轮数
    learning_rate: 学习率
    seq_len: 序列长度
    
    返回：
    results: 包含性能指标的字典
    """
    print(f"\n=== Running {model_name} Experiment ===")
    
    # 初始化模型
    model = model_class(input_size, hidden_size, output_size)
    
    # 训练
    start_time = time.time()
    
    n_sequences, seq_len, input_size = train_data.shape
    train_losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        
        # 遍历每个训练序列
        for i in range(n_sequences):
            # 获取当前序列和标签
            x_seq = train_data[i:i+1]  # 形状: (1, seq_len, input_size)
            y_seq = train_labels[i:i+1]  # 形状: (1, 1)
            
            # 根据模型类型选择前向传播方法
            if hasattr(model, 'sequence_forward'):
                # MinGRU 模型
                output, h_seq = model.sequence_forward(x_seq)
            else:
                # Mamba 模型
                output = model.forward(x_seq)
            
            # 计算损失 (MSE)
            loss = np.mean((output - y_seq) ** 2)
            epoch_loss += loss
            
            # 根据模型类型选择反向传播方法
            dy = 2 * (output - y_seq) / (output.shape[0] * output.shape[1] * output.shape[2])  # 标准化梯度
            if hasattr(model, 'sequence_backward'):
                # MinGRU 模型
                model.sequence_backward(dy)
            else:
                # Mamba 模型
                model.backward(dy)
            
            # 更新权重
            model.update(learning_rate)
            
            # 重置梯度
            model.reset_grads()
        
        train_losses.append(epoch_loss)
        
        # 打印每轮的损失
        # 打印每轮的损失
        # if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.6f}")
    
    train_time = time.time() - start_time
    
    # 测试
    start_time = time.time()
    
    n_test_sequences, seq_len, input_size = test_data.shape
    predictions = []
    
    # 遍历每个测试序列
    for i in range(n_test_sequences):
        # 获取当前序列
        x_seq = test_data[i:i+1]  # 形状: (1, seq_len, input_size)
        
        # 根据模型类型选择前向传播方法
        if hasattr(model, 'sequence_forward'):
            # MinGRU 模型
            output, h_seq = model.sequence_forward(x_seq)
        else:
            # Mamba 模型
            output = model.forward(x_seq)
        
        predictions.append(output)
    
    # 合并预测结果
    predictions = np.concatenate(predictions, axis=0)
    
    # 计算MSE
    test_mse = np.mean((predictions - test_labels[:predictions.shape[0]]) ** 2)
    
    # 计算MAE
    test_mae = np.mean(np.abs(predictions - test_labels[:predictions.shape[0]]))
    
    test_time = time.time() - start_time
    
    print(f"{model_name} Results:")
    print(f"Training Time: {train_time:.2f} seconds")
    print(f"Testing Time: {test_time:.2f} seconds")
    print(f"Test MSE: {test_mse:.6f}")
    print(f"Test MAE: {test_mae:.6f}")
    
    return {
        'model_name': model_name,
        'train_time': train_time,
        'test_time': test_time,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'train_losses': train_losses
    }

def main():
    """
    主函数，运行基准对比实验
    """
    print("Starting Model Benchmarking...")
    
    # 1. 加载数据
    print("Loading data...")
    loader = DataLoader()
    data = loader.load_yahoo_stock(ticker='AAPL')
    
    # 2. 创建批次数据
    seq_len = 10
    batch_size = 32
    
    train_data, train_labels, test_data, test_labels = loader.split_and_create_batches(
        data['data'], 
        seq_len=seq_len, 
        batch_size=batch_size,
        test_ratio=0.2
    )
    
    print(f"Train data shape: {train_data.shape}")
    print(f"Train labels shape: {train_labels.shape}")
    print(f"Test data shape: {test_data.shape}")
    print(f"Test labels shape: {test_labels.shape}")
    
    # 3. 设置模型参数
    input_size = train_data.shape[1]
    hidden_size = 64
    output_size = train_labels.shape[1]
    epochs = 5  # 进一步减少训练轮数，从20改为5
    learning_rate = 0.001
    
    # 4. 运行各个模型的实验
    models = [
        ('MinGRU', MinGRU),
        ('Mamba', Mamba)
    ]
    
    results = []
    for model_name, model_class in models:
        result = run_experiment(
            model_name, model_class, input_size, hidden_size, output_size,
            train_data, train_labels, test_data, test_labels,
            epochs=epochs, learning_rate=learning_rate, seq_len=seq_len
        )
        results.append(result)
    
    # 5. 对比结果
    print("\n=== Benchmark Results Comparison ===")
    print("Model | Train Time (s) | Test Time (s) | Test MSE | Test MAE")
    print("-" * 70)
    
    for result in results:
        print(f"{result['model_name']:6} | {result['train_time']:13.2f} | {result['test_time']:11.2f} | {result['test_mse']:.6f} | {result['test_mae']:.6f}")
    
    # 6. 确定最佳模型
    best_mse_model = min(results, key=lambda x: x['test_mse'])
    best_time_model = min(results, key=lambda x: x['train_time'] + x['test_time'])
    
    print("\n=== Best Models ===")
    print(f"Best MSE: {best_mse_model['model_name']} with MSE = {best_mse_model['test_mse']:.6f}")
    print(f"Best Speed: {best_time_model['model_name']} with Total Time = {best_time_model['train_time'] + best_time_model['test_time']:.2f} seconds")
    
    # 7. 添加可视化代码
    import matplotlib.pyplot as plt
    
    # 绘制训练损失对比
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), results[0]['train_losses'], label='MinGRU')
    plt.plot(range(1, epochs+1), results[1]['train_losses'], label='Mamba')
    plt.title('训练损失对比')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    
    # 绘制验证损失对比
    plt.subplot(1, 2, 2)
    plt.bar(['MinGRU', 'Mamba'], [results[0]['test_mse'], results[1]['test_mse']])
    plt.title('验证损失对比')
    plt.xlabel('Model')
    plt.ylabel('MSE Loss')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('mamba_vs_mingru.png')
    print("\n可视化结果已保存到 mamba_vs_mingru.png")
    
    print("\nBenchmarking completed!")

if __name__ == "__main__":
    main()
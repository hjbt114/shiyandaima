import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import os

class DataLoader:
    def __init__(self, data_dir='./data'):
        self.data_dir = data_dir
        # 确保数据目录存在
        os.makedirs(self.data_dir, exist_ok=True)
    
    def load_yahoo_stock(self, ticker='AAPL', start_date='2010-01-01', end_date='2023-12-31'):
        """下载并预处理股票数据"""
        # 1. 下载数据
        try:
            df = yf.download(ticker, start=start_date, end=end_date)
            
            # 检查数据是否为空
            if df.empty:
                print(f"Warning: No data found for {ticker}. Using simulated data instead.")
                # 使用模拟数据
                return self._generate_simulated_data()
            
            # 2. 只保留收盘价
            data = df['Close'].values.reshape(-1, 1)
            
            # 3. 数据归一化
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)
            
            # 4. 保存数据
            data_path = os.path.join(self.data_dir, f'{ticker}_stock_data.csv')
            df.to_csv(data_path)
            
            return {
                'data': scaled_data,
                'scaler': scaler,
                'original_data': data
            }
        except Exception as e:
            print(f"Error downloading data for {ticker}: {e}. Using simulated data instead.")
            # 使用模拟数据
            return self._generate_simulated_data()
    
    def _generate_simulated_data(self):
        """生成模拟股票数据"""
        # 生成1000个模拟数据点
        np.random.seed(42)
        time = np.arange(0, 100, 0.1)
        price = 100 + np.cumsum(np.random.normal(0, 1, len(time)))
        data = price.reshape(-1, 1)
        
        # 数据归一化
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        return {
            'data': scaled_data,
            'scaler': scaler,
            'original_data': data
        }
    
    def create_stock_batches(self, data, seq_len, batch_size):
        """创建股票数据批次
        参数：
        data: 归一化后的股票数据 (n_samples, 1)
        seq_len: 序列长度（使用前 seq_len 个值预测下一个值）
        batch_size: 批次大小
        
        返回：
        batches: 批次列表，每个批次包含(x, y)
        x: (seq_len, input_size, batch_size)
        y: (1, batch_size)
        """
        total_len = len(data)
        x = []
        y = []
        
        # 创建序列数据
        for i in range(total_len - seq_len):
            x.append(data[i:i+seq_len])  # 前 seq_len 个数据
            y.append(data[i+seq_len])  # 下一个数据
        
        x = np.array(x)
        y = np.array(y)
        
        # 创建批次
        n_batches = len(x) // batch_size
        x = x[:n_batches * batch_size]
        y = y[:n_batches * batch_size]
        
        # 重塑为 (batch_size, n_batches, seq_len, 1)
        x = x.reshape(batch_size, n_batches, seq_len, 1).transpose(1, 2, 3, 0)
        y = y.reshape(batch_size, n_batches, 1).transpose(1, 2, 0)
        
        batches = []
        for i in range(n_batches):
            batches.append((x[i], y[i]))
        
        return batches
    
    def split_and_create_batches(self, data, seq_len, batch_size, test_ratio=0.2):
        """分割数据并创建批次
        参数：
        data: 归一化后的股票数据 (n_samples, 1)
        seq_len: 序列长度（使用前 seq_len 个值预测下一个值）
        batch_size: 批次大小
        test_ratio: 测试数据比例
        
        返回：
        train_data: 训练数据 (n_train_sequences, seq_len, input_size)
        train_labels: 训练标签 (n_train_sequences, 1)
        test_data: 测试数据 (n_test_sequences, seq_len, input_size)
        test_labels: 测试标签 (n_test_sequences, 1)
        """
        total_len = len(data)
        test_size = int(total_len * test_ratio)
        train_size = total_len - test_size
        
        # 分割训练和测试数据
        train_data = data[:train_size]
        test_data = data[train_size:]
        
        # 创建训练序列
        def create_sequences(data, seq_len):
            X, y = [], []
            for i in range(len(data) - seq_len):
                X.append(data[i:i+seq_len])
                y.append(data[i+seq_len])
            return np.array(X), np.array(y)
        
        train_X, train_y = create_sequences(train_data, seq_len)
        test_X, test_y = create_sequences(test_data, seq_len)
        
        # 调整形状以匹配模型输入
        train_X = train_X.reshape(-1, seq_len, 1)
        train_y = train_y.reshape(-1, 1)
        test_X = test_X.reshape(-1, seq_len, 1)
        test_y = test_y.reshape(-1, 1)
        
        return train_X, train_y, test_X, test_y
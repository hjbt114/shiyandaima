from utils.data_loader import DataLoader

# 创建数据加载器实例
loader = DataLoader()

# 下载AAPL股票数据
print("Downloading AAPL stock data...")
data = loader.load_yahoo_stock(ticker='AAPL')

# 打印数据形状和前5个数据点
print(f"Data shape: {data['data'].shape}")
print(f"First 5 data points:")
print(data['data'][:5])

print("Data loading test completed!")
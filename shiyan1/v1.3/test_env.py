import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os

print("=== 环境测试 ===")
print(f"NumPy: {np.__version__}")
print(f"Pandas: {pd.__version__}")
print("Scikit-learn: 可用")
print("Matplotlib: 可用")
print("=== 环境测试完成 ===")

# 测试基本功能
X = np.random.rand(100, 13)
y = np.random.rand(100)

print(f"\n=== 基本功能测试 ===")
print(f"随机数据形状: X={X.shape}, y={y.shape}")

# 测试训练测试分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"训练测试分割: X_train={X_train.shape}, X_test={X_test.shape}")

# 测试标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"标准化后: X_train_scaled={X_train_scaled.shape}, X_test_scaled={X_test_scaled.shape}")

# 测试可视化
plt.figure()
plt.plot([1, 2, 3, 4, 5], [10, 20, 15, 25, 30])
os.makedirs('results', exist_ok=True)
plt.savefig('results/test_plot.png')
print(f"可视化测试: 保存到 results/test_plot.png")

print("=== 基本功能测试完成 ===")

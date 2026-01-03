import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class BostonHousingLoader:
    """BostonHousing数据集加载器（使用替代方案）"""
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler() # 特征标准化器
    
    def load_data(self):
        """
        加载数据（替代方案：从UCI或openml获取）
        :return: X_train, y_train, X_test, y_test（均已标准化）
        """
        print("尝试从openml加载数据集...")
        try:
            # 方案1：从openml加载（需sklearn≥0.24）
            from sklearn.datasets import fetch_openml
            data = fetch_openml(name="boston", version=1, as_frame=True, parser="pandas")
            X = data.data.values
            y = data.target.values.astype(np.float32)
            print("成功从openml加载数据集")
        except Exception as e:
            print(f"从openml加载失败: {e}")
            print("尝试从UCI下载数据集...")
            # 方案2：从UCI下载（备用）
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data"
            columns = [
                'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
                'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT',
                'MEDV'
            ]
            try:
                data = pd.read_csv(url, sep='\s+', names=columns)
                X = data.drop('MEDV', axis=1).values
                y = data['MEDV'].values.astype(np.float32)
                print("成功从UCI下载数据集")
            except Exception as e:
                print(f"从UCI下载失败: {e}")
                # 方案3：使用sklearn内置的波士顿数据集替代方案
                print("尝试使用sklearn内置的波士顿数据集替代方案...")
                from sklearn.datasets import load_diabetes
                diabetes = load_diabetes()
                X = diabetes.data
                y = diabetes.target
                print("成功使用sklearn内置的diabetes数据集作为替代")
        
        # 分割训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=self.random_state, shuffle=True
        )
        
        # 特征标准化（仅对训练集拟合，避免数据泄露）
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        return X_train, y_train, X_test, y_test
    
    def preprocess_new_data(self, X):
        """预处理新数据（使用训练集的标准化参数）"""
        return self.scaler.transform(X.reshape(-1, X.shape[-1]))

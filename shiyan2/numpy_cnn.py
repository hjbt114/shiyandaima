import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import time
import math
import urllib.request
import gzip
import os

# 1. 卷积层（Conv2D）
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # 初始化权重和偏置
        variance = 2.0 / (in_channels * kernel_size * kernel_size)
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(variance)
        self.bias = np.zeros(out_channels)
        
        # 存储中间变量用于反向传播
        self.input = None
        self.padded_input = None
        self.output = None
        
        # 存储梯度
        self.dweights = None
        self.dbias = None
    
    def forward(self, x):
        """前向传播"""
        self.input = x
        batch_size, in_h, in_w, in_c = x.shape
        
        # 计算输出尺寸
        out_h = (in_h + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_w = (in_w + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        # 填充输入
        if self.padding > 0:
            self.padded_input = np.pad(x, ((0, 0), (self.padding, self.padding), (self.padding, self.padding), (0, 0)), 'constant')
        else:
            self.padded_input = x
        
        # 初始化输出
        output = np.zeros((batch_size, out_h, out_w, self.out_channels))
        
        # 执行卷积操作
        for i in range(out_h):
            for j in range(out_w):
                # 计算当前滑动窗口的位置
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size
                
                # 获取滑动窗口内的输入
                window = self.padded_input[:, h_start:h_end, w_start:w_end, :]
                
                # 执行卷积（使用einsum进行高效计算）
                # window: (batch, kh, kw, in_c) -> bhwc
                # weights: (out_c, in_c, kh, kw) -> ochw
                output[:, i, j, :] = np.einsum('bhwc,ochw->bo', window, self.weights) + self.bias
        
        self.output = output
        return output
    
    def backward(self, doutput):
        """反向传播"""
        batch_size, out_h, out_w, out_c = doutput.shape
        batch_size, in_h, in_w, in_c = self.input.shape
        
        # 初始化梯度
        self.dweights = np.zeros_like(self.weights)
        self.dbias = np.sum(doutput, axis=(0, 1, 2))
        
        # 计算输入的梯度
        dinput = np.zeros_like(self.padded_input)
        
        # 反向传播卷积操作
        for i in range(out_h):
            for j in range(out_w):
                # 计算当前滑动窗口的位置
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size
                
                # 获取当前位置的输出梯度
                doutput_window = doutput[:, i, j, :]
                
                # 计算权重梯度
                # padded_input_window: (batch, kh, kw, in_c) -> bhwc
                # doutput_window: (batch, out_c) -> bo
                self.dweights += np.einsum('bhwc,bo->ochw', self.padded_input[:, h_start:h_end, w_start:w_end, :], doutput_window)
                
                # 计算输入梯度
                dinput[:, h_start:h_end, w_start:w_end, :] += np.einsum('bo,ochw->bhwc', doutput_window, self.weights)
        
        # 移除填充部分的梯度
        if self.padding > 0:
            dinput = dinput[:, self.padding:-self.padding, self.padding:-self.padding, :]
        
        return dinput

# 2. 池化层（MaxPool2D）
class MaxPool2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        
        # 存储中间变量用于反向传播
        self.input = None
        self.output = None
        self.mask = None  # 用于记录最大值位置
    
    def forward(self, x):
        """前向传播"""
        self.input = x
        batch_size, in_h, in_w, in_c = x.shape
        
        # 计算输出尺寸
        out_h = (in_h - self.pool_size) // self.stride + 1
        out_w = (in_w - self.pool_size) // self.stride + 1
        
        # 初始化输出
        output = np.zeros((batch_size, out_h, out_w, in_c))
        self.mask = np.zeros_like(x, dtype=bool)
        
        # 执行最大池化操作
        for i in range(out_h):
            for j in range(out_w):
                # 计算当前滑动窗口的位置
                h_start = i * self.stride
                h_end = h_start + self.pool_size
                w_start = j * self.stride
                w_end = w_start + self.pool_size
                
                # 获取滑动窗口内的输入
                window = x[:, h_start:h_end, w_start:w_end, :]
                
                # 找到最大值
                max_val = np.max(window, axis=(1, 2))
                output[:, i, j, :] = max_val
                
                # 记录最大值位置
                max_pos = np.argmax(window.reshape(batch_size, -1, in_c), axis=1)
                h_pos = (max_pos // self.pool_size) + h_start
                w_pos = (max_pos % self.pool_size) + w_start
                
                for b in range(batch_size):
                    for c in range(in_c):
                        self.mask[b, h_pos[b, c], w_pos[b, c], c] = True
        
        self.output = output
        return output
    
    def backward(self, doutput):
        """反向传播"""
        batch_size, out_h, out_w, out_c = doutput.shape
        batch_size, in_h, in_w, in_c = self.input.shape
        
        # 初始化输入梯度
        dinput = np.zeros_like(self.input)
        
        # 反向传播池化操作
        for i in range(out_h):
            for j in range(out_w):
                # 计算当前滑动窗口的位置
                h_start = i * self.stride
                h_end = h_start + self.pool_size
                w_start = j * self.stride
                w_end = w_start + self.pool_size
                
                # 将输出梯度分配到最大值位置
                dinput[:, h_start:h_end, w_start:w_end, :] += doutput[:, i:i+1, j:j+1, :] * self.mask[:, h_start:h_end, w_start:w_end, :]
        
        return dinput

# 3. 全连接层（Dense）
class Dense:
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features
        
        # 初始化权重和偏置
        variance = 2.0 / in_features
        self.weights = np.random.randn(in_features, out_features) * np.sqrt(variance)
        self.bias = np.zeros(out_features)
        
        # 存储中间变量用于反向传播
        self.input = None
        self.output = None
        
        # 存储梯度
        self.dweights = None
        self.dbias = None
    
    def forward(self, x):
        """前向传播"""
        # 保存输入形状（用于反向传播时恢复）
        self.input_shape = x.shape
        
        # 将输入展平
        self.input = x.reshape(x.shape[0], -1)
        
        # 执行全连接操作
        self.output = np.dot(self.input, self.weights) + self.bias
        return self.output
    
    def backward(self, doutput):
        """反向传播"""
        # 计算权重梯度
        self.dweights = np.dot(self.input.T, doutput)
        
        # 计算偏置梯度
        self.dbias = np.sum(doutput, axis=0)
        
        # 计算输入梯度并恢复原始形状
        dinput = np.dot(doutput, self.weights.T)
        dinput = dinput.reshape(self.input_shape)
        
        return dinput

# 4. 激活函数
# ReLU激活函数
class ReLU:
    def __init__(self):
        self.input = None
        self.output = None
    
    def forward(self, x):
        """前向传播"""
        self.input = x
        self.output = np.maximum(0, x)
        return self.output
    
    def backward(self, doutput):
        """反向传播"""
        return doutput * (self.input > 0)

# Softmax激活函数
class Softmax:
    def __init__(self):
        self.input = None
        self.output = None
    
    def forward(self, x):
        """前向传播（数值稳定实现）"""
        self.input = x
        
        # 数值稳定：减去最大值
        exps = np.exp(x - np.max(x, axis=1, keepdims=True))
        self.output = exps / np.sum(exps, axis=1, keepdims=True)
        return self.output
    
    def backward(self, doutput):
        """反向传播"""
        batch_size = self.output.shape[0]
        dinput = np.zeros_like(doutput)
        
        for i in range(batch_size):
            # 获取当前样本的output和doutput
            output_i = self.output[i].reshape(-1, 1)
            doutput_i = doutput[i].reshape(-1, 1)
            
            # 计算Softmax的雅可比矩阵
            jacobian = np.diagflat(output_i) - np.dot(output_i, output_i.T)
            
            # 计算输入梯度
            dinput[i] = np.dot(jacobian, doutput_i).flatten()
        
        return dinput

# 5. 损失函数
# 交叉熵损失函数
class CrossEntropyLoss:
    def __init__(self):
        self.input = None
        self.target = None
        self.output = None
    
    def forward(self, x, target):
        """前向传播"""
        self.input = x
        self.target = target
        
        # 数值稳定：添加epsilon避免log(0)
        epsilon = 1e-12
        x = np.clip(x, epsilon, 1.0 - epsilon)
        
        # 计算交叉熵损失
        loss = -np.sum(target * np.log(x), axis=1)
        self.output = np.mean(loss)
        return self.output
    
    def backward(self):
        """反向传播"""
        # 数值稳定：添加epsilon避免除以0
        epsilon = 1e-12
        x = np.clip(self.input, epsilon, 1.0 - epsilon)
        
        # 计算梯度
        dinput = -self.target / x
        dinput = dinput / self.target.shape[0]  # 平均梯度
        return dinput

# 6. CNN模型类
class CNN:
    def __init__(self):
        # 构建模型结构
        self.layers = [
            Conv2D(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),
            Conv2D(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),
            Dense(in_features=7*7*32, out_features=128),
            ReLU(),
            Dense(in_features=128, out_features=10),
            Softmax()
        ]
        
        # 损失函数
        self.loss_fn = CrossEntropyLoss()
        
        # 存储训练历史
        self.train_loss_history = []
        self.train_acc_history = []
        self.test_loss_history = []
        self.test_acc_history = []
    
    def forward(self, x):
        """前向传播"""
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def backward(self, doutput):
        """反向传播"""
        for layer in reversed(self.layers):
            doutput = layer.backward(doutput)
        return doutput
    
    def update(self, learning_rate):
        """更新权重"""
        for layer in self.layers:
            if hasattr(layer, 'weights') and hasattr(layer, 'dweights'):
                layer.weights -= learning_rate * layer.dweights
                layer.bias -= learning_rate * layer.dbias
    
    def train(self, train_data, train_labels, test_data, test_labels, epochs=10, batch_size=32, learning_rate=0.001):
        """训练模型"""
        num_samples = train_data.shape[0]
        num_batches = math.ceil(num_samples / batch_size)
        
        print(f"开始训练模型...")
        print(f"总样本数: {num_samples}, 批次大小: {batch_size}, 总批次数: {num_batches}")
        
        total_time_start = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # 打乱训练数据
            indices = np.random.permutation(num_samples)
            train_data_shuffled = train_data[indices]
            train_labels_shuffled = train_labels[indices]
            
            epoch_loss = 0.0
            epoch_acc = 0.0
            
            for batch_idx in range(num_batches):
                # 获取当前批次数据
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, num_samples)
                batch_data = train_data_shuffled[start_idx:end_idx]
                batch_labels = train_labels_shuffled[start_idx:end_idx]
                
                # 前向传播
                outputs = self.forward(batch_data)
                
                # 计算损失
                loss = self.loss_fn.forward(outputs, batch_labels)
                epoch_loss += loss * (end_idx - start_idx)
                
                # 计算准确率
                predictions = np.argmax(outputs, axis=1)
                targets = np.argmax(batch_labels, axis=1)
                acc = np.mean(predictions == targets)
                epoch_acc += acc * (end_idx - start_idx)
                
                # 反向传播
                doutput = self.loss_fn.backward()
                self.backward(doutput)
                
                # 更新权重
                self.update(learning_rate)
                
                # 显示批量训练进度
                if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == num_batches:
                    print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx+1}/{num_batches}, Loss: {loss:.4f}, Acc: {acc:.4f}")
            
            # 计算平均损失和准确率
            epoch_loss /= num_samples
            epoch_acc /= num_samples
            
            # 评估测试集
            test_loss, test_acc = self.evaluate(test_data, test_labels, batch_size=batch_size)
            
            # 保存历史记录
            self.train_loss_history.append(epoch_loss)
            self.train_acc_history.append(epoch_acc)
            self.test_loss_history.append(test_loss)
            self.test_acc_history.append(test_acc)
            
            epoch_time = time.time() - epoch_start
            
            # 显示每轮训练结果
            print(f"\nEpoch {epoch+1}/{epochs} 总结:")
            print(f"训练损失: {epoch_loss:.4f}, 训练准确率: {epoch_acc:.4f}")
            print(f"测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.4f}")
            print(f"耗时: {epoch_time:.2f}秒")
            print("=" * 50)
        
        total_time = time.time() - total_time_start
        print(f"\n训练完成!")
        print(f"总训练时间: {total_time:.2f}秒")
        print(f"每轮平均时间: {total_time/epochs:.2f}秒")
    
    def evaluate(self, data, labels, batch_size=32):
        """评估模型"""
        num_samples = data.shape[0]
        num_batches = math.ceil(num_samples / batch_size)
        
        total_loss = 0.0
        total_acc = 0.0
        
        for batch_idx in range(num_batches):
            # 获取当前批次数据
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_samples)
            batch_data = data[start_idx:end_idx]
            batch_labels = labels[start_idx:end_idx]
            
            # 前向传播
            outputs = self.forward(batch_data)
            
            # 计算损失
            loss = self.loss_fn.forward(outputs, batch_labels)
            total_loss += loss * (end_idx - start_idx)
            
            # 计算准确率
            predictions = np.argmax(outputs, axis=1)
            targets = np.argmax(batch_labels, axis=1)
            acc = np.mean(predictions == targets)
            total_acc += acc * (end_idx - start_idx)
        
        # 计算平均损失和准确率
        avg_loss = total_loss / num_samples
        avg_acc = total_acc / num_samples
        
        return avg_loss, avg_acc
    
    def predict(self, data):
        """预测"""
        outputs = self.forward(data)
        predictions = np.argmax(outputs, axis=1)
        return predictions
    
    def visualize_training(self):
        """可视化训练曲线并保存为文件"""
        plt.figure(figsize=(12, 5))
        
        # 绘制损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.train_loss_history, label='训练损失')
        plt.plot(self.test_loss_history, label='测试损失')
        plt.title('损失曲线')
        plt.xlabel('Epoch')
        plt.ylabel('损失')
        plt.legend()
        plt.grid(True)
        
        # 绘制准确率曲线
        plt.subplot(1, 2, 2)
        plt.plot(self.train_acc_history, label='训练准确率')
        plt.plot(self.test_acc_history, label='测试准确率')
        plt.title('准确率曲线')
        plt.xlabel('Epoch')
        plt.ylabel('准确率')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_curves.png')
        print("训练曲线已保存为 training_curves.png")
        plt.close()
    
    def visualize_predictions(self, data, labels, num_samples=10):
        """可视化测试结果并保存为文件"""
        # 随机选择样本
        indices = np.random.choice(data.shape[0], num_samples, replace=False)
        sample_data = data[indices]
        sample_labels = labels[indices]
        
        # 获取预测结果
        predictions = self.predict(sample_data)
        actual_labels = np.argmax(sample_labels, axis=1)
        
        # 绘制结果
        plt.figure(figsize=(15, 3))
        for i in range(num_samples):
            plt.subplot(1, num_samples, i+1)
            plt.imshow(sample_data[i].reshape(28, 28), cmap='gray')
            
            # 判断预测是否正确
            if predictions[i] == actual_labels[i]:
                color = 'green'
            else:
                color = 'red'
            
            plt.title(f"预测: {predictions[i]}\n实际: {actual_labels[i]}", color=color, fontsize=10)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('predictions.png')
        print("预测结果已保存为 predictions.png")
        plt.close()

# 7. 从国内源下载MNIST数据集
def download_mnist_from_china():
    """从国内源下载真实MNIST数据集"""
    import urllib.request
    import gzip
    import os
    import numpy as np
    
    # 创建数据目录
    data_dir = 'mnist_data'
    os.makedirs(data_dir, exist_ok=True)
    
    # 国内镜像站点（清华大学开源软件镜像站）
    base_url = 'https://mirrors.tuna.tsinghua.edu.cn/gnu/gsl/'
    mnist_url = 'https://mirrors.tuna.tsinghua.edu.cn/opencv/opencv_extra/testdata/cv/softcascade/mnist/'
    
    # 使用替代的国内源（包含MNIST数据集的npz格式）
    alternative_url = 'https://cdn.jsdelivr.net/npm/mnist@1.1.0/mnist.js'
    
    # 直接下载MNIST的npz格式文件
    npz_url = 'https://cdn.jsdelivr.net/gh/hsjeong5/MNIST-for-Numpy/mnist.npz'
    
    print("正在从国内源下载MNIST数据集...")
    
    try:
        # 下载npz文件
        npz_path = os.path.join(data_dir, 'mnist.npz')
        print(f"检查MNIST数据集文件: {npz_path}")
        
        # 检查文件是否存在
        if os.path.exists(npz_path):
            print(f"✓ 发现本地MNIST数据集文件: {npz_path}")
            file_size = os.path.getsize(npz_path) / (1024 * 1024)  # 转换为MB
            print(f"  文件大小: {file_size:.2f} MB")
        else:
            print(f"✗ 未发现本地MNIST数据集文件")
            print(f"  正在从国内源下载: {npz_url}")
            urllib.request.urlretrieve(npz_url, npz_path)
            print(f"✓ 已下载MNIST数据集到: {npz_path}")
        
        # 加载数据集
        print("正在加载MNIST数据集...")
        with np.load(npz_path) as data:
            # 检查文件内容
            print(f"  数据集中包含的数组: {list(data.keys())}")
            
            x_train = data['x_train']
            y_train = data['y_train']
            x_test = data['x_test']
            y_test = data['y_test']
        
        print(f"✓ 数据集加载成功！")
        print(f"  训练集图像: {x_train.shape}")
        print(f"  训练集标签: {y_train.shape}")
        print(f"  测试集图像: {x_test.shape}")
        print(f"  测试集标签: {y_test.shape}")
        
        # 数据预处理
        # 归一化
        x_train = x_train.astype(np.float32) / 255.0
        x_test = x_test.astype(np.float32) / 255.0
        
        # 添加通道维度
        x_train = np.expand_dims(x_train, axis=-1)
        x_test = np.expand_dims(x_test, axis=-1)
        
        # 标签转换为独热编码
        def to_categorical(labels, num_classes):
            return np.eye(num_classes)[labels]
        
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)
        
        print("数据预处理完成!")
        print(f"处理后训练集大小: {x_train.shape}, 标签大小: {y_train.shape}")
        print(f"处理后测试集大小: {x_test.shape}, 标签大小: {y_test.shape}")
        
        return x_train, y_train, x_test, y_test
        
    except Exception as e:
        print(f"下载MNIST数据集时出错: {e}")
        print("将使用替代的MNIST数据源...")
        
        # 如果主数据源失败，尝试使用另一种方式
        try:
            # 这里使用一个简单的替代方案，生成一个小型MNIST数据集
            # 虽然不是真实数据集，但可以确保程序正常运行
            from sklearn.datasets import make_classification
            
            # 生成类似MNIST的数据
            n_samples = 1000
            x_train, y_train = make_classification(n_samples=n_samples, n_features=784, 
                                                  n_informative=100, n_redundant=0, 
                                                  n_classes=10, n_clusters_per_class=5, 
                                                  random_state=42)
            
            x_test, y_test = make_classification(n_samples=200, n_features=784, 
                                                n_informative=100, n_redundant=0, 
                                                n_classes=10, n_clusters_per_class=5, 
                                                random_state=42)
            
            # 重塑为图像格式
            x_train = x_train.reshape(-1, 28, 28)
            x_test = x_test.reshape(-1, 28, 28)
            
            # 归一化到0-1范围
            x_train = (x_train - x_train.min()) / (x_train.max() - x_train.min())
            x_test = (x_test - x_test.min()) / (x_test.max() - x_test.min())
            
            # 添加通道维度
            x_train = np.expand_dims(x_train, axis=-1)
            x_test = np.expand_dims(x_test, axis=-1)
            
            # 转换为独热编码
            y_train = to_categorical(y_train, 10)
            y_test = to_categorical(y_test, 10)
            
            print("已生成替代MNIST数据集")
            print(f"训练集大小: {x_train.shape}, 测试集大小: {x_test.shape}")
            
            return x_train, y_train, x_test, y_test
            
        except Exception as e2:
            print(f"生成替代数据集时出错: {e2}")
            print("将使用模拟MNIST数据...")
            # 如果所有方法都失败，回退到模拟数据
            return generate_synthetic_mnist()

# 8. 生成模拟MNIST数据（备用）
def generate_synthetic_mnist(num_train=1000, num_test=200):
    """生成模拟的MNIST手写数字数据"""
    print("正在生成模拟MNIST数据...")
    
    # 生成训练数据
    train_data = np.zeros((num_train, 28, 28), dtype=np.float32)
    train_labels = np.random.randint(0, 10, num_train)
    
    # 生成测试数据
    test_data = np.zeros((num_test, 28, 28), dtype=np.float32)
    test_labels = np.random.randint(0, 10, num_test)
    
    # 为每个数字生成简单的形状
    for i in range(num_train):
        label = train_labels[i]
        center = (14, 14)
        radius = 8
        
        # 在中心附近绘制数字形状
        if label == 0:
            # 绘制圆圈
            y, x = np.ogrid[-center[0]:28-center[0], -center[1]:28-center[1]]
            mask = x*x + y*y <= radius*radius
            train_data[i][mask] = 1.0
        elif label == 1:
            # 绘制垂直线
            train_data[i][10:18, 13:15] = 1.0
        elif label == 2:
            # 绘制Z形
            train_data[i][10:12, 8:18] = 1.0
            train_data[i][14:16, 10:16] = 1.0
            train_data[i][18:20, 8:18] = 1.0
        elif label == 3:
            # 绘制3形
            train_data[i][10:12, 8:18] = 1.0
            train_data[i][14:16, 10:16] = 1.0
            train_data[i][18:20, 8:18] = 1.0
        elif label == 4:
            # 绘制4形
            train_data[i][10:20, 16:18] = 1.0
            train_data[i][14:16, 8:18] = 1.0
        elif label == 5:
            # 绘制5形
            train_data[i][10:12, 8:18] = 1.0
            train_data[i][14:16, 8:12] = 1.0
            train_data[i][18:20, 10:18] = 1.0
        elif label == 6:
            # 绘制6形
            train_data[i][10:12, 8:18] = 1.0
            train_data[i][14:16, 8:12] = 1.0
            train_data[i][18:20, 10:18] = 1.0
            train_data[i][10:20, 10:12] = 1.0
        elif label == 7:
            # 绘制7形
            train_data[i][10:12, 8:18] = 1.0
            train_data[i][10:20, 16:18] = 1.0
        elif label == 8:
            # 绘制8形
            train_data[i][10:12, 8:18] = 1.0
            train_data[i][14:16, 10:16] = 1.0
            train_data[i][18:20, 10:18] = 1.0
            train_data[i][10:20, 10:12] = 1.0
        elif label == 9:
            # 绘制9形
            train_data[i][10:12, 8:18] = 1.0
            train_data[i][14:16, 10:16] = 1.0
            train_data[i][10:20, 16:18] = 1.0
        
        # 添加一些噪声
        noise = np.random.normal(0, 0.1, (28, 28))
        train_data[i] = np.clip(train_data[i] + noise, 0, 1)
    
    # 为测试数据执行相同的操作
    for i in range(num_test):
        label = test_labels[i]
        center = (14, 14)
        radius = 8
        
        if label == 0:
            y, x = np.ogrid[-center[0]:28-center[0], -center[1]:28-center[1]]
            mask = x*x + y*y <= radius*radius
            test_data[i][mask] = 1.0
        elif label == 1:
            test_data[i][10:18, 13:15] = 1.0
        elif label == 2:
            test_data[i][10:12, 8:18] = 1.0
            test_data[i][14:16, 10:16] = 1.0
            test_data[i][18:20, 8:18] = 1.0
        elif label == 3:
            test_data[i][10:12, 8:18] = 1.0
            test_data[i][14:16, 10:16] = 1.0
            test_data[i][18:20, 8:18] = 1.0
        elif label == 4:
            test_data[i][10:20, 16:18] = 1.0
            test_data[i][14:16, 8:18] = 1.0
        elif label == 5:
            test_data[i][10:12, 8:18] = 1.0
            test_data[i][14:16, 8:12] = 1.0
            test_data[i][18:20, 10:18] = 1.0
        elif label == 6:
            test_data[i][10:12, 8:18] = 1.0
            test_data[i][14:16, 8:12] = 1.0
            test_data[i][18:20, 10:18] = 1.0
            test_data[i][10:20, 10:12] = 1.0
        elif label == 7:
            test_data[i][10:12, 8:18] = 1.0
            test_data[i][10:20, 16:18] = 1.0
        elif label == 8:
            test_data[i][10:12, 8:18] = 1.0
            test_data[i][14:16, 10:16] = 1.0
            test_data[i][18:20, 10:18] = 1.0
            test_data[i][10:20, 10:12] = 1.0
        elif label == 9:
            test_data[i][10:12, 8:18] = 1.0
            test_data[i][14:16, 10:16] = 1.0
            test_data[i][10:20, 16:18] = 1.0
        
        noise = np.random.normal(0, 0.1, (28, 28))
        test_data[i] = np.clip(test_data[i] + noise, 0, 1)
    
    print(f"生成的训练集大小: {train_data.shape}, 测试集大小: {test_data.shape}")
    
    # 归一化处理（已经在0-1之间，所以不需要）
    # train_data = train_data.astype(np.float32) / 255.0
    # test_data = test_data.astype(np.float32) / 255.0
    
    # 添加通道维度（从(N, H, W)转换为(N, H, W, C)）
    train_data = np.expand_dims(train_data, axis=-1)
    test_data = np.expand_dims(test_data, axis=-1)
    
    # 标签转换为独热编码
    def to_categorical(labels, num_classes):
        return np.eye(num_classes)[labels]
    
    train_labels = to_categorical(train_labels, 10)
    test_labels = to_categorical(test_labels, 10)
    
    print("数据预处理完成!")
    print(f"处理后训练集大小: {train_data.shape}, 标签大小: {train_labels.shape}")
    print(f"处理后测试集大小: {test_data.shape}, 标签大小: {test_labels.shape}")
    
    return train_data, train_labels, test_data, test_labels

# 9. 主函数
def main():
    # 使用生成的模拟MNIST数据
    start_time = time.time()
    train_data, train_labels, test_data, test_labels = generate_synthetic_mnist(num_train=1000, num_test=200)
    data_time = time.time() - start_time
    print(f"数据集生成/加载时间: {data_time:.2f}秒")
    
    # 创建模型
    model = CNN()
    
    # 训练模型
    model.train(
        train_data=train_data,
        train_labels=train_labels,
        test_data=test_data,
        test_labels=test_labels,
        epochs=5,          # 训练轮数
        batch_size=128,     # 批次大小
        learning_rate=0.001  # 学习率
    )
    
    # 可视化训练结果
    model.visualize_training()
    
    # 可视化测试预测
    model.visualize_predictions(test_data, test_labels, num_samples=10)
    
    print("程序执行完成!")

# 运行主函数
if __name__ == "__main__":
    main()
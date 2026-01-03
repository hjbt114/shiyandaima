import numpy as np

class Layer:
    """层基类：所有层需实现forward/backward方法"""
    def forward(self, x):
        raise NotImplementedError("子类必须实现forward方法")
    
    def backward(self, grad_output):
        raise NotImplementedError("子类必须实现backward方法")
    
    def update_params(self, learning_rate):
        """无参数层（如激活函数）无需实现"""
        pass

class Dense(Layer):
    """全连接层：y=W@x+b"""
    def __init__(self, input_dim, output_dim, weight_initializer='he'):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weight_initializer = weight_initializer
        
        # 权重初始化（关键：影响模型收敛速度）
        if weight_initializer == 'he':
            # He初始化（适合ReLU激活）：W ~ N(0, 2/input_dim)
            self.weights = np.random.randn(input_dim, output_dim) * np.sqrt(2 / input_dim)
        elif weight_initializer == 'xavier':
            # Xavier 初始化（适合Tanh/Sigmoid）：W ~ N(0, 1/(input_dim+output_dim))
            self.weights = np.random.randn(input_dim, output_dim) * np.sqrt(1 / (input_dim + output_dim))
        else:
            raise ValueError("仅支持he/xavier 初始化")
        
        # 偏置初始化（通常为0）
        self.biases = np.zeros((1, output_dim))
        
        # 反向传播需用到的中间变量
        self.input = None
        self.grad_weights = None  # 权重梯度
        self.grad_biases = None   # 偏置梯度
    
    def forward(self, x):
        """前向传播：x.shape=(batch_size, input_dim) → output.shape=(batch_size, output_dim)"""
        self.input = x  # 保存输入，用于反向传播
        return np.dot(x, self.weights) + self.biases
    
    def backward(self, grad_output, l2_lambda=0.001):
        """反向传播：计算梯度并返回输入的梯度
        添加L2正则化：梯度 += l2_lambda * weights
        """
        # grad_output.shape=(batch_size, output_dim)
        self.grad_weights = np.dot(self.input.T, grad_output) / self.input.shape[0] + l2_lambda * self.weights  # 平均梯度 + L2正则化
        self.grad_biases = np.mean(grad_output, axis=0, keepdims=True)  # 偏置梯度（按批次平均）
        grad_input = np.dot(grad_output, self.weights.T)  # 输入的梯度（传给前一层）
        return grad_input
    
    def update_params(self, learning_rate):
        """直接用学习率更新参数（适用于SGD）"""
        self.weights -= learning_rate * self.grad_weights
        self.biases -= learning_rate * self.grad_biases

class Dropout(Layer):
    """Dropout层：正则化技术，随机丢弃部分神经元
    训练时随机将一部分神经元的输出设为0，测试时保持不变
    """
    def __init__(self, rate=0.5):
        self.rate = rate  # 丢弃概率
        self.mask = None  # 掩码（训练时生成，测试时不用）
    
    def forward(self, x, training=True):
        """前向传播：训练时随机丢弃神经元，测试时保持不变
        缩放因子1/(1-rate)确保训练和测试时的期望输出一致
        """
        if not training:
            return x  # 测试时不丢弃，直接返回
        # 生成掩码（保留概率=1-rate）
        self.mask = np.random.binomial(1, 1 - self.rate, size=x.shape) / (1 - self.rate)
        return x * self.mask
    
    def backward(self, grad_output, l2_lambda=0.001):
        """反向传播：仅保留掩码为1的梯度"""
        return grad_output * self.mask

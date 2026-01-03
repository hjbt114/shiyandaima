import numpy as np

class Mamba:
    def __init__(self, input_size, hidden_size, output_size, state_size=64, kernel_size=4):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.state_size = state_size
        self.kernel_size = kernel_size
        
        # 初始化权重 - 使用更稳定的 Xavier 初始化
        self.W_in = np.random.randn(hidden_size, input_size) * np.sqrt(2.0 / input_size)
        
        # 状态空间参数
        self.A = np.ones((state_size, 1)) * -1.0  # 固定为负实数，确保状态衰减
        self.B = np.random.randn(hidden_size, state_size) * np.sqrt(2.0 / hidden_size)
        self.C = np.random.randn(hidden_size, state_size) * np.sqrt(2.0 / state_size)
        self.D = np.random.randn(hidden_size, 1) * 0.1
        
        # 输出投影
        self.W_out = np.random.randn(output_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.b_out = np.zeros((output_size, 1))
        
        # 保存梯度
        self.reset_grads()
        
        # 保存历史梯度，用于调试
        self.grad_history = []
    
    def reset_grads(self):
        """重置梯度"""
        self.dW_in = np.zeros_like(self.W_in)
        self.dA = np.zeros_like(self.A)
        self.dB = np.zeros_like(self.B)
        self.dC = np.zeros_like(self.C)
        self.dD = np.zeros_like(self.D)
        self.dW_out = np.zeros_like(self.W_out)
        self.db_out = np.zeros_like(self.b_out)
    
    def silu(self, x):
        """SiLU 激活函数"""
        return x * 1 / (1 + np.exp(-x))
    
    def forward(self, x):
        """前向传播
        参数：
        x: 输入序列 (seq_len, input_size, batch_size)
        返回：
        output: 输出序列 (seq_len, output_size, batch_size)
        """
        seq_len, input_size, batch_size = x.shape
        
        # 1. 输入投影：将输入映射到隐藏空间
        x_proj = np.zeros((seq_len, self.hidden_size, batch_size))
        for t in range(seq_len):
            x_proj[t] = np.dot(self.W_in, x[t])
        
        # 2. 初始化状态
        s = np.zeros((self.state_size, batch_size))  # 状态空间初始化
        y = np.zeros((seq_len, self.hidden_size, batch_size))  # 隐藏层输出
        
        # 3. 保存中间结果，用于反向传播
        self.s_history = []
        self.gate_history = []
        self.x_proj = x_proj
        
        # 4. 序列处理：逐个时间步计算
        for t in range(seq_len):
            # 4.1 选通门：使用 SiLU 激活函数
            gate = self.silu(x_proj[t])
            
            # 4.2 状态更新：使用状态空间模型
            s = s * np.exp(self.A) + np.dot(self.B.T, gate)  # 状态衰减 + 新输入
            
            # 4.3 隐藏层输出：结合状态和输入
            y[t] = gate * (np.dot(self.C, s) + self.D * x_proj[t])
            
            # 4.4 保存中间结果
            self.s_history.append(s.copy())
            self.gate_history.append(gate.copy())
        
        # 5. 最终输出投影
        output = np.zeros((seq_len, self.output_size, batch_size))
        for t in range(seq_len):
            output[t] = np.dot(self.W_out, y[t]) + self.b_out
        
        # 6. 保存所有需要的中间结果
        self.y = y
        self.output = output
        self.x = x
        
        return output
    
    def backward(self, dy):
        """反向传播
        参数：
        dy: 输出梯度 (seq_len, output_size, batch_size)
        返回：
        dx: 输入梯度 (seq_len, input_size, batch_size)
        """
        seq_len, output_size, batch_size = dy.shape
        
        # 1. 输出层梯度
        dW_out = np.zeros_like(self.W_out)
        db_out = np.zeros_like(self.b_out)
        dy_hidden = np.zeros((seq_len, self.hidden_size, batch_size))
        
        for t in range(seq_len):
            dW_out += np.dot(dy[t], self.y[t].T)
            db_out += np.sum(dy[t], axis=1, keepdims=True)
            dy_hidden[t] = np.dot(self.W_out.T, dy[t])
        
        # 2. 初始化反向传播的状态
        ds_next = np.zeros((self.state_size, batch_size))
        dx_proj = np.zeros((seq_len, self.hidden_size, batch_size))
        
        # 3. 反向传播：从后向前计算
        for t in reversed(range(seq_len)):
            # 3.1 隐藏层输出梯度
            dy_h = dy_hidden[t]
            y = self.y[t]
            gate = self.gate_history[t]
            x_proj = self.x_proj[t]
            s_prev = self.s_history[t-1] if t > 0 else np.zeros((self.state_size, batch_size))
            s = self.s_history[t]
            
            # 3.2 分解梯度
            dgate = dy_h * (np.dot(self.C, s) + self.D * x_proj) + gate * self.D * dy_h
            dx_proj_t = gate * self.D * dy_h
            ds = gate * np.dot(self.C.T, dy_h)
            
            # 3.3 选通门梯度（SiLU导数）
            dgate *= self.silu(x_proj) * (1 + x_proj * (1 - self.silu(x_proj)))
            
            # 3.4 状态更新梯度
            ds_next = ds + ds_next * np.exp(self.A)
            dB = np.dot(gate, ds_next.T)
            dgate += np.dot(self.B, ds_next)
            
            # 3.5 输入投影梯度
            dx_proj[t] += dgate
            
            # 3.6 累积梯度
            self.dB += dB
            self.dC += np.dot(dy_h * gate, s.T)
            self.dD += np.sum(dy_h * gate * x_proj, axis=1, keepdims=True)
        
        # 4. 输入层梯度
        dx = np.zeros((seq_len, self.input_size, batch_size))
        for t in range(seq_len):
            self.dW_in += np.dot(dx_proj[t], self.x[t].T)
            dx[t] = np.dot(self.W_in.T, dx_proj[t])
        
        # 5. 保存梯度
        self.dW_out += dW_out
        self.db_out += db_out
        
        # 6. 保存历史梯度
        self.grad_history.append({
            'dW_in': self.dW_in.copy(),
            'dB': self.dB.copy(),
            'dC': self.dC.copy(),
            'dD': self.dD.copy(),
            'dW_out': self.dW_out.copy()
        })
        
        return dx
    
    def update(self, learning_rate):
        """更新权重"""
        self.W_in -= learning_rate * self.dW_in
        self.B -= learning_rate * self.dB
        self.C -= learning_rate * self.dC
        self.D -= learning_rate * self.dD
        self.W_out -= learning_rate * self.dW_out
        self.b_out -= learning_rate * self.db_out
        
        # 重置梯度
        self.reset_grads()
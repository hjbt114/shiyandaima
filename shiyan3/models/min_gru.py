import numpy as np

class MinGRU:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # 初始化权重
        self.W_z = np.random.randn(hidden_size, hidden_size + input_size) * 0.01  # 更新门权重
        self.W_r = np.random.randn(hidden_size, hidden_size + input_size) * 0.01  # 重置门权重
        self.W_h = np.random.randn(hidden_size, hidden_size + input_size) * 0.01  # 候选隐藏状态权重
        self.W_y = np.random.randn(output_size, hidden_size) * 0.01  # 输出权重
        
        # 初始化偏置
        self.b_z = np.zeros((hidden_size, 1))
        self.b_r = np.zeros((hidden_size, 1))
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))
        
        # 保存梯度
        self.reset_grads()
    
    def reset_grads(self):
        """重置梯度"""
        self.dW_z = np.zeros_like(self.W_z)
        self.dW_r = np.zeros_like(self.W_r)
        self.dW_h = np.zeros_like(self.W_h)
        self.dW_y = np.zeros_like(self.W_y)
        self.db_z = np.zeros_like(self.b_z)
        self.db_r = np.zeros_like(self.b_r)
        self.db_h = np.zeros_like(self.b_h)
        self.db_y = np.zeros_like(self.b_y)
    
    def sigmoid(self, x):
        """Sigmoid激活函数"""
        return 1 / (1 + np.exp(-x))
    
    def tanh(self, x):
        """Tanh激活函数"""
        return np.tanh(x)
    
    def forward(self, x, h_prev=None):
        """前向传播（单个时间步）
        参数：
        x: 当前时间步的输入 (input_size, batch_size)
        h_prev: 前一个时间步的隐藏状态 (hidden_size, batch_size)，可选
        
        返回：
        y: 当前时间步的输出 (output_size, batch_size)
        h: 当前时间步的隐藏状态 (hidden_size, batch_size)
        """
        input_size, batch_size = x.shape
        
        # 初始化隐藏状态
        if h_prev is None:
            h_prev = np.zeros((self.hidden_size, batch_size))
        
        # 保存当前时间步的输入和隐藏状态
        self.x = x
        self.h_prev = h_prev
        
        # 拼接隐藏状态和输入
        combined = np.concatenate([h_prev, x], axis=0)  # (hidden_size+input_size, batch_size)
        
        # 更新门：决定保留多少旧隐藏状态
        z = self.sigmoid(np.dot(self.W_z, combined) + self.b_z)  # (hidden_size, batch_size)
        
        # 重置门：决定如何结合新输入和旧隐藏状态
        r = self.sigmoid(np.dot(self.W_r, combined) + self.b_r)  # (hidden_size, batch_size)
        
        # 候选隐藏状态
        combined_r = np.concatenate([r * h_prev, x], axis=0)  # (hidden_size+input_size, batch_size)
        h_tilde = self.tanh(np.dot(self.W_h, combined_r) + self.b_h)  # (hidden_size, batch_size)
        
        # 新隐藏状态：结合旧隐藏状态和候选隐藏状态
        h = (1 - z) * h_prev + z * h_tilde  # (hidden_size, batch_size)
        
        # 输出
        y = np.dot(self.W_y, h) + self.b_y  # (output_size, batch_size)
        
        # 保存中间结果
        self.z = z
        self.r = r
        self.h_tilde = h_tilde
        self.h = h
        
        return y, h
    
    def backward(self, dy, dh_prev=None):
        """反向传播（单个时间步）
        参数：
        dy: 当前时间步的输出梯度 (output_size, batch_size)
        dh_prev: 下一个时间步的隐藏状态梯度 (hidden_size, batch_size)，可选
        
        返回：
        dx: 当前时间步的输入梯度 (input_size, batch_size)
        dh_prev: 前一个时间步的隐藏状态梯度 (hidden_size, batch_size)
        """
        # 初始化下一个时间步的隐藏状态梯度
        if dh_prev is None:
            dh_prev = np.zeros_like(self.h)
        
        # 输出层梯度
        self.dW_y += np.dot(dy, self.h.T)
        self.db_y += np.sum(dy, axis=1, keepdims=True)
        dh = np.dot(self.W_y.T, dy) + dh_prev  # 隐藏状态梯度
        
        # 隐藏层梯度分解
        # 重新计算当前时间步的中间变量
        combined = np.concatenate([self.h_prev, self.x], axis=0)  # (hidden_size+input_size, batch_size)
        z = self.z
        r = self.r
        combined_r = np.concatenate([r * self.h_prev, self.x], axis=0)  # 结合重置门的隐藏状态和输入
        h_tilde = self.h_tilde
        
        # 隐藏层梯度分解
        dh_tilde = dh * z  # 候选隐藏状态梯度
        dz = dh * (self.h_prev - h_tilde)  # 更新门梯度
        
        # 更新门梯度
        dz_sigmoid = z * (1 - z) * dz  # sigmoid 导数
        self.dW_z += np.dot(dz_sigmoid, combined.T)
        self.db_z += np.sum(dz_sigmoid, axis=1, keepdims=True)
        
        # 候选隐藏状态梯度
        dh_tilde_tanh = (1 - h_tilde**2) * dh_tilde  # tanh 导数
        self.dW_h += np.dot(dh_tilde_tanh, combined_r.T)
        self.db_h += np.sum(dh_tilde_tanh, axis=1, keepdims=True)
        
        # 重置门梯度
        dr_combined = np.dot(self.W_h.T, dh_tilde_tanh)
        dr = dr_combined[:self.hidden_size] * self.h_prev
        dr_sigmoid = r * (1 - r) * dr  # sigmoid 导数
        self.dW_r += np.dot(dr_sigmoid, combined.T)
        self.db_r += np.sum(dr_sigmoid, axis=1, keepdims=True)
        
        # 输入梯度和前一个隐藏状态梯度
        dx_combined = np.dot(self.W_z.T, dz_sigmoid) + np.dot(self.W_r.T, dr_sigmoid)
        dx = dx_combined[self.hidden_size:]  # 输入梯度
        dh_prev = dx_combined[:self.hidden_size] + dh * (1 - z)  # 前一个隐藏状态梯度
        
        return dx, dh_prev
    
    def sequence_forward(self, x_seq, h_prev=None):
        """处理整个序列的前向传播
        参数：
        x_seq: 输入序列 (seq_len, input_size, batch_size)
        h_prev: 初始隐藏状态 (hidden_size, batch_size)，可选
        
        返回：
        y_seq: 输出序列 (seq_len, output_size, batch_size)
        h_seq: 隐藏状态序列 (seq_len, hidden_size, batch_size)
        """
        seq_len, input_size, batch_size = x_seq.shape
        
        # 初始化隐藏状态
        if h_prev is None:
            h_prev = np.zeros((self.hidden_size, batch_size))
        
        # 保存中间结果
        self.x_seq = x_seq
        self.h_prev_initial = h_prev
        self.h_seq = []
        
        # 初始化输出
        y_seq = np.zeros((seq_len, self.output_size, batch_size))
        
        # 逐个时间步处理
        for t in range(seq_len):
            x = x_seq[t]  # (input_size, batch_size)
            y, h_prev = self.forward(x, h_prev)
            y_seq[t] = y
            self.h_seq.append(h_prev)
        
        # 转换为numpy数组
        h_seq = np.array(self.h_seq)
        
        return y_seq, h_seq
    
    def sequence_backward(self, dy_seq, dh_prev=None):
        """处理整个序列的反向传播
        参数：
        dy_seq: 输出序列的梯度 (seq_len, output_size, batch_size)
        dh_prev: 最终隐藏状态的梯度 (hidden_size, batch_size)，可选
        
        返回：
        dx_seq: 输入序列的梯度 (seq_len, input_size, batch_size)
        dh_prev_final: 初始隐藏状态的梯度 (hidden_size, batch_size)
        """
        seq_len, output_size, batch_size = dy_seq.shape
        
        # 初始化最终隐藏状态的梯度
        if dh_prev is None:
            dh_prev = np.zeros((self.hidden_size, batch_size))
        
        # 初始化输入序列的梯度
        dx_seq = np.zeros((seq_len, self.input_size, batch_size))
        
        # 反向遍历序列
        for t in reversed(range(seq_len)):
            dy = dy_seq[t]  # 当前时间步的输出梯度
            dx, dh_prev = self.backward(dy, dh_prev)
            dx_seq[t] = dx
        
        dh_prev_final = dh_prev
        
        return dx_seq, dh_prev_final
    
    def update(self, learning_rate):
        """更新权重"""
        self.W_z -= learning_rate * self.dW_z
        self.W_r -= learning_rate * self.dW_r
        self.W_h -= learning_rate * self.dW_h
        self.W_y -= learning_rate * self.dW_y
        self.b_z -= learning_rate * self.db_z
        self.b_r -= learning_rate * self.db_r
        self.b_h -= learning_rate * self.db_h
        self.b_y -= learning_rate * self.db_y
        
        # 重置梯度
        self.reset_grads()
# MLP 神经网络实现

## 项目简介
本项目实现了一个简单易用的多层感知器（MLP）神经网络框架，可用于回归任务。

## 项目结构
```
lab1-mlp/
├── mlp/ # 核心模块（可直接复用）
│   ├── __init__.py # 模块暴露接口（如from mlp import MLP, Dense）
│   ├── activations.py # 激活函数（ReLU/Tanh/Sigmoid/Linear）
│   ├── datasets.py # 数据集加载（Boston替代方案+预处理）
│   ├── layers.py # 神经网络层（全连接层Dense）
│   ├── losses.py # 损失函数（MSE）
│   ├── model.py # MLP 模型核心（训练/预测/评估）
│   └── optimizers.py # 优化器（SGD/Adam）
├── demo.py # 基础演示脚本（快速运行）
├── demo_advanced.py # 高级演示（超参数调优+正则化）
├── requirements.txt # 依赖列表
├── README.md # 项目说明
└── results/ # 结果保存目录（自动生成，存储可视化图）
```

## 依赖安装
```bash
pip install -r requirements.txt
```

## 使用方法

### 基础演示
```bash
python demo.py
```

### 高级演示
```bash
python demo_advanced.py
```

## 功能特性
- 支持多种激活函数：ReLU、Tanh、Sigmoid、Linear
- 支持多种优化器：SGD、Adam
- 支持全连接层（Dense）
- 支持均方误差（MSE）损失函数
- 包含数据集加载与预处理功能
- 支持模型训练、预测和评估
- 支持结果可视化

## 许可证
MIT

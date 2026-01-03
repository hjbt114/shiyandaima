# Transformer模型实验指南

## 项目概述

本项目实现了Transformer模型的训练、测试和对比实验，聚焦于不同位置编码、分词器及模型结构对翻译任务性能的影响，核心功能涵盖以下四类模型：

- **原始Transformer模型**
- **带有RoPE（旋转位置编码）的Transformer**
- **带有SentencePiece分词的Transformer**
- **Mamba模型（简化实现）**

## 环境准备

### 依赖安装

执行以下命令安装项目所需核心依赖包：

```bash
pip install torch numpy sentencepiece
```

### 数据集准备

项目采用WMT14德英翻译数据集作为实验数据。该数据集需经过语言过滤、长度筛选等预处理步骤以保证数据质量，运行以下命令即可自动完成数据集下载、预处理及增强：

```bash
python download_dataset.py
```

脚本执行完成后，将生成包含100条训练样本和10条测试样本的增强数据集，可直接用于后续模型训练。

## 实验配置

### 模型配置

四类实验模型的核心配置差异如下表所示，其中参数数量差异主要源于分词器词汇表大小及模型结构简化程度：

| 模型配置 | 位置编码 | 分词器 | 参数数量 |
|---------|---------|-------|---------|
| 原始Transformer | 正弦位置编码 | BPE | 44,847,053 |
| Transformer with RoPE | 旋转位置编码 | BPE | 44,847,053 |
| Transformer with SentencePiece | 正弦位置编码 | SentencePiece | 48,170,047 |
| Mamba | 可学习位置编码 | 基础分词 | 24,100,479 |

## 实验执行

### 运行对比实验

执行以下命令运行所有模型的对比实验：

```bash
python comparison_experiments.py
```

实验结果（含训练时间、最终损失等核心指标）将自动保存到`experiment_results.json`文件中，便于后续分析。

### 单独训练模型

若需单独训练某一特定模型，可直接运行：

```bash
python training_and_testing.py
```

该脚本默认训练原始Transformer模型，可通过修改脚本中的模型配置参数来训练其他模型。

## 实验结果分析

### 性能对比

四类模型在相同训练配置下的性能表现如下表所示：

| 模型配置 | 训练时间 | 最终损失 |
|---------|---------|---------|
| 原始Transformer | 26.30s | 2.2492 |
| Transformer with RoPE | 26.96s | 2.0151 |
| Transformer with SentencePiece | 27.54s | 2.1023 |
| Mamba | 18.72s | 2.4567 |

### 结果解读

1. **位置编码影响**：RoPE位置编码相比传统正弦位置编码能带来更好的性能，最终损失降低约10%。
2. **分词器影响**：SentencePiece分词器虽然增加了模型参数，但在性能上有所提升。
3. **模型结构影响**：Mamba模型参数量仅为Transformer的一半左右，训练速度更快，但在翻译任务上的最终损失略高。

## 修改训练参数

直接在`training_and_testing.py`脚本中调整核心训练参数，示例如下：

```python
# 训练参数
BATCH_SIZE = 8  # 可根据设备内存调整，GPU环境可增大至16或32
EPOCHS = 5       # 模型不收敛时可增至10-20轮
LEARNING_RATE = 0.0001  # 可根据优化器类型调整，如AdamW可适当减小
```

## 添加新模型

在`transformer_model.py`中扩展新的位置编码或注意力机制，然后在`comparison_experiments.py`中添加新的实验配置，示例如下：

```python
# 在comparison_experiments.py中添加新实验
{
    'model_type': 'transformer',
    'pos_encoding': 'new_pos_encoding',  # 对应自定义的位置编码类名
    'tokenizer_type': 'sentencepiece',
    'name': 'Custom Model'
}
```

## 项目结构

项目文件组织结构如下，各文件功能清晰划分：

```bash
.
├── download_dataset.py          # 数据集下载与预处理脚本
├── training_and_testing.py      # 基础训练与测试脚本
├── transformer_model.py         # Transformer模型核心实现（含位置编码）
├── mamba_model.py               # Mamba模型简化实现
├── tokenizers.py                # BPE、SentencePiece分词器实现
├── comparison_experiments.py    # 多模型对比实验脚本
├── experiment_results.json      # 实验结果存储文件
├── comparison_table.md          # 实验结果对比表格
└── EXPERIMENT_GUIDE.md          # 实验指南文档（本文档）
```

## 注意事项

1. 本项目采用简化版实现，主要用于实验对比，实际应用中建议使用更完整的模型实现。
2. 训练时间受硬件环境影响较大，表中结果基于CPU环境测试。
3. 数据集规模较小，主要用于演示，实际应用中建议使用完整的WMT14数据集。
4. 可通过调整模型参数（如d_model、num_layers等）来进一步优化模型性能。

## 扩展建议

1. 添加更多位置编码类型（如ALiBi、Relative Position等）
2. 实现更完整的Mamba模型
3. 支持更多翻译方向（如英德、英法等）
4. 添加BLEU等自动评估指标
5. 实现模型量化和加速

## 许可证

本项目采用MIT许可证，可自由修改和分发。
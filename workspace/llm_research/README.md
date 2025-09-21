# LLM Research 学习项目

这是一个用于深度学习和大型语言模型（LLM）学习的个人研究代码库。本项目包含了从基础机器学习算法到高级Transformer架构的实现和学习资料，旨在帮助理解现代AI模型的核心原理和实现细节。

## 项目结构

本项目按照学习主题划分为三个主要子目录：

```
/workspace/llm_research/
├── liner_reg/         # 线性回归相关实现
├── torch_nn/          # PyTorch神经网络基础实现
└── transformer/       # Transformer架构及变体实现
```

## 各目录内容详解

### 1. 线性回归 (`liner_reg/`)
该目录包含线性回归算法的基础实现，适合入门学习：

- `linear_reg_step_by_step.py` - 单变量线性回归的逐步实现
- `multi_linear_reg_step_by_step.py` - 多变量线性回归的逐步实现

这些文件详细展示了从数据准备、模型定义、损失函数计算到参数优化的完整流程，帮助理解机器学习的基础概念。

### 2. PyTorch神经网络 (`torch_nn/`)
该目录包含基于PyTorch的神经网络基础实现：

- `pure_fnn_step_by_step.py` - 纯前馈神经网络的逐步实现
- `add_vs_concat_step_by_step.py.py` - 神经网络中ADD和CONCAT操作的对比分析
- `deep_4layer_torch_step_by_step.py` - 4层深度神经网络的实现
- `tiny_cnn_step_by_step.py` - 小型卷积神经网络(CNN)的实现
- `tiny_resnet_step_by_step.py` - 简化版ResNet残差网络的实现

这些文件覆盖了从简单全连接网络到复杂CNN和残差网络的实现，帮助掌握PyTorch框架的使用和神经网络的构建方法。

### 3. Transformer架构 (`transformer/`)
该目录包含Transformer架构及其变体的实现，是现代LLM的核心组件：

- `Grouped-Query-Attention.py` - 分组查询注意力机制(GQA)的实现
- `minimal_self_attention_no_grad.py` - 简化版自注意力机制实现(无梯度)
- `mqa_learn.py` - 多查询注意力机制(MQA)的学习示例
- `multi_head_self_attention_no_grad.py` - 多头自注意力机制的实现(无梯度)
- `safe_softmax.py` - 安全Softmax实现(防止数值不稳定)
- `self-attention.py` - 基础自注意力机制的实现
- `transformer_decoder_complete.py` - 完整的Transformer解码器实现
- `transformer_encoder_complete.py` - 完整的Transformer编码器实现
- `transformers.png` - Transformer架构示意图

这些文件详细实现了Transformer架构的各个核心组件，从基础的自注意力机制到完整的编码器-解码器架构，帮助深入理解现代LLM的技术基础。

## 学习路径建议

为了更好地利用本代码库进行学习，建议按照以下顺序进行：

1. 从 `liner_reg/` 目录开始，掌握机器学习的基础概念和优化方法
2. 学习 `torch_nn/` 目录中的内容，熟悉PyTorch框架和基础神经网络架构
3. 最后深入 `transformer/` 目录，理解现代LLM的核心技术架构

每个文件都包含了详细的注释和逐步实现，建议结合理论学习和代码实践，以获得更深入的理解。

## 使用方法

1. 确保已安装Python和PyTorch环境
2. 直接运行各个Python文件查看输出结果
3. 建议结合代码注释进行学习，尝试修改参数和实现以加深理解

## 注意事项

- 本项目主要用于学习和研究目的，代码实现尽量保持简洁明了
- 部分实现可能为了便于理解而简化了一些工程优化细节
- 所有代码都在较小的示例数据集上运行，以确保快速验证和理解

## 持续更新

本项目将持续更新，添加更多关于LLM和深度学习的学习材料和实现。如果有任何问题或建议，欢迎提出反馈。

Happy learning! 🚀
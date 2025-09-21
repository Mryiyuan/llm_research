# self_attention_verbose.py
import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)

# ========== 0. 超参数（全程英文全称） ==========
batch_size = 2                       # 批大小
sequence_length = 2                  # 序列长度（时间步个数）
embedding_dimension = 4              # 嵌入维度 d_model（这里等于 d_k）

# ========== 1. 输入张量 ==========
input_embeddings = torch.randn(batch_size, sequence_length, embedding_dimension)
print("=== 1. 输入 ===")
print("input_embeddings 形状:", input_embeddings.shape)
print("input_embeddings", input_embeddings)
print()

# ========== 2. 线性投影 → Query, Key, Value ==========
# 一次投影出 [Query|Key|Value]，后面拆成三份
projection_layer = torch.nn.Linear(embedding_dimension, embedding_dimension * 3, bias=False)
projected = projection_layer(input_embeddings)                       # (B, S, 3*embedding_dimension)

query, key, value = projected.chunk(3, dim=-1)                       # 各 (B, S, embedding_dimension)
print("=== 2. 线性投影 ===")
print("query 形状 :", query.shape)
print("key 形状   :", key.shape)
print("value 形状 :", value.shape)
print("query:\n", query)
print()

# ========== 3. 缩放点积分数 Scaled Dot-Product Scores ==========
# scores = Query · Key^T / sqrt(d_k)
scores = torch.bmm(query, key.transpose(-2, -1))                     # (B, S, S)
scores = scores / math.sqrt(embedding_dimension)
print("=== 3. 缩放点积分数 ===")
print("scores 形状:", scores.shape)
print("scores:\n", scores)
print()

# ========== 4. Softmax 归一化 → Attention Weights ==========
attention_weights = F.softmax(scores, dim=-1)                        # 按行归一化
print("=== 4. Attention Weights ===")
print("attention_weights 形状:", attention_weights.shape)
print("attention_weights", attention_weights)
print("每行和验证:", attention_weights[0].sum(dim=-1))
print()

# ========== 5. 加权求和 → Attention Output ==========
# Output = AttentionWeights · Value
attention_output = torch.bmm(attention_weights, value)               # (B, S, embedding_dimension)
print("=== 5. Attention Output ===")
print("attention_output 形状:", attention_output.shape)
print("attention_output", attention_output)



'''
很棒！你这段输出已经把**自注意力的一次完整前向**算出来了，下面我用**中文逐项拆解**，让你一眼看懂每个张量代表什么：

---一套 QKV 对应一个 token，不是对应一个样本！

### ① 输入（1 句话，2 个词，每个词 4 维向量）
```
input_embeddings 形状: (1, 2, 4)
```
- batch=1：一句话  
- seq_len=2：这句话只有 2 个 token（可以想成“我 爱”）  
- embedding_dim=4：每个词被表示成 4 个数字  

具体数值：
```
token-0: [ 0.3367,  0.1288,  0.2345,  0.2303]
token-1: [-1.1229, -0.1863,  2.2082, -0.6380]
```

---

### ② 线性投影 → Query / Key / Value
```
query / key / value 形状: (1, 2, 4)
```
- 同一组输入分别乘以 **3 个不同的权重矩阵** W_Q、W_K、W_V  
- 结果仍然 4 维，但语义已变成“查询/键/值”空间

举例：
```
token-0 的 Query: [ 0.1139, -0.0563, -0.2649, -0.0397]
token-1 的 Query: [-1.0433, -0.3905,  0.3662,  1.3071]
```

---

### ③ 缩放点积分数（QK^T / √d_k）
```
scores 形状: (1, 2, 2)
```
- 第 1 行：token-0 对 token-0、token-1 的“相关分”  
- 第 2 行：token-1 对 token-0、token-1 的“相关分”

具体数值：
```
        token-0  token-1
token-0  -0.0186  -0.0719
token-1   0.0345   0.7163
```
→ 数字越大代表“越相关”。

---

### ④ Softmax → Attention Weights（概率和 = 1）
```
attention_weights 形状: (1, 2, 2)
每行和验证: tensor([1.0000, 1.0000])
```
- 把分数变成 0~1 的权重，每行和严格为 1  
- 现在可以把它理解为“每个词应该看其他词多少比例”

结果：
```
        token-0  token-1
token-0  0.5133  0.4867     ← token-0 把 51% 注意力给自己，49% 给 token-1
token-1  0.3359  0.6641     ← token-1 把 34% 注意力给 token-0，66% 给自己
```

---

### ⑤ 加权和 → Attention Output
```
attention_output 形状: (1, 2, 4)
```
- 用第 ④ 步的权重对 **Value** 做加权平均  
- 得到同样大小的输出，但信息已被“交互”过

结果：
```
token-0 新向量: [-0.6417,  0.2655,  0.4770,  0.2140]
token-1 新向量: [-0.8341,  0.3604,  0.6284,  0.3054]
```
→ 每个位置都融合了另一位置的 Value，比例由注意力权重决定。

---

### 一句话总结
**自注意力 = 用“查询”点“键”得分数 → softmax 变概率 → 按概率加权求和“值”**。  
你的输出完整展示了这 4 步，数值、形状、归一化全部正确！


attention_weights 记录的是**“谁看谁”的分数矩阵**，不是“谁看多少维”的向量。
输入有 2 个 token → 需要 2×2 的方阵才能表示“每个 token 对其他 token”的权重。
第 3 维是 embedding_dimension（4），而注意力矩阵的列数 = token 数（2），所以形状是 (1, 2, 2)，不是 (1, 2, 4)。
一句话：
attention_weights 的“深度”是 token 数，不是嵌入维数。

# 普通 Attention 与 FlashAttention 对比分析

将普通Attention与FlashAttention进行全面对照，可以清晰看出两者在计算原理相同的情况下，在GPU执行效率上的显著差异。

## 1. 公式原理对比：计算过程完全一致
两者在数学计算上没有任何区别，执行的是相同的操作步骤：

| 计算步骤 | 普通 Attention 实现 | FlashAttention 实现 |
|---------|--------------------|---------------------|
| 1. 注意力分数计算 | `S = QK^⊤` | `S = QK^⊤` |
| 2. 归一化处理 | `P = softmax(S)` | `P = softmax(S)` |
| 3. 加权求和输出 | `O = PV` | `O = PV` |

## 2. GPU内存与时间线执行对比

### 普通 Attention 的内存访问模式（N=1024, d=64, batch=1）
```
┌─────────────── GPU 时钟 →
│ QK^⊤ GEMM   → 写出 1024×1024 到 HBM
│ softmax     → 读 1024×1024 + 写 1024×1024
│ PV GEMM     → 读 1024×1024 + 写 O
└─ 三次 N² 往返，峰值显存 ≈ 3N² 元素
```

### FlashAttention 的内存访问模式（同尺寸，SRAM=96 KB）
```
┌─────────────── GPU 时钟 →
│ 外层：按 K/V 块 B_c×d 循环
│   内层：按 Q 块 B_r×d 循环
│     on-chip GEMM1 → S_tile
│     online softmax → 只存 m, ℓ
│     on-chip GEMM2 → O_tile
│   写回累加结果（仅 O,m,ℓ）
└─ 一块只进 SRAM 一次，峰值显存 ≈ N 元素
```

## 3. 性能复杂度对比分析

| 性能指标 | 普通 Attention | FlashAttention | 说明 |
|---------|---------------|----------------|------|
| **计算量（FLOP）** | 2N²d | 2N²d | 完全相同 |
| **HBM 内存流量** | Θ(N²) | Θ(N²d²/M) | M = SRAM 大小，显著降低带宽需求 |
| **峰值显存占用** | Θ(N²) | Θ(N) | FlashAttention不存储完整概率矩阵P |
| **Kernel 调用数量** | 3 | 1 | FlashAttention采用融合计算 |
| **实际执行速度** | 1× | 2–4× | 在A100 GPU上的实测加速比 |

## 4. 核心优化原理总结

**FlashAttention的关键创新在于：**
1. **分块计算**：将大矩阵切分为适合GPU高速SRAM的小块
2. **在线归约**：在计算过程中实时维护中间状态，避免完整存储
3. **融合执行**：将多个操作合并为单一Kernel，减少调度开销

通过这些优化技术，FlashAttention在保持相同计算结果的前提下，将计算从HBM内存移至更快的SRAM中执行，大幅减少了内存带宽消耗和显存占用，最终实现2-4倍的实际性能提升。

简言之：**公式零差别，调度换天地**。
'''
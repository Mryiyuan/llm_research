# full_qkv_matrices_no_grad.py
import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)

# ========== 0. 超参数 ==========
batch_size = 1
sequence_length = 3                 # 3 个 token，好看又短
embedding_dimension = 4
num_heads = 2
assert embedding_dimension % num_heads == 0
head_dim = embedding_dimension // num_heads

# ========== 1. 输入 ==========
input_embeddings = torch.randn(batch_size, sequence_length, embedding_dimension)
print("=== 1. 输入 ===")
print("input_embeddings 形状:", input_embeddings.shape)
print("input_embeddings:\n", input_embeddings)
print()

# ========== 2. 手工创建 W_Q, W_K, W_V 并打印 ==========
# 为了数值可复现，手动给权重，不用 randn
W_Q = torch.tensor([[ 0.1,  0.2, -0.1,  0.3],
                    [-0.2,  0.4,  0.5, -0.2],
                    [ 0.3, -0.1,  0.2,  0.4],
                    [-0.3,  0.2, -0.4,  0.1]], dtype=torch.float32)

W_K = torch.tensor([[ 0.2,  0.1, -0.2,  0.4],
                    [-0.1,  0.3,  0.6, -0.3],
                    [ 0.4, -0.2,  0.1,  0.5],
                    [-0.2,  0.3, -0.3,  0.2]], dtype=torch.float32)

W_V = torch.tensor([[ 0.3,  0.1, -0.3,  0.2],
                    [-0.2,  0.5,  0.4, -0.1],
                    [ 0.5, -0.3,  0.2,  0.4],
                    [-0.1,  0.2, -0.2,  0.3]], dtype=torch.float32)

print("=== 2. 权重矩阵 ===")
print("W_Q 形状:", W_Q.shape, "\nW_Q:\n", W_Q)
print("W_K 形状:", W_K.shape, "\nW_K:\n", W_K)
print("W_V 形状:", W_V.shape, "\nW_V:\n", W_V)
print()

# ========== 3. 手工线性投影 → Q, K, V ==========
# 逐 token 乘权重：手工实现 nn.Linear 的矩阵乘
Q = input_embeddings @ W_Q.T            # (B, S, d)
K = input_embeddings @ W_K.T
V = input_embeddings @ W_V.T

print("=== 3. 投影结果（逐 token） ===")
print("Q 形状:", Q.shape, "\nQ:\n", Q)
print("K 形状:", K.shape, "\nK:\n", K)
print("V 形状:", V.shape, "\nV:\n", V)
print()

# ========== 4. 拆头 → (B, num_heads, S, head_dim) ==========
def split_heads(x, n_heads, head_dim):
    B, S, _ = x.shape
    x = x.view(B, S, n_heads, head_dim).transpose(1, 2)   # (B, H, S, d_k)
    return x

Q_heads = split_heads(Q, num_heads, head_dim)
K_heads = split_heads(K, num_heads, head_dim)
V_heads = split_heads(V, num_heads, head_dim)

print("=== 4. 拆头结果 ===")
print("Q_heads 形状:", Q_heads.shape, "\nQ_heads:\n", Q_heads)
print("K_heads 形状:", K_heads.shape, "\nK_heads:\n", K_heads)
print("V_heads 形状:", V_heads.shape, "\nV_heads:\n", V_heads)
print()

# ========== 5. 逐头缩放点积分数 ==========
# 合并头到 batch，做完再拆回
B_eff = batch_size * num_heads
S_eff = sequence_length
dk_eff = head_dim

Q_eff = Q_heads.reshape(B_eff, S_eff, dk_eff)
K_eff = K_heads.reshape(B_eff, S_eff, dk_eff)

scores = torch.bmm(Q_eff, K_eff.transpose(-2, -1)) / math.sqrt(dk_eff)
print("=== 5. 逐头分数 (QK^T / √d_k) ===")
print("scores 形状 (合并头):", scores.shape, "\nscores:\n", scores)
print()

# ========== 6. Softmax → Attention Weights ==========
attention_weights = F.softmax(scores, dim=-1)
print("=== 6. Attention Weights (softmax) ===")
print("attention_weights 形状:", attention_weights.shape, "\nattention_weights:\n", attention_weights)
print("每行和验证:", attention_weights.sum(dim=-1))
print()

# ========== 7. 加权求和 → Multi-Head Output ==========
V_eff = V_heads.reshape(B_eff, S_eff, dk_eff)
attention_output_eff = torch.bmm(attention_weights, V_eff)           # (B*H, S, d_k)

# 拆回头维并拼接
attention_output_heads = attention_output_eff.reshape(batch_size, num_heads, sequence_length, head_dim)
attention_output_heads = attention_output_heads.transpose(1, 2)      # (B, S, H, d_k)
multi_head_attention_output = attention_output_heads.reshape(batch_size, sequence_length, embedding_dimension)

print("=== 7. Multi-Head Attention Output（拼接头） ===")
print("multi_head_attention_output 形状:", multi_head_attention_output.shape)
print("multi_head_attention_output:\n", multi_head_attention_output)


"""多头部自注意力机制解析

单头与多头注意力机制对比：
- 单头机制：直接计算（d_k = d_model）
- 多头机制：先切分 → 并行计算 → 再拼接（每头 d_k = d_model / h）

| 维度/步骤 | 单头注意力 | 多头注意力 |
|----------|----------|----------|
| 子空间    | 1个完整空间 | h个独立子空间 |
| 权重矩阵  | 1套 (d, d) | h套 (d/h, d/h) 并行计算 |
| 计算量    | 一次大矩阵乘法 | h次小矩阵乘法（可并行） |
| 表达能力  | 单一视角 | 多视角、多模式 |
| 输出特征  | 全局混合 | 多局部混合再拼回 |

**多头注意力的核心优势**：
→ 多头机制不是简单的"更大容量"，而是提供"更多视角"，使模型能在同一层中同时捕获不同的语义、句法和位置特征，最终拼回完整特征空间。

可以形象地理解为：**多头 = 多副"放大镜"同时分析不同类型的关系**
- 头1：可能专注**句法关系**（如主谓宾搭配）
- 头2：可能捕捉**语义关系**（如同义词、上下位词）
- 头3：可能关注**位置关系**（如相邻、远距离依赖）
- ... 以此类推

与单头机制相比：
- **单头**：在一个"大杂烩"空间中同时寻找所有特征，容易导致特征干扰
- **多头**：通过空间切分，让每个头专注于特定类型的关系，最后再拼接，实现**更丰富的信息表示和更少的特征干扰**

→ 结论：多头注意力机制不是"处理更多token"，而是**"对同一批token提取更多种类的关系模式"**


**多头注意力计算流程**：
1. 每个头独立计算自身的 `attention_output` → 形状为 `(B, S, d_k)`
2. 将所有头的输出**沿最后一维（通道维度）进行拼接** → 形状变为 `(B, S, h×d_k) = (B, S, d_model)`
3. （可选步骤）通过线性投影 `Wo` 进行最终特征融合 → 保持形状 `(B, S, d_model)`

总结：
**"先分头做attention，再concat拼回，最后可选线性融合。"**
"""
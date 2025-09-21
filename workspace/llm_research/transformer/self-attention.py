# minimal_self_attention_full_name.py
import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)

# ---------- 超参 ----------
batch_size = 2                       # 批大小
sequence_length = 4                  # 序列长度（时间步/词元数）
embedding_dim = 8                    # 嵌入维度（= d_model）
dropout_probability = 0.0            # dropout 概率（这里先不用）

# ---------- 1. 输入 ----------
input_embeddings = torch.randn(batch_size, sequence_length, embedding_dim,requires_grad=True)   # ← 打开梯度追踪
print("=== 输入 input_embeddings ===")
print("形状:", input_embeddings.shape)            # (batch_size, sequence_length, embedding_dim)
print("batch-0, token-0:", input_embeddings[0, 0].tolist())
print()

# ---------- 2. 线性映射 → Query, Key, Value ----------
# 一次投影出 [Q|K|V]，后面拆成三份
qkv_projection = torch.nn.Linear(embedding_dim, embedding_dim * 3, bias=False)
qkv = qkv_projection(input_embeddings)            # (B, S, 3*embedding_dim)
query, key, value = qkv.chunk(3, dim=-1)          # 各 (B, S, embedding_dim)

print("=== 线性映射后 ===")
print("query 形状:", query.shape, "| key 形状:", key.shape, "| value 形状:", value.shape)
print("query[0,0]:", query[0, 0].tolist())
print()

# ---------- 3. 缩放点积注意力：Query · Key^T -------------------
attention_scores = torch.bmm(query, key.transpose(-2, -1))      # (B, S, S)
attention_scores /= math.sqrt(embedding_dim)                    # scale
print("=== attention_scores (Query · Key^T / √d_k) ===")
print("形状:", attention_scores.shape)
print("scores[0]:\n", attention_scores[0])
print()

# ---------- 4. Softmax 归一化 -----------------------------
attention_weights = F.softmax(attention_scores, dim=-1)         # 按行归一化
print("=== attention_weights (softmax 后) ===")
print("weights[0]:\n", attention_weights[0])
print("每行和 =", attention_weights[0].sum(dim=-1))
print()

# ---------- 5. 加权和得到输出 ------------------------------
attention_output = torch.bmm(attention_weights, value)          # (B, S, embedding_dim)
print("=== attention_output (加权和) ===")
print("形状:", attention_output.shape)
print("output[0,0]:", attention_output[0, 0].tolist())
print()

# ---------- 6. 梯度流验证 ---------------------------------
attention_output.sum().backward()
print("=== 梯度流回输入 ===")
print("input_embeddings.grad 形状:", input_embeddings.grad.shape)
print("grad[0,0] 前 3 维:", input_embeddings.grad[0, 0, :3].tolist())
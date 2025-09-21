# -*- coding: utf-8 -*-
"""
MQA 单文件学习脚本
目标：肉眼观察“KV 头数 = 1”时 Attention 每一步长什么样
"""
import torch
import math

# -------------- 超参数 --------------
B, T, C = 2, 3, 4          # batch=2，seq=3，dim=4（极小例子方便打印）
n_heads = 2                # Query 头数（>1）；Key/Value 头数固定为 1
d_k = d_v = C // n_heads   # 每个头的维度 = 2
torch.set_printoptions(precision=3, sci_mode=False)

# -------------- 一次线性投影 --------------
# 输出维度拆分：
#   Q 需要 n_heads*d_k ＝ 4
#   K 需要 1*d_k ＝ 2
#   V 需要 1*d_v ＝ 2
# 总输出 = 4+2+2 = 8
proj = torch.nn.Linear(C, n_heads*d_k + 2*d_k, bias=False)

# -------------- 伪造输入 --------------
X = torch.randn(B, T, C)
print('=== MQA 学习日志 ===')
print('X 形状 -> (B,T,C) =', X.shape, '  数值[0]:\n', X[0])

# -------------- 前向：先拆 Q 与 KV --------------
qkv = proj(X)                                      # (B,T,8)
q, kv = torch.split(qkv, [n_heads*d_k, 2*d_k], dim=-1)  # q:(B,T,4)  kv:(B,T,4)
print('投影后 q 形状 -> (B,T,n_heads*d_k) =', q.shape)
print('投影后 kv 形状 -> (B,T,2*d_k) =', kv.shape)

# -------------- reshape 头维度 --------------
# Q 要变成 (B, n_heads, T, d_k)
q = q.view(B, T, n_heads, d_k).transpose(1, 2)      # (B,h,T,d_k)
# K/V 只有 1 个头，手动插入维度
k = kv[..., :d_k].unsqueeze(1)                      # (B,1,T,d_k)
v = kv[..., d_k:].unsqueeze(1)                      # (B,1,T,d_k)
print(' reshape 后 Q[0] 形状 -> (h,T,d_k) =', q[0].shape, '\n', q[0])
print(' reshape 后 K[0] 形状 -> (1,T,d_k) =', k[0].shape, '\n', k[0])
print(' reshape 后 V[0] 形状 -> (1,T,d_k) =', v[0].shape, '\n', v[0])

# -------------- 打分：每个 Query 头 vs 唯一 K --------------
scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)  # (B,h,T,T)
print('打分矩阵 scores[0] 形状 -> (h,T,T) =', scores[0].shape, '\n', scores[0])

# -------------- 因果掩码（下三角遮掉） --------------
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
scores.masked_fill_(mask, float('-inf'))
print('掩码后 scores[0]\n', scores[0])

# -------------- softmax 得注意力权重 --------------
attn = torch.softmax(scores, dim=-1)
print('softmax 后 attn[0,0]（第 0 头第 0 行）\n', attn[0,0])

# -------------- 加权求和 --------------
out = attn @ v                                       # (B,h,T,d_v)
print('输出 out[0,0]（第 0 头第 0 token）\n', out[0,0])
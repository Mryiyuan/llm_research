import torch, math
torch.set_printoptions(precision=3, sci_mode=False)

B, T, C = 2, 3, 4
n_heads = 4               # 总 Query 头数
g = 2                     # 组数 → KV 头数 = g
d_k = d_v = C // n_heads  # 1

# 投影：Q 输出 n_heads*d_k，KV 输出 g*d_k + g*d_v
proj = torch.nn.Linear(C, n_heads*d_k + 2*g*d_k, bias=False)

X = torch.randn(B, T, C)
print('=== GQA 演示 ===')
print('X[0]\n', X[0])

qkv = proj(X)
q, kv = torch.split(qkv, [n_heads*d_k, 2*g*d_k], dim=-1)
q = q.view(B, T, n_heads, d_k).transpose(1, 2)        # (B,h,T,d_k)

# 把 g 份 KV 拆成 K 和 V
k = kv[..., :g*d_k].view(B, T, g, d_k).transpose(1, 2)  # (B,g,T,d_k)
v = kv[..., g*d_k:].view(B, T, g, d_k).transpose(1, 2)  # (B,g,T,d_k)

print('Q[0] shape', q[0].shape, '\n', q[0])
print('K[0] shape', k[0].shape, '\n', k[0])
print('V[0] shape', v[0].shape, '\n', v[0])

# 计算分组索引：head_idx // (n_heads//g) 得到对应 KV 组
head2group = torch.arange(n_heads) // (n_heads // g)  # [0,0,1,1]

scores = torch.empty(B, n_heads, T, T)
for h in range(n_heads):
    g_idx = head2group[h].item()
    scores[:, h] = (q[:, h] @ k[:, g_idx].transpose(-2, -1)) / math.sqrt(d_k)

print('scores[0] shape', scores[0].shape, '\n', scores[0])

# causal mask + softmax
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
scores.masked_fill_(mask, float('-inf'))

attn = torch.softmax(scores, dim=-1)
out = torch.empty(B, n_heads, T, d_v)
for h in range(n_heads):
    g_idx = head2group[h].item()
    out[:, h] = attn[:, h] @ v[:, g_idx]

print('attn[0,0]\n', attn[0,0])
print('out[0,0]\n', out[0,0])
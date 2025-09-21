# transformer_decoder_complete.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 1. 超参数 ----------
BATCH_SIZE = 32
SEQ_LEN = 20            # 训练序列长度
VOCAB_SIZE = 100        # 模拟词表大小
D_MODEL = 128           # 嵌入维
N_HEADS = 4
N_LAYERS = 4
D_FF = 512
NUM_EPOCHS = 10
LR = 1e-3

# ---------- 2. 语言模型数据集（右移标签） ----------
class LMDataset(torch.utils.data.Dataset):
    """随机整数序列 + 右移一位标签"""
    def __init__(self, size=10000, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE):
        self.data = torch.randint(0, vocab_size, (size, seq_len))   # (N, S)
        # 标签 = 右移 1 位，末尾 pad
        self.targets = torch.zeros_like(self.data)
        self.targets[:, :-1] = self.data[:, 1:]
        self.targets[:, -1] = 0   # pad token（ignore_index 用）

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


train_set = LMDataset(size=20000)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)

# ---------- 3. 模型组件 ----------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1), :].unsqueeze(0)


class MultiHeadAttention(nn.Module):
    """带因果掩码的多头自注意力"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.W = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        B, S, D = x.shape
        qkv = self.W(x)                                    # (B, S, 3D)
        q, k, v = qkv.chunk(3, dim=-1)                     # (B, S, D)
        q = q.view(B, S, -1, self.d_k).transpose(1, 2)     # (B, H, S, d_k)
        k = k.view(B, S, -1, self.d_k).transpose(1, 2)
        v = v.view(B, S, -1, self.d_k).transpose(1, 2)

        # 因果掩码：下三角 1，上三角 0
        causal_mask = torch.triu(torch.ones(S, S, device=x.device), diagonal=1).bool()
        scores = torch.bmm(q.reshape(B * N_HEADS, S, self.d_k),
                           k.reshape(B * N_HEADS, S, self.d_k).transpose(-2, -1)) / math.sqrt(self.d_k)
        scores.masked_fill_(causal_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.bmm(attn, v.reshape(B * N_HEADS, S, self.d_k))
        out = out.reshape(B, N_HEADS, S, self.d_k).transpose(1, 2).contiguous()
        return self.out_proj(out.reshape(B, S, D))


class DecoderLayer(nn.Module):
    """Decoder = 带掩码 MHSA + FFN + 残差&LN"""
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # ① 带掩码 MHSA + 残差
        attn_out = self.attn(x)
        x = x + attn_out

        # ② FFN + 残差
        ffn_out = self.ffn(x)
        x = x + ffn_out
        return x


class TransformerDecoderLM(nn.Module):
    """仅 Decoder 的语言模型"""
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)   # 语言模型头

    def forward(self, x):
        # x: (B, S)  token ID
        x = self.embed(x) * math.sqrt(d_model)       # 缩放嵌入
        x = self.pos_enc(x)                          # 加位置编码
        for layer in self.layers:
            x = layer(x)                             # 逐层解码
        x = self.ln_final(x)
        return self.head(x)                          # (B, S, vocab_size)


# ---------- 4. 训练 ----------
model = TransformerDecoderLM(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, D_FF).to(DEVICE)
criterion = nn.CrossEntropyLoss(ignore_index=0)   # pad token 不计损失
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)                                    # (B, S, V)
        loss = criterion(logits.view(-1, VOCAB_SIZE), yb.view(-1))
        # loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), targets.view(-1), ignore_index=0)# Decoder-Only 示例
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        pred = logits.argmax(dim=-1)                         # (B, S)
        correct = (pred == yb).float().sum()
        total_acc += correct.item()

    avg_loss = total_loss / len(train_set)
    avg_acc  = total_acc / (len(train_set) * SEQ_LEN)
    print(f"Epoch {epoch:2d} | loss {avg_loss:.4f} | acc {avg_acc:.4f}")

# ---------- 5. 推理（自回归采样） ----------
model.eval()
with torch.no_grad():
    prefix = torch.randint(0, VOCAB_SIZE, (1, 5)).to(DEVICE)   # 5 个前缀
    max_new = 15
    for _ in range(max_new):
        logits = model(prefix)                                 # (1, S, V)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # 取最后一个位置
        prefix = torch.cat([prefix, next_token], dim=1)        # 拼回去
    print("生成序列:", prefix[0].tolist())



    """Transformer Decoder 因果掩码机制详解

    掩码机制是 Decoder 的核心特色，没有它模型就会"偷看未来"，变成双向而不是自回归生成模式。

    ### 1. 掩码的结构
    对于长度为 `S` 的序列，因果掩码是一个 **下三角矩阵**：

    ```
    [[0, 1, 1, 1],
     [0, 0, 1, 1],
     [0, 0, 0, 1],
     [0, 0, 0, 0]]   ← 下三角为 0（允许关注），上三角为 1（需要屏蔽）
    ```

    - **0** 表示**允许关注**对应位置的信息
    - **1** 表示**需要屏蔽**，通常会将这些位置的值设置为 −∞

    ### 2. 掩码的应用时机
    在 **Scaled Dot-Product Attention** 计算中，掩码在 **Softmax 操作之前**被应用：

    ```python
    # scores 形状为 (B*H, S, S)
    causal_mask = torch.triu(torch.ones(S, S), diagonal=1).bool()
    scores.masked_fill_(causal_mask, -1e9)   # 上三角位置置为 −∞
    attn = F.softmax(scores, dim=-1)
    ```

    这样处理后，每一行进行 softmax 计算时，**未来位置 token 的权重将趋近于 0**，确保模型**只能关注当前及之前的位置**。

    ### 3. 掩码的核心作用
    **"让位置 i 的 Query 只能看到 ≤i 的 Key"** → 这一机制确保模型能够**逐 token 自回归生成**，而不会"作弊"提前获取未来信息。

    ### 4. 掩码机制的形象理解
    > **掩码 = 给模型戴上"眼罩"**，让它永远**向前看**（只能访问已生成的信息），**不能回头**（无法访问未来信息）——这正是**自回归生成**的核心秘诀。

    ### 5. 掩码在完整解码流程中的位置
    ```
    输入序列 (B, S)
       ↓ 嵌入层 + 位置编码
    输入嵌入 (B, S, D)
       ↓ N层Decoder（每层都包含**因果掩码**的MHSA）
    隐藏状态 (B, S, D)
       ↓ 线性层映射到词表空间 (B, S, V)
       ▼
    右移1位标签 vs logits → 计算CrossEntropy损失
    ```

    ### 6. 掩码在训练与推理中的作用
    - **训练阶段**：即使一次性输入整句，掩码机制也确保第 i 个位置的计算只能看到 ≤i 的位置信息
    - **推理阶段**：通过自回归采样，逐 token 生成并拼接到输入序列，实现文本生成

    因果掩码机制是实现自回归语言模型的关键，它保证了生成过程的单向性和逻辑性。
    对！  
`S = sequence_length`，就是**一条序列里 token 的个数**（时间步个数）。  
在 BSD 形状里：

- B = batch  
- **S = seq_len**  
- D = d_model  

掩码矩阵永远是 **S×S**，因为要给“每个位置对每个位置”打分。
    """
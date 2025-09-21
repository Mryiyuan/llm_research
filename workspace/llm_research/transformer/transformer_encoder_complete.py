# transformer_encoder_complete.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------- 1. 超参数 ----------
BATCH_SIZE = 64
SEQ_LEN = 20          # 每条序列长度
D_MODEL = 32          # 嵌入维度
N_HEADS = 4           # 头数
N_LAYERS = 2          # Encoder 层数
D_FF = 128            # FFN 隐藏维
NUM_EPOCHS = 5
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 2. 虚拟数据集 ----------
class DummyDataset(Dataset):
    """随机序列 + 随机标签的二分类数据"""
    def __init__(self, size=10000, seq_len=SEQ_LEN, d_model=D_MODEL):
        self.size = size
        self.seq_len = seq_len
        self.data = torch.randn(size, seq_len, d_model)   # (N, S, D)
        self.labels = torch.randint(0, 2, (size,))        # 0/1

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

train_set = DummyDataset(size=10000)
val_set = DummyDataset(size=2000)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

# ---------- 3. 模型组件（仅 Encoder） ----------
class MultiHeadAttention(nn.Module):
    """最简多头自注意力"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.W = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        qkv = self.W(x)                                    # (B, S, 3D)
        q, k, v = qkv.chunk(3, dim=-1)                     # (B, S, D)
        q = q.view(B, S, -1, self.d_k).transpose(1, 2)     # (B, H, S, d_k)
        k = k.view(B, S, -1, self.d_k).transpose(1, 2)
        v = v.view(B, S, -1, self.d_k).transpose(1, 2)

        scores = torch.bmm(q.reshape(B * N_HEADS, S, self.d_k),
                           k.reshape(B * N_HEADS, S, self.d_k).transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        out = torch.bmm(attn, v.reshape(B * N_HEADS, S, self.d_k))
        out = out.reshape(B, N_HEADS, S, self.d_k).transpose(1, 2).contiguous()
        return self.out_proj(out.reshape(B, S, D))


class EncoderLayer(nn.Module):
    """Pre-Norm 标准顺序：Attention → Add → LN → FFN → Add → LN"""
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn   = MultiHeadAttention(d_model, n_heads)
        self.ffn    = nn.Sequential(
                        nn.Linear(d_model, d_ff),
                        nn.ReLU(),
                        nn.Linear(d_ff, d_model)
                      )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # ① Attention + 残差
        attn_out = self.attn(x)                     # (B, S, D)
        x = x + attn_out                            # Add

        # ② LayerNorm → FFN → 残差
        ffn_out = self.ffn(self.ln2(x))             # LN → FFN
        x = x + ffn_out                             # Add

        # ③ 最终 LayerNorm（可选，很多实现放外面）
        return self.ln1(x)                          # LN → 下一层

# ---------- 3. 模型组件（仅 Encoder） ----------
class PositionalEncoding(nn.Module):
    """固定式 sin-cos 位置编码"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)                      # (max_len, D)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)            # 偶数维
        pe[:, 1::2] = torch.cos(position * div_term)            # 奇数维
        self.register_buffer('pe', pe)                          # 不随优化更新
    def forward(self, x):
        # x: (B, S, D)  取前 S 个位置即可
        return x + self.pe[:x.size(1), :].unsqueeze(0)   
              # 广播到 batch
class TransformerEncoderClf(nn.Module):
    """Encoder-Only 分类器"""
    def __init__(self, d_model, n_heads, n_layers, d_ff, num_classes=2):
        super().__init__()
        self.pos_enc = PositionalEncoding(d_model)   
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_final = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)   # 全局平均池化后分类

    def forward(self, x):
        # x: (B, S, D) → 直接当嵌入（无 Embedding 层，演示用随机实数）
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        x = x.mean(dim=1)           # 全局平均池化 → (B, D)
        return self.classifier(x)   # (B, num_classes)


# ---------- 4. 训练 & 评估 ----------
model = TransformerEncoderClf(D_MODEL, N_HEADS, N_LAYERS, D_FF).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

def accuracy(logits, y):
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()

for epoch in range(1, NUM_EPOCHS + 1):
    # ---- 训练 ----
    model.train()
    train_loss, train_acc = 0.0, 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = criterion(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * xb.size(0)
        train_acc += accuracy(logits, yb) * xb.size(0)

    train_loss /= len(train_set)
    train_acc /= len(train_set)

    # ---- 验证 ----
    model.eval()
    val_loss, val_acc = 0.0, 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            val_loss += loss.item() * xb.size(0)
            val_acc += accuracy(logits, yb) * xb.size(0)

    val_loss /= len(val_set)
    val_acc /= len(val_set)

    print(f"Epoch {epoch:2d} | "
          f"train_loss {train_loss:.4f} acc {train_acc:.4f} | "
          f"val_loss {val_loss:.4f} acc {val_acc:.4f}")

# ---------- 5. 保存 ----------
torch.save(model.state_dict(), "encoder_clf.pt")
print("模型已保存到 encoder_clf.pt")



'''
**d_ff** = **feed-forward network 的隐藏层维度**，也叫 **FFN 内升维倍数**。

- 在 Transformer 论文里默认 **4 × d_model**（例如 512 → 2048）  
- 作用：先升维 **d_model → d_ff** → ReLU → 再降回 **d_ff → d_model**  
- 目的：给每个 token 提供**更宽的非线性变换空间**，再压缩回原维，**不增加序列长度**，只增加表达能力。

一句话：  
**d_ff 就是“FFN 中间那层有多宽”的数字，通常写 4×d_model。**

输入序列 (B, S)
   ↓ 嵌入 + 位置编码
输入嵌入 (B, S, D)
   ↓ N×Encoder（双向 Attention，**无掩码**）
编码序列 (B, S, D)
   ↓ 下游头（平均池化 / CLS / 序列标注）
   ▼
分类/回归/序列标签 logits
无因果掩码：每个 token 能看整句。
任务示例：
情感分类：整句 → 一个标签
序列标注：每个 token → 一个标签（NER、POS）
损失：CrossEntropy（分类）或 MSE（回归）。
'''
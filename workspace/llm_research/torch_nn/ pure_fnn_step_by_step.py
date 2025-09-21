# pure_fnn_step_by_step.py
import torch
import torch.nn as nn

torch.manual_seed(42)

# 1. 造数据 -------------------------------------------------
x = torch.linspace(-1, 1, 100).view(-1, 1)          # (100,1)
y = 3 * x + 1 + 0.1 * torch.randn_like(x)          # (100,1)
print("=== 数据 ===")
print("x[:5] =", x[:5].flatten().tolist())
print("y[:5] =", y[:5].flatten().tolist())
print()

# 2. 定义最纯 FNN：3 个 FC（全连接）层 ----------------------
class PureFNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1, 32)   # 1 → 32
        self.fc2 = nn.Linear(32, 32)  # 32 → 32
        self.fc3 = nn.Linear(32, 1)   # 32 → 1

    def forward(self, x):
        x = torch.relu(self.fc1(x))   # 第一层 + ReLU
        x = torch.relu(self.fc2(x))   # 第二层 + ReLU
        x = self.fc3(x)               # 第三层（线性输出）
        return x

net = PureFNN()
print("=== FNN 结构 ===")
print(net)
print()

criterion = nn.MSELoss()
optimizer = torch.optim.SGD(net.parameters(), lr=1e-2)

# 3. 训练 20 步，每步都打印 -------------------------------
for step in range(1, 21):
    print(f"----- step {step} -----")

    # 3.1 前向
    y_pred = net(x)
    loss = criterion(y_pred, y)
    print("y_pred[:5] =", y_pred[:5].flatten().detach().tolist())
    print(f"loss = {loss.item():.6f}")

    # 3.2 反向
    optimizer.zero_grad()
    loss.backward()

    # 3.3 打印每层梯度范数（纯 FC 的反向传播）
    for name, p in net.named_parameters():
        if p.grad is not None:
            print(f"  {name:10s} 梯度范数 = {p.grad.norm().item():.6f}")
    print()

    # 3.4 更新
    optimizer.step()

# 4. 结束 ---------------------------------------------------
print("=== 20 步后 ===")
with torch.no_grad():
    final_loss = criterion(net(x), y).item()
print(f"final loss = {final_loss:.6f}")
print("Done. 全程只有 FC+ReLU，没有卷积、没有残差，这就是最纯的 FNN。")
# deep_4layer_torch_step_by_step.py
import torch
import torch.nn as nn

torch.manual_seed(42)

# 1. 造数据
x = torch.linspace(-1, 1, 50).view(-1, 1)          # (50,1)
y = 3 * x + 1 + 0.1 * torch.randn_like(x)
print("=== 数据 ===")
print("x[:5] =", x[:5].flatten().tolist())
print("y[:5] =", y[:5].flatten().tolist())
print()

# 2. 4 个隐藏层，每层 8 神经元 → 真正的“深”网络
net = nn.Sequential(
    nn.Linear(1, 8),          # layer 0
    nn.ReLU(),
    nn.Linear(8, 8),          # layer 2
    nn.ReLU(),
    nn.Linear(8, 8),          # layer 4
    nn.ReLU(),
    nn.Linear(8, 8),          # layer 6
    nn.ReLU(),
    nn.Linear(8, 1)           # layer 8  (输出层)
)
print("=== 4 层隐藏网络 ===")
print(net)
print()

criterion = nn.MSELoss()
optimizer = torch.optim.SGD(net.parameters(), lr=1e-3)

# 3. 训练循环（只跑 15 步，足够看梯度）
for step in range(1, 16):
    print(f"----- step {step} -----")

    # 3.1 前向
    y_pred = net(x)
    loss = criterion(y_pred, y)
    print("y_pred[:5] =", y_pred[:5].flatten().detach().tolist())
    print(f"loss = {loss.item():.6f}")

    # 3.2 反向（多层链式，梯度一路流回来）
    optimizer.zero_grad()
    loss.backward()

    # 3.3 亲手打印每一层的梯度范数，看反向传播痕迹
    for i, (name, p) in enumerate(net.named_parameters()):
        if p.grad is not None:
            gnorm = p.grad.norm().item()
            print(f"  {name:12s} 梯度范数 = {gnorm:.6f}")
    print()

    # 3.4 更新
    optimizer.step()

# 4. 结束语
print("=== 15 步后 ===")
with torch.no_grad():
    final_loss = criterion(net(x), y).item()
print(f"final loss = {final_loss:.6f}")
print("梯度从输出层→隐藏层4→3→2→1 一路传回，范数逐层变小，就是典型的深度反向传播。")
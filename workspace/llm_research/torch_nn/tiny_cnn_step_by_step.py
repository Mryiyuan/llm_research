# tiny_cnn_step_by_step.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

torch.manual_seed(42)

# 1. 加载 MNIST 子集（仅 1000 张图，快速演示）
transform = transforms.Compose([transforms.ToTensor()])
train_set = torchvision.datasets.MNIST(root='./data', train=True,
                                       download=True, transform=transform)
# 只取前 1000 张
small_set = torch.utils.data.Subset(train_set, indices=range(1000))
loader = torch.utils.data.DataLoader(small_set, batch_size=100, shuffle=True)

# 2. 定义 CNN：2 个卷积块 + 1 FC
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 块 1
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)  # 28×28 → 28×28, 8 通道
        self.pool1 = nn.MaxPool2d(2)                            # 14×14
        # 块 2
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1) # 14×14 → 14×14, 16 通道
        self.pool2 = nn.MaxPool2d(2)                            # 7×7
        # 分类头
        self.fc = nn.Linear(16 * 7 * 7, 10)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)      # flatten
        x = self.fc(x)
        return x

net = TinyCNN()
print("=== CNN 结构 ===")
print(net)
print()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.05)

# 3. 训练循环（1 epoch，100 样本/批 → 10 个 batch）
for batch_idx, (images, labels) in enumerate(loader, 1):
    print(f"----- batch {batch_idx} -----")

    # 3.1 前向
    outputs = net(images)
    loss = criterion(outputs, labels)
    print(f"loss = {loss.item():.4f}")

    # 3.2 反向
    optimizer.zero_grad()
    loss.backward()

    # 3.3 打印每层梯度范数，看反向传播痕迹
    for name, p in net.named_parameters():
        if p.grad is not None:
            gnorm = p.grad.norm().item()
            print(f"  {name:15s} 梯度范数 = {gnorm:.6f}")
    print()

    # 3.4 更新
    optimizer.step()

    if batch_idx >= 10:          # 只看前 10 个 batch
        break

# 4. 结束
print("=== 前 10 个 batch 结束 ===")
print("CNN 的梯度从 FC 层 → conv2 → conv1 一路传回，梯度范数逐层递减，典型深度反向传播。")
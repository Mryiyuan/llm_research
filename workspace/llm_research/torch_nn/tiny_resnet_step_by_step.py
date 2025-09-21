# tiny_resnet_step_by_step.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

torch.manual_seed(42)

# 1. 数据：CIFAR-10 前 1000 张，32×32 彩色图
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
train_set = torchvision.datasets.CIFAR10(root='./data', train=True,
                                         download=True, transform=transform)
small_set = torch.utils.data.Subset(train_set, range(1000))
loader = torch.utils.data.DataLoader(small_set, batch_size=100, shuffle=True)

# 2. 一个最简残差块（2 层 3×3 卷积 + ReLU + 残差加和）
class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # 下采样分支（保证残差维度一致）
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)   # 残差分支
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity                 # 残差加和
        return torch.relu(out)          # 最后再激活

# 3. 堆 4 个残差块 → 8 层卷积 + 1 层 FC
class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(          # 32×32 → 16×16
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        # 4 个残差块（通道 16→32→64，空间 16→8→4）
        self.layer1 = BasicBlock(16, 16, stride=1)   # 16×16
        self.layer2 = BasicBlock(16, 32, stride=2)   # 8×8
        self.layer3 = BasicBlock(32, 64, stride=2)   # 4×4
        self.layer4 = BasicBlock(64, 64, stride=1)   # 4×4
        self.pool = nn.AdaptiveAvgPool2d((1, 1))     # 全局平均池化 → 1×1
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(start_dim=1)  # (B,64)
        return self.fc(x)

net = TinyResNet()
print("=== TinyResNet 结构 ===")
print(net)
print()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9)

# 4. 训练 1 个 epoch（10 个 batch）
for batch_idx, (images, labels) in enumerate(loader, 1):
    print(f"----- batch {batch_idx} -----")

    outputs = net(images)
    loss = criterion(outputs, labels)
    print(f"loss = {loss.item():.4f}")

    optimizer.zero_grad()
    loss.backward()

    # 打印每个残差块最后一个卷积层的梯度范数，看残差路径
    for name, p in net.named_parameters():
        if p.grad is not None and 'conv2.weight' in name:  # 每个 block 的第二层卷积
            print(f"  {name:20s} 梯度范数 = {p.grad.norm().item():.6f}")
    print()

    optimizer.step()
    if batch_idx >= 10:
        break

print("=== 结束 ===")
print("梯度从 FC → layer4 → layer3 → layer2 → layer1 传回，残差加法处梯度可跳过直连，"
      "这就是 ResNet 让深层网络好训练的关键。")
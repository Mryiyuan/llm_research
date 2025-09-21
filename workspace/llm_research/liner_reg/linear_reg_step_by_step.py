# linear_reg_step_by_step.py
import numpy as np

# 1. 原始 5 条样本
X = np.array([50, 60, 70, 80, 90], dtype=float).reshape(-1, 1)  # (5,1)
y = np.array([150, 180, 210, 240, 270], dtype=float).reshape(-1, 1)  # (5,1)
print("=== 原始数据 ===")
print("X (面积 ㎡):\n", X.flatten())
print("y (售价 万元):\n", y.flatten())
print()

# 2. 超参数
alpha = 1e-4          # 学习率
epochs = 10           # 只跑 10 轮，方便看过程
np.random.seed(42)    # 固定随机种子，结果可复现
k = np.random.randn() # 随机初始化 k
b = np.random.randn() # 随机初始化 b
print("=== 初始化 ===")
print(f"k = {k:.6f},  b = {b:.6f}")
print(f"学习率 alpha = {alpha}")
print()

# 3. 训练循环
for epoch in range(1, epochs + 1):
    print(f"----- Epoch {epoch} -----")

    # 3.1 前向计算
    y_pred = X * k + b          # 广播，形状 (5,1)
    print("y_pred:\n", y_pred.flatten())

    # 3.2 损失 (MSE)
    error = y_pred - y          # (5,1)
    mse = (error ** 2).mean()
    print("error (y_pred - y):\n", error.flatten())
    print(f"MSE = {mse:.4f}")

    # 3.3 梯度
    #    ∂L/∂k = 2/m * X^T @ (y_pred - y)
    #    ∂L/∂b = 2/m * sum(y_pred - y)
    m = X.shape[0]
    grad_k = 2.0 / m * np.sum(X * error)  # 标量
    grad_b = 2.0 / m * np.sum(error)      # 标量
    print(f"grad_k = {grad_k:.6f},  grad_b = {grad_b:.6f}")

    # 3.4 参数更新
    k -= alpha * grad_k
    b -= alpha * grad_b
    print(f"更新后  k = {k:.6f},  b = {b:.6f}")
    print()

# 4. 最终结果
print("=== 10 轮结束后 ===")
print(f"k 最终 = {k:.6f}  (真实值 3.0)")
print(f"b 最终 = {b:.6f}  (真实值 0.0)")
# multi_linear_reg_step_by_step.py
import numpy as np

# 1. 5 条样本，3 个特征
X = np.array([[50, 1, 5],
              [60, 2, 10],
              [70, 2, 3],
              [80, 3, 7],
              [90, 3, 2]], dtype=float)          # (5,3)
y = np.array([150, 200, 240, 300, 350],
             dtype=float).reshape(-1, 1)        # (5,1)

print("=== 原始数据 ===")
print("X (面积㎡ 卧室 房龄):\n", X)
print("y (售价万元):\n", y.flatten())
print()

# 2. 超参数
alpha = 1e-5          # 学习率（特征尺度不同，调小一点）
epochs = 10
np.random.seed(42)
w = np.random.randn(3, 1) * 0.1   # (3,1)
b = 0.0
print("=== 初始化 ===")
print("w 形状=", w.shape, "\nw=\n", w.flatten())
print(f"b = {b}")
print(f"学习率 alpha = {alpha}")
print()

# 3. 训练循环
for epoch in range(1, epochs + 1):
    print(f"----- Epoch {epoch} -----")

    # 3.1 前向
    y_pred = X @ w + b          # (5,1)
    print("y_pred:\n", y_pred.flatten())

    # 3.2 误差 & MSE
    error = y_pred - y            # (5,1)
    mse = (error ** 2).mean()
    print("error (y_pred - y):\n", error.flatten())
    print(f"MSE = {mse:.4f}")

    # 3.3 梯度
    m = X.shape[0]
    grad_w = 2.0 / m * X.T @ error   # (3,1)
    grad_b = 2.0 / m * np.sum(error)  # 标量
    print("grad_w:\n", grad_w.flatten())
    print(f"grad_b = {grad_b:.6f}")

    # 3.4 更新
    w -= alpha * grad_w
    b -= alpha * grad_b
    print("更新后 w:\n", w.flatten())
    print(f"更新后 b = {b:.6f}")
    print()

# 4. 最终结果
print("=== 10 轮结束后 ===")
print("最终 w:\n", w.flatten())
print(f"最终 b = {b:.6f}")

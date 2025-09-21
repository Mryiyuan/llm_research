# add_vs_concat_step_by_step.py
import torch
import torch.nn as nn

torch.manual_seed(42)

# 1. 造一对同形状张量，requires_grad=True 方便看梯度
a = torch.randn(2, 4, 4, requires_grad=True)   # (2,4,4)
b = torch.randn(2, 4, 4, requires_grad=True)   # (2,4,4)

print("=== 原始张量 ===")
print("a =\n", a[0, 0], "\nb =\n", b[0, 0])
print("a.shape =", a.shape, "  b.shape =", b.shape)
print()

# 2. ADD：逐元素相加 → 形状不变
add_out = a + b
print("=== ADD 结果 ===")
print("add_out = a + b\n", add_out[0, 0])
print("add_out.shape =", add_out.shape)
# 造个简单损失，让梯度流回来
loss_add = add_out.sum()
loss_add.backward(retain_graph=True)
print("ADD 梯度 norm：‖∂loss/∂a‖ =", a.grad.norm().item(),
      "  ‖∂loss/∂b‖ =", b.grad.norm().item())
print()

# 3. CONCAT：沿通道维堆叠 → 通道翻倍
# 先清梯度，避免 add 的梯度混在一起
a.grad = None
b.grad = None
cat_out = torch.cat([a, b], dim=0)   # 沿 batch 维拼，形状 (4,4,4)
print("=== CONCAT 结果 ===")
print("cat_out = torch.cat([a,b], dim=0)\n", cat_out[:, 0, 0])  # 只看第一通道
print("cat_out.shape =", cat_out.shape)
loss_cat = cat_out.sum()
loss_cat.backward()
print("CONCAT 梯度 norm：‖∂loss/∂a‖ =", a.grad.norm().item(),
      "  ‖∂loss/∂b‖ =", b.grad.norm().item())
print()

# 4. 一句话总结
print("=== 一句话 ===")
print("ADD：形状不变，数值相加，梯度各自为 1。")
print("CONCAT：指定维度变长，数值原封不动，梯度也是 1（但形状拼起来）。")
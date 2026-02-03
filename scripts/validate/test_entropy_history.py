"""
测试generate_mask_order中的熵历史记录
"""

import numpy as np
from datasets.DMDataset import DMDataset
from generate_mask_order import compute_acquisition_order

# 加载数据集
print("加载数据集...")
dataset = DMDataset('./datasets/体质.xlsx')
print(f"数据集大小: {len(dataset)} 样本 × {dataset.scaled_data.shape[1]} 特征\n")

# 测试样本0
sample_idx = 0

print("="*70)
print("测试：compute_acquisition_order的熵追踪")
print("="*70)

order, entropy_history, selected_dims = compute_acquisition_order(
    dataset, 
    sample_idx=0, 
    max_features=68,  # 明确指定68
    verbose=False, 
    track_entropy=True
)

print(f"生成的order数组长度: {len(order)}")
print(f"熵历史记录长度: {len(entropy_history)}")
print(f"选择的维度数量: {len(selected_dims)}")

print(f"\n初始熵（仅维度0）: {entropy_history[0]:.4f}")
print(f"最终熵: {entropy_history[-1]:.4f}")
print(f"熵减少量: {entropy_history[0] - entropy_history[-1]:.4f}")
print(f"熵减少率: {(entropy_history[0] - entropy_history[-1]) / entropy_history[0] * 100:.2f}%")

# 检查循环次数
print(f"\n贪心循环执行次数: {len(selected_dims) - 1}")  # -1因为维度0不在循环中
print(f"理论应该执行: 67次（range(1, 68)）")

# 检查最后几步
print("\n最后10步的熵变化：")
for i in range(max(0, len(entropy_history)-10), len(entropy_history)):
    if i < len(selected_dims):
        print(f"  步骤{i}: 选择维度{selected_dims[i]:2d}, 熵={entropy_history[i]:.4f}")

# 检查是否所有维度都被选择了
print(f"\n所有维度是否都被选择: {len(set(selected_dims)) == 68}")
print(f"实际选择的唯一维度数: {len(set(selected_dims))}")

# 检查order数组
unique_orders = np.unique(order)
print(f"\norder数组中的唯一值: {len(unique_orders)}")
print(f"order范围: [{order.min()}, {order.max()}]")

# 找出哪个维度的order值最大
max_order_dim = np.argmax(order)
print(f"最后被选择的维度: {max_order_dim}, order值={order[max_order_dim]}")

print("\n" + "="*70)
print("问题诊断")
print("="*70)

print("\n代码逻辑：")
print("  for iteration in range(1, min(max_features, n_features)):")
print("  即 range(1, 68)")
print("  这会执行67次迭代（iteration = 1, 2, ..., 67）")
print("  加上初始的维度0，总共选择了68个维度")
print("\n但是：")
print(f"  entropy_history长度 = {len(entropy_history)}")
print(f"  如果=68: 包含初始熵 + 67次迭代后的熵")
print(f"  如果=69: 可能有额外的记录")

# 手动验证最后一步
print("\n手动验证：当67个维度已知（只剩1个未知）时的熵")
known_mask = np.zeros(68, dtype=np.int32)
for i, dim in enumerate(selected_dims[:67]):  # 前67个选择的维度
    known_mask[dim] = -1

sample = dataset.scaled_data[sample_idx]
result = dataset.compute_entropy_reduction(
    sample=sample,
    known_mask=known_mask,
    min_samples=10,
    similarity_threshold=0.95
)

print(f"当67个维度已知时：")
print(f"  当前整体熵: {result['current_entropy']:.4f}")
print(f"  未知维度数: {len(result['baseline_entropies'])}")
print(f"  未知维度: {list(result['baseline_entropies'].keys())}")

# 所有68个维度都已知
known_mask_all = np.full(68, -1, dtype=np.int32)
result_all = dataset.compute_entropy_reduction(
    sample=sample,
    known_mask=known_mask_all,
    min_samples=10,
    similarity_threshold=0.95
)
print(f"\n当68个维度都已知时：")
print(f"  当前整体熵: {result_all['current_entropy']:.4f}")
print(f"  未知维度数: {len(result_all['baseline_entropies'])}")

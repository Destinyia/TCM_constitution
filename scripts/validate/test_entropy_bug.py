"""
测试compute_entropy_reduction()的bug
"""

import numpy as np
from datasets.DMDataset import DMDataset

# 加载数据集
dataset = DMDataset('./datasets/体质.xlsx')

# 测试样本0
sample = dataset.scaled_data[0]
known_mask = np.zeros(68, dtype=np.int32)
known_mask[0] = -1  # 维度0已知

print("="*80)
print("测试样本0的第一次迭代")
print("="*80)

# 计算熵减少量（使用与generate/verify相同的参数）
result = dataset.compute_entropy_reduction(
    sample=sample, 
    known_mask=known_mask, 
    min_samples=10, 
    similarity_threshold=0.95
)

print(f"\n当前整体熵: {result['current_entropy']:.6f}")
print(f"匹配样本数: {result['n_samples']}")

# 统计
reductions = result['reductions']
zero_count = sum(1 for r in reductions.values() if r == 0.0)
positive_count = sum(1 for r in reductions.values() if r > 0.0)

print(f"\n熵减少量统计:")
print(f"  =0的维度数: {zero_count}")
print(f"  >0的维度数: {positive_count}")
print(f"  总维度数: {len(reductions)}")

# 前10个最优维度
sorted_dims = sorted(reductions.items(), key=lambda x: x[1], reverse=True)[:10]
print(f"\n前10个最优维度:")
for dim, reduction in sorted_dims:
    print(f"  维度{dim} ({dataset.column_names[dim]}): {reduction:.6f}")

# 检查维度26（mask_order中实际选择的）
actual_selected = 26
print(f"\n实际选择的维度{actual_selected}:")
print(f"  名称: {dataset.column_names[actual_selected]}")
print(f"  熵减少量: {reductions.get(actual_selected, 'N/A'):.6f}")

# 找出所有熵减少量=0的维度
zero_dims = [dim for dim, r in reductions.items() if r == 0.0]
print(f"\n熵减少量=0的维度（前20个）:")
for dim in zero_dims[:20]:
    print(f"  维度{dim}: {dataset.column_names[dim]}")

print("\n" + "="*80)
print("结论分析")
print("="*80)

if zero_count > 0:
    print(f"⚠️ 发现bug: {zero_count}个维度的熵减少量被强制设为0")
    print(f"这些维度实际上可能会导致熵增加！")
    print(f"贪心算法会在这{zero_count}个维度中随机选择，导致次优结果。")
else:
    print("✓ 所有维度的熵减少量都>0，算法正常")

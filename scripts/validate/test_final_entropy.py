"""
测试为什么所有维度已知后熵不为0

关键问题：我们计算的是什么熵？
- 当前实现：给定当前样本的已知维度，预测**相似样本集合**中未知维度的条件熵
- 理想情况：给定当前样本的所有维度，当前样本的不确定性应该是0

但是算法逻辑是：
1. 用当前样本的已知维度找到相似样本
2. 计算这些相似样本的未知维度的熵
3. 即使当前样本所有维度都已知，相似样本之间仍有差异
"""

import numpy as np
from datasets.DMDataset import DMDataset

# 加载数据集
print("加载数据集...")
dataset = DMDataset('./datasets/体质.xlsx')
print(f"数据集大小: {len(dataset)} 样本 × {dataset.scaled_data.shape[1]} 特征\n")

# 选择样本0进行测试
sample_idx = 0
sample = dataset.scaled_data[sample_idx]

print("="*70)
print("测试1：仅知道维度0")
print("="*70)
known_mask_1 = np.zeros(68, dtype=np.int32)
known_mask_1[0] = -1  # 只有维度0已知

result_1 = dataset.compute_entropy_reduction(
    sample=sample,
    known_mask=known_mask_1,
    min_samples=10,
    similarity_threshold=0.95
)

print(f"当前整体熵: {result_1['current_entropy']:.4f}")
print(f"相似样本数: {result_1['n_samples']}")
print(f"平均相似度: {result_1['avg_similarity']:.4f}")
print(f"未知维度数: {len(result_1['baseline_entropies'])}")


print("\n" + "="*70)
print("测试2：知道前10个维度")
print("="*70)
known_mask_2 = np.zeros(68, dtype=np.int32)
known_mask_2[:10] = -1  # 前10个维度已知

result_2 = dataset.compute_entropy_reduction(
    sample=sample,
    known_mask=known_mask_2,
    min_samples=10,
    similarity_threshold=0.95
)

print(f"当前整体熵: {result_2['current_entropy']:.4f}")
print(f"相似样本数: {result_2['n_samples']}")
print(f"平均相似度: {result_2['avg_similarity']:.4f}")
print(f"未知维度数: {len(result_2['baseline_entropies'])}")


print("\n" + "="*70)
print("测试3：所有维度都已知")
print("="*70)
known_mask_all = np.full(68, -1, dtype=np.int32)  # 所有维度已知

result_all = dataset.compute_entropy_reduction(
    sample=sample,
    known_mask=known_mask_all,
    min_samples=10,
    similarity_threshold=0.95
)

print(f"当前整体熵: {result_all['current_entropy']:.4f}")
print(f"相似样本数: {result_all['n_samples']}")
print(f"未知维度数: {len(result_all['baseline_entropies'])}")

print("\n" + "="*70)
print("分析：为什么所有维度已知后熵不为0？")
print("="*70)

# 直接调用compute_conditional_entropy_tensor查看详情
print("\n使用所有维度作为条件找相似样本：")
known_indices = list(range(68))
known_values = sample.tolist()

entropy_tensor, n_samples, avg_similarity = dataset.compute_conditional_entropy_tensor(
    known_indices=known_indices,
    known_values=known_values,
    min_samples=10,
    similarity_threshold=0.95
)

print(f"找到的相似样本数: {n_samples}")
print(f"平均相似度: {avg_similarity:.4f}")

# 检查返回的tensor
non_negative = (entropy_tensor[0] >= 0).sum().item()
print(f"非负熵的维度数: {non_negative}")

if n_samples > 0:
    print("\n问题根源：")
    print("1. 当前实现用样本0的所有68个维度去找相似样本")
    print("2. 找到了相似但不完全相同的样本")
    print("3. 计算这些相似样本在各维度上的熵")
    print("4. 即使样本0所有维度都已知，相似样本之间仍有差异")
    print("5. 因此熵不为0")
    print("\n逻辑上的问题：")
    print("- 所有维度已知 → 没有'未知维度'需要预测")
    print("- 但代码仍在计算相似样本集合的熵（而不是当前样本的熵）")
    print("- 应该返回0或者提前终止")
else:
    print("\n所有维度已知后没有未知维度，current_entropy应该是0")


print("\n" + "="*70)
print("建议的修复方案：")
print("="*70)
print("在compute_entropy_reduction()中添加早期终止条件：")
print("if not unknown_indices:")
print("    return {")
print("        'reductions': {},")
print("        'current_entropy': 0.0,  # 所有维度已知，熵为0")
print("        'baseline_entropies': {},")
print("        'n_samples': 0,")
print("        'avg_similarity': 1.0")
print("    }")

import pandas as pd
from DMDataset import DMDataset

# 指定要验证的样本索引
target_index = "596"  # 修改为你想要验证的索引

# 加载原始数据
dataset = DMDataset('./datasets/体质.csv')

# 找到样本在数据中的位置
sample_position = dataset.df.index.get_loc(target_index)

# 获取样本数据
sample_data = dataset.scaled_data[sample_position]

# 重新计算特征获取顺序
known_mask = [0] * 68
sequence = [0]  # 从第0维开始
known_mask[0] = -1

for step in range(1, 68):
    best_features = dataset.get_next_best_feature(
        sample=sample_data,
        known_mask=known_mask,
        top_k=1,
        min_samples=5,
        similarity_threshold=0.95
    )
    
    if best_features:
        next_dim, _, _ = best_features[0]
        known_mask[next_dim] = -1
        sequence.append(next_dim)
    else:
        # 选择第一个未知维度
        unknown_dims = [i for i, mask in enumerate(known_mask) if mask == 0]
        if unknown_dims:
            next_dim = unknown_dims[0]
            known_mask[next_dim] = -1
            sequence.append(next_dim)
        else:
            break

print(f"样本 {target_index} 的特征获取顺序:")
print(sequence)
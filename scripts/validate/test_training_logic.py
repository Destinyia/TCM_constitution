"""
快速测试改进后的训练逻辑
"""
import torch
import torch.nn as nn
from datasets.DMDataset import DMDataset
from models.vqvae import MaskedVQVAE
import pandas as pd
import numpy as np

print('='*70)
print('测试改进后的训练逻辑')
print('='*70)

# 加载数据
print('\n加载数据...')
dataset = DMDataset('./datasets/体质.xlsx')
mask_order_df = pd.read_csv('./datasets/mask_order.csv')

data = torch.FloatTensor(dataset.scaled_data[:10])  # 只取10个样本测试
mask_orders = torch.LongTensor(mask_order_df.values[:10])

print(f'数据形状: {data.shape}')
print(f'Mask orders形状: {mask_orders.shape}')

# 创建模型
print('\n创建模型...')
model = MaskedVQVAE(
    input_dim=68,
    hidden_dim=256,
    num_embeddings=512,
    embedding_dim=64,
    commitment_cost=0.25,
    dropout=0.1
)
print('✓ 模型创建成功')

# 测试前向传播
print('\n测试前向传播...')
n_known = 30
masks = torch.stack([
    (mask_order < n_known).float()
    for mask_order in mask_orders
])

x_recon, pred_scores, pred_logits, vq_loss, perplexity, _ = model(data, masks)

print(f'✓ 前向传播成功')
print(f'  x_recon shape: {x_recon.shape}')
print(f'  pred_scores shape: {pred_scores.shape}')
print(f'  pred_logits shape: {pred_logits.shape}')

# 测试体质得分计算
print('\n测试体质得分计算...')
constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                     '血瘀质', '特禀质', '气郁质', '平和质']

true_scores_list = []
true_labels_list = []

x_np = data.cpu().numpy()
for i in range(2):  # 只测试2个样本
    denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
    result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
    
    # 归一化到0-1
    scores = [result['scores'][name] / 100.0 for name in constitution_names]
    true_scores_list.append(scores)
    
    # 主体质标签
    label = constitution_names.index(result['dominant_constitution'])
    true_labels_list.append(label)
    
    print(f'  样本{i+1}: 主体质={result["dominant_constitution"]} (标签{label})')

true_scores = torch.FloatTensor(true_scores_list)
true_labels = torch.LongTensor(true_labels_list)

print(f'✓ 体质得分计算成功')
print(f'  true_scores shape: {true_scores.shape}')
print(f'  true_labels shape: {true_labels.shape}')
print(f'  Score range: [{true_scores.min():.4f}, {true_scores.max():.4f}]')

# 测试损失计算
print('\n测试损失计算...')

# 特征重构损失
recon_loss = nn.MSELoss()(x_recon[:2], data[:2])
print(f'  重构损失: {recon_loss.item():.4f}')

# 体质得分损失（归一化）
pred_scores_norm = torch.sigmoid(pred_scores[:2])
score_loss = nn.MSELoss()(pred_scores_norm, true_scores)
print(f'  体质得分损失: {score_loss.item():.4f}')
print(f'  Pred scores (sigmoid) range: [{pred_scores_norm.min():.4f}, {pred_scores_norm.max():.4f}]')

# 分类损失
cls_loss = nn.CrossEntropyLoss()(pred_logits[:2], true_labels)
print(f'  分类损失: {cls_loss.item():.4f}')

# 总损失
total_loss = recon_loss + 0.5 * score_loss + 1.0 * cls_loss + vq_loss
print(f'  总损失: {total_loss.item():.4f}')

print('\n✓ 所有测试通过!')
print('='*70)

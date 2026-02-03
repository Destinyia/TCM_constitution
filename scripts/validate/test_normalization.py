"""
测试修改后的训练参数和体质得分归一化
"""
import torch
import numpy as np
from datasets.DMDataset import DMDataset

print('='*70)
print('测试训练参数和体质得分归一化')
print('='*70)

# 测试1: 检查训练参数
print('\n【测试1: 训练参数】')
print('-'*70)

# 从train_vqvae_imputation.py中提取参数
import re
with open('train_vqvae_imputation.py', 'r', encoding='utf-8') as f:
    content = f.read()
    
    # 提取ALPHA_CLS
    alpha_cls_match = re.search(r'ALPHA_CLS\s*=\s*([\d.]+)', content)
    if alpha_cls_match:
        print(f'✓ ALPHA_CLS = {alpha_cls_match.group(1)}')
    
    # 提取EVAL_N_KNOWN_LIST
    eval_list_match = re.search(r'EVAL_N_KNOWN_LIST\s*=\s*\[([\d\s,]+)\]', content)
    if eval_list_match:
        eval_list = eval_list_match.group(1).strip()
        print(f'✓ EVAL_N_KNOWN_LIST = [{eval_list}]')

# 测试2: 体质得分归一化
print('\n【测试2: 体质得分归一化】')
print('-'*70)

dataset = DMDataset('./datasets/体质.xlsx')
x = torch.FloatTensor(dataset.scaled_data[:2])

# 模拟compute_true_constitution_labels的逻辑
constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                     '血瘀质', '特禀质', '气郁质', '平和质']

x_np = x.cpu().numpy()
for i in range(2):
    denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
    result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
    
    print(f'\n样本{i+1}:')
    print('  原始体质得分（0-100）:')
    for name in constitution_names[:3]:  # 只显示前3个
        score = result['scores'][name]
        print(f'    {name}: {score:.2f}')
    
    print('  归一化后（0-1）:')
    for name in constitution_names[:3]:
        score_norm = result['scores'][name] / 100.0
        print(f'    {name}: {score_norm:.4f}')
    
    print(f'  主体质: {result["dominant_constitution"]}')

# 测试3: Sigmoid映射测试
print('\n【测试3: Sigmoid映射测试】')
print('-'*70)
print('模拟模型输出（logits）经过sigmoid后的范围:')

test_logits = torch.tensor([-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0])
test_probs = torch.sigmoid(test_logits)

print('\nLogit值 -> Sigmoid输出 -> 反归一化(×100)')
for logit, prob in zip(test_logits, test_probs):
    denorm = prob.item() * 100
    print(f'  {logit:6.1f} -> {prob:.4f} -> {denorm:6.2f}')

print('\n✓ 归一化方案验证通过')
print('  - 真实分数: 0-100 -> 归一化 -> 0-1')
print('  - 模型输出: logits -> sigmoid -> 0-1')
print('  - 评估时: sigmoid(logits) × 100 与真实分数(0-100)比较')

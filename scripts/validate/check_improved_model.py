import torch
import numpy as np

checkpoint = torch.load('./runs/best_masked_vqvae_improved.pth', map_location='cpu')

print('='*70)
print('改进模型评估结果')
print('='*70)
print(f'最佳Epoch: {checkpoint["epoch"]}')
print(f'最佳准确率(40维): {checkpoint["test_cls_acc"]*100:.2f}%')
print()

eval_results = checkpoint['eval_results']

print('各维度详细结果:')
print('-'*70)
for n_known in sorted(eval_results.keys()):
    result = eval_results[n_known]
    acc = result['cls_acc'] / result['n_samples']
    print(f'\n已知{n_known}维:')
    print(f'  分类准确率: {acc*100:.2f}%')
    print(f'  样本数: {result["n_samples"]}')

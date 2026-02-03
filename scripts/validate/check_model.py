import torch

checkpoint = torch.load('./runs/best_masked_vqvae.pth', map_location='cpu')

print('最佳模型信息:')
print('='*70)
print(f'Epoch: {checkpoint.get("epoch", "N/A")}')
print(f'Checkpoint keys: {list(checkpoint.keys())}')
print()

if 'test_mse' in checkpoint:
    print(f'Test MSE: {checkpoint["test_mse"]:.4f}')
    
if 'test_cls_acc' in checkpoint:
    print(f'Test Classification Accuracy: {checkpoint["test_cls_acc"]*100:.2f}%')
    
if 'eval_results' in checkpoint:
    print('\n评估结果:')
    print('-'*70)
    for n_known, results in checkpoint['eval_results'].items():
        print(f'\n已知{n_known}维:')
        for metric, value in results.items():
            if metric == 'n_samples':
                print(f'  {metric}: {value}')
            elif 'acc' in metric.lower():
                print(f'  {metric}: {value*100:.2f}%')
            else:
                print(f'  {metric}: {value:.4f}')

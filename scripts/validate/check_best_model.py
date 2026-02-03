import torch

checkpoint = torch.load('./runs/best_masked_vqvae.pth')

print("="*70)
print("最佳增强版VQ-VAE模型结果")
print("="*70)
print(f"保存的Epoch: {checkpoint['epoch']}")
print(f"40维准确率（训练监控指标）: {checkpoint['test_cls_acc']*100:.2f}%")
print()
print("各维度准确率:")
for n_k in [20, 40, 50, 60, 67]:
    acc = checkpoint['eval_results'][n_k]['cls_acc'] * 100
    print(f"  {n_k}维: {acc:.2f}%")

print()
print("="*70)
print("对比原始模型（77.01%）:")
original_acc = 77.01
enhanced_acc = checkpoint['eval_results'][67]['cls_acc'] * 100
improvement = enhanced_acc - original_acc
print(f"  原始模型（2层，512码本，64维）: {original_acc:.2f}%")
print(f"  增强模型（4层，1024码本，128维）: {enhanced_acc:.2f}%")
print(f"  提升: +{improvement:.2f}% ({improvement/original_acc*100:.1f}%相对提升)")
print("="*70)

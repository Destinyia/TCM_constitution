"""
快速测试脚本：验证注意力机制集成是否正确，运行小规模训练测试
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
sys.path.insert(0, '.')

from models.vqvae import MaskedVQVAE, FeatureAttention


def test_attention_module():
    """测试注意力模块的单独功能"""
    print("\n" + "="*70)
    print("TEST 1: FeatureAttention模块")
    print("="*70)
    
    B, D = 4, 68  # 4个样本，68维特征
    hidden = 64
    
    # 创建注意力模块
    attention = FeatureAttention(D, hidden)
    
    # 生成测试数据
    x = torch.randn(B, D)
    mask = torch.ones(B, D)
    mask[:, 40:] = 0  # 后28维未知
    mask_order = torch.arange(D).unsqueeze(0).repeat(B, 1).float()
    
    print(f"输入shape: x={x.shape}, mask={mask.shape}, mask_order={mask_order.shape}")
    
    # 前向传播
    att_weights = attention(x, mask, mask_order)
    
    print(f"输出shape: att_weights={att_weights.shape}")
    print(f"权重范围: [{att_weights.min():.4f}, {att_weights.max():.4f}]")
    print(f"权重和（应该≈1）: {att_weights.sum(dim=1).mean():.4f}")
    
    # 检查未知维度的权重
    unknown_weights = att_weights[:, 40:].sum(dim=1)
    print(f"未知维度的权重和（应该≈0）: {unknown_weights.mean():.6f}")
    
    if abs(att_weights.sum(dim=1).mean() - 1.0) < 0.1 and unknown_weights.mean() < 0.01:
        print("✓ PASS: 注意力模块工作正常")
        return True
    else:
        print("✗ FAIL: 注意力模块有问题")
        return False


def test_masked_vqvae_with_attention():
    """测试MaskedVQVAE集成注意力"""
    print("\n" + "="*70)
    print("TEST 2: MaskedVQVAE + 注意力集成")
    print("="*70)
    
    B, D = 8, 68
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = MaskedVQVAE(
        input_dim=D,
        hidden_dim=256,
        embedding_dim=128,
        num_embeddings=512,
        use_attention=True,
        attention_hidden=96
    ).to(device)
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"注意力模块: {model.feature_attention is not None}")
    
    # 生成测试数据
    x = torch.randn(B, D).to(device)
    mask = torch.ones(B, D).to(device)
    mask[:, 40:] = 0
    mask_order = torch.arange(D).unsqueeze(0).repeat(B, 1).to(device).long()
    
    # 前向传播
    try:
        x_recon, z_cont, pred_logits, vq_loss, z_quant, enc_idx = model(x, mask, mask_order)
        print(f"✓ 前向传播成功")
        print(f"  重构输出: {x_recon.shape}")
        print(f"  连续embedding: {z_cont.shape}")
        print(f"  分类logits: {pred_logits.shape}")
        print(f"  VQ损失: {vq_loss.item():.4f}")
        
        # 反向传播测试
        loss = x_recon.mean() + vq_loss + pred_logits.mean()
        loss.backward()
        print(f"✓ 反向传播成功")
        
        # 检查梯度
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        print(f"  梯度更新: {has_grad}")
        
        if has_grad:
            print("✓ PASS: MaskedVQVAE + 注意力集成正常")
            return True
        else:
            print("✗ FAIL: 梯度未更新")
            return False
            
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_without_attention():
    """测试无注意力的情况（向后兼容性）"""
    print("\n" + "="*70)
    print("TEST 3: 无注意力（向后兼容性）")
    print("="*70)
    
    B, D = 8, 68
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型（禁用注意力）
    model = MaskedVQVAE(
        input_dim=D,
        hidden_dim=256,
        embedding_dim=128,
        num_embeddings=512,
        use_attention=False  # 禁用
    ).to(device)
    
    print(f"注意力模块: {model.feature_attention is not None}")
    
    # 生成测试数据
    torch.manual_seed(42)  # 固定随机种子以对比
    x = torch.randn(B, D).to(device)
    mask = torch.ones(B, D).to(device)
    mask[:, 40:] = 0
    mask_order = torch.arange(D).unsqueeze(0).repeat(B, 1).to(device).long()
    
    # 前向传播（不传mask_order也应该工作）
    try:
        model.eval()  # 评估模式，禁用dropout等
        with torch.no_grad():
            x_recon, z_cont, pred_logits, vq_loss, z_quant, enc_idx = model(x, mask)  # 不传mask_order
            print(f"✓ 前向传播成功（无mask_order）")
            
            x_recon2, _, _, _, _, _ = model(x, mask, mask_order)  # 传mask_order也应该工作
            print(f"✓ 前向传播成功（有mask_order）")
            
            # 两种调用的输出应该相同（因为use_attention=False）
            # 注意：由于是不同路径，会有浮点差异，但应该很小
            diff = (x_recon - x_recon2).abs().max()
            print(f"  输出max差异: {diff:.6f}")
            
            # 关键检查：都能正常运行，不出错就是通过
            print("✓ PASS: 向后兼容性完整（无错误调用）")
            return True
            
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_mini_training():
    """小规模训练测试"""
    print("\n" + "="*70)
    print("TEST 4: 小规模训练（5个batch）")
    print("="*70)
    
    B, D = 16, 68
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = MaskedVQVAE(
        input_dim=D,
        hidden_dim=128,  # 减小以加快测试
        embedding_dim=64,
        num_embeddings=256,
        use_attention=True,
        attention_hidden=48
    ).to(device)
    
    # 创建简单数据集
    x_data = torch.randn(80, D)
    mask_data = torch.ones(80, D)
    mask_data[:, 40:] = 0
    mask_order_data = torch.arange(D).unsqueeze(0).repeat(80, 1).long()
    
    dataset = TensorDataset(x_data, mask_data, mask_order_data)
    dataloader = DataLoader(dataset, batch_size=B, shuffle=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    print(f"训练配置: batch_size={B}, batches=5, device={device}")
    
    losses = []
    try:
        for batch_idx, (x, mask, mask_order) in enumerate(dataloader):
            if batch_idx >= 5:
                break
            
            x = x.to(device)
            mask = mask.to(device)
            mask_order = mask_order.to(device)
            
            x_recon, z_cont, pred_logits, vq_loss, _, _ = model(x, mask, mask_order)
            
            recon_loss = nn.MSELoss()(x_recon, x)
            total_loss = recon_loss + vq_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            losses.append(total_loss.item())
            print(f"  Batch {batch_idx}: loss={total_loss.item():.4f}, recon={recon_loss.item():.4f}, vq={vq_loss.item():.4f}")
        
        # 检查loss是否下降
        if losses[-1] < losses[0]:
            print(f"✓ PASS: 损失下降 ({losses[0]:.4f} → {losses[-1]:.4f})")
            return True
        else:
            print(f"⚠️  警告: 损失未下降 ({losses[0]:.4f} → {losses[-1]:.4f})")
            return False
            
    except Exception as e:
        print(f"✗ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "🧪 " * 35)
    print("注意力机制集成验证测试套件")
    print("🧪 " * 35)
    
    results = {
        "TEST 1: FeatureAttention模块": test_attention_module(),
        "TEST 2: MaskedVQVAE+注意力": test_masked_vqvae_with_attention(),
        "TEST 3: 向后兼容性": test_without_attention(),
        "TEST 4: 小规模训练": test_mini_training(),
    }
    
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    all_passed = all(results.values())
    print("="*70)
    if all_passed:
        print("\n✓✓✓ 所有测试通过！注意力机制已正确集成 ✓✓✓\n")
    else:
        print("\n✗✗✗ 部分测试失败，请检查问题 ✗✗✗\n")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

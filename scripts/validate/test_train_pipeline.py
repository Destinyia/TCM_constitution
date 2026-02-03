"""
快速测试训练脚本（少量epoch和数据）
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import pandas as pd
import numpy as np
from models.vqvae import MaskedVQVAE
from datasets.DMDataset import DMDataset
from train_vqvae_imputation import MaskedDataset, create_training_mask, create_evaluation_mask, compute_losses


def quick_test():
    """快速测试训练流程"""
    print("="*70)
    print("快速测试训练流程")
    print("="*70)
    
    # 加载少量数据
    dataset = DMDataset('./datasets/体质.xlsx')
    mask_order_df = pd.read_csv('./datasets/mask_order.csv')
    
    # 只用前100个样本
    data = dataset.scaled_data[:100]
    mask_orders = mask_order_df.values[:100]
    
    print(f"数据: {data.shape}")
    print()
    
    # 创建数据集
    full_dataset = MaskedDataset(data, mask_orders)
    train_dataset, test_dataset = random_split(full_dataset, [80, 20])
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    print(f"训练集: 80, 测试集: 20")
    print()
    
    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    model = MaskedVQVAE(
        input_dim=68,
        hidden_dim=128,
        num_embeddings=256,
        embedding_dim=32,
        commitment_cost=0.25,
        dropout=0.1
    ).to(device)
    
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    print()
    
    # 测试训练一个batch
    print("测试训练一个batch...")
    model.train()
    
    batch_data, batch_mask_orders = next(iter(train_loader))
    batch_data = batch_data.to(device)
    batch_mask_orders = batch_mask_orders.to(device)
    
    print(f"  Batch数据: {batch_data.shape}")
    print(f"  Batch mask orders: {batch_mask_orders.shape}")
    
    # 创建mask
    n_known = 30
    n_random_mask = 5
    batch_masks = torch.stack([
        create_training_mask(order, n_known, n_random_mask)
        for order in batch_mask_orders
    ]).to(device)
    
    print(f"  已知维度数 (平均): {batch_masks.sum(dim=1).mean().item():.1f}")
    print()
    
    # 前向传播
    print("前向传播...")
    x_recon, vq_loss, perplexity, encodings = model(batch_data, batch_masks)
    
    print(f"  重构输出: {x_recon.shape}")
    print(f"  VQ损失: {vq_loss.item():.4f}")
    print(f"  Perplexity: {perplexity.item():.2f}")
    print()
    
    # 计算损失
    print("计算损失...")
    losses = compute_losses(model, batch_data, batch_masks, x_recon, vq_loss)
    
    for key, value in losses.items():
        print(f"  {key}: {value.item():.4f}")
    print()
    
    # 反向传播
    print("反向传播...")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    losses['total_loss'].backward()
    optimizer.step()
    print("  ✓ 反向传播成功")
    print()
    
    # 测试评估
    print("测试评估...")
    model.eval()
    
    with torch.no_grad():
        eval_masks = torch.stack([
            create_evaluation_mask(order, 30)
            for order in batch_mask_orders
        ]).to(device)
        
        x_recon, _, _, _ = model(batch_data, eval_masks)
        
        mse = nn.MSELoss()(x_recon, batch_data)
        mae = nn.L1Loss()(x_recon, batch_data)
        
        unknown_mask = 1 - eval_masks
        n_unknown = unknown_mask.sum()
        mse_unknown = nn.MSELoss(reduction='sum')(
            x_recon * unknown_mask, batch_data * unknown_mask
        ) / n_unknown
        
        print(f"  MSE (全部): {mse.item():.4f}")
        print(f"  MAE (全部): {mae.item():.4f}")
        print(f"  MSE (未知): {mse_unknown.item():.4f}")
    
    print()
    print("="*70)
    print("✓ 所有测试通过！训练流程正常")
    print("="*70)


if __name__ == '__main__':
    quick_test()

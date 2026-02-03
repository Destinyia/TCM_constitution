import torch
# import torch.nn as nn
import torch.nn.functional as F
# import math
from datasets.DMDataset import DMDataset
from models.vae import VAE

if __name__ == '__main__':
    
    # 初始化数据集
    dataset = DMDataset('./datasets/体质.xlsx')
    
    # 使用推荐配置创建VAE
    model = VAE(input_dim=68, hidden_dims=[64, 48, 32], latent_dim=20)
    
    # 测试前向传播
    batch_size = 32
    sample_batch = torch.stack([dataset[i] for i in range(batch_size)])
    
    print(f"数据集样本形状: {sample_batch.shape}")
    
    # 创建随机掩码模拟缺失值
    mask = torch.bernoulli(torch.ones_like(sample_batch) * 0.7)
    
    # 前向传播
    x_recon, recon_loss, kl_loss, z = model(sample_batch, mask)
    
    print(f"输入形状: {sample_batch.shape}")
    print(f"重建形状: {x_recon.shape}")
    print(f"潜在变量形状: {z.shape}")
    print(f"重建损失: {recon_loss.item():.4f}")
    print(f"KL损失: {kl_loss.item():.4f}")
    print(f"总损失: {(recon_loss + kl_loss).item():.4f}")
    
    # 测试缺失值预测
    x_complete = model.predict_missing(sample_batch, mask)
    
    # 计算重建精度
    known_mse = F.mse_loss(x_recon * mask, sample_batch * mask)
    missing_mse = F.mse_loss(x_recon * (1-mask), sample_batch * (1-mask)) if (1-mask).sum() > 0 else torch.tensor(0.0)
    
    print(f"已知特征重建MSE: {known_mse.item():.4f}")
    print(f"缺失特征预测MSE: {missing_mse.item():.4f}")
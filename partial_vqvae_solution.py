"""
VQ-VAE用于缺失值预测的可行性分析与改进方案

当前VQ-VAE模型结构：
- Encoder: input_dim → hidden_dim → hidden_dim//2 → embedding_dim
- VectorQuantizer: 离散化瓶颈
- Decoder: embedding_dim → hidden_dim//2 → hidden_dim → input_dim

核心问题：
1. 当前模型要求完整的68维输入
2. 无法处理部分观测（前N维已知，后M维未知）
3. 无法指导模型"基于已知维度推断未知维度"

改进方案：
"""

import torch
from torch import nn
import torch.nn.functional as F


class PartialVQVAE(nn.Module):
    """
    支持部分观测输入的VQ-VAE
    
    核心思想：
    1. 输入包含两部分：(观测值, mask)
    2. Encoder学习从部分观测到完整潜在表示的映射
    3. Decoder重构完整的68维输出（包括未观测维度）
    
    训练策略：
    - 随机mask部分维度（根据mask_order.csv的顺序）
    - 损失函数：
      a. 重构损失（所有维度）
      b. 更高权重给未观测维度的重构
      c. VQ损失
    """
    
    def __init__(self, input_dim=68, hidden_dim=128, num_embeddings=512, 
                 embedding_dim=64, commitment_cost=0.25):
        super().__init__()
        
        self.input_dim = input_dim
        
        # Encoder: 同时编码观测值和mask信息
        # 输入: [B, input_dim * 2] (观测值 + mask)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),  # *2 因为拼接了mask
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, embedding_dim),
        )
        
        # Vector Quantizer
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        
        # Decoder: 从离散潜在向量重构完整输出
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, input_dim),
        )
        
    def forward(self, x, mask):
        """
        Args:
            x: [B, input_dim] 输入数据（未观测位置用0填充）
            mask: [B, input_dim] 1表示已观测，0表示未观测
            
        Returns:
            x_recon: [B, input_dim] 重构的完整数据
            vq_loss: VQ损失
            perplexity: codebook使用率
            encodings: 离散编码
        """
        # 拼接观测值和mask
        masked_x = x * mask  # 确保未观测位置为0
        encoder_input = torch.cat([masked_x, mask], dim=-1)  # [B, input_dim*2]
        
        # 编码
        z_e = self.encoder(encoder_input)
        
        # 向量量化
        z_q, vq_loss, perplexity, encodings = self.vq(z_e)
        
        # 解码
        x_recon = self.decoder(z_q)
        
        return x_recon, vq_loss, perplexity, encodings


class VectorQuantizer(nn.Module):
    """向量量化层（复用原始实现）"""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        self.commitment_cost = commitment_cost

    def forward(self, inputs):
        # Flatten input
        flat_input = inputs.view(-1, self.embedding_dim)
        
        # Calculate distances
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self.embedding.weight.t()))
        
        # Encoding
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, 
                               device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # Quantize
        quantized = torch.matmul(encodings, self.embedding.weight).view(inputs.shape)
        
        # Loss
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        # Straight-through estimator
        quantized = inputs + (quantized - inputs).detach()
        
        # Perplexity
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        encoding_indices = torch.argmax(encodings, dim=1)
        
        return quantized, loss, perplexity, encoding_indices


def train_partial_vqvae(model, dataset, mask_order_df, epochs=100, device='cuda'):
    """
    训练支持部分观测的VQ-VAE
    
    训练策略：
    1. 每个batch随机选择观测维度数量 k ~ Uniform(10, 68)
    2. 根据mask_order选择前k个维度作为观测
    3. 损失函数：
       - 重构损失（全部维度）
       - 额外权重给未观测维度（鼓励推断能力）
    """
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 准备数据
    X = torch.FloatTensor(dataset.scaled_data).to(device)
    mask_orders = torch.LongTensor(mask_order_df.values).to(device)
    
    dataloader = DataLoader(
        TensorDataset(X, mask_orders),
        batch_size=256,
        shuffle=True
    )
    
    for epoch in range(epochs):
        total_loss = 0
        total_recon_loss = 0
        total_vq_loss = 0
        
        for batch_x, batch_order in dataloader:
            # 随机选择观测维度数量
            k = torch.randint(10, 69, (1,)).item()  # 10到68之间
            
            # 生成mask
            mask = (batch_order < k).float()  # [B, 68]
            
            # 前向传播
            x_recon, vq_loss, perplexity, _ = model(batch_x, mask)
            
            # 重构损失（所有维度）
            recon_loss_all = F.mse_loss(x_recon, batch_x)
            
            # 未观测维度的重构损失（额外权重）
            unobserved_mask = 1 - mask
            recon_loss_unobserved = F.mse_loss(
                x_recon * unobserved_mask, 
                batch_x * unobserved_mask
            )
            
            # 总损失
            recon_loss = recon_loss_all + 2.0 * recon_loss_unobserved
            loss = recon_loss + vq_loss
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_vq_loss += vq_loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(dataloader)
            avg_recon = total_recon_loss / len(dataloader)
            avg_vq = total_vq_loss / len(dataloader)
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Recon: {avg_recon:.4f} | "
                  f"VQ: {avg_vq:.4f}")
    
    return model


def predict_missing_values(model, observed_data, mask, device='cuda'):
    """
    使用训练好的模型预测缺失值
    
    Args:
        model: 训练好的PartialVQVAE
        observed_data: [B, input_dim] 观测值（未观测位置填0）
        mask: [B, input_dim] 1表示已观测，0表示未观测
        
    Returns:
        predictions: [B, input_dim] 完整预测（包括已知和推断的维度）
    """
    model.eval()
    with torch.no_grad():
        observed_data = observed_data.to(device)
        mask = mask.to(device)
        
        x_recon, _, _, _ = model(observed_data, mask)
        
    return x_recon


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    from datasets.DMDataset import DMDataset
    
    print("="*70)
    print("VQ-VAE缺失值预测方案")
    print("="*70)
    print()
    
    print("【方案概述】")
    print("1. 模型输入: (观测值, mask) → 拼接为 [B, 136]")
    print("2. Encoder: 从部分观测学习完整潜在表示")
    print("3. VQ: 离散化瓶颈，学习数据的离散原型")
    print("4. Decoder: 重构完整68维输出")
    print()
    
    print("【训练策略】")
    print("- 随机mask策略: 每个batch随机选择k维(10≤k≤68)已知")
    print("- 根据mask_order.csv选择前k维作为观测")
    print("- 损失函数: 重构损失(全部) + 2×重构损失(未观测) + VQ损失")
    print()
    
    print("【推理流程】")
    print("步骤1: 使用信息熵贪心策略获取前N维特征")
    print("       - N=34时可解释80%信息")
    print("       - N=49时可解释90%信息")
    print("步骤2: 将前N维+mask输入模型")
    print("步骤3: 模型输出完整68维预测")
    print("步骤4: 基于完整特征预测体质得分")
    print()
    
    print("【优势】")
    print("✓ 自然处理缺失值（mask机制）")
    print("✓ 学习数据分布（VQ离散化）")
    print("✓ 可解释性（codebook可视化）")
    print("✓ 灵活推断（支持任意观测维度数）")
    print()
    
    print("【实现建议】")
    print("1. 数据准备: 加载mask_order.csv")
    print("2. 模型初始化: PartialVQVAE(input_dim=68, hidden_dim=128, ...)")
    print("3. 训练: train_partial_vqvae(model, dataset, mask_order_df)")
    print("4. 评估: 在测试集上评估不同k值下的重构误差")
    print("5. 体质预测: 使用重构的完整特征训练分类器")
    print()
    
    print("="*70)
    print("测试模型结构...")
    print("="*70)
    
    # 测试模型
    model = PartialVQVAE(
        input_dim=68,
        hidden_dim=128,
        num_embeddings=512,
        embedding_dim=64
    )
    
    # 模拟输入
    batch_size = 16
    x = torch.randn(batch_size, 68)
    mask = torch.zeros(batch_size, 68)
    mask[:, :34] = 1  # 前34维已知（80%信息）
    
    x_recon, vq_loss, perplexity, encodings = model(x, mask)
    
    print(f"✓ 输入形状: {x.shape}")
    print(f"✓ Mask形状: {mask.shape} (已知维度: {mask[0].sum().item():.0f}/68)")
    print(f"✓ 输出形状: {x_recon.shape}")
    print(f"✓ VQ损失: {vq_loss.item():.4f}")
    print(f"✓ Perplexity: {perplexity.item():.2f}")
    print()
    
    print("模型结构验证成功！")
    print("下一步: 使用真实数据训练模型")

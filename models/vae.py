import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class VAE(nn.Module):
    def __init__(self, input_dim=68, hidden_dims=None, latent_dim=20, dropout_rate=0.2):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # 根据样本量和输入维度计算合理的网络深度和宽度
        if hidden_dims is None:
            # 计算合理的网络结构
            hidden_dims = self._calculate_optimal_architecture(input_dim, latent_dim, n_samples=7000)
        self.hidden_dims = hidden_dims  # 新增这行
        
        print(f"VAE架构: 输入维度={input_dim}, 隐藏层={hidden_dims}, 潜在维度={latent_dim}")
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder (对称结构)
        decoder_layers = []
        hidden_dims_reverse = hidden_dims[::-1]  # 反转隐藏层维度
        prev_dim = latent_dim
        for i, h_dim in enumerate(hidden_dims_reverse):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = h_dim
        
        decoder_layers.append(nn.Linear(hidden_dims_reverse[-1], input_dim))
        decoder_layers.append(nn.Sigmoid())  # 输出在[0,1]范围内
        
        self.decoder = nn.Sequential(*decoder_layers)
        
    def _calculate_optimal_architecture(self, input_dim, latent_dim, n_samples=7000):
        """
        根据输入维度和样本量计算合理的网络架构
        参考规则:
        - 隐藏层维度: 在输入维度和潜在维度之间平滑过渡
        - 网络深度: 基于样本复杂度和VC维度考虑
        - 参数数量: 控制在样本数的1/10到1/100之间
        """
        # 计算建议的隐藏层数量 (2-4层)
        n_layers = max(2, min(4, int(math.log2(input_dim)) - 1))
        
        # 计算每层的维度 (几何级数递减)
        hidden_dims = []
        for i in range(n_layers):
            # 从输入维度平滑过渡到潜在维度
            ratio = (i + 1) / (n_layers + 1)
            dim = int(input_dim * (1 - ratio) + latent_dim * ratio)
            hidden_dims.append(dim)
        
        # 调整维度确保网络不会太小
        hidden_dims = [max(dim, 32) for dim in hidden_dims]
        
        # 计算总参数数量
        total_params = self._estimate_parameters(input_dim, hidden_dims, latent_dim)
        samples_per_param = n_samples / total_params if total_params > 0 else 0
        
        print(f"网络架构分析:")
        print(f"  - 隐藏层数: {n_layers}")
        print(f"  - 隐藏维度: {hidden_dims}")
        print(f"  - 估计参数量: {total_params:,}")
        print(f"  - 样本/参数比: {samples_per_param:.2f}")
        
        # 如果样本参数比太低，减小网络规模
        if samples_per_param < 5:
            print("警告: 样本参数比较低，考虑减小网络规模")
            # 减小隐藏层维度
            hidden_dims = [dim // 2 for dim in hidden_dims]
        
        return hidden_dims
    
    def _estimate_parameters(self, input_dim, hidden_dims, latent_dim):
        """估计模型参数数量"""
        params = 0
        prev_dim = input_dim
        
        # 编码器参数
        for h_dim in hidden_dims:
            params += (prev_dim + 1) * h_dim  # 权重 + 偏置
            params += h_dim * 2  # BatchNorm参数 (gamma + beta)
            prev_dim = h_dim
        
        # 潜在层参数
        params += (hidden_dims[-1] + 1) * latent_dim * 2  # mu和logvar
        
        # 解码器参数
        hidden_dims_reverse = hidden_dims[::-1]
        prev_dim = latent_dim
        for h_dim in hidden_dims_reverse:
            params += (prev_dim + 1) * h_dim
            params += h_dim * 2  # BatchNorm
            prev_dim = h_dim
        
        # 输出层
        params += (hidden_dims_reverse[-1] + 1) * input_dim
        
        return params
    
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x, mask=None, alpha=0.5):
        """
        Args:
            x: input tensor [batch_size, 68]
            mask: binary mask [batch_size, 68], 1表示已知，0表示缺失
        """
        device = x.device
        if mask is not None:
            # 用0填充缺失值，但编码时只考虑已知特征
            random_fill = torch.rand_like(x)  # [0,1]均匀随机
            x_masked = x * mask + random_fill * (1 - mask)
        else:
            x_masked = x
            mask = torch.ones_like(x)
        
        mu, logvar = self.encode(x_masked)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        
        # 计算三种损失
    
        # 1. 已知特征重建损失 (原有的)
        known_recon_loss = F.mse_loss(x_recon * mask, x * mask, reduction='sum') / (mask.sum() + 1e-8)
        
        # 2. 缺失值预测损失 (新增的关键！)
        unknown_mask = 1 - mask
        if unknown_mask.sum() > 0:
            unknown_pred_loss = F.mse_loss(x_recon * unknown_mask, x * unknown_mask, 
                                        reduction='sum') / (unknown_mask.sum() + 1e-8)
        else:
            unknown_pred_loss = torch.tensor(0.0, device=device)
        
        # 3. KL散度损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        
        # 4. 一致性损失: 鼓励模型对同一数据的完整和缺失版本编码一致
        with torch.no_grad():
            # 用真实完整数据编码
            mu_full, logvar_full = self.encode(x)
        
        consistency_loss = F.mse_loss(mu, mu_full) + F.mse_loss(logvar, logvar_full)
        
        # 总损失 = 已知重建 + 缺失预测 + KL + 一致性
        total_loss = (
            alpha * known_recon_loss +               # 已知特征重建
            (1 - alpha) * unknown_pred_loss +        # 缺失值预测
            0.01 * kl_loss +                         # KL散度 (小权重)
            0.1 * consistency_loss                   # 一致性 (中等权重)
        )
        
        # 返回详细的损失信息
        loss_dict = {
            'total': total_loss,
            'known_recon': known_recon_loss,
            'unknown_pred': unknown_pred_loss,
            'kl': kl_loss,
            'consistency': consistency_loss,
            'recon_ratio': known_recon_loss.item() / (known_recon_loss.item() + unknown_pred_loss.item() + 1e-8)
        }
        
        return x_recon, loss_dict, z
    
    def predict_missing(self, x, mask):
        """
        预测缺失值
        Args:
            x: 包含缺失值的输入 [batch_size, 68]
            mask: 掩码 [batch_size, 68], 1表示已知，0表示缺失
        Returns:
            x_complete: 补全后的完整数据
        """
        with torch.no_grad():
            x_recon, _, _, _ = self.forward(x, mask)
            # 用预测值填充缺失位置
            x_complete = x * mask + x_recon * (1 - mask)
        return x_complete

# 预定义的合理配置
def get_recommended_VAE(input_dim=68, n_samples=7000):
    """获取推荐的VAE配置"""
    
    # 基于经验规则的配置
    if n_samples < 5000:
        # 小样本配置
        hidden_dims = [48, 32]
        latent_dim = 16
    elif n_samples < 10000:
        # 中等样本配置 (7000样本适用)
        hidden_dims = [64, 48, 32]
        latent_dim = 20
    else:
        # 大样本配置
        hidden_dims = [96, 64, 48, 32]
        latent_dim = 24
    
    print(f"推荐配置 for {n_samples}样本, {input_dim}维度:")
    print(f"  - 隐藏层: {hidden_dims}")
    print(f"  - 潜在维度: {latent_dim}")
    
    return VAE(input_dim=input_dim, hidden_dims=[64, 48, 32], latent_dim=latent_dim)

if __name__ == '__main__':    
    # 使用推荐配置创建VAE
    model = VAE(input_dim=68, hidden_dims=[64, 48, 32, 20], latent_dim=20)
    
    # 测试前向传播
    batch_size = 32
    sample_batch = torch.randn(32, 68)
    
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
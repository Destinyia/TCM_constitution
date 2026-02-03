import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    """Residual MLP block for tabular features (Pre-LN)."""

    def __init__(self, dim: int, hidden_mult: float = 2.0, dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        hidden_dim = int(dim * hidden_mult)
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
        if activation == "relu":
            self.act = nn.ReLU()
        else:
            self.act = nn.GELU()

    def forward(self, x):
        h = self.ln(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.dropout(h)
        return x + h


class ResidualMLP(nn.Module):
    """A simple Residual-MLP stack: in_proj -> N*ResBlock -> out_proj."""

    def __init__(
        self,
        in_dim: int,
        model_dim: int,
        out_dim: int,
        num_blocks: int = 4,
        block_hidden_mult: float = 2.0,
        dropout: float = 0.1,
        activation: str = "gelu",
        out_norm: bool = False,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, model_dim)
        self.in_ln = nn.LayerNorm(model_dim)
        self.blocks = nn.ModuleList(
            [ResBlock(model_dim, hidden_mult=block_hidden_mult, dropout=dropout, activation=activation) for _ in range(num_blocks)]
        )
        self.out_proj = nn.Linear(model_dim, out_dim)
        self.out_ln = nn.LayerNorm(out_dim) if out_norm else None
        if activation == "relu":
            self.act = nn.ReLU()
        else:
            self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.in_ln(h)
        h = self.act(h)
        h = self.dropout(h)
        for block in self.blocks:
            h = block(h)
        h = self.out_proj(h)
        if self.out_ln is not None:
            h = self.out_ln(h)
        return h


class FeatureAttention(nn.Module):
    """Mask-aware per-feature attention using mask_order as prior importance.

    目标：让模型在编码前对"更早被采集"的特征给予更高关注，同时保留可学习的调节能力。
    - 输入：特征mask、mask_order（越小越重要）
    - 输出：每个特征的注意力权重（softmax归一化）
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, mask_order: torch.Tensor):
        # mask_order越小代表越重要，先归一化再取反得到先验权重
        order_norm = mask_order.float()
        order_norm = order_norm / (order_norm.max(dim=1, keepdim=True).values + 1e-6)
        order_prior = 1.0 - order_norm  # 重要性先验：值越大越重要

        # 拼接mask与先验，逐特征打分
        feat_tokens = torch.stack([mask, order_prior], dim=-1)  # [B, D, 2]
        att_logits = self.proj(feat_tokens).squeeze(-1)        # [B, D]

        # 未知特征不参与注意力归一化
        att_logits = att_logits.masked_fill(mask == 0, -1e4)
        att_weights = torch.softmax(att_logits, dim=1)
        return att_weights


class VectorQuantizer(nn.Module):
    """向量量化层"""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super(VectorQuantizer, self).__init__()
        
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        self._commitment_cost = commitment_cost
        
        # 初始化码本
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._embedding.weight.data.uniform_(-1/self._num_embeddings, 1/self._num_embeddings)
    
    def forward(self, inputs):
        """
        inputs: [batch_size, embedding_dim]
        """
        # 计算距离
        distances = (torch.sum(inputs**2, dim=1, keepdim=True) 
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(inputs, self._embedding.weight.t()))
        
        # 找到最近的码字
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # 量化
        quantized = torch.matmul(encodings, self._embedding.weight)
        
        # 计算VQ损失
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self._commitment_cost * e_latent_loss
        
        # Straight-through estimator
        quantized = inputs + (quantized - inputs).detach()
        
        return quantized, loss, encoding_indices


class MaskedVQVAE(nn.Module):
    """带掩码的VQ-VAE（增强版：4层编解码器 + 可选mask_order注意力）"""
    
    def __init__(self, input_dim=68, hidden_dim=256, embedding_dim=128, 
                 num_embeddings=1024, commitment_cost=0.25, dropout=0.1,
                 use_attention: bool = True, attention_hidden: int = 64):
        """
        增强版VQ-VAE模型
        
        参数:
            input_dim: 输入特征维度（68）
            hidden_dim: 隐藏层维度（256）
            embedding_dim: 嵌入维度（128，原64）
            num_embeddings: 码本大小（1024，原512）
            commitment_cost: 承诺损失系数
            dropout: Dropout比例
            use_attention: 是否启用基于mask_order的特征注意力
            attention_hidden: 注意力MLP的隐藏维度
        """
        super(MaskedVQVAE, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.use_attention = use_attention
        self.feature_attention = FeatureAttention(input_dim, attention_hidden) if use_attention else None
        
        # 【增强Encoder - 4层】
        # 输入: 68*2=136维（特征+mask）
        # 第1层: 136 → 512
        self.encoder_fc1 = nn.Linear(input_dim * 2, hidden_dim * 2)
        self.encoder_ln1 = nn.LayerNorm(hidden_dim * 2)
        
        # 第2层: 512 → 384
        hidden_dim_mid1 = int(hidden_dim * 1.5)  # 384
        self.encoder_fc2 = nn.Linear(hidden_dim * 2, hidden_dim_mid1)
        self.encoder_ln2 = nn.LayerNorm(hidden_dim_mid1)
        
        # 第3层: 384 → 256
        self.encoder_fc3 = nn.Linear(hidden_dim_mid1, hidden_dim)
        self.encoder_ln3 = nn.LayerNorm(hidden_dim)
        
        # 第4层: 256 → 128
        self.encoder_fc4 = nn.Linear(hidden_dim, embedding_dim)
        self.encoder_ln4 = nn.LayerNorm(embedding_dim)
        
        self.encoder_dropout = nn.Dropout(dropout)
        
        # 向量量化层
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        
        # 【增强Decoder - 4层，对称于Encoder】
        # 第1层: 128 → 256
        self.decoder_fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.decoder_ln1 = nn.LayerNorm(hidden_dim)
        
        # 第2层: 256 → 384
        self.decoder_fc2 = nn.Linear(hidden_dim, hidden_dim_mid1)
        self.decoder_ln2 = nn.LayerNorm(hidden_dim_mid1)
        
        # 第3层: 384 → 512
        self.decoder_fc3 = nn.Linear(hidden_dim_mid1, hidden_dim * 2)
        self.decoder_ln3 = nn.LayerNorm(hidden_dim * 2)
        
        # 第4层: 512 → 68
        self.decoder_fc4 = nn.Linear(hidden_dim * 2, input_dim)
        
        self.decoder_dropout = nn.Dropout(dropout)
        
        # 体质分类头（使用量化前的连续embedding）
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 9)  # 9个体质类别
        )
    
    def encode(self, x, mask, mask_order=None):
        """
        Encoder: 136 → 512 → 384 → 256 → 128
        
        参数:
            x: [batch_size, 68]
            mask: [batch_size, 68]
        返回:
            z: [batch_size, 128]
        """
        # 掩码输入
        x_masked = x * mask

        # 结合mask_order的注意力，强化重要特征的贡献
        if self.use_attention and mask_order is not None:
            att_weights = self.feature_attention(x, mask, mask_order)
            # 1 + att_weights：保持原值基础上按注意力进行放大
            x_masked = x_masked * (1.0 + att_weights)

        x_input = torch.cat([x_masked, mask], dim=1)  # [batch, 136]
        
        # 第1层
        h = self.encoder_fc1(x_input)
        h = self.encoder_ln1(h)
        h = F.relu(h)
        h = self.encoder_dropout(h)
        
        # 第2层
        h = self.encoder_fc2(h)
        h = self.encoder_ln2(h)
        h = F.relu(h)
        h = self.encoder_dropout(h)
        
        # 第3层
        h = self.encoder_fc3(h)
        h = self.encoder_ln3(h)
        h = F.relu(h)
        h = self.encoder_dropout(h)
        
        # 第4层（输出embedding）
        z = self.encoder_fc4(h)
        z = self.encoder_ln4(z)
        
        return z
    
    def decode(self, z):
        """
        Decoder: 128 → 256 → 384 → 512 → 68
        
        参数:
            z: [batch_size, 128]
        返回:
            x_recon: [batch_size, 68]
        """
        # 第1层
        h = self.decoder_fc1(z)
        h = self.decoder_ln1(h)
        h = F.relu(h)
        h = self.decoder_dropout(h)
        
        # 第2层
        h = self.decoder_fc2(h)
        h = self.decoder_ln2(h)
        h = F.relu(h)
        h = self.decoder_dropout(h)
        
        # 第3层
        h = self.decoder_fc3(h)
        h = self.decoder_ln3(h)
        h = F.relu(h)
        h = self.decoder_dropout(h)
        
        # 第4层（输出重构）
        x_recon = self.decoder_fc4(h)
        
        return x_recon
    
    def forward(self, x, mask, mask_order=None):
        """
        完整前向传播
        
        参数:
            x: [batch_size, 68]
            mask: [batch_size, 68]
        返回:
            x_recon: 重构的特征 [batch_size, 68]
            z_continuous: 量化前的embedding [batch_size, 128]
            pred_logits: 体质分类logits [batch_size, 9]
            vq_loss: 向量量化损失
            z_quantized: 量化后的embedding [batch_size, 128]
            encoding_indices: 码本索引 [batch_size, 1]
        """
        # Encoder
        z_continuous = self.encode(x, mask, mask_order)
        
        # 向量量化
        z_quantized, vq_loss, encoding_indices = self.vq(z_continuous)
        
        # Decoder（使用量化后的向量）
        x_recon = self.decode(z_quantized)
        
        # 体质分类（使用量化前的连续向量，避免VQ瓶颈）
        pred_logits = self.classifier(z_continuous)
        
        return x_recon, z_continuous, pred_logits, vq_loss, z_quantized, encoding_indices


class ResMaskedVQVAE(nn.Module):
    """Masked VQ-VAE built from Residual MLP blocks (recommended)."""

    def __init__(
        self,
        input_dim: int = 68,
        model_dim: int = 512,
        embedding_dim: int = 128,
        num_embeddings: int = 1024,
        commitment_cost: float = 0.25,
        num_blocks: int = 4,
        block_hidden_mult: float = 2.0,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.model_dim = model_dim
        self.embedding_dim = embedding_dim

        # Encoder: [x*mask, mask] -> z_continuous
        self.encoder = ResidualMLP(
            in_dim=input_dim * 2,
            model_dim=model_dim,
            out_dim=embedding_dim,
            num_blocks=num_blocks,
            block_hidden_mult=block_hidden_mult,
            dropout=dropout,
            activation=activation,
            out_norm=True,
        )

        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)

        # Decoder: z_quantized -> x_recon
        self.decoder = ResidualMLP(
            in_dim=embedding_dim,
            model_dim=model_dim,
            out_dim=input_dim,
            num_blocks=num_blocks,
            block_hidden_mult=block_hidden_mult,
            dropout=dropout,
            activation=activation,
            out_norm=False,
        )

        # Classifier (uses z_continuous to avoid VQ bottleneck)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.LayerNorm(256),
            nn.GELU() if activation != "relu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU() if activation != "relu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 9),
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, x, mask):
        x_masked = x * mask
        x_input = torch.cat([x_masked, mask], dim=1)
        return self.encoder(x_input)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, mask, mask_order=None):
        z_continuous = self.encode(x, mask)
        z_quantized, vq_loss, encoding_indices = self.vq(z_continuous)
        x_recon = self.decode(z_quantized)
        pred_logits = self.classifier(z_continuous)
        return x_recon, z_continuous, pred_logits, vq_loss, z_quantized, encoding_indices

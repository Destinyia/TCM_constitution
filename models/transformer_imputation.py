"""
Transformer缺失值预测模型（阶段一：基础能力训练）

特点：
1. 使用-1标记未知维度
2. 自注意力机制学习特征依赖
3. 位置编码保留mask_order信息
4. 多任务学习：重构 + 分类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """正弦位置编码"""
    def __init__(self, d_model, max_len=68, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: [B, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerImputation(nn.Module):
    """
    Transformer缺失值预测模型
    
    输入：
        - 特征值（已知=0-1，未知=-1）
        - mask（已知=1，未知=0）
    
    输出：
        - 重构的特征值
        - 体质分类logits
    """
    def __init__(self, 
                 input_dim=68,
                 d_model=128,
                 nhead=4,
                 num_encoder_layers=3,
                 dim_feedforward=512,
                 dropout=0.1,
                 num_classes=9):
        """
        参数：
            input_dim: 特征维度（68）
            d_model: Transformer隐藏维度（128，考虑到数据规模）
            nhead: 注意力头数（4）
            num_encoder_layers: Encoder层数（3）
            dim_feedforward: 前馈网络维度（512）
            dropout: Dropout比例
            num_classes: 分类类别数（9种体质）
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # ===== 输入嵌入层 =====
        # 将每个特征值（0-1或-1）映射到d_model维
        self.value_embedding = nn.Linear(1, d_model)
        
        # mask信息嵌入（帮助模型区分已知和未知）
        self.mask_embedding = nn.Linear(1, d_model)
        
        # 位置编码（保留特征顺序信息）
        self.pos_encoder = PositionalEncoding(d_model, max_len=input_dim, dropout=dropout)
        
        # ===== Transformer Encoder =====
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN，训练更稳定
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # ===== [CLS] token用于分类 =====
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # ===== 重构分支 =====
        # 预测每个特征的值（数据主要在0-1，但包含合法的-1特殊值）
        self.reconstruction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Tanh()  # 输出[-1, 1]，以覆盖数据中的合法-1
        )
        
        # ===== 分类分支 =====
        # 使用[CLS] token进行体质分类
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, mask):
        """
        前向传播
        
        Args:
            x: [B, 68] 特征值（已知=0-1，未知=-1）
            mask: [B, 68] 0/1 mask（已知=1，未知=0）
        
        Returns:
            x_recon: [B, 68] 重构的特征值（主要在0-1，可能为-1）
            logits: [B, 9] 分类logits
            feature_repr: [B, d_model] [CLS]的表示（用于后续可能的对比学习）
        """
        B = x.size(0)

        # 统一输入约定：mask==0 的维度一律视为未知，并强制置为-1。
        # 这样可以避免训练/评估脚本遗漏预处理导致的分布不一致。
        x = x * mask + (-1.0) * (1.0 - mask)
        
        # ===== 1. 输入嵌入 =====
        # 特征值嵌入（-1会被嵌入到特定的向量）
        x_embed = self.value_embedding(x.unsqueeze(-1))  # [B, 68, d_model]
        
        # mask嵌入（让模型显式知道哪些是已知的）
        mask_embed = self.mask_embedding(mask.unsqueeze(-1))  # [B, 68, d_model]
        
        # 融合特征和mask信息
        token_embed = x_embed + mask_embed  # [B, 68, d_model]
        
        # 添加位置编码（保留特征顺序）
        token_embed = self.pos_encoder(token_embed)  # [B, 68, d_model]
        
        # ===== 2. 添加[CLS] token =====
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, d_model]
        token_embed = torch.cat([cls_tokens, token_embed], dim=1)  # [B, 69, d_model]
        
        # ===== 3. Transformer编码 =====
        encoded = self.transformer_encoder(token_embed)  # [B, 69, d_model]
        
        # 分离[CLS]和特征tokens
        cls_output = encoded[:, 0, :]  # [B, d_model]
        feature_outputs = encoded[:, 1:, :]  # [B, 68, d_model]
        
        # ===== 4. 重构 =====
        x_recon = self.reconstruction_head(feature_outputs).squeeze(-1)  # [B, 68]
        
        # ===== 5. 分类 =====
        logits = self.classifier(cls_output)  # [B, 9]
        
        return x_recon, logits, cls_output
    
    def predict_with_confidence(self, x, mask):
        """
        预测并返回置信度（用于主动学习的停止条件）
        """
        x_recon, logits, _ = self.forward(x, mask)
        
        # 分类置信度
        probs = F.softmax(logits, dim=-1)
        confidence = probs.max(dim=-1)[0]
        
        return x_recon, logits, confidence


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 测试模型
    print("="*70)
    print("Transformer缺失值预测模型测试")
    print("="*70)
    
    # 创建模型
    model = TransformerImputation(
        input_dim=68,
        d_model=128,
        nhead=4,
        num_encoder_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        num_classes=9
    )
    
    print(f"模型参数量: {count_parameters(model):,}")
    print()
    
    # 创建测试数据
    batch_size = 4
    x = torch.rand(batch_size, 68)  # 已知特征0-1
    mask = torch.zeros(batch_size, 68)
    mask[:, :30] = 1  # 前30个维度已知
    
    # 未知维度设为-1
    x = x * mask + (-1) * (1 - mask)
    
    print(f"输入形状: {x.shape}")
    print(f"Mask形状: {mask.shape}")
    print(f"已知维度数: {mask.sum(dim=1)}")
    print()
    
    # 前向传播
    x_recon, logits, cls_repr = model(x, mask)
    
    print(f"重构输出形状: {x_recon.shape}")
    print(f"分类输出形状: {logits.shape}")
    print(f"CLS表示形状: {cls_repr.shape}")
    print()
    
    print(f"重构值范围: [{x_recon.min():.3f}, {x_recon.max():.3f}]")
    print(f"分类预测: {logits.argmax(dim=1)}")
    print()
    
    print("✓ 模型测试通过！")

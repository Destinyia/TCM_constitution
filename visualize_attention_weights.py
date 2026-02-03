"""
可视化注意力权重分布和mask_order相关性分析

目标：验证注意力机制是否学到了合理的特征重要性
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_model(ckpt_path, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """加载checkpoint中的模型"""
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # 从config推断模型配置
    config = checkpoint.get('config', {})
    arch = checkpoint.get('arch', 'mlp')
    
    if arch == 'res':
        from models.vqvae import ResMaskedVQVAE
        model = ResMaskedVQVAE(
            input_dim=config.get('INPUT_DIM', 68),
            model_dim=config.get('res_model_dim', 512),
            embedding_dim=config.get('EMBEDDING_DIM', 128),
            num_embeddings=config.get('NUM_EMBEDDINGS', 1024),
            commitment_cost=config.get('COMMITMENT_COST', 0.25),
            num_blocks=config.get('res_num_blocks', 4),
            block_hidden_mult=config.get('res_block_hidden_mult', 2.0),
            dropout=config.get('DROPOUT', 0.1),
            activation=config.get('res_activation', 'gelu'),
        )
    else:
        from models.vqvae import MaskedVQVAE
        model = MaskedVQVAE(
            input_dim=config.get('INPUT_DIM', 68),
            hidden_dim=config.get('HIDDEN_DIM', 256),
            embedding_dim=config.get('EMBEDDING_DIM', 128),
            num_embeddings=config.get('NUM_EMBEDDINGS', 1024),
            commitment_cost=config.get('COMMITMENT_COST', 0.25),
            dropout=config.get('DROPOUT', 0.1),
            use_attention=True,
            attention_hidden=96,
        )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, config


@torch.no_grad()
def extract_attention_weights(model, x, mask, mask_order, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    提取模型的注意力权重
    
    Returns:
        att_weights: [B, D] 注意力权重
    """
    x = x.to(device)
    mask = mask.to(device)
    mask_order = mask_order.to(device)
    
    if not hasattr(model, 'feature_attention') or model.feature_attention is None:
        print("⚠️  该模型不包含注意力机制")
        return None
    
    # 计算注意力权重
    att_weights = model.feature_attention(x, mask, mask_order)
    
    return att_weights.cpu().numpy()


def analyze_attention_distribution(att_weights, mask_order_np):
    """
    分析注意力权重的分布特性
    
    Args:
        att_weights: [B, D] numpy array
        mask_order_np: [B, D] numpy array
    
    Returns:
        analysis_dict: 包含各项分析指标的字典
    """
    analysis = {}
    
    # 1. 全局统计
    analysis['mean_weight'] = att_weights.mean()
    analysis['std_weight'] = att_weights.std()
    analysis['min_weight'] = att_weights.min()
    analysis['max_weight'] = att_weights.max()
    analysis['entropy'] = -np.sum(att_weights * np.log(att_weights + 1e-8), axis=1).mean()
    
    # 2. 按mask_order分层分析
    flat_order = mask_order_np.flatten()
    flat_weight = att_weights.flatten()
    
    # 按order分桶
    n_buckets = 8
    order_buckets = np.linspace(0, 67, n_buckets + 1)
    bucket_weights = []
    
    for i in range(n_buckets):
        mask_bucket = (flat_order >= order_buckets[i]) & (flat_order < order_buckets[i + 1])
        if mask_bucket.sum() > 0:
            avg_weight = flat_weight[mask_bucket].mean()
            bucket_weights.append(avg_weight)
        else:
            bucket_weights.append(0)
    
    analysis['bucket_weights'] = bucket_weights
    analysis['bucket_ranges'] = order_buckets
    
    # 3. 相关性分析：注意力权重 vs mask_order
    correlation = np.corrcoef(flat_order, flat_weight)[0, 1]
    analysis['order_weight_correlation'] = correlation
    
    # 4. 集中度指标（Gini系数）
    sorted_weights = np.sort(flat_weight)
    n = len(sorted_weights)
    cumsum = np.cumsum(sorted_weights)
    gini = (2 * np.sum((np.arange(1, n + 1)) * sorted_weights)) / (n * np.sum(sorted_weights)) - (n + 1) / n
    analysis['gini_coefficient'] = gini  # 0=完全均等，1=完全集中
    
    return analysis


def visualize_attention_comprehensive(att_weights, mask_order_np, save_dir='./runs/attention_analysis'):
    """
    绘制全面的注意力分析图表
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 平展数据用于全局分析
    flat_order = mask_order_np.flatten()
    flat_weight = att_weights.flatten()
    
    # 1. 注意力权重直方图
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(flat_weight, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    ax.set_xlabel('注意力权重')
    ax.set_ylabel('频次')
    ax.set_title('注意力权重分布')
    ax.grid(True, alpha=0.3)
    
    # 2. 权重 vs mask_order 散点图
    ax = fig.add_subplot(gs[0, 1])
    scatter = ax.scatter(flat_order, flat_weight, alpha=0.5, s=10, c=flat_order, cmap='viridis')
    ax.set_xlabel('采集顺序 (mask_order)')
    ax.set_ylabel('注意力权重')
    ax.set_title('权重 vs 采集顺序')
    plt.colorbar(scatter, ax=ax)
    
    # 拟合趋势线
    z = np.polyfit(flat_order, flat_weight, 1)
    p = np.poly1d(z)
    order_sorted = np.sort(flat_order)
    ax.plot(order_sorted, p(order_sorted), "r-", linewidth=2, label=f'趋势 (slope={z[0]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. 按特征维度的平均权重
    ax = fig.add_subplot(gs[0, 2])
    avg_weights_by_dim = att_weights.mean(axis=0)
    ax.bar(range(len(avg_weights_by_dim)), avg_weights_by_dim, color='coral', alpha=0.7)
    ax.set_xlabel('特征维度')
    ax.set_ylabel('平均注意力权重')
    ax.set_title('各维度的平均注意力权重')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. 按mask_order分桶的权重分布
    ax = fig.add_subplot(gs[1, 0])
    analysis = analyze_attention_distribution(att_weights, mask_order_np)
    n_buckets = len(analysis['bucket_weights'])
    bucket_labels = [f"{int(analysis['bucket_ranges'][i])}-{int(analysis['bucket_ranges'][i+1])}" 
                     for i in range(n_buckets)]
    bars = ax.bar(range(n_buckets), analysis['bucket_weights'], color='lightgreen', alpha=0.7, edgecolor='black')
    ax.set_xticks(range(n_buckets))
    ax.set_xticklabels(bucket_labels, rotation=45, ha='right')
    ax.set_ylabel('平均权重')
    ax.set_title('按采集顺序分桶的平均权重')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上标注数值
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    # 5. 权重累积分布
    ax = fig.add_subplot(gs[1, 1])
    sorted_indices = np.argsort(flat_weight)[::-1]
    cumsum = np.cumsum(flat_weight[sorted_indices]) / flat_weight.sum()
    ax.plot(range(len(cumsum)), cumsum, linewidth=2, color='purple')
    ax.fill_between(range(len(cumsum)), cumsum, alpha=0.3, color='purple')
    ax.axhline(y=0.8, color='r', linestyle='--', label='80%权重')
    ax.axhline(y=0.9, color='orange', linestyle='--', label='90%权重')
    ax.set_xlabel('特征数（按权重降序）')
    ax.set_ylabel('累积权重比例')
    ax.set_title('权重累积分布（Lorenz曲线）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. 样本间的权重差异
    ax = fig.add_subplot(gs[1, 2])
    sample_stds = att_weights.std(axis=1)
    ax.hist(sample_stds, bins=20, color='lightcoral', alpha=0.7, edgecolor='black')
    ax.set_xlabel('样本内权重标准差')
    ax.set_ylabel('样本数')
    ax.set_title('样本间权重分布差异')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 7. 热力图：前100个样本的权重矩阵
    ax = fig.add_subplot(gs[2, :])
    n_samples_viz = min(100, att_weights.shape[0])
    im = ax.imshow(att_weights[:n_samples_viz, :], aspect='auto', cmap='RdYlGn', interpolation='nearest')
    ax.set_xlabel('特征维度')
    ax.set_ylabel('样本索引')
    ax.set_title(f'注意力权重热力图（前{n_samples_viz}个样本）')
    plt.colorbar(im, ax=ax, label='权重')
    
    plt.savefig(f'{save_dir}/attention_comprehensive_analysis.png', dpi=150, bbox_inches='tight')
    print(f"✓ 综合分析图已保存: {save_dir}/attention_comprehensive_analysis.png")
    
    return analysis


def print_analysis_summary(analysis):
    """打印分析摘要"""
    print("\n" + "="*70)
    print("注意力机制分析摘要")
    print("="*70)
    print(f"\n【权重统计】")
    print(f"  平均权重: {analysis['mean_weight']:.4f}")
    print(f"  权重标准差: {analysis['std_weight']:.4f}")
    print(f"  最小权重: {analysis['min_weight']:.6f}")
    print(f"  最大权重: {analysis['max_weight']:.6f}")
    
    print(f"\n【分布特性】")
    print(f"  权重熵: {analysis['entropy']:.4f}")
    print(f"    - 解释：0=完全集中(1个特征)，log(D)=完全均等(所有特征)")
    print(f"    - 当前值{'<0.5'  if analysis['entropy'] < 0.5 else '≈0.5-1.0' if analysis['entropy'] < 1.0 else '>1.0'}表示权重{'高度集中' if analysis['entropy'] < 0.5 else '适度分散' if analysis['entropy'] < 1.0 else '均匀分布'}")
    
    print(f"  Gini系数: {analysis['gini_coefficient']:.4f}")
    print(f"    - 0=完全均等，1=完全集中")
    print(f"    - 当前值{'表示高度集中' if analysis['gini_coefficient'] > 0.6 else '表示适度分散' if analysis['gini_coefficient'] > 0.3 else '表示均匀分布'}")
    
    print(f"\n【与mask_order的相关性】")
    corr = analysis['order_weight_correlation']
    print(f"  相关系数: {corr:.4f}")
    if abs(corr) < 0.3:
        print(f"    ⚠️  弱相关：注意力权重与采集顺序几乎无关")
        print(f"       → 模型可能未充分利用mask_order信息")
        print(f"       → 建议：增加attention_hidden或调整训练配置")
    elif abs(corr) < 0.5:
        print(f"    ✓ 中等相关：注意力权重部分考虑采集顺序")
        print(f"       → 注意力机制工作正常")
    else:
        print(f"    ✓✓ 强相关：注意力权重高度遵循采集顺序")
        print(f"       → 注意力机制充分利用了mask_order先验")
    
    print(f"\n【按采集顺序分桶的平均权重】")
    for i, (weight, start, end) in enumerate(zip(analysis['bucket_weights'], 
                                                   analysis['bucket_ranges'][:-1],
                                                   analysis['bucket_ranges'][1:])):
        print(f"  [{int(start):2d}-{int(end):2d}): {weight:.4f}  {'█' * int(weight*50)}")
    
    print(f"\n【诊断】")
    if abs(corr) > 0.5 and analysis['gini_coefficient'] > 0.4:
        print(f"  ✓✓ 理想状态：权重集中于早期特征，符合医学直觉")
    elif abs(corr) > 0.3 and analysis['entropy'] < 1.0:
        print(f"  ✓ 正常状态：权重有差异，but未过度集中")
    else:
        print(f"  ⚠️  待优化：权重分布可能不够理想")
        print(f"     建议调整参数或检查mask_order质量")
    
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_ckpt', type=str, required=True, help='模型checkpoint路径')
    parser.add_argument('--n_samples', type=int, default=100, help='用于分析的样本数')
    parser.add_argument('--save_dir', type=str, default='./runs/attention_analysis', help='结果保存目录')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print(f"加载模型: {args.model_ckpt}")
    model, config = load_model(args.model_ckpt, device=args.device)
    
    # 生成测试数据
    print(f"生成测试数据 ({args.n_samples}个样本)...")
    B = args.n_samples
    D = 68
    x = torch.randn(B, D)
    mask = torch.ones(B, D)
    mask[:, 40:] = 0  # 后28维为未知
    mask_order = torch.arange(D).unsqueeze(0).repeat(B, 1)
    
    # 提取注意力权重
    print("提取注意力权重...")
    att_weights = extract_attention_weights(model, x, mask, mask_order.long(), args.device)
    
    if att_weights is None:
        print("❌ 无法提取注意力权重，程序退出")
        return
    
    mask_order_np = mask_order.numpy()
    
    # 分析
    print("分析注意力分布...")
    analysis = analyze_attention_distribution(att_weights, mask_order_np)
    
    # 可视化
    print("生成可视化...")
    visualize_attention_comprehensive(att_weights, mask_order_np, args.save_dir)
    
    # 打印摘要
    print_analysis_summary(analysis)
    
    print(f"✓ 所有分析已完成，结果保存在: {args.save_dir}")


if __name__ == '__main__':
    main()

"""
验证mask_order文件中的特征选择顺序是否真正实现了信息熵递减

使用前50个样本进行验证
"""
import numpy as np
import pandas as pd
from datasets.DMDataset import DMDataset
import matplotlib.pyplot as plt

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def validate_entropy_reduction(dataset, mask_order_path, n_samples=50, save_path='entropy_validation.png', random_seed=42):
    """
    验证mask_order文件的熵减少效果
    
    Args:
        dataset: DMDataset实例
        mask_order_path: mask_order.csv路径
        n_samples: 验证的样本数量
        save_path: 保存图表路径
        random_seed: 随机种子（用于随机抽样）
    """
    # 加载mask_order
    order_df = pd.read_csv(mask_order_path)
    total_samples = len(order_df)
    
    # 随机抽取样本
    np.random.seed(random_seed)
    n_samples = min(n_samples, total_samples)
    sample_indices = np.random.choice(total_samples, size=n_samples, replace=False)
    sample_indices = np.sort(sample_indices)  # 排序便于打印
    
    print(f"="*70)
    print(f"信息熵减少验证")
    print(f"="*70)
    print(f"数据集总样本数: {total_samples}")
    print(f"随机抽取样本数: {n_samples}")
    print(f"样本索引: {sample_indices[:10].tolist()}{'...' if n_samples > 10 else ''}")
    print(f"特征维度数: {dataset.scaled_data.shape[1]}")
    print()
    
    # 存储每个样本在不同已知维度数下的熵
    all_entropies = []
    n_features = dataset.scaled_data.shape[1]
    
    for idx, sample_idx in enumerate(sample_indices):
        sample = dataset.scaled_data[sample_idx]
        order = order_df.values[sample_idx]
        
        sample_entropies = []
        
        # 从1个已知维度（维度0）到全部已知
        for k in range(1, n_features + 1):
            # 生成mask
            known_mask = np.zeros(n_features, dtype=np.int32)
            known_mask[order < k] = -1
            
            # 计算当前状态的整体熵
            result = dataset.compute_entropy_reduction(
                sample=sample,
                known_mask=known_mask,
                min_samples=10,
                similarity_threshold=0.95
            )
            
            current_entropy = result['current_entropy']
            sample_entropies.append(current_entropy)
        
        all_entropies.append(sample_entropies)
        
        if (idx + 1) % 10 == 0:
            print(f"已处理 {idx + 1}/{n_samples} 个样本（样本索引: {sample_idx}）")
    
    all_entropies = np.array(all_entropies)  # [n_samples, n_features]
    
    # 统计分析
    mean_entropies = all_entropies.mean(axis=0)
    std_entropies = all_entropies.std(axis=0)
    
    # 计算熵减少率
    initial_entropies = all_entropies[:, 0]
    final_entropies = all_entropies[:, -1]
    reduction_rates = (initial_entropies - final_entropies) / (initial_entropies + 1e-10) * 100
    
    print()
    print(f"="*70)
    print(f"验证结果")
    print(f"="*70)
    print(f"初始熵（仅维度0）: {initial_entropies.mean():.4f} ± {initial_entropies.std():.4f}")
    print(f"最终熵（全部维度）: {final_entropies.mean():.4f} ± {final_entropies.std():.4f}")
    print(f"平均熵减少率: {reduction_rates.mean():.2f}% ± {reduction_rates.std():.2f}%")
    print()
    
    # 检查单调性
    monotonic_count = 0
    for sample_entropies in all_entropies:
        # 检查是否单调递减（允许小的波动）
        diffs = np.diff(sample_entropies)
        non_increasing = (diffs <= 1e-6).sum() / len(diffs)
        if non_increasing >= 0.9:  # 至少90%是递减的
            monotonic_count += 1
    
    print(f"单调递减样本数: {monotonic_count}/{n_samples} ({monotonic_count/n_samples*100:.1f}%)")
    print()
    
    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 所有样本的熵曲线
    ax1 = axes[0, 0]
    for i in range(min(10, n_samples)):
        ax1.plot(range(1, n_features + 1), all_entropies[i], alpha=0.3, linewidth=0.5)
    ax1.plot(range(1, n_features + 1), mean_entropies, 'r-', linewidth=2, label='平均熵')
    ax1.fill_between(range(1, n_features + 1), 
                      mean_entropies - std_entropies, 
                      mean_entropies + std_entropies, 
                      alpha=0.2, color='red')
    ax1.set_xlabel('已知特征数量')
    ax1.set_ylabel('系统整体熵')
    ax1.set_title(f'信息熵变化曲线 (前{min(10, n_samples)}个样本)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 平均熵减少量
    ax2 = axes[0, 1]
    entropy_reductions = -np.diff(mean_entropies)
    ax2.bar(range(2, n_features + 1), entropy_reductions, alpha=0.7, color='steelblue')
    ax2.set_xlabel('新增已知特征位置')
    ax2.set_ylabel('平均熵减少量')
    ax2.set_title('每步平均熵减少量')
    ax2.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. 熵减少率分布
    ax3 = axes[1, 0]
    ax3.hist(reduction_rates, bins=20, alpha=0.7, color='green', edgecolor='black')
    ax3.axvline(reduction_rates.mean(), color='r', linestyle='--', linewidth=2, 
                label=f'平均值: {reduction_rates.mean():.1f}%')
    ax3.set_xlabel('熵减少率 (%)')
    ax3.set_ylabel('样本数量')
    ax3.set_title(f'熵减少率分布 (n={n_samples})')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. 累积熵减少百分比
    ax4 = axes[1, 1]
    cumulative_reduction = (initial_entropies.mean() - mean_entropies) / initial_entropies.mean() * 100
    ax4.plot(range(1, n_features + 1), cumulative_reduction, linewidth=2, color='purple')
    
    # 添加多个阈值线
    thresholds = [50, 80, 90, 95]
    colors = ['green', 'blue', 'orange', 'red']
    for threshold, color in zip(thresholds, colors):
        ax4.axhline(y=threshold, color=color, linestyle='--', alpha=0.5, label=f'{threshold}%阈值')
    
    ax4.set_xlabel('已知特征数量')
    ax4.set_ylabel('累积熵减少率 (%)')
    ax4.set_title('累积熵减少百分比')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 105)
    
    # 找到达到不同阈值所需的特征数
    print(f"\n{'='*70}")
    print(f"特征数与信息解释能力")
    print(f"{'='*70}")
    for threshold in [50, 60, 70, 80, 90, 95, 99]:
        idx_threshold = np.where(cumulative_reduction >= threshold)[0]
        if len(idx_threshold) > 0:
            n_features_threshold = idx_threshold[0] + 1
            print(f"解释{threshold:2d}%信息需要: {n_features_threshold:2d}/{n_features} 个特征 ({n_features_threshold/n_features*100:5.1f}%)")
        else:
            print(f"解释{threshold:2d}%信息需要: >={n_features} 个特征")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ 验证图表已保存: {save_path}")
    plt.show()
    
    return {
        'all_entropies': all_entropies,
        'mean_entropies': mean_entropies,
        'reduction_rates': reduction_rates,
        'monotonic_ratio': monotonic_count / n_samples
    }


if __name__ == '__main__':
    # 加载数据集
    print("加载数据集...")
    dataset = DMDataset('./datasets/体质.xlsx')
    
    # 验证完整的mask_order文件（随机抽取30个样本）
    print("开始验证...\n")
    results = validate_entropy_reduction(
        dataset=dataset,
        mask_order_path='./datasets/mask_order.csv',
        n_samples=30,  # 从完整数据集中随机抽取30个样本
        save_path='entropy_validation.png',
        random_seed=42  # 固定随机种子以保证可重复性
    )
    
    print(f"\n{'='*70}")
    print(f"验证完成！")
    print(f"{'='*70}")

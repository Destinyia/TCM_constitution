"""
验证mask_order_test.csv中的维度抽取顺序的信息熵增益
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from datasets.DMDataset import DMDataset
from tqdm import tqdm

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi']
matplotlib.rcParams['axes.unicode_minus'] = False

def verify_mask_order(mask_order_path, dataset_path, max_iterations=10):
    """
    验证mask_order文件中的维度抽取顺序
    
    Args:
        mask_order_path: mask_order文件路径
        dataset_path: 原始数据集路径
        max_iterations: 最大验证迭代次数
    """
    print("="*80)
    print("信息熵增益验证实验")
    print("="*80)
    
    # 加载数据
    print(f"\n加载数据集: {dataset_path}")
    dataset = DMDataset(dataset_path)
    
    print(f"加载mask_order: {mask_order_path}")
    mask_order_df = pd.read_csv(mask_order_path, index_col=0)
    
    print(f"\n数据集大小: {len(dataset)} 样本, {dataset.scaled_data.shape[1]} 维度")
    print(f"Mask order大小: {mask_order_df.shape}")
    
    # 验证数据一致性
    if len(dataset) != len(mask_order_df):
        print(f"警告: 数据集样本数({len(dataset)}) 与 mask_order样本数({len(mask_order_df)}) 不一致")
        n_samples = min(len(dataset), len(mask_order_df))
        print(f"只验证前{n_samples}个样本")
    else:
        n_samples = len(dataset)
    
    # 存储验证结果
    all_results = []
    failed_samples = []
    
    print(f"\n开始验证{n_samples}个样本...")
    print(f"每个样本验证前{max_iterations}次迭代\n")
    
    for sample_idx in tqdm(range(n_samples), desc="验证进度"):
        try:
            result = verify_single_sample(
                sample_idx=sample_idx,
                dataset=dataset,
                mask_order=mask_order_df.iloc[sample_idx].values,
                max_iterations=max_iterations
            )
            all_results.append(result)
            
        except Exception as e:
            print(f"\n样本 {sample_idx} 验证失败: {e}")
            failed_samples.append(sample_idx)
    
    print(f"\n验证完成! 成功: {len(all_results)}, 失败: {len(failed_samples)}")
    
    if failed_samples:
        print(f"失败样本索引: {failed_samples}")
    
    # 分析结果
    print("\n" + "="*80)
    print("结果分析")
    print("="*80)
    
    analyze_results(all_results, max_iterations)
    
    # 可视化
    print("\n生成可视化图表...")
    visualize_results(all_results, max_iterations, save_path='mask_order_verification.png')
    
    return all_results, failed_samples


def verify_single_sample(sample_idx, dataset, mask_order, max_iterations=10):
    """
    验证单个样本的维度抽取顺序
    
    Args:
        sample_idx: 样本索引
        dataset: DMDataset实例
        mask_order: 该样本的维度抽取顺序数组
        max_iterations: 最大迭代次数
        
    Returns:
        dict: 验证结果
    """
    sample = dataset.scaled_data[sample_idx]
    
    # 初始化：维度0已知
    known_indices = [0]
    known_values = [sample[0]]
    
    result = {
        'sample_idx': sample_idx,
        'gender': sample[0],
        'iterations': [],
        'selected_dims': [0],  # 维度0总是第一个
        'entropy_values': [],
        'entropy_reductions': [],
        'is_monotonic_decreasing': True
    }
    
    # 计算初始整体熵
    try:
        initial_entropy_tensor, n_samples, _ = dataset.compute_conditional_entropy_tensor(
            known_indices=known_indices,
            known_values=known_values,
            min_samples=10,
            similarity_threshold=0.95
        )
        
        # 计算初始整体熵
        unknown_entropies = []
        for dim in range(len(sample)):
            if dim not in known_indices:
                entropy = initial_entropy_tensor[0, dim].item()
                if entropy != -1:
                    unknown_entropies.append(entropy)
        
        current_entropy = np.mean(unknown_entropies) if unknown_entropies else 0.0
        result['entropy_values'].append(current_entropy)
        
    except Exception as e:
        raise Exception(f"初始熵计算失败: {e}")
    
    # 按照mask_order指定的顺序逐步添加维度
    # 创建一个排序的维度列表（按order值从小到大排序，排除维度0）
    dim_order_sorted = np.argsort(mask_order)  # 返回索引
    dim_order_sorted = [d for d in dim_order_sorted if d not in known_indices]  # 排除已知维度
    
    for iter_idx in range(min(max_iterations, len(dim_order_sorted))):
        # 按order值从小到大选择下一个维度
        next_dim = dim_order_sorted[iter_idx]
        
        # 将该维度加入已知
        known_indices.append(next_dim)
        known_values.append(sample[next_dim])
        result['selected_dims'].append(next_dim)
        
        # 计算新的整体熵
        try:
            new_entropy_tensor, n_samples, _ = dataset.compute_conditional_entropy_tensor(
                known_indices=known_indices,
                known_values=known_values,
                min_samples=10,
                similarity_threshold=0.95
            )
            
            # 计算新的整体熵
            unknown_entropies = []
            for dim in range(len(sample)):
                if dim not in known_indices:
                    entropy = new_entropy_tensor[0, dim].item()
                    if entropy != -1:
                        unknown_entropies.append(entropy)
            
            new_entropy = np.mean(unknown_entropies) if unknown_entropies else 0.0
            
            # 计算熵减少量
            entropy_reduction = current_entropy - new_entropy
            
            result['entropy_values'].append(new_entropy)
            result['entropy_reductions'].append(entropy_reduction)
            
            # 检查单调性
            if entropy_reduction < -1e-6:  # 允许小的数值误差
                result['is_monotonic_decreasing'] = False
            
            # 记录迭代信息
            iter_info = {
                'iteration': iter_idx + 1,
                'selected_dim': next_dim,
                'feature_name': dataset.column_names[next_dim],
                'current_entropy': current_entropy,
                'new_entropy': new_entropy,
                'entropy_reduction': entropy_reduction,
                'n_samples': n_samples
            }
            result['iterations'].append(iter_info)
            
            # 更新当前熵
            current_entropy = new_entropy
            
        except Exception as e:
            print(f"  迭代{iter_idx+1}失败: {e}")
            break
    
    return result


def analyze_results(all_results, max_iterations):
    """
    分析验证结果
    
    Args:
        all_results: 所有样本的验证结果列表
        max_iterations: 最大迭代次数
    """
    n_samples = len(all_results)
    
    print(f"\n验证样本数: {n_samples}")
    print(f"验证迭代数: {max_iterations}")
    
    # 1. 单调性检查
    monotonic_count = sum(1 for r in all_results if r['is_monotonic_decreasing'])
    print(f"\n单调递减样本数: {monotonic_count}/{n_samples} ({monotonic_count/n_samples*100:.1f}%)")
    
    if monotonic_count < n_samples:
        print("\n非单调样本:")
        for r in all_results:
            if not r['is_monotonic_decreasing']:
                print(f"  样本 {r['sample_idx']}: 性别={r['gender']:.3f}")
                for i, red in enumerate(r['entropy_reductions']):
                    if red < 0:
                        dim = r['selected_dims'][i+1]
                        print(f"    迭代{i+1}: 维度{dim} 熵增加了 {abs(red):.6f}")
    
    # 2. 平均熵曲线
    entropy_curves = []
    for r in all_results:
        entropy_curves.append(r['entropy_values'])
    
    # 找到最短的曲线长度
    min_len = min(len(c) for c in entropy_curves)
    
    # 计算平均和标准差
    avg_entropy = []
    std_entropy = []
    for i in range(min_len):
        values = [c[i] for c in entropy_curves if i < len(c)]
        avg_entropy.append(np.mean(values))
        std_entropy.append(np.std(values))
    
    print(f"\n平均熵曲线 (前{min_len}步):")
    print("步骤 | 平均熵    | 标准差    | 相对初始值")
    print("-" * 50)
    for i in range(min_len):
        rel_change = (avg_entropy[i] - avg_entropy[0]) / avg_entropy[0] * 100 if avg_entropy[0] > 0 else 0
        print(f"{i:4d} | {avg_entropy[i]:.6f} | {std_entropy[i]:.6f} | {rel_change:+.1f}%")
    
    # 3. 熵减少量统计
    all_reductions = []
    for r in all_results:
        all_reductions.extend(r['entropy_reductions'])
    
    if all_reductions:
        print(f"\n熵减少量统计:")
        print(f"  平均: {np.mean(all_reductions):.6f}")
        print(f"  中位数: {np.median(all_reductions):.6f}")
        print(f"  标准差: {np.std(all_reductions):.6f}")
        print(f"  最小: {np.min(all_reductions):.6f}")
        print(f"  最大: {np.max(all_reductions):.6f}")
        print(f"  负值数量: {sum(1 for x in all_reductions if x < 0)}/{len(all_reductions)}")
    
    # 4. 总体熵降低率
    initial_entropies = [r['entropy_values'][0] for r in all_results]
    final_entropies = [r['entropy_values'][-1] for r in all_results]
    
    avg_initial = np.mean(initial_entropies)
    avg_final = np.mean(final_entropies)
    reduction_rate = (avg_initial - avg_final) / avg_initial * 100 if avg_initial > 0 else 0
    
    print(f"\n总体熵降低:")
    print(f"  初始平均熵: {avg_initial:.6f}")
    print(f"  最终平均熵: {avg_final:.6f}")
    print(f"  降低率: {reduction_rate:.2f}%")


def visualize_results(all_results, max_iterations, save_path='mask_order_verification.png'):
    """
    可视化验证结果
    
    Args:
        all_results: 验证结果列表
        max_iterations: 最大迭代次数
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Mask Order 验证结果', fontsize=16, fontweight='bold')
    
    # 1. 所有样本的熵曲线
    ax = axes[0, 0]
    for r in all_results:
        color = 'green' if r['is_monotonic_decreasing'] else 'red'
        alpha = 0.3 if r['is_monotonic_decreasing'] else 0.8
        ax.plot(range(len(r['entropy_values'])), r['entropy_values'], 
               color=color, alpha=alpha, linewidth=1)
    
    # 计算平均曲线
    entropy_curves = [r['entropy_values'] for r in all_results]
    min_len = min(len(c) for c in entropy_curves)
    avg_entropy = [np.mean([c[i] for c in entropy_curves if i < len(c)]) for i in range(min_len)]
    ax.plot(range(len(avg_entropy)), avg_entropy, 'b-', linewidth=3, label='平均', zorder=10)
    
    ax.set_xlabel('已知特征数量', fontsize=11)
    ax.set_ylabel('平均整体熵', fontsize=11)
    ax.set_title('熵曲线（绿色=单调递减，红色=有增加）', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 熵减少量分布
    ax = axes[0, 1]
    all_reductions = []
    for r in all_results:
        all_reductions.extend(r['entropy_reductions'])
    
    ax.hist(all_reductions, bins=30, edgecolor='black', alpha=0.7, color='#2E86AB')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='零线')
    ax.axvline(np.mean(all_reductions), color='orange', linestyle='--', 
              linewidth=2, label=f'均值={np.mean(all_reductions):.4f}')
    ax.set_xlabel('熵减少量', fontsize=11)
    ax.set_ylabel('频数', fontsize=11)
    ax.set_title('熵减少量分布', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3. 各迭代步骤的平均熵减少量
    ax = axes[1, 0]
    # 计算每个迭代步骤的平均熵减少量
    step_reductions = {}
    for r in all_results:
        for i, red in enumerate(r['entropy_reductions']):
            if i not in step_reductions:
                step_reductions[i] = []
            step_reductions[i].append(red)
    
    steps = sorted(step_reductions.keys())
    avg_reductions = [np.mean(step_reductions[s]) for s in steps]
    std_reductions = [np.std(step_reductions[s]) for s in steps]
    
    ax.bar(steps, avg_reductions, yerr=std_reductions, alpha=0.7, 
          edgecolor='black', color='#F18F01', capsize=5)
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel('迭代步骤', fontsize=11)
    ax.set_ylabel('平均熵减少量', fontsize=11)
    ax.set_title('边际收益递减', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. 统计摘要
    ax = axes[1, 1]
    ax.axis('off')
    
    monotonic_count = sum(1 for r in all_results if r['is_monotonic_decreasing'])
    initial_entropies = [r['entropy_values'][0] for r in all_results]
    final_entropies = [r['entropy_values'][-1] for r in all_results]
    avg_initial = np.mean(initial_entropies)
    avg_final = np.mean(final_entropies)
    reduction_rate = (avg_initial - avg_final) / avg_initial * 100 if avg_initial > 0 else 0
    
    summary_text = f"""
    验证统计摘要
    ═══════════════════════
    验证样本数: {len(all_results)}
    验证迭代数: {max_iterations}
    
    单调性检查
    ─────────────────
    单调递减: {monotonic_count}/{len(all_results)} ({monotonic_count/len(all_results)*100:.1f}%)
    有熵增加: {len(all_results)-monotonic_count}
    
    熵降低统计
    ─────────────────
    初始平均熵: {avg_initial:.4f}
    最终平均熵: {avg_final:.4f}
    降低率: {reduction_rate:.1f}%
    
    熵减少量统计
    ─────────────────
    平均: {np.mean(all_reductions):.6f}
    中位数: {np.median(all_reductions):.6f}
    负值比例: {sum(1 for x in all_reductions if x < 0)/len(all_reductions)*100:.1f}%
    
    结论
    ─────────────────
    {'✅ 维度顺序有效' if monotonic_count >= len(all_results)*0.9 else '⚠️ 需要检查'}
    """
    
    from matplotlib.font_manager import FontProperties
    font_prop = FontProperties(family='SimHei', size=10)
    
    ax.text(0.1, 0.5, summary_text, fontproperties=font_prop,
           verticalalignment='center', 
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"图表已保存到: {save_path}")
    plt.close()


def main():
    """主函数"""
    mask_order_path = './datasets/mask_order_test.csv'
    dataset_path = './datasets/体质.xlsx'
    max_iterations = 10
    
    results, failed = verify_mask_order(
        mask_order_path=mask_order_path,
        dataset_path=dataset_path,
        max_iterations=max_iterations
    )
    
    print("\n" + "="*80)
    print("验证完成！")
    print("="*80)


if __name__ == '__main__':
    main()

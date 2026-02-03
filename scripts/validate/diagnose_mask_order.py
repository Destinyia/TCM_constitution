"""
诊断mask_order生成问题
"""

import numpy as np
import pandas as pd
from datasets.DMDataset import DMDataset

def diagnose_sample(sample_idx, dataset, mask_order_df, verbose=True):
    """
    诊断单个样本的mask_order生成问题
    """
    sample = dataset.scaled_data[sample_idx]
    mask_order = mask_order_df.iloc[sample_idx].values
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"样本 {sample_idx} 诊断")
        print(f"{'='*80}")
        print(f"性别: {sample[0]:.3f}")
    
    # 初始化
    known_indices = [0]
    known_values = [sample[0]]
    
    # 逐步模拟
    for iter_idx in range(10):
        if verbose:
            print(f"\n--- 迭代 {iter_idx + 1} ---")
        
        # 当前应该选择的维度（根据mask_order）
        selected_dim_candidates = np.where(mask_order == iter_idx + 1)[0]
        if len(selected_dim_candidates) == 0:
            break
        selected_dim_actual = selected_dim_candidates[0]
        
        # 计算当前状态下的熵减少量
        known_mask = np.zeros(dataset.scaled_data.shape[1], dtype=np.int32)
        known_mask[known_indices] = -1
        
        try:
            result = dataset.compute_entropy_reduction(
                sample=sample,
                known_mask=known_mask,
                min_samples=10,
                similarity_threshold=0.95
            )
            
            # 找出熵减少量最大的维度（理论最优）
            if result['reductions']:
                best_dim_theory = max(result['reductions'].items(), key=lambda x: x[1])
                
                # 实际选择的维度的熵减少量
                actual_reduction = result['reductions'].get(selected_dim_actual, np.nan)
                
                if verbose:
                    print(f"实际选择: 维度{selected_dim_actual} ({dataset.column_names[selected_dim_actual]})")
                    print(f"  熵减少量: {actual_reduction:.6f}")
                    print(f"理论最优: 维度{best_dim_theory[0]} ({dataset.column_names[best_dim_theory[0]]})")
                    print(f"  熵减少量: {best_dim_theory[1]:.6f}")
                    
                    if selected_dim_actual != best_dim_theory[0]:
                        rank = sorted(result['reductions'].items(), key=lambda x: x[1], reverse=True)
                        rank_dict = {dim: i+1 for i, (dim, _) in enumerate(rank)}
                        actual_rank = rank_dict.get(selected_dim_actual, -1)
                        print(f"⚠️ 非最优选择！实际选择排名: {actual_rank}/{len(result['reductions'])}")
                        
                        if actual_reduction < 0:
                            print(f"❌ 熵增加了 {abs(actual_reduction):.6f}")
                
                # 更新已知维度
                known_indices.append(selected_dim_actual)
                known_values.append(sample[selected_dim_actual])
                
        except Exception as e:
            if verbose:
                print(f"计算失败: {e}")
            break


def analyze_mask_order_quality(mask_order_path, dataset_path):
    """
    分析mask_order的整体质量
    """
    print("="*80)
    print("Mask Order 质量分析")
    print("="*80)
    
    dataset = DMDataset(dataset_path)
    mask_order_df = pd.read_csv(mask_order_path, index_col=0)
    
    n_samples = min(len(dataset), len(mask_order_df))
    print(f"\n分析样本数: {n_samples}")
    
    # 统计
    optimal_count = 0
    suboptimal_count = 0
    negative_count = 0
    
    for sample_idx in range(n_samples):
        sample = dataset.scaled_data[sample_idx]
        mask_order = mask_order_df.iloc[sample_idx].values
        
        known_indices = [0]
        known_values = [sample[0]]
        
        for iter_idx in range(10):
            selected_dim_candidates = np.where(mask_order == iter_idx + 1)[0]
            if len(selected_dim_candidates) == 0:
                break
            selected_dim = selected_dim_candidates[0]
            
            known_mask = np.zeros(dataset.scaled_data.shape[1], dtype=np.int32)
            known_mask[known_indices] = -1
            
            try:
                result = dataset.compute_entropy_reduction(
                    sample=sample,
                    known_mask=known_mask,
                    min_samples=10,
                    similarity_threshold=0.95
                )
                
                if result['reductions']:
                    best_dim = max(result['reductions'].items(), key=lambda x: x[1])[0]
                    actual_reduction = result['reductions'].get(selected_dim, 0)
                    
                    if selected_dim == best_dim:
                        optimal_count += 1
                    else:
                        suboptimal_count += 1
                    
                    if actual_reduction < 0:
                        negative_count += 1
                
                known_indices.append(selected_dim)
                known_values.append(sample[selected_dim])
                
            except:
                break
    
    total_selections = optimal_count + suboptimal_count
    
    print(f"\n选择质量统计:")
    print(f"  最优选择: {optimal_count}/{total_selections} ({optimal_count/total_selections*100:.1f}%)")
    print(f"  次优选择: {suboptimal_count}/{total_selections} ({suboptimal_count/total_selections*100:.1f}%)")
    print(f"  导致熵增: {negative_count}/{total_selections} ({negative_count/total_selections*100:.1f}%)")


def main():
    mask_order_path = './datasets/mask_order_test.csv'
    dataset_path = './datasets/体质.xlsx'
    
    # 质量分析
    analyze_mask_order_quality(mask_order_path, dataset_path)
    
    # 详细诊断第一个样本
    print("\n" + "="*80)
    print("详细诊断示例（样本0）")
    print("="*80)
    
    dataset = DMDataset(dataset_path)
    mask_order_df = pd.read_csv(mask_order_path, index_col=0)
    
    diagnose_sample(0, dataset, mask_order_df, verbose=True)


if __name__ == '__main__':
    main()

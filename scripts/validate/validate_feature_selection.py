"""
特征选择验证脚本：对比贪心策略 vs 随机策略的信息熵增益
强制约束：维度0（性别）必须已知
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets.DMDataset import DMDataset
from tqdm import tqdm
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体 - 尝试多个可用字体
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.family'] = 'sans-serif'

# 设置全局字体大小，确保中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class FeatureSelectionValidator:
    def __init__(self, dataset, n_iterations=10, min_samples=10, similarity_threshold=0.95):
        """
        特征选择验证器
        
        Args:
            dataset: DMDataset实例
            n_iterations: 迭代次数（选择多少个特征）
            min_samples: 最小样本数量
            similarity_threshold: 相似度阈值
        """
        self.dataset = dataset
        self.n_iterations = n_iterations
        self.min_samples = min_samples
        self.similarity_threshold = similarity_threshold
        
    def validate_single_sample_greedy(self, sample_idx, verbose=False):
        """
        对单个样本使用贪心策略进行验证
        
        Args:
            sample_idx: 样本索引
            verbose: 是否打印详细信息
            
        Returns:
            dict: 包含完整验证结果的字典
        """
        sample = self.dataset.scaled_data[sample_idx]
        
        # 初始化：维度0（性别）已知
        known_indices = [0]
        known_values = [sample[0]]
        
        # 创建已知掩码
        known_mask = np.zeros(len(sample), dtype=np.int32)
        known_mask[0] = -1  # 维度0已知
        
        results = {
            'sample_idx': sample_idx,
            'gender': sample[0],
            'iterations': [],
            'selected_dims': [0],  # 维度0总是第一个
            'predicted_reductions': [],
            'actual_reductions': [],
            'cumulative_entropy': [],
            'n_samples_matched': []
        }
        
        # 计算初始整体熵
        try:
            initial_entropy_tensor, n_samples, avg_sim = self.dataset.compute_conditional_entropy_tensor(
                known_indices=known_indices,
                known_values=known_values,
                min_samples=self.min_samples,
                similarity_threshold=self.similarity_threshold
            )
            
            # 计算初始整体熵（所有未知维度的平均熵）
            unknown_entropies = []
            for dim in range(len(sample)):
                if dim not in known_indices:
                    entropy = initial_entropy_tensor[0, dim].item()
                    if entropy != -1:
                        unknown_entropies.append(entropy)
            
            initial_entropy = np.mean(unknown_entropies) if unknown_entropies else 0.0
            results['cumulative_entropy'].append(initial_entropy)
            
            if verbose:
                print(f"\n样本 {sample_idx} (性别={sample[0]:.3f})")
                print(f"初始整体熵: {initial_entropy:.4f}, 匹配样本数: {n_samples}")
        
        except Exception as e:
            print(f"样本 {sample_idx} 初始化失败: {e}")
            return None
        
        # 迭代选择特征
        for iter_idx in range(self.n_iterations):
            try:
                # 计算当前状态下各维度的熵减少量
                reduction_result = self.dataset.compute_entropy_reduction(
                    sample=sample,
                    known_mask=known_mask,
                    min_samples=self.min_samples,
                    similarity_threshold=self.similarity_threshold
                )
                
                if not reduction_result['reductions']:
                    if verbose:
                        print(f"迭代 {iter_idx+1}: 没有可选择的维度")
                    break
                
                # 选择熵减少量最大的维度
                best_dim = max(reduction_result['reductions'].items(), key=lambda x: x[1])[0]
                predicted_reduction = reduction_result['reductions'][best_dim]
                
                # 记录当前整体熵
                current_entropy = reduction_result['current_entropy']
                
                # 将该维度加入已知
                known_indices.append(best_dim)
                known_values.append(sample[best_dim])
                known_mask[best_dim] = -1
                
                # 计算实际的新整体熵
                new_entropy_tensor, n_samples, avg_sim = self.dataset.compute_conditional_entropy_tensor(
                    known_indices=known_indices,
                    known_values=known_values,
                    min_samples=self.min_samples,
                    similarity_threshold=self.similarity_threshold
                )
                
                # 计算新的整体熵
                unknown_entropies = []
                for dim in range(len(sample)):
                    if dim not in known_indices:
                        entropy = new_entropy_tensor[0, dim].item()
                        if entropy != -1:
                            unknown_entropies.append(entropy)
                
                new_entropy = np.mean(unknown_entropies) if unknown_entropies else 0.0
                actual_reduction = current_entropy - new_entropy
                
                # 记录结果
                results['selected_dims'].append(best_dim)
                results['predicted_reductions'].append(predicted_reduction)
                results['actual_reductions'].append(actual_reduction)
                results['cumulative_entropy'].append(new_entropy)
                results['n_samples_matched'].append(n_samples)
                
                iter_info = {
                    'iteration': iter_idx + 1,
                    'selected_dim': best_dim,
                    'feature_name': self.dataset.column_names[best_dim],
                    'predicted_reduction': predicted_reduction,
                    'actual_reduction': actual_reduction,
                    'current_entropy': current_entropy,
                    'new_entropy': new_entropy,
                    'n_samples': n_samples,
                    'avg_similarity': avg_sim
                }
                results['iterations'].append(iter_info)
                
                if verbose:
                    print(f"迭代 {iter_idx+1}: 选择维度{best_dim}({self.dataset.column_names[best_dim]})")
                    print(f"  预测减少: {predicted_reduction:.4f}, 实际减少: {actual_reduction:.4f}")
                    print(f"  整体熵: {current_entropy:.4f} -> {new_entropy:.4f}, 匹配样本: {n_samples}")
                
            except Exception as e:
                if verbose:
                    print(f"迭代 {iter_idx+1} 失败: {e}")
                break
        
        return results
    
    def validate_single_sample_random(self, sample_idx, exclude_dims=None, verbose=False):
        """
        对单个样本使用随机策略进行验证
        
        Args:
            sample_idx: 样本索引
            exclude_dims: 要排除的维度列表（如已在贪心策略中使用的）
            verbose: 是否打印详细信息
            
        Returns:
            dict: 包含完整验证结果的字典
        """
        sample = self.dataset.scaled_data[sample_idx]
        
        # 初始化：维度0（性别）已知
        known_indices = [0]
        known_values = [sample[0]]
        known_mask = np.zeros(len(sample), dtype=np.int32)
        known_mask[0] = -1
        
        # 可选维度（排除维度0和exclude_dims）
        available_dims = list(range(1, len(sample)))
        if exclude_dims:
            available_dims = [d for d in available_dims if d not in exclude_dims]
        
        # 随机选择N个维度
        if len(available_dims) < self.n_iterations:
            selected_dims_random = available_dims
        else:
            selected_dims_random = np.random.choice(available_dims, self.n_iterations, replace=False).tolist()
        
        results = {
            'sample_idx': sample_idx,
            'gender': sample[0],
            'selected_dims': [0] + selected_dims_random,
            'cumulative_entropy': [],
            'entropy_reductions': []
        }
        
        # 计算初始整体熵
        try:
            initial_entropy_tensor, _, _ = self.dataset.compute_conditional_entropy_tensor(
                known_indices=known_indices,
                known_values=known_values,
                min_samples=self.min_samples,
                similarity_threshold=self.similarity_threshold
            )
            
            unknown_entropies = []
            for dim in range(len(sample)):
                if dim not in known_indices:
                    entropy = initial_entropy_tensor[0, dim].item()
                    if entropy != -1:
                        unknown_entropies.append(entropy)
            
            initial_entropy = np.mean(unknown_entropies) if unknown_entropies else 0.0
            results['cumulative_entropy'].append(initial_entropy)
            current_entropy = initial_entropy
        
        except Exception as e:
            if verbose:
                print(f"样本 {sample_idx} 随机策略初始化失败: {e}")
            return None
        
        # 依次加入随机选择的维度
        for dim in selected_dims_random:
            try:
                known_indices.append(dim)
                known_values.append(sample[dim])
                
                # 计算新的整体熵
                new_entropy_tensor, _, _ = self.dataset.compute_conditional_entropy_tensor(
                    known_indices=known_indices,
                    known_values=known_values,
                    min_samples=self.min_samples,
                    similarity_threshold=self.similarity_threshold
                )
                
                unknown_entropies = []
                for d in range(len(sample)):
                    if d not in known_indices:
                        entropy = new_entropy_tensor[0, d].item()
                        if entropy != -1:
                            unknown_entropies.append(entropy)
                
                new_entropy = np.mean(unknown_entropies) if unknown_entropies else 0.0
                reduction = current_entropy - new_entropy
                
                results['cumulative_entropy'].append(new_entropy)
                results['entropy_reductions'].append(reduction)
                current_entropy = new_entropy
                
            except Exception as e:
                if verbose:
                    print(f"随机策略添加维度 {dim} 失败: {e}")
                break
        
        return results
    
    def validate_multiple_samples(self, n_samples=50, seed=42):
        """
        批量验证多个样本
        
        Args:
            n_samples: 验证样本数量
            seed: 随机种子
            
        Returns:
            dict: 包含所有样本的验证结果
        """
        np.random.seed(seed)
        
        # 随机选择样本
        total_samples = len(self.dataset)
        if n_samples > total_samples:
            n_samples = total_samples
        
        sample_indices = np.random.choice(total_samples, n_samples, replace=False)
        
        greedy_results = []
        random_results = []
        
        print(f"\n开始验证 {n_samples} 个样本...")
        for idx in tqdm(sample_indices, desc="验证进度"):
            # 贪心策略
            greedy_res = self.validate_single_sample_greedy(idx, verbose=False)
            if greedy_res:
                greedy_results.append(greedy_res)
                
                # 随机策略（使用不同的维度）
                random_res = self.validate_single_sample_random(idx, verbose=False)
                if random_res:
                    random_results.append(random_res)
        
        print(f"成功验证 {len(greedy_results)} 个样本")
        
        return {
            'greedy': greedy_results,
            'random': random_results,
            'n_iterations': self.n_iterations,
            'min_samples': self.min_samples,
            'similarity_threshold': self.similarity_threshold
        }
    
    def analyze_results(self, validation_results):
        """
        分析验证结果
        
        Args:
            validation_results: validate_multiple_samples的返回结果
            
        Returns:
            dict: 统计分析结果
        """
        greedy_results = validation_results['greedy']
        random_results = validation_results['random']
        
        analysis = {
            'n_samples': len(greedy_results),
            'greedy': {},
            'random': {},
            'comparison': {}
        }
        
        # 分析贪心策略
        greedy_final_entropies = [r['cumulative_entropy'][-1] for r in greedy_results if r['cumulative_entropy']]
        greedy_total_reductions = []
        greedy_prediction_errors = []
        
        for r in greedy_results:
            if r['cumulative_entropy']:
                total_reduction = r['cumulative_entropy'][0] - r['cumulative_entropy'][-1]
                greedy_total_reductions.append(total_reduction)
            
            if r['predicted_reductions'] and r['actual_reductions']:
                for pred, actual in zip(r['predicted_reductions'], r['actual_reductions']):
                    if actual > 0:
                        error = abs(pred - actual) / actual
                        greedy_prediction_errors.append(error)
        
        analysis['greedy'] = {
            'avg_final_entropy': np.mean(greedy_final_entropies) if greedy_final_entropies else 0,
            'std_final_entropy': np.std(greedy_final_entropies) if greedy_final_entropies else 0,
            'avg_total_reduction': np.mean(greedy_total_reductions) if greedy_total_reductions else 0,
            'std_total_reduction': np.std(greedy_total_reductions) if greedy_total_reductions else 0,
            'avg_prediction_error': np.mean(greedy_prediction_errors) if greedy_prediction_errors else 0,
            'median_prediction_error': np.median(greedy_prediction_errors) if greedy_prediction_errors else 0
        }
        
        # 分析随机策略
        random_final_entropies = [r['cumulative_entropy'][-1] for r in random_results if r['cumulative_entropy']]
        random_total_reductions = []
        
        for r in random_results:
            if r['cumulative_entropy']:
                total_reduction = r['cumulative_entropy'][0] - r['cumulative_entropy'][-1]
                random_total_reductions.append(total_reduction)
        
        analysis['random'] = {
            'avg_final_entropy': np.mean(random_final_entropies) if random_final_entropies else 0,
            'std_final_entropy': np.std(random_final_entropies) if random_final_entropies else 0,
            'avg_total_reduction': np.mean(random_total_reductions) if random_total_reductions else 0,
            'std_total_reduction': np.std(random_total_reductions) if random_total_reductions else 0
        }
        
        # 对比分析
        if greedy_total_reductions and random_total_reductions:
            gain_ratio = np.mean(greedy_total_reductions) / np.mean(random_total_reductions)
            analysis['comparison'] = {
                'gain_ratio': gain_ratio,
                'greedy_better_count': sum(1 for g, r in zip(greedy_total_reductions, random_total_reductions) if g > r),
                'improvement_percentage': (gain_ratio - 1) * 100
            }
        
        return analysis
    
    def plot_results(self, validation_results, save_path='validation_results.png'):
        """
        可视化验证结果
        
        Args:
            validation_results: 验证结果
            save_path: 保存路径
        """
        greedy_results = validation_results['greedy']
        random_results = validation_results['random']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('特征选择策略对比：贪心 vs 随机（维度0强制已知）', fontsize=16, fontweight='bold')
        
        # 1. 累积熵曲线（平均）
        ax = axes[0, 0]
        greedy_entropy_curves = [r['cumulative_entropy'] for r in greedy_results if r['cumulative_entropy']]
        random_entropy_curves = [r['cumulative_entropy'] for r in random_results if r['cumulative_entropy']]
        
        if greedy_entropy_curves:
            max_len = max(len(c) for c in greedy_entropy_curves)
            greedy_avg = []
            for i in range(max_len):
                values = [c[i] for c in greedy_entropy_curves if i < len(c)]
                greedy_avg.append(np.mean(values))
            ax.plot(range(len(greedy_avg)), greedy_avg, 'o-', label='贪心策略', linewidth=2, markersize=6)
        
        if random_entropy_curves:
            max_len = max(len(c) for c in random_entropy_curves)
            random_avg = []
            for i in range(max_len):
                values = [c[i] for c in random_entropy_curves if i < len(c)]
                random_avg.append(np.mean(values))
            ax.plot(range(len(random_avg)), random_avg, 's--', label='随机策略', linewidth=2, markersize=6)
        
        ax.set_xlabel('已知特征数量', fontsize=11)
        ax.set_ylabel('平均整体熵', fontsize=11)
        ax.set_title('累积熵曲线对比', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. 总熵减少量分布
        ax = axes[0, 1]
        greedy_reductions = [r['cumulative_entropy'][0] - r['cumulative_entropy'][-1] 
                            for r in greedy_results if r['cumulative_entropy']]
        random_reductions = [r['cumulative_entropy'][0] - r['cumulative_entropy'][-1] 
                            for r in random_results if r['cumulative_entropy']]
        
        ax.boxplot([greedy_reductions, random_reductions], labels=['贪心', '随机'])
        ax.set_ylabel('总信息增益', fontsize=11)
        ax.set_title('信息增益分布对比', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 3. 预测误差分布（仅贪心）
        ax = axes[0, 2]
        prediction_errors = []
        for r in greedy_results:
            if r['predicted_reductions'] and r['actual_reductions']:
                for pred, actual in zip(r['predicted_reductions'], r['actual_reductions']):
                    if actual > 0:
                        error = abs(pred - actual) / actual * 100
                        prediction_errors.append(error)
        
        if prediction_errors:
            ax.hist(prediction_errors, bins=30, edgecolor='black', alpha=0.7)
            ax.axvline(np.mean(prediction_errors), color='red', linestyle='--', 
                      linewidth=2, label=f'均值={np.mean(prediction_errors):.1f}%')
            ax.set_xlabel('相对预测误差 (%)', fontsize=11)
            ax.set_ylabel('频数', fontsize=11)
            ax.set_title('贪心策略预测误差分布', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
        
        # 4. 边际收益递减（贪心）
        ax = axes[1, 0]
        marginal_gains = []
        for r in greedy_results:
            if r['actual_reductions']:
                marginal_gains.append(r['actual_reductions'])
        
        if marginal_gains:
            max_len = max(len(g) for g in marginal_gains)
            avg_marginal = []
            for i in range(max_len):
                values = [g[i] for g in marginal_gains if i < len(g)]
                avg_marginal.append(np.mean(values))
            
            ax.bar(range(1, len(avg_marginal)+1), avg_marginal, alpha=0.7, edgecolor='black')
            ax.set_xlabel('迭代次数', fontsize=11)
            ax.set_ylabel('平均边际增益', fontsize=11)
            ax.set_title('贪心策略边际收益递减', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
        
        # 5. 样本匹配数量变化
        ax = axes[1, 1]
        sample_counts = []
        for r in greedy_results:
            if r['n_samples_matched']:
                sample_counts.append(r['n_samples_matched'])
        
        if sample_counts:
            max_len = max(len(s) for s in sample_counts)
            avg_samples = []
            for i in range(max_len):
                values = [s[i] for s in sample_counts if i < len(s)]
                avg_samples.append(np.mean(values))
            
            ax.plot(range(1, len(avg_samples)+1), avg_samples, 'o-', linewidth=2, markersize=6)
            ax.set_xlabel('迭代次数', fontsize=11)
            ax.set_ylabel('平均匹配样本数', fontsize=11)
            ax.set_title('匹配样本数量变化', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # 6. 统计摘要
        ax = axes[1, 2]
        ax.axis('off')
        
        analysis = self.analyze_results(validation_results)
        
        summary_text = f"""
        验证统计摘要
        ═══════════════════════
        验证样本数: {analysis['n_samples']}
        迭代次数: {validation_results['n_iterations']}
        
        贪心策略
        ─────────────────
        平均信息增益: {analysis['greedy']['avg_total_reduction']:.4f}
        最终平均熵: {analysis['greedy']['avg_final_entropy']:.4f}
        预测误差: {analysis['greedy']['avg_prediction_error']*100:.1f}%
        
        随机策略
        ─────────────────
        平均信息增益: {analysis['random']['avg_total_reduction']:.4f}
        最终平均熵: {analysis['random']['avg_final_entropy']:.4f}
        
        对比结果
        ─────────────────
        增益比率: {analysis['comparison'].get('gain_ratio', 0):.2f}
        性能提升: {analysis['comparison'].get('improvement_percentage', 0):.1f}%
        贪心更优: {analysis['comparison'].get('greedy_better_count', 0)}/{analysis['n_samples']}
        """
        
        # 使用支持中文的字体属性
        from matplotlib.font_manager import FontProperties
        # 尝试获取中文字体
        try:
            font_prop = FontProperties(family='SimHei', size=10)
        except:
            try:
                font_prop = FontProperties(family='Microsoft YaHei', size=10)
            except:
                font_prop = FontProperties(size=10)
        
        ax.text(0.1, 0.5, summary_text, fontproperties=font_prop,
               verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {save_path}")
        plt.show()


def main():
    """主函数"""
    print("="*60)
    print("特征选择算法验证实验")
    print("约束条件：维度0（性别）强制已知")
    print("="*60)
    
    # 加载数据集
    print("\n加载数据集...")
    dataset = DMDataset('./datasets/体质.xlsx')
    print(f"数据集大小: {len(dataset)} 样本")
    print(f"特征维度: {dataset.scaled_data.shape[1]} 维")
    
    # 统计性别分布
    gender_values = dataset.scaled_data[:, 0]
    unique_genders = np.unique(gender_values)
    print(f"\n维度0（性别）分布:")
    for gender in unique_genders:
        count = np.sum(gender_values == gender)
        print(f"  性别值 {gender:.3f}: {count} 样本 ({count/len(dataset)*100:.1f}%)")
    
    # 创建验证器
    validator = FeatureSelectionValidator(
        dataset=dataset,
        n_iterations=10,  # 选择前10个特征
        min_samples=10,
        similarity_threshold=0.95
    )
    
    # 单样本详细验证
    print("\n" + "="*60)
    print("单样本详细验证（样本索引=0）")
    print("="*60)
    single_result = validator.validate_single_sample_greedy(sample_idx=0, verbose=True)
    
    if single_result:
        print("\n选择的特征序列:")
        for i, dim in enumerate(single_result['selected_dims']):
            if i == 0:
                print(f"  {i}. 维度{dim} ({dataset.column_names[dim]}) [强制已知]")
            else:
                print(f"  {i}. 维度{dim} ({dataset.column_names[dim]})")
    
    # 批量验证
    print("\n" + "="*60)
    print("批量样本验证")
    print("="*60)
    
    validation_results = validator.validate_multiple_samples(n_samples=50, seed=42)
    
    # 分析结果
    print("\n" + "="*60)
    print("结果分析")
    print("="*60)
    
    analysis = validator.analyze_results(validation_results)
    
    print(f"\n贪心策略:")
    print(f"  平均信息增益: {analysis['greedy']['avg_total_reduction']:.4f} ± {analysis['greedy']['std_total_reduction']:.4f}")
    print(f"  最终平均熵: {analysis['greedy']['avg_final_entropy']:.4f}")
    print(f"  预测误差: {analysis['greedy']['avg_prediction_error']*100:.2f}% (中位数: {analysis['greedy']['median_prediction_error']*100:.2f}%)")
    
    print(f"\n随机策略:")
    print(f"  平均信息增益: {analysis['random']['avg_total_reduction']:.4f} ± {analysis['random']['std_total_reduction']:.4f}")
    print(f"  最终平均熵: {analysis['random']['avg_final_entropy']:.4f}")
    
    print(f"\n对比结果:")
    print(f"  增益比率: {analysis['comparison']['gain_ratio']:.2f}")
    print(f"  性能提升: {analysis['comparison']['improvement_percentage']:.2f}%")
    print(f"  贪心策略更优的样本数: {analysis['comparison']['greedy_better_count']}/{analysis['n_samples']}")
    
    # 可视化
    print("\n生成可视化图表...")
    validator.plot_results(validation_results, save_path='validation_results.png')
    
    # 保存详细结果
    print("\n保存详细结果...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存为JSON（简化版）
    simplified_results = {
        'timestamp': timestamp,
        'n_samples': analysis['n_samples'],
        'n_iterations': validation_results['n_iterations'],
        'analysis': analysis,
        'sample_results': {
            'greedy': [
                {
                    'sample_idx': r['sample_idx'],
                    'gender': float(r['gender']),
                    'selected_dims': r['selected_dims'],
                    'total_reduction': r['cumulative_entropy'][0] - r['cumulative_entropy'][-1] if r['cumulative_entropy'] else 0
                }
                for r in validation_results['greedy']
            ],
            'random': [
                {
                    'sample_idx': r['sample_idx'],
                    'gender': float(r['gender']),
                    'selected_dims': r['selected_dims'],
                    'total_reduction': r['cumulative_entropy'][0] - r['cumulative_entropy'][-1] if r['cumulative_entropy'] else 0
                }
                for r in validation_results['random']
            ]
        }
    }
    
    with open(f'validation_results_{timestamp}.json', 'w', encoding='utf-8') as f:
        json.dump(simplified_results, f, indent=2, ensure_ascii=False)
    
    print(f"结果已保存到: validation_results_{timestamp}.json")
    
    print("\n" + "="*60)
    print("验证完成！")
    print("="*60)


if __name__ == '__main__':
    main()

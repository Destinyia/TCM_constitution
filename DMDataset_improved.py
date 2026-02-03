"""
改进版 DMDataset - 解决原始算法的问题
"""

import os
import torch
import json
import logging
import numpy as np
import pandas as pd
from enum import Enum
from typing import Dict, Tuple, List, Optional
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler


class SimilarityStrategy(Enum):
    """相似度匹配策略"""
    STRICT = 0      # 要求严格相似度，不足样本返回None
    RELAXED = 1     # 自动降级（原始行为）
    ADAPTIVE = 2    # 根据样本质量自适应调整阈值


class DMDatasetImproved(Dataset):
    """改进版DMDataset - 修复主要问题"""
    
    # 配置常数
    EPSILON_DEFAULTS = {
        'normalized': 1e-5,     # MinMaxScaler [0,1] - 改为更大
        'comparison': 1e-6,     # 浮点数比较
    }
    
    SPECIAL_DIMENSIONS = {
        0: 'exact_match'  # 维度0需要精确匹配（如果是体质类型）
    }
    
    def __init__(self, file_path, sheet_name=0, transform=None, log_level=logging.WARNING):
        """
        Args:
            file_path (str): Path to the Excel file.
            sheet_name (str or int, optional): Name or index of the sheet to load.
            transform (callable, optional): Optional transform to be applied on a sample.
            log_level: 日志级别
        """
        # 设置日志
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(log_level)
        
        # 统计信息
        self.stats = {
            'similarity_match_calls': 0,
            'similarity_degradation_count': 0,
            'entropy_computation_failures': 0,
        }
        
        # 加载数据
        self.df = pd.read_excel(file_path, sheet_name=sheet_name, index_col=0)
        self.df = self.df.drop(columns=self.df.columns[[-1, -2]])
        self.column_types = self.df.loc['column_types'].values
        self.df.drop('column_types', axis=0, inplace=True)
        
        # 处理特殊值
        self._handle_special_values()
        
        self.transform = transform
        self.column_names = self.df.columns.values
        
        # 初始化缩放器
        self.scaler = MinMaxScaler()
        self.scaled_data = self.scaler.fit_transform(self.df.values)
        
        # 恢复特殊值标记（应该在 [0,1] 范围内的 -1）
        for col_idx in [37, 38]:
            self.scaled_data[self._get_missing_marker_mask(self.df.values[:, col_idx], '-3'), col_idx] = -1.0
        
        # 数据完整性检查
        self._validate_data_integrity()
        
        self.tensor = torch.Tensor(self.scaled_data.astype(np.float32))
        self.uniques = [np.unique(self.scaled_data[:, i]) for i in range(self.scaled_data.shape[1])]
    
    def _handle_special_values(self):
        """处理特殊值（-3）"""
        for col_idx in [37, 38]:
            col_data = self.df.values[:, col_idx].copy()
            mask = col_data == '-3'
            self.df.values[mask, col_idx] = 1
    
    def _get_missing_marker_mask(self, values, marker='-3'):
        """获取特殊值标记的掩码"""
        return values == marker
    
    def _validate_data_integrity(self):
        """【改进】检查数据完整性"""
        # 检查NaN
        nan_count = np.isnan(self.scaled_data).sum()
        if nan_count > 0:
            self.logger.warning(f"数据中包含{nan_count}个NaN值")
        
        # 检查值范围（应该是 [-1, 1] 或 [0, 1]）
        valid_range = (self.scaled_data >= -1.0) & (self.scaled_data <= 1.0)
        invalid_count = (~valid_range).sum()
        if invalid_count > 0:
            self.logger.error(f"{invalid_count}个值超出[-1,1]范围")
            raise ValueError(f"数据中有{invalid_count}个值超出范围")
    
    def _validate_input(self, known_indices, known_values):
        """【改进】验证输入数据的有效性"""
        # 检查索引范围
        if not all(isinstance(idx, (int, np.integer)) for idx in known_indices):
            raise TypeError("索引必须是整数类型")
        
        if not all(0 <= idx < self.scaled_data.shape[1] for idx in known_indices):
            raise ValueError(f"索引超出范围 [0, {self.scaled_data.shape[1]-1}]: {known_indices}")
        
        # 检查值的范围
        for val in known_values:
            if np.isnan(val) or np.isinf(val):
                raise ValueError(f"包含NaN或inf: {val}")
            if not (-1.0 - 1e-5 <= val <= 1.0 + 1e-5):
                self.logger.warning(f"值 {val} 略超出范围，将被裁剪")
        
        # 检查长度一致性
        if len(known_indices) != len(known_values):
            raise ValueError(f"索引长度{len(known_indices)} ≠ 值长度{len(known_values)}")
        
        # 检查重复索引
        if len(set(known_indices)) != len(known_indices):
            raise ValueError(f"索引中有重复值: {known_indices}")
    
    def __len__(self):
        return len(self.scaled_data)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        sample = self.scaled_data[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return torch.tensor(sample, dtype=torch.float32)
    
    def denormal(self, data):
        """反归一化"""
        return self.scaler.inverse_transform(data)
    
    def cosine_similarity_match(self, known_indices, known_values, 
                                similarity_threshold=0.95, 
                                min_samples=10, 
                                epsilon=None,
                                strategy=SimilarityStrategy.ADAPTIVE) -> Dict:
        """
        【改进】使用余弦相似度匹配样本
        
        改进点：
        1. 返回字典，包含置信度等额外信息
        2. 支持多种匹配策略
        3. 动态epsilon选择
        4. 返回降级标志
        
        Args:
            known_indices: 已知特征的维度索引
            known_values: 对应已知特征的具体取值（归一化后）
            similarity_threshold: 余弦相似度阈值
            min_samples: 最小样本数量要求
            epsilon: 浮点数比较容差（None时自动选择）
            strategy: 匹配策略
        
        Returns:
            dict: {
                'indices': 选中的样本索引数组,
                'n_samples': 实际样本数量,
                'avg_similarity': 平均相似度,
                'similarity_std': 相似度标准差,
                'is_degraded': 是否降级,
                'degradation_factor': 降级程度 [0,1],
                'strategy_used': 最终使用的策略
            }
        """
        # 验证输入
        self._validate_input(known_indices, known_values)
        self.stats['similarity_match_calls'] += 1
        
        if epsilon is None:
            epsilon = self.EPSILON_DEFAULTS['comparison']
        
        # 构建查询向量（仅已知维度）
        query_vector = torch.tensor(known_values, dtype=torch.float32).unsqueeze(0)
        
        # 提取数据集中已知维度的数据
        known_data = torch.tensor(
            self.scaled_data[:, known_indices], dtype=torch.float32
        )
        
        # 计算余弦相似度
        query_norm = torch.norm(query_vector, dim=1, keepdim=True).clamp(min=epsilon)
        data_norm = torch.norm(known_data, dim=1, keepdim=True).clamp(min=epsilon)
        
        query_normalized = query_vector / query_norm
        data_normalized = known_data / data_norm
        
        similarities = torch.mm(query_normalized, data_normalized.T).squeeze(0)
        
        # 【改进】严格相似度匹配
        exact_match_mask = similarities >= similarity_threshold
        exact_match_indices = torch.where(exact_match_mask)[0]
        
        is_degraded = False
        degradation_factor = 0.0
        strategy_used = strategy.name
        
        if len(exact_match_indices) >= min_samples:
            # 有足够的高相似度样本
            selected_indices = exact_match_indices
            avg_similarity = similarities[exact_match_indices].mean().item()
            similarity_std = similarities[exact_match_indices].std().item()
        else:
            # 处理不足情况
            if strategy == SimilarityStrategy.STRICT:
                self.logger.warning(
                    f"严格模式：高相似度样本不足 "
                    f"({len(exact_match_indices)} < {min_samples})"
                )
                return {
                    'indices': np.array([], dtype=int),
                    'n_samples': 0,
                    'avg_similarity': 0.0,
                    'similarity_std': 0.0,
                    'is_degraded': True,
                    'degradation_factor': 1.0,
                    'strategy_used': 'STRICT_FAILED'
                }
            
            elif strategy == SimilarityStrategy.RELAXED:
                # 原始行为：自动降级
                is_degraded = True
                k = max(min_samples, len(exact_match_indices))
                k = min(k, len(similarities))
                
                top_similarities, top_indices = torch.topk(similarities, k=k)
                selected_indices = top_indices
                avg_similarity = top_similarities.mean().item()
                similarity_std = top_similarities.std().item()
                degradation_factor = 1.0 - (avg_similarity / similarity_threshold)
                
                self.logger.warning(
                    f"相似度降级：需要{min_samples}样本，"
                    f"只找到{len(exact_match_indices)}个高相似度，"
                    f"降级使用{k}个，平均相似度{avg_similarity:.4f}"
                )
            
            else:  # ADAPTIVE
                # 自适应策略：根据相似度分布调整阈值
                q25 = torch.quantile(similarities, 0.25).item()
                q50 = torch.quantile(similarities, 0.50).item()
                
                adaptive_threshold = max(q50, similarity_threshold * 0.8)
                adaptive_mask = similarities >= adaptive_threshold
                adaptive_indices = torch.where(adaptive_mask)[0]
                
                if len(adaptive_indices) >= min_samples:
                    selected_indices = adaptive_indices
                    avg_similarity = similarities[adaptive_indices].mean().item()
                    similarity_std = similarities[adaptive_indices].std().item()
                    is_degraded = adaptive_threshold < similarity_threshold
                    degradation_factor = max(0, 1.0 - adaptive_threshold / similarity_threshold)
                    strategy_used = f'ADAPTIVE(threshold={adaptive_threshold:.4f})'
                else:
                    # 最后退路：获取最接近的N个样本
                    k = max(min_samples, 10)
                    top_similarities, top_indices = torch.topk(similarities, k=k)
                    selected_indices = top_indices
                    avg_similarity = top_similarities.mean().item()
                    similarity_std = top_similarities.std().item()
                    is_degraded = True
                    degradation_factor = 1.0
                    strategy_used = 'FALLBACK'
            
            if is_degraded:
                self.stats['similarity_degradation_count'] += 1
        
        result = {
            'indices': selected_indices.cpu().numpy(),
            'n_samples': len(selected_indices),
            'avg_similarity': avg_similarity,
            'similarity_std': similarity_std,
            'is_degraded': is_degraded,
            'degradation_factor': float(degradation_factor),
            'strategy_used': strategy_used
        }
        
        self.logger.debug(f"相似度匹配结果: {result}")
        return result
    
    def _discretize_feature(self, feature_values, method='quantile', n_bins=None):
        """
        【改进】更好的离散化方法
        
        Args:
            feature_values: 特征值数组
            method: 'quantile'(等频), 'uniform'(等宽), 'kmeans'
            n_bins: 箱数（None时自动选择）
        
        Returns:
            tuple: (discretized, n_bins_used, info_loss_estimate)
        """
        valid_values = feature_values[~self._has_missing_marker_vectorized(feature_values)]
        
        if len(valid_values) == 0:
            return np.array([], dtype=int), 1, 1.0
        
        # 自动选择合适的箱数（Sturges 准则）
        if n_bins is None:
            n_bins = int(np.ceil(np.log2(len(valid_values)) + 1))
            n_bins = np.clip(n_bins, 3, 20)
        
        try:
            if method == 'quantile':
                # 等频分箱（更好地处理倾斜分布）
                discretized, bin_edges = pd.qcut(
                    valid_values, q=n_bins, labels=False, 
                    retbins=True, duplicates='drop'
                )
                n_bins_actual = len(bin_edges) - 1
            
            elif method == 'uniform':
                # 等宽分箱
                discretized = np.digitize(
                    valid_values, bins=np.linspace(0, 1, n_bins)
                )
                n_bins_actual = n_bins
            
            else:
                raise ValueError(f"Unknown discretization method: {method}")
            
            # 估计信息损失（越多非空箱，信息损失越小）
            unique_bins = len(np.unique(discretized))
            info_loss = 1.0 - (unique_bins / len(valid_values))
            
            return discretized, n_bins_actual, info_loss
        
        except Exception as e:
            self.logger.error(f"离散化失败: {e}")
            return np.array([], dtype=int), 1, 1.0
    
    def _has_missing_marker_vectorized(self, values, marker=-1.0, epsilon=None):
        """向量化的特殊值检查"""
        if epsilon is None:
            epsilon = self.EPSILON_DEFAULTS['comparison']
        return np.abs(np.asarray(values) - marker) < epsilon
    
    def _compute_feature_entropies(self, indices, data, epsilon=1e-8, 
                                   discretize_method='quantile'):
        """
        【改进】计算特征熵
        
        改进点：
        1. 改进离散化策略
        2. 更好的特殊值处理
        3. 返回信息损失评估
        
        Args:
            indices: 要计算熵的特征索引
            data: 数据矩阵
            epsilon: 平滑参数
            discretize_method: 离散化方法
        
        Returns:
            dict: {feature_index: {'entropy': value, 'info_loss': value, 'n_samples': int}}
        """
        entropies = {}
        n_samples = len(data)
        
        if n_samples == 0:
            return {idx: {'entropy': 0.0, 'info_loss': 0.0, 'n_samples': 0} for idx in indices}
        
        for idx in indices:
            feature_values = data[:, idx]
            
            # 找有效值（非特殊标记）
            valid_mask = ~self._has_missing_marker_vectorized(feature_values)
            valid_values = feature_values[valid_mask]
            
            if len(valid_values) == 0:
                entropies[idx] = {'entropy': 0.0, 'info_loss': 1.0, 'n_samples': 0}
                continue
            
            # 离散化
            discretized, n_bins, info_loss = self._discretize_feature(
                feature_values, method=discretize_method
            )
            
            if len(discretized) == 0:
                entropies[idx] = {'entropy': 0.0, 'info_loss': 1.0, 'n_samples': len(valid_values)}
                continue
            
            # 计算概率分布
            unique_values, counts = np.unique(discretized, return_counts=True)
            probabilities = counts / len(discretized)
            
            # 计算熵
            entropy = -np.sum(probabilities * np.log(probabilities + epsilon))
            
            entropies[idx] = {
                'entropy': float(entropy),
                'info_loss': float(info_loss),
                'n_samples': len(valid_values)
            }
        
        return entropies
    
    def compute_conditional_entropy_strict(self, known_indices, known_values,
                                           tolerance=1e-5):
        """
        【改进】严格的条件熵计算
        
        要求已知维度 **精确匹配**（允许小容差）
        这才是真正的 H(X|Y=y) 条件熵
        
        Args:
            known_indices: 已知维度
            known_values: 已知值（需要精确匹配）
            tolerance: 允许的匹配容差（相对于[0,1]范围）
        
        Returns:
            tuple: (entropy_tensor [1, n_dims], n_matched_samples, matched_fraction)
        """
        self._validate_input(known_indices, known_values)
        
        # 构建精确匹配掩码
        mask = np.ones(len(self.scaled_data), dtype=bool)
        for idx, val in zip(known_indices, known_values):
            col_data = self.scaled_data[:, idx]
            col_mask = np.abs(col_data - val) <= tolerance
            mask &= col_mask
        
        matched_data = self.scaled_data[mask]
        n_matched = len(matched_data)
        matched_fraction = n_matched / len(self.scaled_data)
        
        if n_matched < 5:
            self.logger.warning(
                f"严格匹配样本不足: {n_matched} < 5, "
                f"匹配率: {matched_fraction:.2%}"
            )
        
        # 创建结果tensor
        result_tensor = torch.full((1, self.scaled_data.shape[1]), -1.0, 
                                   dtype=torch.float32)
        
        # 计算未知维度的熵
        all_indices = set(range(self.scaled_data.shape[1]))
        unknown_indices = list(all_indices - set(known_indices))
        
        if matched_data.size > 0 and unknown_indices:
            entropies = self._compute_feature_entropies(
                unknown_indices, matched_data
            )
            for idx in unknown_indices:
                result_tensor[0, idx] = entropies[idx]['entropy']
        
        return result_tensor, n_matched, matched_fraction
    
    def get_stats(self):
        """获取统计信息"""
        return self.stats.copy()
    
    def report_stats(self):
        """生成统计报告"""
        total_calls = self.stats['similarity_match_calls']
        degradations = self.stats['similarity_degradation_count']
        
        if total_calls > 0:
            degradation_rate = degradations / total_calls
            self.logger.info(
                f"统计信息:\n"
                f"  - 相似度匹配调用次数: {total_calls}\n"
                f"  - 降级发生次数: {degradations}\n"
                f"  - 降级率: {degradation_rate:.2%}"
            )
        else:
            self.logger.info("还未进行任何相似度匹配")


if __name__ == '__main__':
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(name)s - %(levelname)s - %(message)s'
    )
    
    # 加载数据集
    try:
        dataset = DMDatasetImproved('./datasets/体质.xlsx', log_level=logging.INFO)
        print(f"数据集加载成功，大小: {len(dataset)}")
        
        # 测试改进的余弦相似度匹配
        print("\n=== 测试相似度匹配 ===")
        result = dataset.cosine_similarity_match(
            known_indices=[0, 1, 2],
            known_values=[0.5, 0.3, 0.7],
            similarity_threshold=0.95,
            min_samples=10,
            strategy=SimilarityStrategy.ADAPTIVE
        )
        print(f"匹配结果: {result}")
        
        # 测试严格条件熵
        print("\n=== 测试严格条件熵 ===")
        entropy_tensor, n_matched, matched_frac = dataset.compute_conditional_entropy_strict(
            known_indices=[0, 1],
            known_values=[0.5, 0.3],
            tolerance=1e-5
        )
        print(f"精确匹配样本: {n_matched} ({matched_frac:.2%})")
        
        # 输出统计
        dataset.report_stats()
        
    except Exception as e:
        logging.error(f"运行出错: {e}", exc_info=True)

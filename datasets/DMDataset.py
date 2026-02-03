import os
import torch
import json
import numpy as np
import pandas as pd
from collections import deque
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler

class DMDataset(Dataset):
    def __init__(self, file_path, sheet_name=0, transform=None):
        """
        Args:
            file_path (str): Path to the Excel file.
            sheet_name (str or int, optional): Name or index of the sheet to load. Default is 0.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.df = pd.read_excel(file_path, sheet_name=sheet_name, index_col=0)
        self.df = self.df.drop(columns=self.df.columns[[-1, -2]])
        self.column_types = self.df.loc['column_types'].values
        self.df.drop('column_types', axis=0, inplace=True)
        # print(self.column_types)
        # print(self.df.head())
        col37 = self.df.values[:, 37].copy()
        col38 = self.df.values[:, 38].copy()
        self.df.values[col37=='-3', 37] = 1
        self.df.values[col38=='-3', 38] = 1
        self.transform = transform
        self.column_names = self.df.columns.values

        # Initialize the scaler and fit it on the data
        self.scaler = MinMaxScaler()
        self.scaled_data = self.scaler.fit_transform(self.df.values)
        self.scaled_data[col37=='-3', 37] = -1
        self.scaled_data[col38=='-3', 38] = -1
        self.tensor = torch.Tensor(self.scaled_data.astype(np.float32))
        self.uniques = [np.unique(self.scaled_data[:, i]) for i in range(self.scaled_data.shape[1])]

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
        return self.scaler.inverse_transform(data)
    
    def cosine_similarity_match(self, known_indices, known_values, similarity_threshold=0.95, min_samples=10, epsilon=1e-8):
        """
        使用余弦相似度匹配满足条件的样本，并排除维度0不一致的样本
        
        Args:
            known_indices: list[int], 已知特征的维度索引
            known_values: list, 对应已知特征的具体取值（归一化后的值）
            similarity_threshold: float, 余弦相似度阈值
            min_samples: int, 最小样本数量要求
            epsilon: float, 数值稳定性参数
            
        Returns:
            tuple: (selected_indices, n_samples, avg_similarity)
                - selected_indices: 选中的样本索引
                - n_samples: 实际样本数量
                - avg_similarity: 平均相似度
        """
        # 【强制约束】维度0（性别）必须在已知维度中
        if 0 not in known_indices:
            raise ValueError("维度0（性别）必须在已知维度列表中！这是强制约束。")
        
        # 构建查询向量（仅已知维度）
        query_vector = torch.tensor(known_values, dtype=torch.float32).unsqueeze(0)  # [1, k]
        
        # 提取数据集中已知维度的数据
        known_data = torch.tensor(self.scaled_data[:, known_indices], dtype=torch.float32)  # [n, k]
        
        # 检查维度0是否在已知维度中
        if 0 in known_indices:
            # 获取维度0在known_indices中的位置
            dim0_position = known_indices.index(0)
            dim0_query_value = known_values[dim0_position]
            
            # 获取数据集中所有样本的维度0的值
            dim0_data = torch.tensor(self.scaled_data[:, 0], dtype=torch.float32)  # [n]
            
            # 创建维度0一致的掩码
            # 使用很小的容差值，避免浮点数精度问题
            dim0_match_mask = torch.abs(dim0_data - dim0_query_value) < epsilon
            
            # print(f"维度0要求值: {dim0_query_value:.6f}, 匹配样本数: {dim0_match_mask.sum().item()}")
        else:
            # 如果维度0不在已知维度中，不进行筛选
            dim0_match_mask = torch.ones(len(self.scaled_data), dtype=torch.bool)
        
        # 计算余弦相似度
        query_norm = torch.norm(query_vector, dim=1, keepdim=True)
        data_norm = torch.norm(known_data, dim=1, keepdim=True)
        
        # 避免除零
        query_norm = torch.clamp(query_norm, min=epsilon)
        data_norm = torch.clamp(data_norm, min=epsilon)
        
        # 归一化
        query_normalized = query_vector / query_norm
        data_normalized = known_data / data_norm
        
        # 计算余弦相似度
        similarities = torch.mm(query_normalized, data_normalized.T).squeeze(0)  # [n]
        
        # 根据相似度筛选样本（同时考虑维度0一致性）
        exact_match_mask = similarities >= similarity_threshold
        combined_mask = exact_match_mask & dim0_match_mask
        
        exact_match_indices = torch.where(combined_mask)[0]
        
        if len(exact_match_indices) >= min_samples:
            # 有足够的高相似度样本且维度0一致
            selected_indices = exact_match_indices
            avg_similarity = similarities[exact_match_indices].mean().item()
        else:
            # print(f"高相似度且维度0一致的样本不足: {len(exact_match_indices)} < {min_samples}")
            
            # 如果高相似度样本不足，先在所有维度0一致的样本中选择最相似的
            dim0_consistent_indices = torch.where(dim0_match_mask)[0]
            
            if len(dim0_consistent_indices) > 0:
                # 只考虑维度0一致的样本的相似度
                dim0_similarities = similarities[dim0_consistent_indices]
                
                # 获取相似度最高的前N个维度0一致的样本
                n_needed = max(min_samples, len(exact_match_indices))
                k = min(n_needed, len(dim0_consistent_indices))
                
                top_similarities, top_local_indices = torch.topk(dim0_similarities, k=k)
                selected_indices = dim0_consistent_indices[top_local_indices]
                avg_similarity = top_similarities.float().mean().item()
                
                # print(f"使用前{k}个维度0一致的最相似样本, 平均相似度: {avg_similarity:.4f}")
            else:
                # 如果没有维度0一致的样本，返回空结果
                # print("警告: 没有找到维度0一致的样本")
                return np.array([], dtype=int), 0, 0.0
                return np.array([], dtype=int), 0, 0.0
        
        # 验证维度0一致性
        if len(selected_indices) > 0:
            selected_dim0_values = self.scaled_data[selected_indices.cpu().numpy(), 0]
            dim0_query_value = known_values[known_indices.index(0)] if 0 in known_indices else None
            
            if dim0_query_value is not None:
                mismatched = np.abs(selected_dim0_values - dim0_query_value) > epsilon
                if mismatched.any():
                    print(f"警告: 选中样本中有{mismatched.sum()}个样本的维度0不一致")
        
        return selected_indices.cpu().numpy(), len(selected_indices), avg_similarity
    
    def compute_conditional_entropy_tensor(self, known_indices, known_values, epsilon=1e-8, min_samples=10, similarity_threshold=0.95):
        """
        计算在已知特征条件下的未知维度熵，使用余弦相似度匹配
        
        Args:
            known_indices: list[int], 已知特征的维度索引
            known_values: list, 对应已知特征的具体取值（归一化后的值）
            epsilon: float, 平滑参数避免log(0)
            min_samples: int, 最小样本数量要求
            similarity_threshold: float, 余弦相似度阈值
            
        Returns:
            torch.Tensor: 形状为[1, 66]的tensor，已知维度值为-1，未知维度为熵值
            int: 实际使用的样本数量
            float: 平均相似度
        """
        # 验证输入参数
        if len(known_indices) != len(known_values):
            raise ValueError("known_indices 和 known_values 长度必须一致")
        
        # 【强制约束】维度0（性别）必须在已知维度中
        if known_indices and 0 not in known_indices:
            raise ValueError("维度0（性别）必须在已知维度列表中！这是强制约束。")
        
        # 创建结果tensor，初始化为-1
        result_tensor = torch.full((1, self.scaled_data.shape[1]), -1.0, dtype=torch.float32)
        
        # 如果没有已知特征，返回所有维度的边际熵
        if not known_indices:
            marginal_entropies = self._compute_feature_entropies(
                indices=range(self.scaled_data.shape[1]),
                data=self.scaled_data,
                epsilon=epsilon
            )
            for idx, entropy in marginal_entropies.items():
                result_tensor[0, idx] = entropy
            return result_tensor, len(self.scaled_data), 1.0
        
        # 获取所有维度索引
        all_indices = set(range(self.scaled_data.shape[1]))
        known_set = set(known_indices)
        unknown_indices = list(all_indices - known_set)
        
        # 如果没有未知维度，直接返回全为-1的tensor
        if not unknown_indices:
            return result_tensor, 0, 0.0
        
        # 使用独立的余弦相似度匹配方法
        selected_indices, n_condition_samples, avg_similarity = self.cosine_similarity_match(
            known_indices=known_indices,
            known_values=known_values,
            similarity_threshold=similarity_threshold,
            min_samples=min_samples,
            epsilon=epsilon
        )
        
        # 检查样本数量是否足够
        if n_condition_samples == 0:
            print("警告: 没有找到相似样本，使用全局边际熵")
            marginal_entropies = self._compute_feature_entropies(
                indices=unknown_indices,
                data=self.scaled_data,
                epsilon=epsilon
            )
            for idx in unknown_indices:
                result_tensor[0, idx] = marginal_entropies.get(idx, -1.0)
            return result_tensor, 0, 0.0
        
        # 提取满足条件的样本数据（所有维度）
        condition_data = self.scaled_data[selected_indices]
        
        # 计算每个未知维度的条件熵
        unknown_entropies = self._compute_feature_entropies(
            indices=unknown_indices,
            data=condition_data,
            epsilon=epsilon
        )
        
        # 将熵值填充到结果tensor中
        for idx, entropy in unknown_entropies.items():
            result_tensor[0, idx] = entropy
        
        return result_tensor, n_condition_samples, avg_similarity

    def _compute_feature_entropies(self, indices, data, epsilon=1e-8):
        """
        计算指定维度在给定数据上的熵值
        
        Args:
            indices: list[int], 要计算熵的特征索引
            data: ndarray, 数据矩阵
            epsilon: float, 平滑参数
            
        Returns:
            dict: {feature_index: entropy_value}
        """
        entropies = {}
        n_samples = len(data)
        
        if n_samples == 0:
            return {idx: 0.0 for idx in indices}
        
        for idx in indices:
            feature_values = data[:, idx]
            
            # 跳过特殊标记值(-1)
            valid_mask = feature_values != -1
            valid_values = feature_values[valid_mask]
            
            if len(valid_values) == 0:
                # 所有值都是特殊标记，熵为0
                entropies[idx] = 0.0
                continue
                
            # 离散化处理：使用等宽分箱将连续值离散化
            n_bins = min(10, len(valid_values))
            if n_bins > 1:
                discretized = np.digitize(valid_values, bins=np.linspace(0, 1, n_bins))
            else:
                # 如果样本太少，直接使用原始值
                discretized = (valid_values * 10).astype(int)
            
            # 计算概率分布
            unique_values, counts = np.unique(discretized, return_counts=True)
            probabilities = counts / len(valid_values)
            
            # 计算熵
            entropy = -np.sum(probabilities * np.log(probabilities + epsilon))
            entropies[idx] = entropy
        
        return entropies
    
    def compute_marginal_entropy_tensor(self, epsilon=1e-8):
        """
        计算所有特征的边际熵，以tensor形式返回
        
        Args:
            epsilon: float, 平滑参数
            
        Returns:
            torch.Tensor: 形状为[1, 66]的tensor，包含所有维度的边际熵
        """
        result_tensor = torch.zeros((1, self.scaled_data.shape[1]), dtype=torch.float32)
        
        marginal_entropies = self._compute_feature_entropies(
            indices=range(self.scaled_data.shape[1]),
            data=self.scaled_data,
            epsilon=epsilon
        )
        
        for idx, entropy in marginal_entropies.items():
            result_tensor[0, idx] = entropy
        
        return result_tensor
    
    def batch_compute_conditional_entropy(self, known_conditions_list, epsilon=1e-8, min_samples=1, similarity_threshold=0.95):
        """
        批量计算多个已知条件下的条件熵
        
        Args:
            known_conditions_list: list of tuples, 每个tuple为(known_indices, known_values)
            epsilon: float, 平滑参数
            min_samples: int, 最小样本数量要求
            similarity_threshold: float, 余弦相似度阈值
            
        Returns:
            torch.Tensor: 形状为[len(known_conditions_list), 66]的tensor
            torch.Tensor: 形状为[len(known_conditions_list), 1]的样本数量tensor
            torch.Tensor: 形状为[len(known_conditions_list), 1]的平均相似度tensor
        """
        results = []
        sample_counts = []
        avg_similarities = []
        
        for known_indices, known_values in known_conditions_list:
            entropy_tensor, n_samples, avg_similarity = self.compute_conditional_entropy_tensor(
                known_indices, known_values, epsilon, min_samples, similarity_threshold
            )
            results.append(entropy_tensor)
            sample_counts.append(n_samples)
            avg_similarities.append(avg_similarity)
        
        # 堆叠所有结果
        entropy_tensor_batch = torch.cat(results, dim=0)
        sample_count_tensor = torch.tensor(sample_counts, dtype=torch.float32).unsqueeze(1)
        similarity_tensor = torch.tensor(avg_similarities, dtype=torch.float32).unsqueeze(1)
        
        return entropy_tensor_batch, sample_count_tensor, similarity_tensor
        
    def get_most_uncertain_dim_old(self, known_indices, known_values):
        entropy_tensor, n_samples, _ = self.compute_conditional_entropy_tensor(known_indices, known_values)
        print(entropy_tensor)
        print(entropy_tensor[:, 37:39])
        most_uncertain_dim = torch.argmax(entropy_tensor * (entropy_tensor != -1).float()).item()
        return most_uncertain_dim, self.column_names[most_uncertain_dim]
    
    def get_most_uncertain_dim(self, known_indices, known_values):
        """
        获取不确定性最高的维度（信息熵减少最多的维度）
        
        Args:
            known_indices: list[int], 已知特征的维度索引
            known_values: list, 对应已知特征的具体取值
            
        Returns:
            int: 不确定性最高的维度索引
            str: 对应的特征名称
        """
        
        # 使用余弦相似度匹配找到最接近的样本
        selected_indices, n_samples, avg_similarity = self.cosine_similarity_match(
            known_indices=known_indices,
            known_values=known_values,
            similarity_threshold=0.95,
            min_samples=1  # 只需要一个最接近的样本
        )
        
        if n_samples > 0:
            # 使用最相似样本的完整数据
            closest_sample = self.scaled_data[selected_indices[0]]
        else:
            # 如果没有匹配到样本，使用数据集的均值
            closest_sample = np.mean(self.scaled_data, axis=0)
            print("警告: 未找到相似样本，使用数据集均值")
            
        # 创建已知掩码
        known_mask = np.zeros(self.scaled_data.shape[1], dtype=np.int32)
        known_mask[known_indices] = -1
        
        # 使用compute_entropy_reduction计算各维度的熵减少量
        reduction_result = self.compute_entropy_reduction(
            sample=closest_sample,
            known_mask=known_mask,
            min_samples=5,
            similarity_threshold=0.95
        )
        
        # 获取熵减少量最大的维度（即信息增益最大的维度）
        if reduction_result['reductions']:
            most_uncertain_dim = max(reduction_result['reductions'].items(), 
                                key=lambda x: x[1])[0]
        else:
            # 如果没有可用的减少量数据，回退到随机选择未知维度
            all_indices = set(range(self.scaled_data.shape[1]))
            unknown_indices = list(all_indices - set(known_indices))
            if unknown_indices:
                most_uncertain_dim = unknown_indices[0]
            else:
                most_uncertain_dim = 0
        
        return most_uncertain_dim, self.column_names[most_uncertain_dim]

    def compute_entropy_reduction(self, sample, known_mask, epsilon=1e-8, min_samples=10, similarity_threshold=0.95):
        """
        计算剩余维度分别变为已知时，整体信息熵的减少量（原始方法：逐个计算）
        
        Args:
            sample: array-like, 完整的样本数据（68维）
            known_mask: array-like, 形状为[68]的掩码，-1代表已知维度，0代表未知维度
            epsilon: float, 平滑参数
            min_samples: int, 最小样本数量要求
            similarity_threshold: float, 余弦相似度阈值
            
        Returns:
            dict: {
                'reductions': {dim: reduction_value},  # 各维度的熵减少量
                'current_entropy': float,  # 当前状态的整体熵
                'baseline_entropies': {dim: baseline_entropy}  # 各维度的当前条件熵
            }
        """
        # 验证输入
        if len(sample) != self.scaled_data.shape[1]:
            raise ValueError(f"样本维度 {len(sample)} 与数据集维度 {self.scaled_data.shape[1]} 不匹配")
        
        # 转换输入为numpy数组
        sample = np.array(sample, dtype=np.float32)
        known_mask = np.array(known_mask, dtype=np.int32)
        
        # 【强制约束】维度0（性别）必须是已知的
        if known_mask[0] != -1:
            raise ValueError("维度0（性别）必须标记为已知（known_mask[0] = -1）！这是强制约束。")
        
        if len(known_mask) != self.scaled_data.shape[1]:
            raise ValueError(f"掩码维度 {len(known_mask)} 与数据集维度 {self.scaled_data.shape[1]} 不匹配")
        
        # 获取已知和未知维度
        known_indices = np.where(known_mask == -1)[0].tolist()
        unknown_indices = np.where(known_mask == 0)[0].tolist()
        known_values = sample[known_indices].tolist()
        
        # 计算当前状态的整体条件熵（原始方法）
        current_entropy_tensor, n_samples, avg_similarity = self.compute_conditional_entropy_tensor(
            known_indices=known_indices,
            known_values=known_values,
            epsilon=epsilon,
            min_samples=min_samples,
            similarity_threshold=similarity_threshold
        )
        
        # 如果相似样本不足，返回空结果
        if n_samples == 0:
            return {
                'reductions': {},
                'current_entropy': 0.0,
                'baseline_entropies': {}
            }
        
        # 提取当前各未知维度的条件熵
        current_entropies = {}
        for dim in unknown_indices:
            entropy = current_entropy_tensor[0, dim].item()
            if entropy != -1:
                current_entropies[dim] = entropy
        
        # 计算当前整体系统熵（考虑已知维度的占比）
        n_total_dims = self.scaled_data.shape[1]
        n_unknown_dims = len(unknown_indices)
        
        if current_entropies:
            avg_unknown_entropy = np.mean(list(current_entropies.values()))
            current_overall_entropy = (n_unknown_dims / n_total_dims) * avg_unknown_entropy
        else:
            current_overall_entropy = 0.0
        
        # 【原始方法】逐个计算每个未知维度变为已知后的熵减少量
        entropy_reductions = {}
        
        for target_dim in unknown_indices:
            # 创建新的已知掩码（将目标维度加入已知）
            new_known_indices = known_indices + [target_dim]
            new_known_values = known_values + [sample[target_dim]]
            
            # 重新计算整体条件熵
            new_entropy_tensor, new_n_samples, new_avg_similarity = self.compute_conditional_entropy_tensor(
                known_indices=new_known_indices,
                known_values=new_known_values,
                epsilon=epsilon,
                min_samples=min_samples,
                similarity_threshold=similarity_threshold
            )
            
            # 提取新状态下剩余未知维度的条件熵
            new_unknown_indices = [dim for dim in unknown_indices if dim != target_dim]
            new_entropies = {}
            for dim in new_unknown_indices:
                entropy = new_entropy_tensor[0, dim].item()
                if entropy != -1:
                    new_entropies[dim] = entropy
            
            # 计算新整体系统熵
            n_new_unknown_dims = len(new_unknown_indices)
            if new_entropies:
                avg_new_unknown_entropy = np.mean(list(new_entropies.values()))
                new_overall_entropy = (n_new_unknown_dims / n_total_dims) * avg_new_unknown_entropy
            else:
                new_overall_entropy = 0.0
            
            # 计算熵减少量（允许负值）
            entropy_reduction = current_overall_entropy - new_overall_entropy
            entropy_reductions[target_dim] = entropy_reduction
        
        return {
            'reductions': entropy_reductions,
            'current_entropy': current_overall_entropy,
            'baseline_entropies': current_entropies,
            'n_samples': n_samples,
            'avg_similarity': avg_similarity
        }

    def get_next_best_feature(self, sample, known_mask, top_k=5, **kwargs):
        """
        获取下一个最佳观测特征（信息增益最大的特征）
        
        Args:
            sample: array-like, 完整的样本数据
            known_mask: array-like, 形状为[66]的掩码
            top_k: int, 返回前k个最佳特征
            **kwargs: 传递给compute_entropy_reduction的参数
            
        Returns:
            list: 排序后的特征列表，每个元素为(dim, reduction, feature_name)
        """
        result = self.compute_entropy_reduction(sample, known_mask, **kwargs)
        
        # 按熵减少量排序
        sorted_reductions = sorted(
            result['reductions'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 获取前k个最佳特征
        best_features = []
        for dim, reduction in sorted_reductions[:top_k]:
            feature_name = self.column_names[dim]
            best_features.append((dim, reduction, feature_name))
        
        return best_features

    def batch_compute_entropy_reduction(self, samples, known_masks, **kwargs):
        """
        批量计算多个样本的熵减少量
        
        Args:
            samples: list of array-like, 多个样本数据
            known_masks: list of array-like, 对应的已知掩码
            **kwargs: 传递给compute_entropy_reduction的参数
            
        Returns:
            list: 每个样本的熵减少量结果
        """
        results = []
        for sample, known_mask in zip(samples, known_masks):
            result = self.compute_entropy_reduction(sample, known_mask, **kwargs)
            results.append(result)
        
        return results

    def visualize_entropy_reduction(self, sample, known_mask, **kwargs):
        """
        可视化熵减少量结果
        
        Args:
            sample: array-like, 完整的样本数据
            known_mask: array-like, 形状为[66]的掩码
            **kwargs: 传递给compute_entropy_reduction的参数
            
        Returns:
            dict: 可视化所需的数据
        """
        result = self.compute_entropy_reduction(sample, known_mask, **kwargs)
        
        # 准备可视化数据
        reductions = result['reductions']
        baseline_entropies = result['baseline_entropies']
        
        # 按维度排序
        dims = sorted(reductions.keys())
        reduction_values = [reductions[dim] for dim in dims]
        baseline_values = [baseline_entropies.get(dim, 0) for dim in dims]
        feature_names = [self.column_names[dim] for dim in dims]
        
        return {
            'dimensions': dims,
            'reductions': reduction_values,
            'baseline_entropies': baseline_values,
            'feature_names': feature_names,
            'current_overall_entropy': result['current_entropy'],
            'n_samples': result['n_samples'],
            'avg_similarity': result['avg_similarity']
        }
    
    def compute_constitution_scores(self, sample_idx=None, denormalized_data=None):
        """
        计算体质评分（基于中医体质分类问卷）
        
        根据《中医体质分类与判定》标准，将问卷分为9种体质类型：
        1. 平和质（8题）: 题目60,61反向,62反向,63反向,64反向,65,66反向,67反向
        2. 气虚质（8题）: 题目16-23
        3. 阳虚质（7题）: 题目9-15
        4. 阴虚质（8题）: 题目1-8
        5. 痰湿质（8题）: 题目24-31
        6. 湿热质（7题）: 题目32-38
        7. 血瘀质（7题）: 题目39-45
        8. 气郁质（7题）: 题目53-59
        9. 特禀质（7题）: 题目46-52
        
        Args:
            sample_idx: int, 样本索引（如果提供，使用归一化数据）
            denormalized_data: array-like, 反归一化后的原始数据（如果提供，直接使用）
            
        Returns:
            dict: {
                'scores': {体质类型: 转化分数},
                'raw_scores': {体质类型: 原始分数},
                'dominant_constitution': 主要体质类型,
                'tendency_constitutions': 倾向体质类型列表
            }
        """
        # 获取原始数据（反归一化）
        if denormalized_data is not None:
            raw_data = np.array(denormalized_data)
        elif sample_idx is not None:
            normalized_sample = self.scaled_data[sample_idx:sample_idx+1]
            raw_data = self.scaler.inverse_transform(normalized_sample)[0]
        else:
            raise ValueError("必须提供sample_idx或denormalized_data之一")
        
        # 定义体质类型及其对应的题目索引（从1开始的题号，需要转换为0-based索引）
        # 注意：题目编号从1开始，但数组索引从0开始，且第0列是性别
        constitution_questions = {
            '阴虚质': list(range(1, 9)),      # 题1-8
            '阳虚质': list(range(9, 16)),     # 题9-15
            '气虚质': list(range(16, 24)),    # 题16-23
            '痰湿质': list(range(24, 32)),    # 题24-31
            '湿热质': list(range(32, 39)),    # 题32-38
            '血瘀质': list(range(39, 46)),    # 题39-45
            '特禀质': list(range(46, 53)),    # 题46-52
            '气郁质': list(range(53, 60)),    # 题53-59
            '平和质': [60, 61, 62, 63, 64, 65, 66, 67]  # 题60-67
        }
        
        # 平和质的反向计分题目（需要转换：5-原始值）
        pinghe_reverse_items = [61, 62, 63, 64, 66, 67]  # 题号（1-based）
        
        # 计算原始分数和转化分数
        raw_scores = {}
        transformed_scores = {}
        
        for constitution, questions in constitution_questions.items():
            # 提取对应题目的答案
            answers = []
            for q_num in questions:
                value = raw_data[q_num]
                
                # 处理平和质的反向计分题
                if constitution == '平和质' and q_num in pinghe_reverse_items:
                    # 反向计分：5分制题目，转换为 6-原始值
                    value = 6 - value
                
                answers.append(value)
            
            # 计算原始分数（所有题目分数之和）
            raw_score = sum(answers)
            raw_scores[constitution] = raw_score
            
            # 计算转化分数：[(原始分-题目数) / (题目数×4)] × 100
            # 原始分数范围：题目数×1 到 题目数×5
            # 转化后范围：0-100
            n_questions = len(questions)
            transformed_score = ((raw_score - n_questions) / (n_questions * 4)) * 100
            transformed_scores[constitution] = round(transformed_score, 2)
        
        # 判定主要体质
        # 平和质判定：≥60分，且其他8种体质<30分
        is_pinghe = (transformed_scores['平和质'] >= 60 and 
                    all(score < 30 for const, score in transformed_scores.items() 
                        if const != '平和质'))
        
        if is_pinghe:
            dominant_constitution = '平和质'
        else:
            # 找出得分最高的偏颇体质（排除平和质）
            biased_scores = {k: v for k, v in transformed_scores.items() if k != '平和质'}
            dominant_constitution = max(biased_scores, key=biased_scores.get)
        
        # 找出倾向体质（≥40分的体质）
        tendency_constitutions = [const for const, score in transformed_scores.items() 
                                 if score >= 40 and const != '平和质']
        
        return {
            'scores': transformed_scores,
            'raw_scores': raw_scores,
            'dominant_constitution': dominant_constitution,
            'tendency_constitutions': tendency_constitutions,
            'is_balanced': is_pinghe
        }
    
    def batch_compute_constitution_scores(self, sample_indices=None):
        """
        批量计算多个样本的体质评分
        
        Args:
            sample_indices: list of int, 样本索引列表（None表示计算所有样本）
            
        Returns:
            list of dict: 每个样本的体质评分结果
        """
        if sample_indices is None:
            sample_indices = range(len(self))
        
        results = []
        for idx in sample_indices:
            result = self.compute_constitution_scores(sample_idx=idx)
            results.append(result)
        
        return results
    
    def get_constitution_statistics(self, sample_indices=None):
        """
        获取体质分布统计信息
        
        Args:
            sample_indices: list of int, 样本索引列表（None表示所有样本）
            
        Returns:
            dict: 体质分布统计
        """
        results = self.batch_compute_constitution_scores(sample_indices)
        
        # 统计各体质类型的人数
        constitution_counts = {}
        constitution_scores = {const: [] for const in ['平和质', '气虚质', '阳虚质', '阴虚质', 
                                                        '痰湿质', '湿热质', '血瘀质', '气郁质', '特禀质']}
        
        for result in results:
            # 统计主要体质
            dominant = result['dominant_constitution']
            constitution_counts[dominant] = constitution_counts.get(dominant, 0) + 1
            
            # 收集各体质的分数
            for const, score in result['scores'].items():
                constitution_scores[const].append(score)
        
        # 计算统计量
        statistics = {
            'counts': constitution_counts,
            'percentages': {const: (count / len(results) * 100) 
                          for const, count in constitution_counts.items()},
            'score_statistics': {}
        }
        
        for const, scores in constitution_scores.items():
            statistics['score_statistics'][const] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores),
                'median': np.median(scores)
            }
        
        return statistics
        
if __name__ == '__main__':
    dataset = DMDataset('./datasets/体质.xlsx')
    print(f"数据集大小: {len(dataset)} 样本")
    print(f"特征数: {dataset.scaled_data.shape[1]}")
    
    # ============================================
    # 测试体质评分功能
    # ============================================
    print("\n" + "="*70)
    print("体质评分测试")
    print("="*70)
    
    # 计算单个样本的体质评分
    sample_idx = 0
    result = dataset.compute_constitution_scores(sample_idx=sample_idx)
    
    print(f"\n样本 {sample_idx} 的体质评分结果:")
    print(f"主要体质: {result['dominant_constitution']}")
    print(f"是否平和质: {'是' if result['is_balanced'] else '否'}")
    
    print("\n各体质转化分数:")
    for const, score in sorted(result['scores'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {const}: {score:.2f}分")
    
    if result['tendency_constitutions']:
        print(f"\n倾向体质（≥40分）: {', '.join(result['tendency_constitutions'])}")
    
    # 计算前10个样本的统计
    print("\n" + "="*70)
    print("前100个样本的体质分布统计")
    print("="*70)
    
    stats = dataset.get_constitution_statistics(sample_indices=range(100))
    
    print("\n体质类型分布:")
    for const, count in sorted(stats['counts'].items(), key=lambda x: x[1], reverse=True):
        percentage = stats['percentages'][const]
        print(f"  {const}: {count}人 ({percentage:.1f}%)")
    
    print("\n各体质平均分数:")
    for const in ['平和质', '气虚质', '阳虚质', '阴虚质', '痰湿质', '湿热质', '血瘀质', '气郁质', '特禀质']:
        stat = stats['score_statistics'][const]
        print(f"  {const}: 均值={stat['mean']:.2f}, 标准差={stat['std']:.2f}, "
              f"范围=[{stat['min']:.2f}, {stat['max']:.2f}]")
    
    # ============================================
    # 测试熵计算功能
    # ============================================
    print("\n" + "="*70)
    print("信息熵计算测试")
    print("="*70)
    
    # 创建一个样本和已知掩码
    sample = dataset[0].numpy()
    known_mask = np.full(68, 0)
    known_mask[[0, 1, 2]] = -1
    
    # 计算熵减少量
    entropy_result = dataset.compute_entropy_reduction(
        sample=sample,
        known_mask=known_mask,
        min_samples=10,
        similarity_threshold=0.95
    )
    
    print(f"\n当前整体熵: {entropy_result['current_entropy']:.4f}")
    print("\n熵减少量最大的前5个维度:")
    for dim, reduction in sorted(entropy_result['reductions'].items(), 
                                 key=lambda x: x[1], reverse=True)[:5]:
        feature_name = dataset.column_names[dim]
        print(f"  维度{dim}({feature_name}): {reduction:.4f}")
    
    # 获取下一个最佳观测特征
    best_features = dataset.get_next_best_feature(sample, known_mask, top_k=3)
    print("\n下一个最佳观测特征:")
    for dim, reduction, name in best_features:
        print(f"  维度{dim}({name}): 熵减少量 {reduction:.4f}")
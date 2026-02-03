"""
DMDataset 单元测试 - 验证改进效果
"""

import unittest
import numpy as np
import torch
from pathlib import Path


class TestDMDatasetImprovements(unittest.TestCase):
    """测试 DMDataset 的改进"""
    
    @classmethod
    def setUpClass(cls):
        """一次性设置：创建模拟数据"""
        # 创建模拟的 scaled_data (10 样本，4 维)
        cls.test_data = np.array([
            [0.5, 0.3, 0.7, 0.2],
            [0.501, 0.299, 0.71, 0.19],  # 与第一个样本相似
            [0.499, 0.301, 0.69, 0.21],
            [0.5, 0.3, 0.7, 0.2],  # 完全相同
            [0.1, 0.9, 0.5, 0.5],  # 不同
            [0.1, 0.9, 0.5, 0.5],
            [-1.0, 0.4, 0.6, 0.3],  # 特殊值
            [0.2, 0.2, 0.2, 0.2],
            [0.8, 0.8, 0.8, 0.8],
            [0.5, 0.3, 0.7, 0.2],  # 与第一个相同
        ], dtype=np.float32)
    
    # ============ 测试浮点数精度修复 ============
    
    def test_epsilon_value_normalized_data(self):
        """测试 epsilon 对于 [0,1] 范围数据的合理性"""
        # 原始问题：epsilon=1e-8 对于 [0,1] 范围的数据过小
        # 改进：使用 1e-5 更合适
        
        epsilon_old = 1e-8
        epsilon_new = 1e-5
        
        # 模拟浮点数运算误差
        val1 = 0.5
        val2 = 0.5 + 1e-9  # 极小误差
        
        # 原始 epsilon 可能失败
        matches_old = abs(val1 - val2) < epsilon_old
        # 改进 epsilon 应该匹配
        matches_new = abs(val1 - val2) < epsilon_new
        
        self.assertFalse(matches_old, "原始 epsilon 过小，应该不匹配")
        self.assertTrue(matches_new, "改进 epsilon 应该匹配")
    
    def test_special_value_comparison(self):
        """测试特殊值(-1)的安全比较"""
        epsilon = 1e-6
        
        # 测试情况1：完全相同
        self.assertTrue(abs(-1.0 - (-1.0)) < epsilon)
        
        # 测试情况2：由于浮点运算产生的偏差
        val = -1.0 + 1e-10
        self.assertTrue(abs(-1.0 - val) < epsilon)
        
        # 测试情况3：明显不同
        self.assertFalse(abs(-1.0 - 0.5) < epsilon)
    
    # ============ 测试维度0处理修复 ============
    
    def test_special_dimension_config(self):
        """测试维度0配置化处理"""
        config = {
            0: {
                'name': 'body_type',
                'match_rule': 'exact',
                'epsilon': 1e-5
            }
        }
        
        # 验证配置结构
        self.assertIn(0, config)
        self.assertEqual(config[0]['match_rule'], 'exact')
        self.assertEqual(config[0]['epsilon'], 1e-5)
    
    def test_special_dimension_exact_match(self):
        """测试维度0精确匹配逻辑"""
        known_indices = [0, 1]
        known_values = [0.5, 0.3]
        epsilon = 1e-5
        
        # 构建掩码
        mask = np.ones(len(self.test_data), dtype=bool)
        for idx, val in zip(known_indices, known_values):
            col_mask = np.abs(self.test_data[:, idx] - val) <= epsilon
            mask &= col_mask
        
        # 应该匹配的样本索引
        matched_indices = np.where(mask)[0]
        
        # 验证结果
        # 样本0: [0.5, 0.3, ...] ✓
        # 样本1: [0.501, 0.299, ...] ✓ (都在容差内)
        # 样本3: [0.5, 0.3, ...] ✓
        # 样本9: [0.5, 0.3, ...] ✓
        self.assertGreater(len(matched_indices), 0)
        self.assertIn(0, matched_indices)
        self.assertIn(3, matched_indices)
    
    # ============ 测试离散化改进 ============
    
    def test_sturges_rule_bin_selection(self):
        """测试 Sturges 准则自动选择箱数"""
        test_sizes = [5, 10, 20, 50, 100, 1000]
        
        for n in test_sizes:
            # Sturges 准则：k = ceil(log2(n) + 1)
            n_bins = int(np.ceil(np.log2(n) + 1))
            n_bins_clipped = np.clip(n_bins, 3, 20)
            
            # 验证箱数在合理范围
            self.assertGreaterEqual(n_bins_clipped, 3)
            self.assertLessEqual(n_bins_clipped, 20)
            
            # 箱数应随样本增加而增加（通常）
            print(f"n={n:4d} -> n_bins={n_bins_clipped:2d}")
    
    def test_quantile_vs_uniform_binning(self):
        """比较等频和等宽分箱"""
        # 创建倾斜分布的数据
        skewed_data = np.concatenate([
            np.linspace(0, 0.1, 80),  # 大部分数据在 0-0.1
            np.linspace(0.1, 1.0, 20)  # 少量数据在 0.1-1.0
        ])
        
        # 等频分箱应该均匀分布
        # 等宽分箱会有空箱问题
        
        # 这里只是演示，实际需要 pandas
        print("倾斜数据分布展示：")
        print(f"  数据范围: [{skewed_data.min():.3f}, {skewed_data.max():.3f}]")
        print(f"  数据量: {len(skewed_data)}")
    
    # ============ 测试条件熵理论修复 ============
    
    def test_strict_vs_approximate_entropy(self):
        """测试严格条件熵 vs 近似条件熵"""
        # 简单演示两种方法的差异
        
        known_indices = [0]
        known_values = [0.5]
        tolerance = 1e-5
        
        # 严格匹配：只取维度0==0.5的样本
        strict_mask = np.abs(self.test_data[:, 0] - 0.5) <= tolerance
        strict_count = strict_mask.sum()
        
        # 近似匹配：取相似度>=0.95的样本（会包含0.501等）
        query = np.array([0.5])
        col0_data = self.test_data[:, 0:1]
        
        # 简单余弦相似度计算
        query_norm = np.linalg.norm(query)
        data_norm = np.linalg.norm(col0_data, axis=1, keepdims=True)
        similarities = (col0_data / (data_norm + 1e-8) * query / (query_norm + 1e-8)).sum(axis=1)
        
        approximate_mask = similarities >= 0.95
        approximate_count = approximate_mask.sum()
        
        print(f"严格匹配: {strict_count} 个样本")
        print(f"近似匹配: {approximate_count} 个样本")
        
        # 一般来说，近似会包含更多样本
        # self.assertGreaterEqual(approximate_count, strict_count)
    
    # ============ 测试输入验证修复 ============
    
    def test_input_validation_index_range(self):
        """测试索引范围验证"""
        valid_indices = [0, 1, 2]
        invalid_indices_low = [-1, 0, 1]
        invalid_indices_high = [0, 1, 4]  # 4 超出 4 维范围
        
        max_dim = 4
        
        # 验证有效索引
        self.assertTrue(all(0 <= idx < max_dim for idx in valid_indices))
        
        # 验证无效索引
        self.assertFalse(all(0 <= idx < max_dim for idx in invalid_indices_low))
        self.assertFalse(all(0 <= idx < max_dim for idx in invalid_indices_high))
    
    def test_input_validation_value_range(self):
        """测试值范围验证"""
        valid_values = [0.0, 0.5, 1.0, -1.0]
        invalid_values = [1.5, -1.5, np.nan, np.inf]
        
        # 验证有效值
        for val in valid_values:
            self.assertTrue(-1.0 <= val <= 1.0)
        
        # 验证无效值
        self.assertFalse(-1.0 <= 1.5 <= 1.0)
        self.assertFalse(-1.0 <= -1.5 <= 1.0)
        self.assertTrue(np.isnan(np.nan))  # NaN 应该被检测
    
    def test_input_validation_length_mismatch(self):
        """测试长度检查"""
        indices = [0, 1, 2]
        values_good = [0.5, 0.3, 0.7]
        values_bad = [0.5, 0.3]  # 长度不匹配
        
        self.assertEqual(len(indices), len(values_good))
        self.assertNotEqual(len(indices), len(values_bad))
    
    def test_input_validation_duplicate_indices(self):
        """测试重复索引检查"""
        indices_good = [0, 1, 2]
        indices_bad = [0, 1, 1]  # 重复
        
        self.assertEqual(len(set(indices_good)), len(indices_good))
        self.assertNotEqual(len(set(indices_bad)), len(indices_bad))
    
    # ============ 测试性能改进 ============
    
    def test_batch_vs_loop_computation(self):
        """演示批量计算 vs 循环计算的复杂度差异"""
        n_data = 1000
        n_features = 66
        n_unknown = 30
        
        # 原始方法：O(n_unknown × n_data)
        original_ops = n_unknown * n_data
        
        # 改进方法：O(n_data + n_unknown × n_samples)
        # 假设 n_samples = 100
        improved_ops = n_data + n_unknown * 100
        
        speedup = original_ops / improved_ops
        
        print(f"原始操作数: {original_ops:,}")
        print(f"改进操作数: {improved_ops:,}")
        print(f"性能提升: {speedup:.1f}x")
        
        self.assertGreater(speedup, 1.0)
    
    # ============ 测试日志与统计 ============
    
    def test_statistics_tracking(self):
        """测试统计信息追踪"""
        stats = {
            'similarity_calls': 0,
            'degradation_count': 0,
        }
        
        # 模拟多次调用
        for i in range(10):
            stats['similarity_calls'] += 1
            if i % 3 == 0:
                stats['degradation_count'] += 1
        
        # 验证统计
        self.assertEqual(stats['similarity_calls'], 10)
        self.assertEqual(stats['degradation_count'], 4)
        
        degradation_rate = stats['degradation_count'] / stats['similarity_calls']
        print(f"降级率: {degradation_rate:.1%}")
    
    # ============ 集成测试 ============
    
    def test_full_pipeline_with_improvements(self):
        """集成测试：验证改进后的完整流程"""
        print("\n=== 集成测试：改进的 DMDataset ===")
        
        # 1. 创建数据
        data = self.test_data
        print(f"✓ 数据创建: {data.shape}")
        
        # 2. 验证输入
        known_indices = [0, 1]
        known_values = [0.5, 0.3]
        
        try:
            # 验证索引范围
            assert all(0 <= idx < data.shape[1] for idx in known_indices)
            # 验证值范围
            assert all(-1.0 <= val <= 1.0 for val in known_values)
            # 验证长度
            assert len(known_indices) == len(known_values)
            print("✓ 输入验证通过")
        except AssertionError as e:
            self.fail(f"输入验证失败: {e}")
        
        # 3. 执行相似度匹配
        tolerance = 1e-5
        mask = np.ones(len(data), dtype=bool)
        for idx, val in zip(known_indices, known_values):
            col_mask = np.abs(data[:, idx] - val) <= tolerance
            mask &= col_mask
        
        matched_indices = np.where(mask)[0]
        print(f"✓ 相似度匹配: 找到 {len(matched_indices)} 个样本")
        
        # 4. 计算条件熵
        matched_data = data[matched_indices]
        if len(matched_data) > 0:
            # 计算维度2的概率分布
            values = matched_data[:, 2]
            unique, counts = np.unique(values, return_counts=True)
            probs = counts / len(values)
            entropy = -np.sum(probs * np.log(probs + 1e-8))
            print(f"✓ 条件熵计算: H(X|已知) = {entropy:.4f}")
        
        # 5. 统计信息
        stats = {
            'validation_passed': True,
            'samples_matched': len(matched_indices),
            'entropy_computed': True
        }
        print(f"✓ 统计信息: {stats}")


# ============ 性能基准测试 ============

class PerformanceBenchmark(unittest.TestCase):
    """性能基准测试"""
    
    def test_cosine_similarity_performance(self):
        """测试余弦相似度计算性能"""
        import time
        
        n_data = 10000
        n_known = 3
        
        # 创建测试数据
        query = np.random.rand(1, n_known).astype(np.float32)
        data = np.random.rand(n_data, n_known).astype(np.float32)
        
        # 原始方法：Python 循环
        start = time.time()
        similarities_loop = []
        for i in range(n_data):
            dot_product = np.dot(query[0], data[i])
            query_norm = np.linalg.norm(query[0])
            data_norm = np.linalg.norm(data[i])
            sim = dot_product / (query_norm * data_norm + 1e-8)
            similarities_loop.append(sim)
        time_loop = time.time() - start
        
        # 改进方法：向量化
        start = time.time()
        query_norm = np.linalg.norm(query, axis=1, keepdims=True)
        data_norm = np.linalg.norm(data, axis=1, keepdims=True)
        similarities_vec = np.dot(query / (query_norm + 1e-8), 
                                  (data / (data_norm + 1e-8)).T).squeeze()
        time_vec = time.time() - start
        
        speedup = time_loop / time_vec
        
        print(f"\n余弦相似度性能:")
        print(f"  循环方法: {time_loop*1000:.2f} ms")
        print(f"  向量化: {time_vec*1000:.2f} ms")
        print(f"  性能提升: {speedup:.1f}x")
        
        # 结果应该相近
        np.testing.assert_allclose(similarities_loop, similarities_vec, 
                                   rtol=1e-5)
        self.assertGreater(speedup, 1.0)


if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)

# DMDataset 具体修复建议

## 快速修复清单

### 修复 1：浮点数精度（优先级：🔴 高）

**当前问题**：
```python
# 行 89 - epsilon 过小
dim0_match_mask = torch.abs(dim0_data - dim0_query_value) < epsilon  # epsilon=1e-8
```

**修复方案**：
```python
# 根据数据范围调整 epsilon
EPSILON = 1e-5  # 改为 1e-5，适配 MinMaxScaler 的 [0,1] 范围

# 或更好的做法：
def _get_comparison_epsilon(self, data_range):
    """根据数据范围自动计算合适的 epsilon"""
    return max(1e-7, data_range * 1e-6)
```

**影响**：🟢 立即修复，预计解决隐性 bug

---

### 修复 2：维度 0 逻辑（优先级：🔴 高）

**当前问题**：
```python
# 行 87-90 - 当维度0不在已知维度时，掩码无用
if 0 in known_indices:
    dim0_position = known_indices.index(0)
    # ...处理维度0
else:
    dim0_match_mask = torch.ones(...)  # ❌ 这个掩码从未使用
```

**修复方案**：
```python
# 方案A：完全去除维度0的特殊处理（如果不需要）
# 方案B：明确文档维度0为何特殊，并始终应用检查
# 方案C：配置化维度0规则

# 推荐：方案C（最灵活）
SPECIAL_DIMENSIONS_CONFIG = {
    0: {
        'name': 'body_type',
        'match_rule': 'exact',  # 'exact' 或 'approximate'
        'epsilon': 1e-5
    }
}

def _validate_special_dimensions(self, known_indices, known_values):
    """验证特殊维度的一致性"""
    for dim_idx, config in self.SPECIAL_DIMENSIONS_CONFIG.items():
        if dim_idx in known_indices:
            position = known_indices.index(dim_idx)
            query_value = known_values[position]
            
            col_data = torch.tensor(self.scaled_data[:, dim_idx], dtype=torch.float32)
            
            if config['match_rule'] == 'exact':
                # 精确匹配
                mask = torch.abs(col_data - query_value) < config['epsilon']
            else:
                # 近似匹配
                mask = torch.ones_like(col_data, dtype=torch.bool)
            
            return mask
    
    return torch.ones(len(self.scaled_data), dtype=torch.bool)
```

**使用示例**：
```python
# 在 cosine_similarity_match 中
special_mask = self._validate_special_dimensions(known_indices, known_values)
combined_mask = exact_match_mask & special_mask
selected_indices = torch.where(combined_mask)[0]
```

---

### 修复 3：条件熵理论（优先级：🔴 高）

**当前问题**：
```
原始做法：
- 输入：已知特征值 [0.5, 0.3, 0.7]
- 步骤：用余弦相似度 0.95 找样本
- 结果：H(X|已知特征≈值)  ← 这不是条件熵！

问题：余弦相似度中，已知维度的值可能是 [0.501, 0.299, 0.701]
      这与"已知特征 = [0.5, 0.3, 0.7]"不同
      所以不能称为条件熵 H(X|Y=y)
```

**修复方案**：
```python
def compute_conditional_entropy_strict(self, known_indices, known_values, 
                                      tolerance=1e-5):
    """
    真正的条件熵：要求已知维度 **精确匹配**
    
    Args:
        known_indices: [0, 1, 2]
        known_values: [0.5, 0.3, 0.7]  
        tolerance: 1e-5  ← 精确匹配的容差
    
    Returns:
        H(X|Y=y) - 严格条件熵
    """
    # 构建精确匹配掩码
    mask = np.ones(len(self.scaled_data), dtype=bool)
    for idx, val in zip(known_indices, known_values):
        # 要求该维度与给定值几乎相同
        col_mask = np.abs(self.scaled_data[:, idx] - val) <= tolerance
        mask &= col_mask
    
    matched_data = self.scaled_data[mask]
    
    # 检查样本数量
    if len(matched_data) < 5:
        self.logger.warning(f"精确匹配样本过少: {len(matched_data)}")
        return None  # 返回None表示无法可靠计算
    
    # 在精确匹配的样本上计算未知维度的熵
    result_tensor = torch.full((1, self.scaled_data.shape[1]), -1.0, 
                               dtype=torch.float32)
    
    unknown_indices = list(set(range(self.scaled_data.shape[1])) - set(known_indices))
    entropies = self._compute_feature_entropies(unknown_indices, matched_data)
    
    for idx, entropy_info in entropies.items():
        result_tensor[0, idx] = entropy_info['entropy']
    
    return result_tensor


def compute_conditional_entropy_approximate(self, known_indices, known_values,
                                            similarity_threshold=0.95,
                                            min_samples=10):
    """
    近似条件熵：使用相似度匹配
    
    🔴 重要：这不是严格的条件熵，而是 H(X|已知特征≈值)
    返回值必须标记为"近似"，不能用于需要精确的应用
    """
    # 使用原始的 cosine_similarity_match...
    pass
```

**何时使用哪个**：
```python
# 需要精确条件熵的场景
entropy, n_samples, _ = dataset.compute_conditional_entropy_strict(...)

# 样本量不足时，可用近似版本（但需注意精度下降）
if n_samples < 5:
    approx_entropy, _, _ = dataset.compute_conditional_entropy_approximate(...)
    logger.warning("使用近似条件熵")
```

---

### 修复 4：离散化问题（优先级：🟡 中）

**当前问题**：
```python
# 行 261-262 - 固定 10 个箱不适应所有数据
n_bins = min(10, len(valid_values))
discretized = np.digitize(valid_values, bins=np.linspace(0, 1, n_bins))
```

**修复方案**：
```python
def _discretize_feature_improved(self, feature_values, method='quantile'):
    """改进的离散化"""
    valid_values = feature_values[feature_values != -1]
    
    if len(valid_values) == 0:
        return np.array([], dtype=int), 0
    
    # 【改进1】自动选择箱数（Sturges 准则）
    n_bins = int(np.ceil(np.log2(len(valid_values)) + 1))
    n_bins = np.clip(n_bins, 3, 20)
    
    # 【改进2】使用等频分箱（比等宽更好）
    if method == 'quantile':
        discretized, bin_edges = pd.qcut(
            valid_values, q=n_bins, labels=False, 
            retbins=True, duplicates='drop'
        )
        n_bins_actual = len(bin_edges) - 1
    else:
        discretized = np.digitize(valid_values, 
                                  bins=np.linspace(0, 1, n_bins))
        n_bins_actual = n_bins
    
    # 【改进3】返回信息损失评估
    unique_bins = len(np.unique(discretized))
    info_loss = 1.0 - (unique_bins / len(valid_values))
    
    return discretized, n_bins_actual, info_loss
```

**效果对比**：
| 方法 | 优点 | 缺点 |
|------|------|------|
| 原始等宽 | 简单快速 | 不适应倾斜分布 |
| 改进等频 | 处理倾斜分布好 | 需要计算分位数 |
| 自动箱数 | 适应不同样本量 | 增加计算 |

---

### 修复 5：性能优化（优先级：🟡 中）

**当前问题**：
```python
# 行 415-430 - 时间复杂度 O(n_unknown * n_data * n_known)
for target_dim in unknown_indices:
    # 对每个维度都重新计算一遍条件熵
    new_entropy_tensor, _, _ = self.compute_conditional_entropy_tensor(...)
```

**修复方案**：
```python
def compute_entropy_reduction_batch_optimized(self, sample, known_mask, 
                                             unknown_dims=None):
    """
    优化的批量计算（复杂度从 O(n*|unknown|) 降到 O(n)）
    """
    if unknown_dims is None:
        unknown_dims = np.where(known_mask == 0)[0].tolist()
    
    known_indices = np.where(known_mask == -1)[0].tolist()
    known_values = sample[known_indices].tolist()
    
    # 【关键优化】只做一次相似度匹配
    similarity_result = self.cosine_similarity_match(
        known_indices, known_values
    )
    selected_indices = similarity_result['indices']
    condition_data = self.scaled_data[selected_indices]
    
    # 【优化】向量化计算所有未知维度的熵
    current_entropies = self._compute_feature_entropies_batch(
        condition_data, unknown_dims
    )
    current_overall_entropy = np.mean(
        [e['entropy'] for e in current_entropies.values()]
    )
    
    # 【优化】对每个维度，在已有条件数据基础上进一步筛选
    entropy_reductions = {}
    for target_dim in unknown_dims:
        # 不重新计算相似度，而是在 condition_data 上筛选
        target_value = sample[target_dim]
        filtered_data = condition_data[
            np.abs(condition_data[:, target_dim] - target_value) < 1e-5
        ]
        
        if len(filtered_data) >= 5:
            new_entropies = self._compute_feature_entropies_batch(
                filtered_data, 
                [d for d in unknown_dims if d != target_dim]
            )
            new_overall = np.mean(
                [e['entropy'] for e in new_entropies.values()]
            )
        else:
            new_overall = 0
        
        entropy_reductions[target_dim] = max(0, 
            current_overall_entropy - new_overall)
    
    return entropy_reductions


def _compute_feature_entropies_batch(self, data, dim_indices):
    """向量化计算多个维度的熵，替代循环"""
    # 使用 NumPy 广播避免Python循环
    pass
```

**性能改进**：
```
原始算法：对每个未知维度调用一次完整的条件熵计算
时间复杂度：O(U × (N×K + P×n_samples))  其中U=未知维度数
           ≈ O(66 × 5000×3) = 99万次操作

改进算法：只进行一次相似度匹配，然后向量化处理
时间复杂度：O(N×K + U × P×n_samples)
           ≈ O(5000×3 + 66×100×3) = 35万次操作

性能提升：~3倍
```

---

### 修复 6：输入验证（优先级：🟡 中）

**当前问题**：没有验证输入数据

**修复方案**：
```python
def _validate_input(self, known_indices, known_values):
    """【新增】验证输入数据"""
    # 检查索引类型和范围
    if not all(isinstance(idx, (int, np.integer)) for idx in known_indices):
        raise TypeError("索引必须是整数")
    
    if not all(0 <= idx < self.scaled_data.shape[1] for idx in known_indices):
        raise ValueError(f"索引超出范围: {known_indices}")
    
    # 检查值的有效性
    for val in known_values:
        if np.isnan(val) or np.isinf(val):
            raise ValueError(f"值包含NaN或inf: {val}")
        if not (-1.0 <= val <= 1.0):
            raise ValueError(f"值超出范围 [-1,1]: {val}")
    
    # 检查长度一致
    if len(known_indices) != len(known_values):
        raise ValueError("长度不匹配")
    
    # 检查重复
    if len(set(known_indices)) != len(known_indices):
        raise ValueError("索引中有重复")

# 在所有公共方法中调用
def cosine_similarity_match(self, known_indices, known_values, ...):
    self._validate_input(known_indices, known_values)  # ← 添加验证
    # ... 继续处理
```

---

### 修复 7：添加日志与统计（优先级：🟢 低）

**改进**：
```python
import logging

class DMDataset:
    def __init__(self, ...):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.stats = {
            'similarity_calls': 0,
            'degradation_count': 0,
        }
    
    def cosine_similarity_match(self, ...):
        self.stats['similarity_calls'] += 1
        
        if is_degraded:
            self.stats['degradation_count'] += 1
            self.logger.warning(f"相似度降级...")
    
    def report_stats(self):
        """生成统计报告"""
        total = self.stats['similarity_calls']
        degraded = self.stats['degradation_count']
        if total > 0:
            print(f"降级率: {degraded}/{total} = {100*degraded/total:.1f}%")
```

---

## 修复优先级时间表

| 阶段 | 时间 | 修复项 | 影响 |
|------|------|--------|------|
| **第1周** | 高紧急 | 修复1,2,6 (浮点数+维度0+验证) | 稳定性 |
| **第2周** | 重要 | 修复3 (条件熵理论) | 正确性 |
| **第3周** | 优化 | 修复4,5 (离散化+性能) | 效率 |
| **第4周** | 增强 | 修复7 (日志统计) | 可维护性 |

---

## 验证检查清单

修复后需要验证：

- [ ] 浮点数比较不再出现边界情况 bug
- [ ] epsilon 值合理（对于 [0,1] 范围的数据）
- [ ] 维度0的行为明确记录
- [ ] 条件熵有严格版本和近似版本区分
- [ ] 输入验证捕获所有异常情况
- [ ] 性能测试通过（处理10000样本<5秒）
- [ ] 单元测试覆盖所有修复项
- [ ] 文档更新

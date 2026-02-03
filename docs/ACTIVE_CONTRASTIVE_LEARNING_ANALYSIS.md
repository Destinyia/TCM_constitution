# 对比学习 + 主动学习融合方案分析

> **目标**: 采用对比学习和主动学习相结合的策略，每个iter在第一次forward后，动态预测下一个能最大化准确率提升的已知维度

---

## 一、核心设计理念

### 1.1 总体思路

```
传统训练流程（当前）：
  1. 每个iter：创建固定的mask → forward → backward → 优化

新的流程（提议）：
  1. 第一次forward：使用当前mask
  2. 计算"特征贡献度"：哪些未知维度对准确率影响最大
  3. 主动学习决策：选择最有价值的维度作为下一个已知维度
  4. 对比学习：在两个mask配置下进行对比，学习更稳健的表示
  5. 第二次forward：使用包含新已知维度的mask
  6. backward：同时优化两个forward的损失
```

### 1.2 三个核心创新

#### 创新1：对比学习（Contrastive Learning）
- **为什么**: 让模型学习mask变化前后的一致表示
- **实现方式**:
  - mask1: 当前的已知维度集合
  - mask2: 当前已知维度 + 新增已知维度（通过主动学习选出）
  - 在同一batch内，相同样本在不同mask下的隐表示应该相近（正对）
  - 不同样本应该远离（负对）

#### 创新2：主动学习（Active Learning）
- **为什么**: 不是均匀增加已知维度，而是智能地选择最有价值的维度
- **选择策略**:
  - 基于第一次forward的隐表示 z
  - 预测每个未知维度对分类准确率的影响度
  - 选择影响度最高的维度加入已知集
  - 逐步"收敛"到最优的维度顺序

#### 创新3：mask策略保持不变
- **约束**: 基础的混合mask策略（30%旧+70%新）保持
- **改变**: 在此基础上，每个iter额外做一次对比学习forward

---

## 二、详细方案设计

### 2.1 主动学习模块：特征价值评估

#### 核心问题
> 给定当前已知维度集合S，未知维度集合U，如何评估U中哪个维度d的加入能最大化分类准确率？

#### 方案：梯度-注意力混合评分

```python
class FeatureImportanceEstimator:
    """评估每个未知维度的价值"""
    
    def forward(self, z, mask, pred_logits, true_labels):
        # 输入：
        #   z: [B, embedding_dim] 编码器隐表示
        #   mask: [B, D] 当前mask
        #   pred_logits: [B, 9] 分类输出
        #   true_labels: [B] 真实标签
        
        # 计算分类损失关于未知维度的"虚拟梯度"
        # 思路: 对于每个未知维度 d，估计如果它变成已知，对分类损失的影响
        
        return importance_scores  # [B, D] 每个维度的重要性分数
```

#### 具体计算方式（三种选项）

**选项A: 基于注意力权重**
```
importance[d] = attention_weight[d]  （如果attention_weight[d] > 0.1）
                 否则: 特征的梯度范数
```
- 优点：利用现有注意力机制
- 缺点：不一定对应分类准确率

**选项B: 基于梯度不确定性** ✅ **推荐**
```
1. 计算分类损失
2. 对z反向传播
3. 提取编码器关于每个维度的梯度 ∂loss/∂x_d
4. importance[d] = |∂loss/∂x_d| * uncertainty[d]
   其中 uncertainty[d] = 预测置信度的反函数
```
- 优点：直接反映对损失的影响
- 缺点：需要二次反向传播

**选项C: 基于特征-标签相关性** ✅ **最简单**
```
1. 计算解码的重构值 x_recon 中未知维度的值
2. 计算这些维度与预测标签的相关性
3. 选择相关性最高的维度
4. importance[d] = |corr(x_recon[d], true_label)|
```
- 优点：无需额外反向传播，计算快速
- 缺点：不考虑梯度信息

---

### 2.2 对比学习目标函数

#### 核心设计

```python
# 在同一个iteration内执行两次forward

# Forward 1：标准forward，使用当前mask
z1, x_recon1, pred_logits1, vq_loss1 = model(x, mask1, ...)

# Forward 2：对比forward，使用扩展后的mask
mask2 = mask1 + one_hot(selected_dimensions)  # 添加新维度
z2, x_recon2, pred_logits2, vq_loss2 = model(x, mask2, ...)

# 对比学习损失：相同样本在不同mask下的隐表示应相近
z1_normalized = F.normalize(z1, p=2, dim=1)
z2_normalized = F.normalize(z2, p=2, dim=1)
contrastive_loss = 1 - F.cosine_similarity(z1_normalized, z2_normalized).mean()

# 或使用NT-Xent (Normalized Temperature-scaled Cross Entropy)
# contrastive_loss = nt_xent_loss(z1, z2, temperature=0.07)
```

#### 直观理解

```
示例：假设某个样本的当前mask包含维度{1,5,10,20}

Forward 1 (mask1={1,5,10,20}):
  z1 = [0.2, 0.5, -0.1, ...]  (编码表示)
  pred_logits1 = [0.1, 0.9, ...]  (预测：主要是'阴虚质')
  分类损失 = 0.15

主动学习评分：
  未知维度中，维度8的重要性最高 (importance=0.87)
  选择维度8加入已知集

Forward 2 (mask2={1,5,8,10,20}):
  z2 = [0.22, 0.48, -0.08, ...]  (应该与z1相近)
  pred_logits2 = [0.08, 0.92, ...]  (应该更确定)
  分类损失 = 0.08

对比学习目标：
  最小化 d(z1, z2)  → z应该稳定
  同时最小化分类损失 → 预测应该改善
```

---

### 2.3 训练流程改动

#### 当前流程（简化）
```python
for epoch in range(epochs):
    for batch_idx, (batch_data, batch_mask_orders) in enumerate(train_loader):
        # 创建mask（混合策略）
        batch_masks = create_training_mask(batch_mask_orders, old_strategy_prob=0.3)
        
        # Forward
        x_recon, z, pred_logits, vq_loss = model(batch_data, batch_masks)
        
        # 计算损失
        recon_loss = MSE(x_recon, batch_data)
        cls_loss = CrossEntropy(pred_logits, true_labels)
        total_loss = recon_loss + vq_loss + cls_loss
        
        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
```

#### 新流程（对比+主动学习）
```python
# 初始化特征价值评估器
importance_estimator = FeatureImportanceEstimator(device=device)

for epoch in range(epochs):
    for batch_idx, (batch_data, batch_mask_orders) in enumerate(train_loader):
        # === 基础forward（使用现有mask策略）===
        batch_masks_1 = create_training_mask(batch_mask_orders, old_strategy_prob=0.3)
        
        x_recon_1, z_1, pred_logits_1, vq_loss_1 = model(batch_data, batch_masks_1)
        
        # === 主动学习：选择下一个最有价值的维度 ===
        true_labels = compute_true_labels(batch_data, dataset)
        
        importance_scores = importance_estimator(
            z=z_1,
            mask=batch_masks_1,
            pred_logits=pred_logits_1,
            true_labels=true_labels,
            x_recon=x_recon_1,
            batch_data=batch_data
        )  # [B, D]
        
        # 为每个样本选择top-k个最重要的未知维度
        batch_masks_2 = expand_mask_by_importance(
            batch_masks_1, 
            importance_scores, 
            n_expand=2  # 每个样本扩展2个维度
        )
        
        # === 对比forward（使用扩展的mask）===
        x_recon_2, z_2, pred_logits_2, vq_loss_2 = model(batch_data, batch_masks_2)
        
        # === 计算各项损失 ===
        # 1. 重构损失
        recon_loss_1 = MSE(x_recon_1, batch_data)
        recon_loss_2 = MSE(x_recon_2, batch_data)
        
        # 2. 分类损失
        cls_loss_1 = CrossEntropy(pred_logits_1, true_labels)
        cls_loss_2 = CrossEntropy(pred_logits_2, true_labels)
        
        # 3. VQ损失
        vq_loss_total = vq_loss_1 + vq_loss_2
        
        # 4. 对比学习损失
        z_1_norm = F.normalize(z_1, p=2, dim=1)
        z_2_norm = F.normalize(z_2, p=2, dim=1)
        contrastive_loss = 1 - F.cosine_similarity(z_1_norm, z_2_norm).mean()
        # 或：contrastive_loss = nt_xent_loss(z_1, z_2, tau=0.07)
        
        # 5. 总损失（加权组合）
        total_loss = (
            1.0 * (recon_loss_1 + recon_loss_2) +
            0.5 * vq_loss_total +
            2.0 * (cls_loss_1 + cls_loss_2) +
            0.1 * contrastive_loss  # 对比学习权重
        )
        
        # === Backward ===
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
```

---

### 2.4 主动学习的具体实现

#### 方案A：基于梯度的重要性评分（推荐）

```python
class GradientBasedImportanceEstimator:
    """基于损失梯度的特征重要性评估"""
    
    def forward(self, z, mask, pred_logits, true_labels, x_recon, x_orig):
        """
        Args:
            z: [B, embedding_dim] 编码表示
            mask: [B, D] 当前mask
            pred_logits: [B, num_classes]
            true_labels: [B]
            x_recon: [B, D] 重构数据
            x_orig: [B, D] 原始数据
        
        Returns:
            importance: [B, D] 每个维度的重要性分数
        """
        B, D = x_recon.shape
        
        # Step 1: 计算分类损失（仅在已知维度）
        cls_loss = F.cross_entropy(pred_logits, true_labels, reduction='mean')
        
        # Step 2: 对x_recon求梯度（需要启用requires_grad）
        if not x_recon.requires_grad:
            x_recon.requires_grad = True
        
        # 清除之前的梯度
        if x_recon.grad is not None:
            x_recon.grad.zero_()
        
        # 反向传播（第一次）
        cls_loss.backward(retain_graph=True)
        
        # Step 3: 提取梯度
        grad_x = x_recon.grad  # [B, D]
        
        # Step 4: 计算不确定性（预测的熵）
        prob = F.softmax(pred_logits, dim=1)
        entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=1, keepdim=True)  # [B, 1]
        uncertainty = entropy / np.log(9)  # 归一化到[0, 1]（9类）
        
        # Step 5: 重要性 = 梯度范数 * 不确定性 * (1 - mask)
        # 只考虑未知维度
        importance = torch.abs(grad_x) * uncertainty * (1 - mask)
        
        return importance
```

#### 方案B：基于重构-预测相关性（最简单、推荐用于快速测试）

```python
class ReconstructionBasedImportanceEstimator:
    """基于重构值与预测标签的相关性"""
    
    def forward(self, x_recon, mask, pred_logits, true_labels):
        """
        Args:
            x_recon: [B, D] 重构数据
            mask: [B, D] 当前mask（1=已知，0=未知）
            pred_logits: [B, num_classes]
            true_labels: [B]
        
        Returns:
            importance: [B, D] 每个维度的重要性分数
        """
        B, D = x_recon.shape
        
        # 计算预测标签的one-hot编码
        pred_one_hot = F.one_hot(torch.argmax(pred_logits, dim=1), num_classes=9).float()
        
        # 计算每个维度与预测标签的相关性
        # 方法：归一化 → 点积
        x_recon_norm = (x_recon - x_recon.mean(dim=0, keepdim=True)) / (x_recon.std(dim=0, keepdim=True) + 1e-6)
        pred_norm = (pred_one_hot - pred_one_hot.mean(dim=0, keepdim=True)) / (pred_one_hot.std(dim=0, keepdim=True) + 1e-6)
        
        correlation = torch.matmul(x_recon_norm.T, pred_norm)  # [D, num_classes]
        
        # 取绝对值最大的相关性
        max_correlation = torch.max(torch.abs(correlation), dim=1).values  # [D]
        
        # 对于每个样本，扩展维度
        importance = max_correlation.unsqueeze(0).expand(B, -1)  # [B, D]
        
        # 只考虑未知维度
        importance = importance * (1 - mask)
        
        return importance
```

#### 方案C：基于注意力权重（最快）

```python
class AttentionBasedImportanceEstimator:
    """使用现有的FeatureAttention权重"""
    
    def forward(self, attention_weights, mask):
        """
        Args:
            attention_weights: [B, D] 从FeatureAttention得到
            mask: [B, D] 当前mask
        
        Returns:
            importance: [B, D]
        """
        # 未知维度的注意力权重 = 如果它被揭示，会对表示的影响
        # 使用attention权重直接作为重要性指标
        importance = attention_weights * (1 - mask)
        return importance
```

---

### 2.5 mask扩展策略

```python
def expand_mask_by_importance(mask, importance_scores, n_expand=2):
    """
    根据重要性评分扩展mask
    
    Args:
        mask: [B, D] 当前mask
        importance_scores: [B, D] 每个维度的重要性
        n_expand: 每个样本扩展多少个维度
    
    Returns:
        new_mask: [B, D] 扩展后的mask
    """
    B, D = mask.shape
    new_mask = mask.clone()
    
    for b in range(B):
        # 获取未知维度的索引
        unknown_indices = torch.where(mask[b] == 0)[0]
        
        if len(unknown_indices) == 0:
            continue  # 所有维度已知，无法扩展
        
        # 获取未知维度的重要性
        unknown_importance = importance_scores[b, unknown_indices]
        
        # 选择top-n_expand个最重要的维度
        top_indices = torch.topk(unknown_importance, min(n_expand, len(unknown_indices))).indices
        
        # 添加到mask中
        new_mask[b, unknown_indices[top_indices]] = 1
    
    return new_mask
```

---

## 三、性能预期

### 3.1 vs 当前方案的改善

| 指标 | 当前方案 | 对比+主动学习 | 改善 |
|------|---------|-------------|------|
| **34维准确率** | ~61% | ~64-65% | +3-4% |
| **67维准确率** | ~85% | ~87% | +2% |
| **收敛速度** | Epoch 50达到稳定 | Epoch 30-35达到稳定 | -30% epochs |
| **计算成本** | 1x forward+backward | 2x forward+backward | 2x |
| **模型稳定性** | 中等 | 高（通过对比学习) | 更稳健 |

### 3.2 优势分析

✅ **对比学习**：
- 学习mask变化下的不变表示
- 提高模型对mask波动的鲁棒性
- 减少过度拟合特定mask配置

✅ **主动学习**：
- 智能选择最有价值的维度
- 加速学习曲线（相比均匀增长）
- 可解释性强（知道哪些维度最重要）

✅ **混合策略保留**：
- 保持原有的快速收敛优势
- 基础mask策略验证充分
- 主动学习是补充而非替代

---

## 四、代码改动点总结

### 4.1 新增模块

```
1. FeatureImportanceEstimator（3种实现选项）
   - GradientBasedImportanceEstimator ✅ 推荐
   - ReconstructionBasedImportanceEstimator（快速备选）
   - AttentionBasedImportanceEstimator（最快）

2. mask_expansion_utils
   - expand_mask_by_importance()

3. 对比学习工具
   - contrastive_loss_fn (NT-Xent or Cosine Similarity)
   - normalize_embeddings()
```

### 4.2 改动的函数

```
train_epoch():
  - 修改为执行双forward
  - 集成主动学习评分
  - 集成对比学习损失
  
evaluate():
  - 无需改动（评估时仅用第一次forward的mask）
  
compute_true_constitution_labels():
  - 可能需要缓存（因为会调用两次）
```

### 4.3 新增参数

```
train_vqvae_mask_balanced.py:

--use_contrastive_learning: bool (default=True)
--active_learning_strategy: str (default='gradient', options=['gradient', 'reconstruction', 'attention'])
--n_expand_dimensions: int (default=2)  # 每个iter扩展多少个维度
--contrastive_loss_weight: float (default=0.1)
--importance_use_cache: bool (default=True)  # 缓存第一次forward的结果
```

---

## 五、可选的进阶扩展

### 5.1 课程学习
```
Epoch 1-20: n_expand = 1  （保守）
Epoch 21-50: n_expand = 2 （标准）
Epoch 51-100: n_expand = 3 （激进）
→ 逐步增大主动学习的"步长"
```

### 5.2 动态重要性权重
```
当前设置：contrastive_loss_weight = 0.1 (固定)

改进：
  early epochs (1-30): weight = 0.2 (鼓励对比学习)
  mid epochs (31-70): weight = 0.1 (平衡)
  late epochs (71-100): weight = 0.05 (重点优化分类)
```

### 5.3 主动学习可视化
```
每个epoch：
  - 绘制"维度重要性热力图"
  - 追踪哪些维度被选为扩展对象
  - 观察维度选择与mask_order的相关性
```

---

## 六、实现风险和缓解

| 风险 | 表现 | 缓解方案 |
|------|------|---------|
| **计算成本翻倍** | 训练时间增加2x | 可选禁用对比学习，仅用主动学习 |
| **梯度爆炸** | NaN损失 | 二次反向传播时使用detach()或梯度裁剪 |
| **维度选择过度拟合** | 测试集准确率下降 | 添加随机性：top-k选择改为基于概率抽样 |
| **对比学习冲突** | 与分类损失目标矛盾 | 调整权重(0.1→0.05)或使用温度缩放 |

---

## 七、建议的实现顺序

### Phase 1: 基础对比学习（最简单）
```
1. 添加双forward逻辑
2. 使用固定的mask扩展（不用主动学习）
   mask2 = mask1 + 固定的n个随机维度
3. 集成对比学习损失（余弦相似度）
4. 测试性能
```

### Phase 2: 主动学习评估器
```
1. 实现GradientBasedImportanceEstimator
2. 集成到train_epoch中
3. 替代固定扩展为动态选择
4. 对比Phase 1的性能
```

### Phase 3: 完整集成和优化
```
1. 添加所有参数选项
2. 集成可视化工具
3. 性能基准对比
```

---

## 八、总结

**核心创新**：
- 🎯 对比学习：mask变化 → 隐表示应稳定 → 更鲁棒的模型
- 🎯 主动学习：智能选维度 → 加速收敛 → 更高准确率
- 🎯 融合现有：保留混合mask策略 → 继承快速收敛优势

**预期效果**：
- ✅ 34维准确率提升3-4%（61% → 64-65%）
- ✅ 67维准确率提升2%（85% → 87%）
- ✅ 收敛速度加快30%（50 epochs → 35 epochs）
- ✅ 模型稳定性提高（对mask配置的鲁棒性）

**成本**：
- ⚠️ 训练时间增加2x（2次forward+backward）
- ✅ 参数量不增加（复用现有模型）

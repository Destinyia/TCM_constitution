# 对比+主动学习 - 快速参考

## 🎯 核心要点（30秒速览）

| 概念 | 说明 |
|------|------|
| **对比学习** | 同一样本，在两个不同mask下，隐表示应相近 |
| **主动学习** | 不是随机选择下一个已知维度，而是选最重要的 |
| **什么是重要** | 能最大化分类准确率提升的维度 |
| **如何评估** | 基于梯度、重构相关性或注意力权重 |
| **mask策略** | 基础的混合策略保持不变（30%旧+70%新） |

---

## 🔄 单次Iteration流程图

```
┌─────────────────────────────────────────────────────────┐
│ 输入：batch_data, batch_mask_orders                      │
└──────────────────┬──────────────────────────────────────┘
                   ↓
         ┌─────────────────────┐
         │ Step 1: 创建mask_1  │ (现有混合策略)
         └──────────┬──────────┘
                    ↓
        ┌──────────────────────┐
        │ Step 2: Forward 1    │
        │ x_recon_1, z_1, ...  │
        └──────────┬───────────┘
                   ↓
        ┌──────────────────────┐
        │ Step 3: 评估重要性   │
        │ importance_scores    │ ← 基于z_1的梯度/重构
        └──────────┬───────────┘
                   ↓
        ┌──────────────────────┐
        │ Step 4: 扩展mask_1   │
        │ mask_2 = mask_1 +    │ ← 选top-k最重要维度
        │ top_k_dimensions     │
        └──────────┬───────────┘
                   ↓
        ┌──────────────────────┐
        │ Step 5: Forward 2    │
        │ x_recon_2, z_2, ...  │
        └──────────┬───────────┘
                   ↓
        ┌──────────────────────────┐
        │ Step 6: 计算总损失       │
        │ loss = recon + vq +      │
        │        cls + contrastive │
        │ contrastive = d(z_1,z_2) │
        └──────────┬───────────────┘
                   ↓
        ┌──────────────────────┐
        │ Step 7: Backward     │
        │ optimizer.step()     │
        └──────────────────────┘
```

---

## 📊 三种重要性评估方案对比

### 方案A：梯度方案 ⭐ **推荐**

```python
# 最准确，但计算代价最大
importance = |∂cls_loss/∂x_d| × uncertainty(pred)

优点：
  ✓ 直接反映对分类损失的影响
  ✓ 物理意义清楚
  
缺点：
  ✗ 需要二次反向传播
  ✗ 需要处理detach()防止梯度重复
```

### 方案B：相关性方案 ⭐ **平衡**

```python
# 折中：准确度不错，计算快速
importance = |corr(x_recon[d], true_label)|

优点：
  ✓ 无需额外反向传播
  ✓ 计算简单快速
  ✓ 能反映维度与分类的相关性
  
缺点：
  ✗ 不是直接的梯度信息
  ✗ 对outliers敏感
```

### 方案C：注意力方案 ⭐ **最快**

```python
# 最快，但精度依赖FeatureAttention的质量
importance = attention_weights[d] × (1 - mask[d])

优点：
  ✓ 最快（无需额外计算）
  ✓ 利用现有注意力机制
  
缺点：
  ✗ 注意力权重未必对应分类准确率
  ✗ 可能被mask_order先验"锁定"
```

---

## 💡 核心实现细节

### 对比学习损失选项

#### 选项1：余弦相似度（简单，推荐）

```python
z1_norm = F.normalize(z1, p=2, dim=1)  # [B, embedding_dim]
z2_norm = F.normalize(z2, p=2, dim=1)

# 余弦相似度（越大越好）
cos_sim = F.cosine_similarity(z1_norm, z2_norm)  # [B]

# 损失（最大化相似度 = 最小化 1 - 相似度）
contrastive_loss = (1 - cos_sim).mean()
```

#### 选项2：NT-Xent (InfoNCE，更复杂)

```python
def nt_xent_loss(z1, z2, tau=0.07):
    """归一化温度缩放交叉熵"""
    # 组合成batch中的正/负对
    # 更适合大batch场景
    # 这里省略，参考SimCLR实现
    pass
```

### mask扩展的实现

```python
def expand_mask_by_importance(mask, importance, n_expand=2):
    """
    mask: [B, D]  1=已知，0=未知
    importance: [B, D]  每个维度的重要性
    n_expand: 每个样本扩展多少维
    """
    B, D = mask.shape
    new_mask = mask.clone()
    
    for b in range(B):
        # 获取未知维度的索引和重要性
        unknown_idx = (mask[b] == 0).nonzero(as_tuple=True)[0]
        
        if len(unknown_idx) == 0:
            continue
        
        unknown_importance = importance[b, unknown_idx]
        
        # 选择最重要的n_expand个
        top_n = min(n_expand, len(unknown_idx))
        top_idx = torch.topk(unknown_importance, top_n).indices
        
        # 更新mask
        new_mask[b, unknown_idx[top_idx]] = 1
    
    return new_mask
```

---

## ⚙️ 参数配置建议

### 初始配置（推荐用于测试）

```python
# 在train_vqvae_mask_balanced.py中

# 对比学习参数
use_contrastive_learning = True
contrastive_loss_weight = 0.1  # 1.0的重构损失相比下的权重

# 主动学习参数
active_learning_strategy = 'reconstruction'  # 快速测试用
# 或改为 'gradient' 以获得更高准确率
n_expand_dimensions = 2  # 每个iter扩展2个维度

# 其他
importance_cache_size = 128  # 缓存最近的重要性评分
```

### 进阶配置（优化性能）

```python
# 课程学习：逐步增加难度
if epoch < 20:
    n_expand = 1
    contrastive_weight = 0.2
elif epoch < 50:
    n_expand = 2
    contrastive_weight = 0.1
else:
    n_expand = 3
    contrastive_weight = 0.05
```

---

## 🔍 调试清单

### 验证对比学习是否工作

```bash
# 在训练过程中监控这些指标
1. contrastive_loss 应该单调递减
   ✓ Epoch 1: ~0.5 → Epoch 50: ~0.05
   
2. z1和z2的余弦相似度应该逐步增大
   ✓ Epoch 1: ~0.8 → Epoch 50: ~0.95
   
3. 主体质准确率应该更平稳（less volatile）
   ✓ 对比学习前: 跳跃较大
   ✓ 对比学习后: 更平稳上升
```

### 验证主动学习是否工作

```bash
# 在训练过程中监控
1. 被选为"扩展维度"的维度分布
   ✓ 应该集中在某些特定维度（最重要的）
   ✗ 如果完全随机分布，说明评估器可能失效
   
2. 与mask_order的相关性
   ✓ 被选的维度应该倾向于mask_order较小的（重要的）
   ✗ 如果无关，可能需要调整重要性计算方式
   
3. mask_2相比mask_1的准确率提升
   ✓ 应该稳定提升（例如+1-2%）
   ✗ 如果下降或无变化，说明选择策略需要调整
```

### 常见问题排查

| 问题 | 原因 | 解决 |
|------|------|------|
| contrastive_loss为NaN | 梯度爆炸或数值不稳定 | 使用detach()，调整权重 |
| 准确率下降 | 对比学习冲突或mask_2不合理 | 降低contrastive_weight到0.05 |
| 维度选择无规律 | 重要性评估器失效 | 尝试其他方案(gradient→reconstruction) |
| 训练明显变慢 | 计算成本太高 | 使用方案C(注意力方案)加速 |

---

## 📈 预期收益对标

### Baseline（当前方案）
```
34维准确率: 61.0%
67维准确率: 85.0%
收敛epoch: ~50
计算开销: 1x
```

### 对比+主动学习方案
```
34维准确率: 64-65%  (+3-4%)  ✅
67维准确率: 87%     (+2%)    ✅
收敛epoch: ~30-35   (-30%)   ✅
计算开销: 2x        ⚠️
```

### 如何达成
```
✓ 对比学习贡献：+1%（更稳健的表示）
✓ 主动学习贡献：+2-3%（智能维度选择）
✓ 融合带来：更快收敛（早期学到最重要维度）
```

---

## 🚀 实现的三个阶段

### Phase 1: 最小化可行产品（1-2小时）
```python
# 只添加双forward和对比学习，mask扩展固定
train_epoch_v1():
  for batch in dataloader:
    mask1 = create_training_mask(...)
    z1, pred1 = model(x, mask1)
    
    # 固定扩展（不用主动学习）
    mask2 = mask1 + random_expand(n=2)
    z2, pred2 = model(x, mask2)
    
    # 对比损失
    contrastive = 1 - cosine_sim(z1, z2)
    
    loss = recon + cls + 0.1 * contrastive
    backward()
```

### Phase 2: 集成主动学习（2-3小时）
```python
# 添加重要性评估，使用动态mask扩展
train_epoch_v2():
  for batch in dataloader:
    mask1 = create_training_mask(...)
    z1, pred1, x_recon1 = model(x, mask1)
    
    # 评估重要性 ← 新增
    importance = estimate_importance_v2(z1, pred1, x_recon1)
    
    # 动态扩展 ← 替换随机
    mask2 = expand_mask_by_importance(mask1, importance, n=2)
    z2, pred2, x_recon2 = model(x, mask2)
    
    # 对比损失
    contrastive = 1 - cosine_sim(z1, z2)
    
    loss = recon + cls + 0.1 * contrastive
    backward()
```

### Phase 3: 生产级优化（2-3小时）
```python
# 参数化、可视化、性能优化
train_epoch_v3():
  # 完整的参数配置
  use_contrastive = True
  strategy = 'gradient'  # 可选择
  n_expand = 2
  weight = 0.1
  
  # 缓存重要性
  importance_cache = {}
  
  # 日志记录
  log_selected_dimensions()
  log_mask_similarity()
  
  # 课程学习
  if epoch < 30:
    n_expand = 1
  elif epoch < 70:
    n_expand = 2
  else:
    n_expand = 3
```

---

## 💻 快速测试命令

### 启动训练（对比+主动学习版）
```bash
python train_vqvae_mask_balanced.py \
  --vqvae_arch mlp \
  --run_dir ./runs/contrastive_active \
  --use_contrastive_learning \
  --active_learning_strategy reconstruction \
  --n_expand_dimensions 2 \
  --contrastive_loss_weight 0.1
```

### 监控训练
```bash
# 实时查看contrastive_loss
tail -f logs/training.log | grep -E "contrastive|重要性|准确率"

# 绘制损失曲线对比
python plot_loss_comparison.py \
  --baseline ./runs/vqvae_attention/loss_log.csv \
  --active ./runs/contrastive_active/loss_log.csv
```

### 分析维度选择
```bash
# 生成选择热力图
python analyze_dimension_selection.py \
  --log_file ./runs/contrastive_active/selection_log.json
```

---

## 📝 完整的开发时间表

| Phase | 任务 | 时间 | 输出 |
|-------|------|------|------|
| Phase 1 | 基础对比学习 | 1-2h | 双forward+固定扩展 |
| Phase 2 | 主动学习集成 | 2-3h | 动态mask选择 |
| Phase 3 | 优化和验证 | 2-3h | 参数化、可视化、性能对标 |
| **总计** | **完整方案** | **5-8h** | **生产级代码** |

---

## 🎓 关键概念复习

### 为什么对比学习有帮助？
```
当前问题：模型对mask配置敏感
  mask1={1,5,10} → z1=[0.2, 0.5, ...]
  mask2={1,5,10,20} → z2=[0.5, 0.1, ...]  完全不同！
  
对比学习解决：
  最小化 d(z1, z2)
  → z2应该与z1相近
  → 模型学到mask不敏感的表示
  → 更稳健
```

### 为什么主动学习有帮助？
```
当前方案：均匀增长 N→N+k (随机选)
  收敛慢，因为可能包含无用维度
  
主动学习：智能选择 N→N+k (最重要的)
  加速收敛，优先学习重要维度
  类似"优先级课程学习"
```

### 两者如何协作？
```
主动学习选维度 (快速学习过程) + 
对比学习稳表示 (防止过度拟合特定mask)
= 快速稳健的学习
```


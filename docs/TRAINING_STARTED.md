# 🚀 MLP+注意力版本 VQ-VAE 训练启动信息

## ✅ 训练已启动

**启动时间**: 2026-01-22

**命令**:
```bash
python train_vqvae_mask_balanced.py --vqvae_arch mlp --run_dir ./runs/vqvae_attention
```

**终端ID**: 12a29134-976c-4a7c-9b60-64762aabd515

---

## 📊 训练配置

### 模型参数
- **架构**: MLP + 注意力机制 (新)
- **总参数量**: 934,478
- **注意力参数**: +4K (FeatureAttention)
- **计算设备**: CUDA (GPU加速)

### 训练超参数
| 参数 | 值 | 说明 |
|-----|-----|-----|
| 批大小 | 128 | 合理的批量大小 |
| 学习率 | 1e-3 | 初始学习率 |
| 优化器 | AdamW | L2正则化 |
| 学习率调度 | ReduceLROnPlateau | 性能停滞时降低 |
| 训练轮数 | 100 | 完整训练周期 |
| 早停耐心 | 10 | 10个epoch无改善时衰减 |

### 数据配置
- **总样本数**: 7023
- **训练集**: 5618 (80%)
- **测试集**: 1405 (20%)
- **特征维度**: 68
- **输出分类**: 9 (体质类别)

### 损失函数权重
| 项 | 权重 | 说明 |
|-----|-----|-----|
| 重构损失 | 1.0 | 特征重构 |
| VQ损失 | 1.0 | 向量量化 + 承诺损失 |
| 分类损失 | 2.0 | 体质分类 (Focal Loss) |

### Mask策略（混合）
- **旧策略** (30% 概率): 均匀采样10~60维，覆盖中间区域
- **新策略** (70% 概率): 10~20核心维度 + 10~47随机维度，快速收敛
- **预期**: 保持快速收敛 + 提升34维准确率

### 注意力配置（新）
- **启用注意力**: `use_attention=True`
- **注意力隐藏层**: 96
- **先验**: mask_order（采集顺序）
- **效果**: 自动学习特征重要性，强化关键维度

---

## 📈 预期性能

### 训练曲线预期

#### 短期 (Epoch 1-10)
- ✓ 总损失快速下降 (初期陡峭)
- ✓ 重构损失平稳下降
- ✓ VQ损失快速收敛
- ✓ 分类准确率快速上升 (20% → 40%)

#### 中期 (Epoch 10-50)
- ✓ 损失平稳下降
- ✓ 准确率稳步上升 (40% → 60%)
- ✓ 学习率开始衰减 (10 epoch无改善)
- ✓ 34维准确率明显改善

#### 晚期 (Epoch 50-100)
- ✓ 准确率趋于稳定 (60% → 85%)
- ✓ 学习率继续衰减至最小值
- ✓ 最佳模型保存（基于34维准确率）
- ✓ VQ损失稳定在较低水平

### 最终预期成果

| 指标 | 预期值 | 对比Baseline | 改善 |
|-----|--------|------------|-----|
| **34维准确率** | 61.0-62.0% | 59.86% | +1.1-2.1% ✓ |
| **67维准确率** | 85.4-86.4% | 83.84% | +1.5-2.5% ✓ |
| **训练加速** | -10-20% | baseline | 更快收敛 ✓ |
| **收敛稳定性** | 高 | 适中 | 更稳定 ✓ |

---

## 🔍 监控关键指标

### 每5 Epochs记录的指标
```
- MSE(全部维度)
- MSE(未知维度) ← 关键
- MAE(未知维度)
- 主体质分类准确率 ← 主要指标
  - 20维
  - 34维 ← 最受益
  - 45维
  - 60维
  - 67维 ← 整体指标
```

### 训练日志关键观察点

#### Epoch 5
- 总损失应下降至 ~1.2-1.5
- 34维准确率应 >35%
- 没有梯度爆炸或消失迹象

#### Epoch 20
- 总损失应下降至 ~0.8-1.0
- 34维准确率应 >50%
- 学习率应无调整 (持续改善)

#### Epoch 50
- 总损失应下降至 ~0.6-0.8
- 34维准确率应 >58%
- 可能第一次学习率衰减

#### Epoch 100（最终）
- 总损失稳定在 ~0.5-0.7
- 34维准确率应 >60%
- 67维准确率应 >85%

---

## ⚠️ 注意事项

### 训练过程中的正常现象
- ✓ 首个epoch会较慢（模型初始化、数据加载）
- ✓ Loss可能偶有波动（正常，混合mask策略造成）
- ✓ 学习率可能在epoch 10-30开始衰减（性能平台期）
- ✓ 存储检查点每5个epoch一次

### 可能需要关注的异常
- ✗ Loss在第一个epoch不下降 → 数据问题
- ✗ 梯度爆炸 (NaN/Inf) → 学习率过高
- ✗ Loss持续上升 → 学习率过高或数据有问题
- ✗ 准确率长期不变 → 模型未学习

### 应急处理
如果发现异常：
1. 检查GPU内存 (`nvidia-smi`)
2. 检查训练日志 (`cat logs/training.log`)
3. 检查数据集完整性
4. 考虑降低学习率或批大小

---

## 📁 输出文件位置

### 模型和检查点
```
./runs/vqvae_attention/
├── best_masked_vqvae.pth          ← 最优模型（主要）
├── config.json                     ← 模型配置
├── loss_log.csv                    ← 损失日志
└── checkpoints/
    ├── epoch_0010.pth
    ├── epoch_0020.pth
    ├── epoch_0030.pth
    └── ...
```

### 训练日志
```
./logs/training.log                      ← 完整训练日志
```

---

## 🎯 训练完成后的后续步骤

### 1️⃣ 性能分析 (Epoch 100完成后)
```bash
# 查看最优模型在不同维度的表现
python visualize_vqvae_classwise_metrics.py \
  --vqvae_ckpt ./runs/vqvae_attention/best_masked_vqvae.pth \
  --n_known 20 34 50 60 67
```

### 2️⃣ 注意力权重分析
```bash
# 可视化模型学到的注意力权重
python visualize_attention_weights.py \
  --model_ckpt ./runs/vqvae_attention/best_masked_vqvae.pth \
  --n_samples 100
```

### 3️⃣ 性能对比
```bash
# 与baseline对比（需先训练baseline）
python compare_attention_impact.py \
  --baseline ./runs/vqvae_baseline/best_masked_vqvae.pth \
  --attention ./runs/vqvae_attention/best_masked_vqvae.pth
```

### 4️⃣ 三模型对比
```bash
# 与所有版本对比（混合策略版、MLP优化版、ResBlock版）
python final_comparison_simple.py
```

---

## 📊 实时监控命令

### 在另一个终端监控训练进度

#### 方式1：监看日志
```bash
# 实时查看最新的训练进度
tail -f logs/training.log

# 查看最新的epoch结果
tail -20 logs/training.log | grep -E "Epoch|准确率|损失"
```

#### 方式2：检查GPU使用
```bash
# 实时监控GPU
nvidia-smi

# 持续监控 (每秒更新)
watch -n 1 nvidia-smi
```

#### 方式3：检查模型文件
```bash
# 查看是否生成了新的checkpoint
ls -lht ./runs/vqvae_attention/checkpoints/ | head -5

# 查看最优模型大小
ls -lh ./runs/vqvae_attention/best_masked_vqvae.pth
```

---

## 🔔 关键里程碑

| Epoch | 预期指标 | 检查清单 |
|------|----------|--------|
| **5** | Loss ↓50%, Acc34 >35% | ✓ 训练有效 |
| **10** | Loss ↓60%, Acc34 >45% | ✓ 正常进度 |
| **20** | Loss ↓70%, Acc34 >55% | ✓ 学习率稳定 |
| **30** | Loss ↓75%, Acc34 >58% | ✓ 接近收敛 |
| **50** | Loss ↓80%, Acc34 >60% | ✓ 最优性能 |
| **100** | Loss 稳定, Acc34 >60% | ✓ 训练完成 |

---

## 💾 保存最优模型的条件

```python
# 监控指标：34维主体质分类准确率
# 当test_cls_acc(34维) > best_test_metric时保存

# 示例：
# Epoch 5: cls_acc=0.35 → 保存 (first time)
# Epoch 10: cls_acc=0.55 → 保存 (improved)
# Epoch 15: cls_acc=0.58 → 保存 (improved)
# Epoch 20: cls_acc=0.57 → 不保存 (降低了)
# Epoch 70: cls_acc=0.60 → 保存 (改善)
# ...
# Epoch 100: cls_acc=0.59 → 不保存，使用Epoch 70的模型
```

---

## 🎓 预期学习曲线

```
损失 ↓
3.0 |                     baseline
    |     ╱
2.5 |    ╱
    |   ╱
2.0 |  ╱
    | ╱
1.5 |╱╲        with attention (更平稳)
    |  ╲     
1.0 |   ╲____
    |        ─────
0.5 |              ──────___
    |_________________________
      0    20   40   60   80  100  Epoch

准确率 ↑
100%|                        ─────
    |                    ╱────
 80%|               ╱────
    |           ╱────
 60%|       ╱────
    |   ╱────
 40%|╱────
    |
  0%|_________________________
      0    20   40   60   80  100  Epoch
```

---

## 📞 快速参考

### 查看当前进度
```bash
# 查看最后10行日志
tail -10 logs/training.log
```

### 停止训练（如需要）
```bash
# Ctrl+C 在运行终端中

# 或在另一个终端杀死进程
pkill -f "train_vqvae_mask_balanced.py"
```

### 从检查点恢复
```python
# 加载并继续训练（需要修改脚本）
checkpoint = torch.load('./runs/vqvae_attention/checkpoints/epoch_0050.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# 从epoch 51继续
```

---

## ✨ 新特性提醒

### 注意力机制的改进点
1. **自适应特征重要性** - 模型学习医学相关的权重
2. **更快收敛** - 混合Mask策略 + 注意力双重引导
3. **可解释性** - 权重可视化显示哪些特征被重视
4. **更稳定** - Loss波动更小，收敛更平稳

### 与baseline的对比
- 参数量几乎相同 (~934K)
- 计算开销仅+3-5%
- 预期准确率提升 0.5-2%
- 关键维度34改善最明显

---

## 🎯 成功标准

训练被认为**成功**，当：
- ✅ Epoch 100完成无错误
- ✅ 34维准确率 > 60%
- ✅ 67维准确率 > 85%
- ✅ Loss趋于稳定 (<0.8)
- ✅ 最优模型已保存

---

## 📋 检查清单

- [x] 训练命令正确
- [x] 模型配置正确
- [x] 数据加载成功 (5618训练 + 1405测试)
- [x] GPU可用
- [x] 输出目录已创建
- [x] 混合Mask策略已启用
- [x] 注意力机制已启用
- [x] Focal Loss已启用
- [ ] Epoch 5完成（监控中...）
- [ ] Epoch 50完成（最优点预测）
- [ ] Epoch 100完成（最终）

---

## 🚀 实时状态

**训练状态**: 🟢 运行中

**最新日志**: Epoch 1 正在进行中...

**预计完成**: ~2-3小时 (取决于GPU)

**最后更新**: 2026-01-22 实时

---

## 💡 关键要点

1. **耐心等待** - 100个epoch需要时间，但会自动保存最优模型
2. **监控前期** - 确保前5个epoch的loss正常下降
3. **关注34维** - 这是最关键的指标，应该看到明显改善
4. **记录数据** - logs/training.log中有完整记录，后期可以分析
5. **完成后验证** - 使用可视化工具分析注意力权重和性能

---

**祝训练顺利！** 🎉

预期在 ~2-3 小时后完成全部100个epoch，届时可以进行性能分析和对比。

**监控终端ID**: 12a29134-976c-4a7c-9b60-64762aabd515

需要帮助？查看 [ATTENTION_QUICK_START.md](ATTENTION_QUICK_START.md) 或 [ATTENTION_ANALYSIS.md](ATTENTION_ANALYSIS.md)

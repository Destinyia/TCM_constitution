"""
训练优化版VQ-VAE模型 - ResBlock架构（参数规模保持~2.0M）

优化策略：
1. 架构：从MLP改为ResBlock（梯度流更稳定）
2. 参数规模：保持~2.0M（和MLP版本相同的数据利用率）
3. 正则化：Dropout 0.2, 权重衰减 1e-4
4. 训练策略：混合mask策略（30%旧+70%新）
5. 学习率调度：patience=10（更缓和的衰减）
6. VQ权重：1.0（回调，缓和VQ约束）

ResBlock优势：
- Pre-LN + 残差连接 → 梯度流更稳定
- 深度模型中显著改进性能
- 预期能突破MLP的性能天花板

参数配置：
- model_dim: 448
- num_blocks: 6
- block_hidden_mult: 2.4
- embedding_dim: 192
- num_embeddings: 1536
- 预期参数量: ~2.0M

目标：从85.41% → 86-88% 准确率
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from models.vqvae import ResMaskedVQVAE
from datasets.DMDataset import DMDataset

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class FocalLoss(nn.Module):
    """Focal Loss用于解决类别不平衡问题"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=self.alpha, reduction='none')(inputs, targets)
        p = torch.softmax(inputs, dim=1)
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MaskedDataset(Dataset):
    """支持Mask的数据集"""
    def __init__(self, data, mask_orders):
        self.data = torch.FloatTensor(data)
        self.mask_orders = torch.LongTensor(mask_orders)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.mask_orders[idx]


def create_training_mask_old_strategy(mask_order, n_known):
    """旧策略：均匀采样mask_order前n_known个维度"""
    return (mask_order < n_known).float()


def create_training_mask_new_strategy(mask_order, n_known_base, n_random_add):
    """新策略：强制包含核心维度 + 随机补充"""
    D = len(mask_order)
    mask = (mask_order < n_known_base).float()
    
    if n_random_add > 0:
        available_indices = (mask == 0).nonzero(as_tuple=True)[0]
        if len(available_indices) >= n_random_add:
            selected_indices = available_indices[torch.randperm(len(available_indices))[:n_random_add]]
            mask[selected_indices] = 1
    
    return mask


def create_training_mask(mask_order, old_strategy_prob=0.3):
    """混合策略：30%旧策略+70%新策略"""
    if np.random.rand() < old_strategy_prob:
        n_known = np.random.randint(10, 61)
        return create_training_mask_old_strategy(mask_order, n_known)
    else:
        n_known_base = np.random.randint(10, 21)
        min_total = 20
        max_total = 67
        min_random = max(10, min_total - n_known_base)
        max_random = min(47, max_total - n_known_base)
        n_random_add = np.random.randint(min_random, max_random + 1)
        return create_training_mask_new_strategy(mask_order, n_known_base, n_random_add)


def create_evaluation_mask(mask_order, n_known):
    """评估用mask（只根据mask_order）"""
    return (mask_order < n_known).float()


def compute_true_constitution_labels(x_batch, dataset):
    """计算真实体质标签"""
    batch_size = x_batch.size(0)
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    true_scores = []
    true_labels = []
    x_np = x_batch.cpu().numpy()
    
    for i in range(batch_size):
        denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        scores = [result['scores'][name] / 100.0 for name in constitution_names]
        true_scores.append(scores)
        dominant_const = result['dominant_constitution']
        label = constitution_names.index(dominant_const)
        true_labels.append(label)
    
    true_scores = torch.FloatTensor(true_scores).to(x_batch.device)
    true_labels = torch.LongTensor(true_labels).to(x_batch.device)
    
    return true_scores, true_labels


def train_epoch(model, dataloader, optimizer, device, dataset, old_strategy_prob=0.3,
                alpha_recon=1.0, alpha_vq=1.0, alpha_cls=2.0, 
                class_weights=None, use_focal_loss=True, focal_gamma=2.0):
    """训练一个epoch（多任务学习，混合mask策略）"""
    model.train()
    total_losses = {
        'total_loss': 0,
        'recon_loss_all': 0,
        'recon_loss_known': 0,
        'recon_loss_unknown': 0,
        'vq_loss': 0,
        'cls_loss': 0,
    }
    
    for batch_data, batch_mask_orders in tqdm(dataloader, desc='Training'):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)
        
        # 创建训练mask（混合策略）
        batch_masks = torch.stack([
            create_training_mask(order, old_strategy_prob)
            for order in batch_mask_orders
        ]).to(device)
        
        # 计算真实的体质标签
        true_scores, true_labels = compute_true_constitution_labels(batch_data, dataset)
        
        # 前向传播
        x_recon, z_continuous, pred_logits, vq_loss, z_quantized, encoding_indices = model(batch_data, batch_masks)
        
        # 计算损失
        recon_loss_all = nn.MSELoss()(x_recon, batch_data)
        unknown_mask = 1 - batch_masks
        n_unknown = unknown_mask.sum()
        if n_unknown > 0:
            recon_loss_unknown = nn.MSELoss(reduction='sum')(
                x_recon * unknown_mask, batch_data * unknown_mask
            ) / (n_unknown + 1e-8)
        else:
            recon_loss_unknown = torch.tensor(0.0, device=device)
        
        # 分类损失
        if use_focal_loss:
            focal_loss_fn = FocalLoss(alpha=class_weights, gamma=focal_gamma, reduction='mean')
            cls_loss = focal_loss_fn(pred_logits, true_labels)
        elif class_weights is not None:
            cls_loss = nn.CrossEntropyLoss(weight=class_weights)(pred_logits, true_labels)
        else:
            cls_loss = nn.CrossEntropyLoss()(pred_logits, true_labels)
        
        # 总损失
        total_loss = (
            alpha_recon * (recon_loss_all + 2.0 * recon_loss_unknown) +
            alpha_vq * vq_loss +
            alpha_cls * cls_loss
        )
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # 累积损失
        total_losses['total_loss'] += total_loss.item()
        total_losses['recon_loss_all'] += recon_loss_all.item()
        total_losses['recon_loss_unknown'] += recon_loss_unknown.item()
        total_losses['vq_loss'] += vq_loss.item()
        total_losses['cls_loss'] += cls_loss.item()
    
    # 平均损失
    for key in total_losses:
        total_losses[key] /= len(dataloader)
    
    return total_losses


@torch.no_grad()
def evaluate(model, dataloader, dataset, device, n_known_list):
    """评估模型性能"""
    model.eval()
    
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    results = {
        n_k: {
            'mse': 0, 'mae': 0, 
            'mse_unknown': 0, 'mae_unknown': 0,
            'cls_acc': 0,
            'n_samples': 0
        } 
        for n_k in n_known_list
    }
    
    for batch_data, batch_mask_orders in tqdm(dataloader, desc='Evaluating', ncols=80):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)
        batch_size = batch_data.size(0)
        
        for n_k in n_known_list:
            # 创建评估mask
            batch_masks = torch.stack([
                create_evaluation_mask(order, n_k)
                for order in batch_mask_orders
            ]).to(device)
            
            # 前向传播
            x_recon, z_continuous, pred_logits, _, _, _ = model(batch_data, batch_masks)
            
            # 计算指标
            mse = nn.MSELoss()(x_recon, batch_data)
            mae = nn.L1Loss()(x_recon, batch_data)
            
            unknown_mask = 1 - batch_masks
            n_unknown = unknown_mask.sum()
            if n_unknown > 0:
                mse_unknown = nn.MSELoss(reduction='sum')(
                    x_recon * unknown_mask, batch_data * unknown_mask
                ) / n_unknown
                mae_unknown = nn.L1Loss(reduction='sum')(
                    x_recon * unknown_mask, batch_data * unknown_mask
                ) / n_unknown
            else:
                mse_unknown = torch.tensor(0.0)
                mae_unknown = torch.tensor(0.0)
            
            results[n_k]['mse'] += mse.item()
            results[n_k]['mae'] += mae.item()
            results[n_k]['mse_unknown'] += mse_unknown.item()
            results[n_k]['mae_unknown'] += mae_unknown.item()
            
            # 分类准确率
            x_np = batch_data.cpu().numpy()
            pred_labels = torch.argmax(pred_logits, dim=1).cpu().numpy()
            
            for i in range(batch_size):
                denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
                true_result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
                true_label = constitution_names.index(true_result['dominant_constitution'])
                
                if pred_labels[i] == true_label:
                    results[n_k]['cls_acc'] += 1
                
                results[n_k]['n_samples'] += 1
    
    # 平均
    for n_k in n_known_list:
        n_samples = results[n_k]['n_samples']
        results[n_k]['mse'] /= len(dataloader)
        results[n_k]['mae'] /= len(dataloader)
        results[n_k]['mse_unknown'] /= len(dataloader)
        results[n_k]['mae_unknown'] /= len(dataloader)
        results[n_k]['cls_acc'] /= n_samples
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=str, default='./runs/vqvae_resblock_opt', help='输出目录')
    parser.add_argument('--save_name', type=str, default='best_masked_vqvae.pth', help='模型文件名')
    args = parser.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    best_path = os.path.join(args.run_dir, args.save_name)

    # ==================== 超参数 ====================
    INPUT_DIM = 68
    RES_MODEL_DIM = 448
    RES_NUM_BLOCKS = 6
    RES_BLOCK_HIDDEN_MULT = 2.4
    RES_ACTIVATION = 'gelu'
    NUM_EMBEDDINGS = 1536
    EMBEDDING_DIM = 192
    COMMITMENT_COST = 0.25
    DROPOUT = 0.2
    
    BATCH_SIZE = 128
    EPOCHS = 150
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    
    USE_FOCAL_LOSS = True
    FOCAL_GAMMA = 2.0
    
    ALPHA_RECON = 1.0
    ALPHA_VQ = 1.0
    ALPHA_CLS = 2.0
    
    OLD_STRATEGY_PROB = 0.3
    EVAL_N_KNOWN_LIST = [10, 20, 30, 34, 40, 50, 60, 67]
    
    TRAIN_RATIO = 0.8
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*70)
    print("VQ-VAE缺失值预测训练（ResBlock优化版 - 参数规模~2.0M）")
    print("="*70)
    print(f"设备: {DEVICE}")
    print(f"输入维度: {INPUT_DIM}")
    print(f"\n🔵 ResBlock架构配置（梯度流更稳定）:")
    print(f"  模型维度: {RES_MODEL_DIM}")
    print(f"  ResBlock数量: {RES_NUM_BLOCKS}")
    print(f"  块内扩展倍数: {RES_BLOCK_HIDDEN_MULT}")
    print(f"  激活函数: {RES_ACTIVATION}")
    print(f"\nCodebook & 嵌入:")
    print(f"  Codebook大小: {NUM_EMBEDDINGS}")
    print(f"  嵌入维度: {EMBEDDING_DIM}")
    print(f"\n训练配置:")
    print(f"  批大小: {BATCH_SIZE}")
    print(f"  训练轮数: {EPOCHS}")
    print(f"  学习率: {LEARNING_RATE}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  VQ权重: {ALPHA_VQ} (缓和)")
    print(f"  权重衰减: {WEIGHT_DECAY}")
    print(f"  学习率衰减patience: 10 (缓和)")
    print(f"\n混合Mask策略: 30%旧 + 70%新")
    print(f"评估维度: {EVAL_N_KNOWN_LIST}")
    print(f"\n🎯 对比:")
    print(f"  MLP版(85.41%, 2.0M参数) → ResBlock版(目标86-88%, 2.0M参数)")
    print(f"  关键改进: 梯度流稳定性、深度模型性能")
    print("="*70)
    print()
    
    # 加载数据
    print("加载数据集...")
    dataset = DMDataset('./datasets/体质.xlsx')
    mask_order_df = pd.read_csv('./datasets/mask_order.csv')
    
    data = dataset.scaled_data
    mask_orders = mask_order_df.values
    
    print(f"数据集大小: {len(data)} 样本 × {data.shape[1]} 特征")
    print()
    
    # 划分数据集
    full_dataset = MaskedDataset(data, mask_orders)
    train_size = int(TRAIN_RATIO * len(full_dataset))
    test_size = len(full_dataset) - train_size
    
    train_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"训练集: {train_size} 样本")
    print(f"测试集: {test_size} 样本")
    print()
    
    # 计算类别权重
    print("计算类别分布和权重...")
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    class_counts = {name: 0 for name in constitution_names}
    for idx in train_dataset.indices:
        x, _ = full_dataset[idx]
        denorm_data = dataset.scaler.inverse_transform(x.numpy().reshape(1, -1))[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        class_counts[result['dominant_constitution']] += 1
    
    total_samples = sum(class_counts.values())
    class_weights = []
    for name in constitution_names:
        count = class_counts[name]
        if count > 0:
            weight = np.sqrt(total_samples / (len(constitution_names) * count))
        else:
            weight = 1.0
        class_weights.append(weight)
    
    mean_weight = np.mean(class_weights)
    class_weights = [w / mean_weight for w in class_weights]
    class_weights_tensor = torch.FloatTensor(class_weights).to(DEVICE)
    
    print("\n各体质样本分布:")
    for name, count in class_counts.items():
        weight = class_weights_tensor[constitution_names.index(name)].item()
        print(f"  {name}: {count} 样本 (权重: {weight:.3f})")
    print()
    
    # 创建模型
    print("创建模型（ResBlock架构）...")
    model = ResMaskedVQVAE(
        input_dim=INPUT_DIM,
        model_dim=RES_MODEL_DIM,
        embedding_dim=EMBEDDING_DIM,
        num_embeddings=NUM_EMBEDDINGS,
        commitment_cost=COMMITMENT_COST,
        num_blocks=RES_NUM_BLOCKS,
        block_hidden_mult=RES_BLOCK_HIDDEN_MULT,
        dropout=DROPOUT,
        activation=RES_ACTIVATION,
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print()
    
    # 优化器和调度器
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',
        factor=0.5,
        patience=10,
        verbose=True,
        min_lr=1e-6
    )
    
    # 训练
    print("开始训练...")
    print("="*70)
    
    train_losses_history = []
    eval_results_history = []
    best_test_metric = 0.0
    best_epoch = 0
    
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 70)
        
        # 训练
        train_losses = train_epoch(
            model, train_loader, optimizer, DEVICE, dataset,
            old_strategy_prob=OLD_STRATEGY_PROB,
            alpha_recon=ALPHA_RECON,
            alpha_vq=ALPHA_VQ,
            alpha_cls=ALPHA_CLS,
            class_weights=class_weights_tensor,
            use_focal_loss=USE_FOCAL_LOSS,
            focal_gamma=FOCAL_GAMMA
        )
        train_losses_history.append(train_losses)
        
        print(f"训练 - 总损失: {train_losses['total_loss']:.4f} | "
              f"重构: {train_losses['recon_loss_all']:.4f} | "
              f"VQ: {train_losses['vq_loss']:.4f} | "
              f"分类: {train_losses['cls_loss']:.4f}")
        
        # 每5个epoch评估一次
        if epoch % 5 == 0:
            eval_results = evaluate(model, test_loader, dataset, DEVICE, EVAL_N_KNOWN_LIST)
            eval_results_history.append(eval_results)
            
            print("\n评估结果:")
            for n_k in EVAL_N_KNOWN_LIST:
                print(f"  已知{n_k}维 - "
                      f"MSE(全): {eval_results[n_k]['mse']:.4f} | "
                      f"MSE(未知): {eval_results[n_k]['mse_unknown']:.4f} | "
                      f"主体质准确率: {eval_results[n_k]['cls_acc']*100:.1f}%")
            
            # 保存最佳模型
            current_metric = eval_results[34]['cls_acc']
            if current_metric > best_test_metric:
                best_test_metric = current_metric
                best_epoch = epoch
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'test_cls_acc': current_metric,
                    'eval_results': eval_results,
                    'arch': 'res',
                    'config': {
                        'INPUT_DIM': INPUT_DIM,
                        'RES_MODEL_DIM': RES_MODEL_DIM,
                        'NUM_EMBEDDINGS': NUM_EMBEDDINGS,
                        'EMBEDDING_DIM': EMBEDDING_DIM,
                        'COMMITMENT_COST': COMMITMENT_COST,
                        'DROPOUT': DROPOUT,
                        'RES_NUM_BLOCKS': RES_NUM_BLOCKS,
                        'RES_BLOCK_HIDDEN_MULT': RES_BLOCK_HIDDEN_MULT,
                        'RES_ACTIVATION': RES_ACTIVATION,
                    }
                }, best_path)
                print(f"  ✅ 保存最佳模型 (主体质准确率: {current_metric*100:.2f}%)")
            
            # 更新学习率调度器
            scheduler.step(current_metric)
        else:
            if best_test_metric > 0:
                scheduler.step(best_test_metric)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"当前学习率: {current_lr:.6f}")
    
    # 最终评估
    print("\n" + "="*70)
    print("最终评估（使用最佳模型）")
    print("="*70)
    
    checkpoint = torch.load(best_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载最佳模型 (Epoch {checkpoint['epoch']}, 主体质准确率: {checkpoint['test_cls_acc']*100:.2f}%)")
    
    final_results = evaluate(model, test_loader, dataset, DEVICE, EVAL_N_KNOWN_LIST)
    
    print("\n最终测试集结果:")
    print("-" * 70)
    for n_k in EVAL_N_KNOWN_LIST:
        print(f"已知{n_k}维: 准确率 {final_results[n_k]['cls_acc']*100:.2f}%")
    
    print("\n" + "="*70)
    print("训练完成！")
    print(f"最佳模型已保存至: {best_path}")
    print(f"最佳67维准确率: {final_results[67]['cls_acc']*100:.2f}%")
    print("="*70)


if __name__ == '__main__':
    os.makedirs('./runs', exist_ok=True)
    main()

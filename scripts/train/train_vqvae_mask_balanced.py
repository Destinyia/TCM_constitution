"""
训练支持缺失值预测的VQ-VAE模型（平衡版mask策略）

训练策略（混合采样）：
- 30%概率：旧策略（均匀采样10~60维，覆盖中间区域）
- 70%概率：新策略（10~20核心维度 + 10~47随机维度，快速收敛）

目标：
- 保持新策略的快速收敛和高整体准确率
- 通过旧策略补充30~40维的训练样本，提升该区域泛化能力

评估策略：
- 只用mask_order.csv的mask
- 测试已知20、34、45、60、67维时的预测精度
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
from models.vqvae import MaskedVQVAE, ResMaskedVQVAE
from datasets.DMDataset import DMDataset

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class FocalLoss(nn.Module):
    """Focal Loss用于解决类别不平衡问题
    
    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    其中p_t是正确类别的预测概率
    
    Args:
        alpha: 类别权重，shape=[num_classes]
        gamma: 聚焦参数，默认2.0。gamma越大，对易分类样本的损失抑制越强
        reduction: 'mean' or 'sum'
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: [B, C] 模型输出的logits
            targets: [B] 真实标签
        """
        # 计算交叉熵
        ce_loss = nn.CrossEntropyLoss(weight=self.alpha, reduction='none')(inputs, targets)
        
        # 计算预测概率
        p = torch.softmax(inputs, dim=1)
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)  # 获取正确类别的概率
        
        # 计算focal loss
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
        """
        Args:
            data: [N, D] numpy array
            mask_orders: [N, D] numpy array, mask_order.csv的内容
        """
        self.data = torch.FloatTensor(data)
        self.mask_orders = torch.LongTensor(mask_orders)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.mask_orders[idx]


def create_training_mask_old_strategy(mask_order, n_known):
    """
    旧策略：均匀采样mask_order前n_known个维度
    
    Args:
        mask_order: [D] 每个维度的获取顺序
        n_known: 前n_known个维度标记为已知（10~60）
        
    Returns:
        mask: [D] 1表示已知，0表示未知
    """
    return (mask_order < n_known).float()


def create_training_mask_new_strategy(mask_order, n_known_base, n_random_add):
    """
    新策略：强制包含核心维度 + 随机补充
    
    Args:
        mask_order: [D] 每个维度的获取顺序
        n_known_base: 从mask_order选择前n_known_base个最重要的维度（10~20）
        n_random_add: 随机额外添加n_random_add个维度（10~47）
        
    Returns:
        mask: [D] 1表示已知，0表示未知
    """
    D = len(mask_order)
    
    # 步骤1: 根据mask_order选择前n_known_base个维度（核心维度）
    mask = (mask_order < n_known_base).float()
    
    # 步骤2: 随机额外添加n_random_add个维度
    if n_random_add > 0:
        # 获取所有未被选中的维度索引
        available_indices = (mask == 0).nonzero(as_tuple=True)[0]
        
        # 随机选择n_random_add个维度
        if len(available_indices) >= n_random_add:
            selected_indices = available_indices[torch.randperm(len(available_indices))[:n_random_add]]
            mask[selected_indices] = 1
    
    return mask


def create_training_mask(mask_order, old_strategy_prob=0.3):
    """
    混合策略：结合旧策略和新策略的优势
    
    - 30%概率使用旧策略（均匀10~60维）→ 覆盖中间区域（30~40维）
    - 70%概率使用新策略（10~20核心+随机）→ 快速收敛
    
    Args:
        mask_order: [D] 每个维度的获取顺序
        old_strategy_prob: 使用旧策略的概率，默认0.3
        
    Returns:
        mask: [D] 1表示已知，0表示未知
    """
    if np.random.rand() < old_strategy_prob:
        # 旧策略：均匀采样10~60维
        n_known = np.random.randint(10, 61)
        return create_training_mask_old_strategy(mask_order, n_known)
    else:
        # 新策略：10~20核心 + 10~47随机
        n_known_base = np.random.randint(10, 21)
        
        # 计算需要的随机维度数，确保总数在[20, 67]范围内
        min_total = 20
        max_total = 67
        min_random = max(10, min_total - n_known_base)
        max_random = min(47, max_total - n_known_base)
        
        n_random_add = np.random.randint(min_random, max_random + 1)
        return create_training_mask_new_strategy(mask_order, n_known_base, n_random_add)


def create_evaluation_mask(mask_order, n_known):
    """
    创建评估用的mask（只根据mask_order）
    
    Args:
        mask_order: [D] 每个维度的获取顺序
        n_known: 前n_known个维度标记为已知
        
    Returns:
        mask: [D] 1表示已知，0表示未知
    """
    return (mask_order < n_known).float()


def compute_true_constitution_labels(x_batch, dataset):
    """
    计算真实的体质得分和主体质标签
    
    Args:
        x_batch: [B, D] 标准化后的数据
        dataset: DMDataset实例
        
    Returns:
        true_scores: [B, 9] 9种体质的转化分数
        true_labels: [B] 主体质类别索引 (0-8)
    """
    batch_size = x_batch.size(0)
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    true_scores = []
    true_labels = []
    
    x_np = x_batch.cpu().numpy()
    
    for i in range(batch_size):
        # 反归一化
        denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
        
        # 计算体质得分
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        
        # 提取9种体质的转化分数并归一化到0-1（原始范围约0-100）
        scores = [result['scores'][name] / 100.0 for name in constitution_names]
        true_scores.append(scores)
        
        # 主体质索引
        dominant_const = result['dominant_constitution']
        label = constitution_names.index(dominant_const)
        true_labels.append(label)
    
    true_scores = torch.FloatTensor(true_scores).to(x_batch.device)
    true_labels = torch.LongTensor(true_labels).to(x_batch.device)
    
    return true_scores, true_labels


def compute_losses(model, x, mask, x_recon, vq_loss):
    """
    计算所有损失项
    
    Args:
        model: VQ-VAE模型
        x: [B, D] 真实数据
        mask: [B, D] mask
        x_recon: [B, D] 重构数据
        vq_loss: VQ损失（commitment loss已包含在内）
        
    Returns:
        loss_dict: 包含各项损失的字典
    """
    # 1. 重构损失（所有维度）
    recon_loss_all = nn.MSELoss()(x_recon, x)
    
    # 2. 已知维度的重构损失
    known_mask = mask
    recon_loss_known = nn.MSELoss()(x_recon * known_mask, x * known_mask)
    
    # 3. 未知维度的预测损失（关键！）
    unknown_mask = 1 - mask
    n_unknown = unknown_mask.sum()
    if n_unknown > 0:
        recon_loss_unknown = nn.MSELoss(reduction='sum')(
            x_recon * unknown_mask, x * unknown_mask
        ) / (n_unknown + 1e-8)
    else:
        recon_loss_unknown = torch.tensor(0.0, device=x.device)
    
    # 4. 总损失
    # vq_loss已经包含了commitment_cost * e_latent_loss
    total_loss = (
        recon_loss_all +           # 基础重构损失
        2.0 * recon_loss_unknown + # 更高权重给未知维度
        vq_loss                    # VQ损失（包含量化损失和承诺损失）
    )
    
    return {
        'total_loss': total_loss,
        'recon_loss_all': recon_loss_all,
        'recon_loss_known': recon_loss_known,
        'recon_loss_unknown': recon_loss_unknown,
        'vq_loss': vq_loss,
    }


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
        
        # 前向传播（新模型返回：x_recon, z_continuous, pred_logits, vq_loss, z_quantized, encoding_indices）
        x_recon, z_continuous, pred_logits, vq_loss, z_quantized, encoding_indices = model(
            batch_data, batch_masks, batch_mask_orders
        )
        
        # 计算各项损失
        # 1. 特征重构损失
        recon_loss_all = nn.MSELoss()(x_recon, batch_data)
        unknown_mask = 1 - batch_masks
        n_unknown = unknown_mask.sum()
        if n_unknown > 0:
            recon_loss_unknown = nn.MSELoss(reduction='sum')(
                x_recon * unknown_mask, batch_data * unknown_mask
            ) / (n_unknown + 1e-8)
        else:
            recon_loss_unknown = torch.tensor(0.0, device=device)
        
        # 2. 主体质分类损失（使用Focal Loss或加权交叉熵）
        if use_focal_loss:
            # 使用Focal Loss，自动处理难分类样本
            focal_loss_fn = FocalLoss(alpha=class_weights, gamma=focal_gamma, reduction='mean')
            cls_loss = focal_loss_fn(pred_logits, true_labels)
        elif class_weights is not None:
            cls_loss = nn.CrossEntropyLoss(weight=class_weights)(pred_logits, true_labels)
        else:
            cls_loss = nn.CrossEntropyLoss()(pred_logits, true_labels)
        
        # 3. 总损失（多任务学习）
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
def evaluate(model, dataloader, dataset, device, n_known_list=[20, 30, 34, 45, 60, 67]):
    """
    评估模型在不同已知维度数下的性能
    
    Args:
        model: 模型
        dataloader: 数据加载器
        dataset: DMDataset实例
        device: 设备
        n_known_list: 要评估的已知维度数列表
        
    Returns:
        results: 包含各指标的字典
    """
    model.eval()
    
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    results = {
        n_k: {
            'mse': 0, 'mae': 0, 
            'mse_unknown': 0, 'mae_unknown': 0,
            'cls_acc': 0,    # 主体质判定准确率
            'n_samples': 0
        } 
        for n_k in n_known_list
    }
    
    for batch_data, batch_mask_orders in tqdm(dataloader, desc='Evaluating'):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)
        batch_size = batch_data.size(0)
        
        for n_k in n_known_list:
            # 创建评估mask（只根据mask_order，不随机mask）
            batch_masks = torch.stack([
                create_evaluation_mask(order, n_k)
                for order in batch_mask_orders
            ]).to(device)
            
            # 前向传播（新模型）
            x_recon, z_continuous, pred_logits, _, _, _ = model(batch_data, batch_masks, batch_mask_orders)
            
            # 计算特征重构指标
            # 全部维度
            mse = nn.MSELoss()(x_recon, batch_data)
            mae = nn.L1Loss()(x_recon, batch_data)
            
            # 仅未知维度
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
            
            # 计算主体质判定准确率
            x_np = batch_data.cpu().numpy()
            pred_labels = torch.argmax(pred_logits, dim=1).cpu().numpy()
            
            for i in range(batch_size):
                # 反归一化真实数据
                denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
                
                # 计算真实主体质
                true_result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
                true_label = constitution_names.index(true_result['dominant_constitution'])
                
                # 主体质判定准确率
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


@torch.no_grad()
def evaluate_constitution_scores(model, dataset, dataloader, device, n_known_list=[20, 30, 40]):
    """
    评估体质得分预测的准确性
    
    Args:
        model: VQ-VAE模型
        dataset: DMDataset实例（用于反归一化和计算体质得分）
        dataloader: 数据加载器
        device: 设备
        n_known_list: 要评估的已知维度数列表
        
    Returns:
        constitution_results: 包含体质得分误差的字典
    """
    model.eval()
    
    constitution_results = {
        n_k: {
            'score_mae': {const: [] for const in ['阴虚质', '阳虚质', '气虚质', '痰湿质', 
                                                   '湿热质', '血瘀质', '特禀质', '气郁质', '平和质']},
            'score_mse': {const: [] for const in ['阴虚质', '阳虚质', '气虚质', '痰湿质',
                                                   '湿热质', '血瘀质', '特禀质', '气郁质', '平和质']},
            'dominant_accuracy': 0,
            'n_samples': 0
        }
        for n_k in n_known_list
    }
    
    all_data_indices = []
    for batch_data, batch_mask_orders in dataloader:
        batch_size = batch_data.size(0)
        all_data_indices.extend(range(len(all_data_indices), len(all_data_indices) + batch_size))
    
    # 重新遍历数据
    data_idx = 0
    for batch_data, batch_mask_orders in tqdm(dataloader, desc='Evaluating Constitution Scores'):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)
        batch_size = batch_data.size(0)
        
        for n_k in n_known_list:
            # 创建评估mask
            batch_masks = torch.stack([
                create_evaluation_mask(order, n_k)
                for order in batch_mask_orders
            ]).to(device)
            
            # 模型预测
            x_recon, _, _, _, _, _ = model(batch_data, batch_masks, batch_mask_orders)
            
            # 转回CPU和numpy
            x_true_np = batch_data.cpu().numpy()
            x_recon_np = x_recon.cpu().numpy()
            
            # 对每个样本计算体质得分
            for i in range(batch_size):
                sample_idx = data_idx + i
                
                # 反归一化
                true_denorm = dataset.scaler.inverse_transform(x_true_np[i:i+1])[0]
                recon_denorm = dataset.scaler.inverse_transform(x_recon_np[i:i+1])[0]
                
                # 计算真实体质得分
                true_scores = dataset.compute_constitution_scores(denormalized_data=true_denorm)
                # 计算预测体质得分
                pred_scores = dataset.compute_constitution_scores(denormalized_data=recon_denorm)
                
                # 计算每个体质的得分误差
                for const in true_scores['scores'].keys():
                    true_score = true_scores['scores'][const]
                    pred_score = pred_scores['scores'][const]
                    
                    mae = abs(true_score - pred_score)
                    mse = (true_score - pred_score) ** 2
                    
                    constitution_results[n_k]['score_mae'][const].append(mae)
                    constitution_results[n_k]['score_mse'][const].append(mse)
                
                # 主体质判定准确率
                if true_scores['dominant_constitution'] == pred_scores['dominant_constitution']:
                    constitution_results[n_k]['dominant_accuracy'] += 1
                
                constitution_results[n_k]['n_samples'] += 1
        
        data_idx += batch_size
    
    # 计算平均值
    for n_k in n_known_list:
        n_samples = constitution_results[n_k]['n_samples']
        
        # 平均每个体质的误差
        for const in constitution_results[n_k]['score_mae'].keys():
            mae_list = constitution_results[n_k]['score_mae'][const]
            mse_list = constitution_results[n_k]['score_mse'][const]
            
            constitution_results[n_k]['score_mae'][const] = np.mean(mae_list)
            constitution_results[n_k]['score_mse'][const] = np.mean(mse_list)
        
        # 主体质准确率
        constitution_results[n_k]['dominant_accuracy'] /= n_samples
    
    return constitution_results


def plot_constitution_score_comparison(constitution_results, n_known_list):
    """绘制体质得分误差对比图"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 子图1: 各体质MAE对比（分组柱状图）
    ax = axes[0, 0]
    x = np.arange(len(constitution_names))
    width = 0.25
    
    for i, n_k in enumerate(n_known_list):
        mae_values = [constitution_results[n_k]['score_mae'][const] for const in constitution_names]
        ax.bar(x + i*width, mae_values, width, label=f'已知{n_k}维')
    
    ax.set_xlabel('体质类型')
    ax.set_ylabel('得分MAE')
    ax.set_title('各体质得分预测误差 (MAE)')
    ax.set_xticks(x + width)
    ax.set_xticklabels(constitution_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 子图2: 主体质判定准确率对比
    ax = axes[0, 1]
    accuracies = [constitution_results[n_k]['dominant_accuracy']*100 for n_k in n_known_list]
    bars = ax.bar([f'{n}维' for n in n_known_list], accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_ylabel('准确率 (%)')
    ax.set_title('主体质判定准确率')
    ax.set_ylim([0, 100])
    ax.axhline(y=80, color='r', linestyle='--', alpha=0.5, label='优秀线(80%)')
    ax.axhline(y=70, color='orange', linestyle='--', alpha=0.5, label='良好线(70%)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 在柱子上标注数值
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom')
    
    # 子图3: 平均MAE趋势
    ax = axes[1, 0]
    avg_mae = []
    for n_k in n_known_list:
        mae_values = [constitution_results[n_k]['score_mae'][const] for const in constitution_names]
        avg_mae.append(np.mean(mae_values))
    
    ax.plot(n_known_list, avg_mae, marker='o', linewidth=2, markersize=8)
    ax.set_xlabel('已知维度数')
    ax.set_ylabel('平均MAE')
    ax.set_title('平均体质得分MAE vs 已知维度数')
    ax.grid(True, alpha=0.3)
    
    # 标注数值
    for i, (n, mae) in enumerate(zip(n_known_list, avg_mae)):
        ax.text(n, mae, f'{mae:.2f}', ha='center', va='bottom')
    
    # 子图4: MSE热力图
    ax = axes[1, 1]
    mse_matrix = []
    for const in constitution_names:
        row = [constitution_results[n_k]['score_mse'][const] for n_k in n_known_list]
        mse_matrix.append(row)
    
    mse_matrix = np.array(mse_matrix)
    im = ax.imshow(mse_matrix, cmap='YlOrRd', aspect='auto')
    
    ax.set_xticks(np.arange(len(n_known_list)))
    ax.set_yticks(np.arange(len(constitution_names)))
    ax.set_xticklabels([f'{n}维' for n in n_known_list])
    ax.set_yticklabels(constitution_names)
    ax.set_title('各体质得分MSE热力图')
    
    # 添加颜色条
    plt.colorbar(im, ax=ax)
    
    # 在格子中标注数值
    for i in range(len(constitution_names)):
        for j in range(len(n_known_list)):
            text = ax.text(j, i, f'{mse_matrix[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    plt.savefig('./runs/constitution_score_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ 体质得分对比图已保存: ./runs/constitution_score_comparison.png")
    plt.close()


def plot_training_curves(train_losses_history, eval_results_history, save_path='training_curves.png'):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    epochs = range(1, len(train_losses_history) + 1)
    
    # 1. 总损失
    ax = axes[0, 0]
    ax.plot(epochs, [h['total_loss'] for h in train_losses_history], label='训练')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('总损失')
    ax.set_title('总损失曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 重构损失
    ax = axes[0, 1]
    ax.plot(epochs, [h['recon_loss_all'] for h in train_losses_history], label='全部维度')
    ax.plot(epochs, [h['recon_loss_known'] for h in train_losses_history], label='已知维度')
    ax.plot(epochs, [h['recon_loss_unknown'] for h in train_losses_history], label='未知维度')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('重构损失')
    ax.set_title('重构损失曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. VQ损失
    ax = axes[0, 2]
    ax.plot(epochs, [h['vq_loss'] for h in train_losses_history])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('VQ损失')
    ax.set_title('VQ损失曲线（量化+承诺）')
    ax.grid(True, alpha=0.3)
    
    # 4-6. 评估MSE（不同已知维度数）
    n_known_list = [20, 30, 40]
    for idx, n_known in enumerate(n_known_list):
        ax = axes[1, idx]
        eval_epochs = range(1, len(eval_results_history) + 1)
        mse_all = [h[n_known]['mse'] for h in eval_results_history]
        mse_unknown = [h[n_known]['mse_unknown'] for h in eval_results_history]
        
        ax.plot(eval_epochs, mse_all, label='全部维度', marker='o')
        ax.plot(eval_epochs, mse_unknown, label='未知维度', marker='s')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE')
        ax.set_title(f'已知{n_known}维时的预测误差')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 训练曲线已保存: {save_path}")


def plot_training_curves(train_losses_history, eval_results_history, eval_n_known_list, save_dir):
    """绘制训练过程中的损失和指标曲线。"""
    import matplotlib.pyplot as plt
    import os
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 提取数据
    epochs_train = list(range(1, len(train_losses_history) + 1))
    eval_epochs = list(range(5, 5 * (len(eval_results_history) + 1), 5))[:len(eval_results_history)]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 1) 总损失
    ax = axes[0, 0]
    ax.plot(epochs_train, [h['total_loss'] for h in train_losses_history], 'b-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('训练总损失')
    ax.grid(True, alpha=0.3)
    
    # 2) 各分项损失
    ax = axes[0, 1]
    ax.plot(epochs_train, [h['recon_loss_all'] for h in train_losses_history], label='重构(全)', linewidth=1.5)
    ax.plot(epochs_train, [h['recon_loss_unknown'] for h in train_losses_history], label='重构(未知)', linewidth=1.5)
    ax.plot(epochs_train, [h['vq_loss'] for h in train_losses_history], label='VQ', linewidth=1.5)
    ax.plot(epochs_train, [h['cls_loss'] for h in train_losses_history], label='分类', linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('各损失分项')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3) 未知维MSE（多条曲线）
    ax = axes[0, 2]
    for n_k in eval_n_known_list:
        mse_vals = [r[n_k]['mse_unknown'] for r in eval_results_history]
        ax.plot(eval_epochs, mse_vals, marker='o', label=f'{n_k}维', linewidth=2, markersize=5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE (未知维)')
    ax.set_title('未知维重构MSE')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4) 主体质分类准确率
    ax = axes[1, 0]
    for n_k in eval_n_known_list:
        acc_vals = [r[n_k]['cls_acc'] * 100 for r in eval_results_history]
        ax.plot(eval_epochs, acc_vals, marker='s', label=f'{n_k}维', linewidth=2, markersize=5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('准确率 (%)')
    ax.set_title('主体质分类准确率')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=33.33, color='r', linestyle='--', alpha=0.5, linewidth=1)
    
    # 5) 全维MSE
    ax = axes[1, 1]
    for n_k in eval_n_known_list:
        mse_vals = [r[n_k]['mse'] for r in eval_results_history]
        ax.plot(eval_epochs, mse_vals, marker='^', label=f'{n_k}维', linewidth=2, markersize=5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE (全部维)')
    ax.set_title('全部维重构MSE')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6) 训练总结
    ax = axes[1, 2]
    ax.axis('off')
    best_accs = {}
    for n_k in eval_n_known_list:
        acc_vals = [r[n_k]['cls_acc'] * 100 for r in eval_results_history]
        best_accs[n_k] = max(acc_vals) if acc_vals else 0
    
    summary = "训练总结\n" + "="*30 + "\n\n"
    summary += f"总训练轮数: {len(train_losses_history)}\n"
    summary += f"评估次数: {len(eval_results_history)}\n\n"
    summary += "最佳准确率:\n"
    for n_k in sorted(best_accs.keys()):
        summary += f"  {n_k}维: {best_accs[n_k]:.2f}%\n"
    
    ax.text(0.1, 0.9, summary, transform=ax.transAxes,
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=str, default='./runs/vqvae', help='输出目录（保存最佳模型等）')
    parser.add_argument('--save_name', type=str, default='best_masked_vqvae.pth', help='最佳模型文件名')
    parser.add_argument('--vqvae_arch', type=str, default='res', choices=['res', 'mlp'], help='VQ-VAE结构：res为ResBlock版，mlp为旧版')
    parser.add_argument('--res_model_dim', type=int, default=512, help='ResVQVAE的model维度')
    parser.add_argument('--res_num_blocks', type=int, default=4, help='ResVQVAE的ResBlock数量')
    parser.add_argument('--res_block_hidden_mult', type=float, default=2.0, help='ResBlock内部扩展倍数')
    parser.add_argument('--res_activation', type=str, default='gelu', choices=['gelu', 'relu'], help='ResVQVAE激活函数')
    args = parser.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    best_path = os.path.join(args.run_dir, args.save_name)

    # ==================== 超参数（增强配置）====================
    INPUT_DIM = 68
    HIDDEN_DIM = 256
    NUM_EMBEDDINGS = 1024  # 从512增大到1024（提升2倍码本容量）
    EMBEDDING_DIM = 128    # 从64增大到128（提升2倍表达能力）
    COMMITMENT_COST = 0.25
    DROPOUT = 0.2
    
    BATCH_SIZE = 128
    EPOCHS = 200  # 增加训练轮次以充分收敛
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    
    # Focal Loss参数（解决类别不平衡）
    USE_FOCAL_LOSS = True   # 是否使用Focal Loss
    FOCAL_GAMMA = 2.0       # Focal Loss的gamma参数，越大越关注难分类样本
    
    # 多任务学习损失权重
    ALPHA_RECON = 1.0          # 特征重构损失权重
    ALPHA_VQ = 1.0             # VQ损失权重
    ALPHA_CLS = 2.0            # 主体质分类交叉熵权重（使用类别权重+增大权重解决不平衡）
    
    # 训练时的混合mask策略
    OLD_STRATEGY_PROB = 0.3  # 使用旧策略（均匀10~60维）的概率，用于补充中间区域训练样本
    # 旧策略：均匀采样10~60维（覆盖30~40维）
    # 新策略：10~20核心维度 + 10~47随机维度（快速收敛）
    
    # 评估时的固定mask
    EVAL_N_KNOWN_LIST = [20, 34, 45, 60, 67]
    
    TRAIN_RATIO = 0.8
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*70)
    print("VQ-VAE缺失值预测训练（平衡版Mask策略）")
    print("="*70)
    print(f"设备: {DEVICE}")
    print(f"输入维度: {INPUT_DIM}")
    print(f"隐藏维度: {HIDDEN_DIM}")
    print(f"Codebook大小: {NUM_EMBEDDINGS}")
    print(f"嵌入维度: {EMBEDDING_DIM}")
    print(f"Encoder层数: 4层")
    print(f"Decoder层数: 4层")
    print(f"批大小: {BATCH_SIZE}")
    print(f"训练轮数: {EPOCHS}")
    print(f"学习率: {LEARNING_RATE}")
    print(f"\n混合Mask策略:")
    print(f"  - 旧策略概率: {OLD_STRATEGY_PROB*100:.0f}% (均匀10~60维，覆盖30~40维)")
    print(f"  - 新策略概率: {(1-OLD_STRATEGY_PROB)*100:.0f}% (10~20核心+随机，快速收敛)")
    print(f"  - 预期效果: 保持快速收敛 + 提升34维准确率")
    print(f"\n评估时已知维度: {EVAL_N_KNOWN_LIST}")
    print("="*70)
    print()
    
    # ==================== 加载数据 ====================
    print("加载数据集...")
    dataset = DMDataset('./datasets/体质.xlsx')
    mask_order_df = pd.read_csv('./datasets/mask_order.csv')
    
    data = dataset.scaled_data
    mask_orders = mask_order_df.values
    
    print(f"数据集大小: {len(data)} 样本 × {data.shape[1]} 特征")
    print()
    
    # ==================== 划分数据集 ====================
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
    
    # ==================== 计算类别权重（解决类别不平衡）====================
    print("计算类别分布和权重...")
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    # 统计训练集中各体质的样本数
    class_counts = {name: 0 for name in constitution_names}
    for idx in train_dataset.indices:
        x, _ = full_dataset[idx]
        denorm_data = dataset.scaler.inverse_transform(x.numpy().reshape(1, -1))[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        class_counts[result['dominant_constitution']] += 1
    
    # 计算类别权重（使用平方根平滑，避免权重过大）
    total_samples = sum(class_counts.values())
    class_weights = []
    for name in constitution_names:
        count = class_counts[name]
        if count > 0:
            # 使用平方根平滑：sqrt(total / count) 而不是 total / count
            # 这样可以减少极端权重，提高训练稳定性
            weight = np.sqrt(total_samples / (len(constitution_names) * count))
        else:
            weight = 1.0
        class_weights.append(weight)
    
    # 归一化权重，使平均权重为1.0
    mean_weight = np.mean(class_weights)
    class_weights = [w / mean_weight for w in class_weights]
    
    class_weights_tensor = torch.FloatTensor(class_weights).to(DEVICE)
    
    print("\n各体质样本分布:")
    for name, count in class_counts.items():
        weight = class_weights_tensor[constitution_names.index(name)].item()
        print(f"  {name}: {count} 样本 (权重: {weight:.3f})")
    print()
    
    # ==================== 创建模型 ====================
    print("创建模型...")
    if args.vqvae_arch == 'res':
        model = ResMaskedVQVAE(
            input_dim=INPUT_DIM,
            model_dim=args.res_model_dim,
            embedding_dim=EMBEDDING_DIM,
            num_embeddings=NUM_EMBEDDINGS,
            commitment_cost=COMMITMENT_COST,
            num_blocks=args.res_num_blocks,
            block_hidden_mult=args.res_block_hidden_mult,
            dropout=DROPOUT,
            activation=args.res_activation,
        ).to(DEVICE)
    else:
        model = MaskedVQVAE(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            num_embeddings=NUM_EMBEDDINGS,
            embedding_dim=EMBEDDING_DIM,
            commitment_cost=COMMITMENT_COST,
            dropout=DROPOUT,
            use_attention=True,           # 启用mask_order引导的特征注意力
            attention_hidden=96
        ).to(DEVICE)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print()
    
    # ==================== 优化器和学习率调度器 ====================
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # 使用ReduceLROnPlateau：当验证性能停滞时自动降低学习率
    # 这比固定的CosineAnnealing更灵活，能更好地避免训练波动
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',           # 监控指标越大越好（准确率）
        factor=0.5,           # 学习率衰减因子：lr = lr * 0.5
        patience=10,          # 容忍10个epoch性能不提升
        verbose=True,         # 打印学习率变化
        min_lr=1e-6           # 最小学习率
    )
    
    # ==================== 训练循环 ====================
    print("开始训练...")
    print("="*70)
    
    train_losses_history = []
    eval_results_history = []
    best_test_metric = 0.0  # 主体质准确率，越高越好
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
        
        # 打印训练损失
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
            
            # 保存最佳模型（使用40维的主体质准确率作为主要指标）
            # 注意：evaluate() 内部已对 n_samples 做过平均，这里不应再次除以 n_samples。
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
                    'arch': args.vqvae_arch,
                    'config': {
                        'INPUT_DIM': INPUT_DIM,
                        'HIDDEN_DIM': HIDDEN_DIM,
                        'NUM_EMBEDDINGS': NUM_EMBEDDINGS,
                        'EMBEDDING_DIM': EMBEDDING_DIM,
                        'COMMITMENT_COST': COMMITMENT_COST,
                        'DROPOUT': DROPOUT,
                        'res_model_dim': args.res_model_dim,
                        'res_num_blocks': args.res_num_blocks,
                        'res_block_hidden_mult': args.res_block_hidden_mult,
                        'res_activation': args.res_activation,
                    }
                }, best_path)
                print(f"  ✅ 保存最佳模型 (主体质准确率: {current_metric*100:.2f}%)")
            
            # 更新学习率调度器（基于40维准确率）
            scheduler.step(current_metric)
        else:
            # 如果不是评估轮次，也要更新scheduler（使用当前最佳指标）
            if best_test_metric > 0:
                scheduler.step(best_test_metric)
        
        # 打印当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        print(f"当前学习率: {current_lr:.6f}")
    
    # ==================== 最终评估 ====================
    print("\n" + "="*70)
    print("最终评估（使用最佳模型）")
    print("="*70)
    
    # 加载最佳模型
    checkpoint = torch.load(best_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载最佳模型 (Epoch {checkpoint['epoch']}, 主体质准确率: {checkpoint['test_cls_acc']*100:.2f}%)")
    
    final_results = evaluate(model, test_loader, dataset, DEVICE, EVAL_N_KNOWN_LIST)
    
    print("\n最终测试集结果:")
    print("-" * 70)
    for n_k in EVAL_N_KNOWN_LIST:
        print(f"已知{n_k}维:")
        
        print(f"  特征重构 - MSE(未知): {final_results[n_k]['mse_unknown']:.4f}, MAE(未知): {final_results[n_k]['mae_unknown']:.4f}")
        print(f"  主体质判定 - 准确率: {final_results[n_k]['cls_acc']*100:.2f}%")
        print()
    
    print("="*70)
    print("训练完成！")
    print(f"最佳模型已保存至: {best_path}")
    print(f"最佳67维准确率: {max([final_results[67]['cls_acc']] + [r[67]['cls_acc'] for r in eval_results_history if 67 in r])*100:.2f}%")
    print("="*70)


if __name__ == '__main__':
    # 确保保存目录存在
    os.makedirs('./runs', exist_ok=True)
    main()

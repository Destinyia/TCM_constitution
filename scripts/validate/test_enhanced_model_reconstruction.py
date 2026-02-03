"""
测试增强版VQ-VAE模型：
用重构的特征按照体质公式计算主体质，评估准确率
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from datasets.DMDataset import DMDataset
from models.vqvae import MaskedVQVAE


def create_evaluation_mask(mask_order, n_known):
    """创建评估mask（前n_known个维度已知）"""
    return (mask_order < n_known).float()


def compute_true_constitution_labels(x_batch, dataset):
    """计算真实的体质得分和标签"""
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    x_np = x_batch.cpu().numpy()
    true_scores_list = []
    true_labels = []
    
    for i in range(len(x_np)):
        # 反归一化
        denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
        
        # 计算体质得分
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        
        # 获取9个体质的得分（0-100范围）
        scores = [result['scores'][name] for name in constitution_names]
        true_scores_list.append(scores)
        
        # 获取主体质标签
        label = constitution_names.index(result['dominant_constitution'])
        true_labels.append(label)
    
    true_scores = torch.FloatTensor(true_scores_list).to(x_batch.device)
    true_labels = torch.LongTensor(true_labels).to(x_batch.device)
    
    return true_scores, true_labels


@torch.no_grad()
def evaluate_reconstruction_classification(model, dataloader, dataset, device, n_known=67):
    """
    评估用重构特征计算体质的准确率
    
    Args:
        model: VQ-VAE模型
        dataloader: 数据加载器
        dataset: DMDataset实例
        device: 设备
        n_known: 已知维度数（67表示全部已知）
        
    Returns:
        results: 包含各项指标的字典
    """
    model.eval()
    
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    # 统计信息
    total_samples = 0
    correct_direct = 0  # 直接用分类头的准确数
    correct_recon = 0   # 用重构特征计算的准确数
    
    # 各体质的统计
    class_correct_direct = {name: 0 for name in constitution_names}
    class_correct_recon = {name: 0 for name in constitution_names}
    class_total = {name: 0 for name in constitution_names}
    
    # 重构误差统计
    mse_list = []
    mae_list = []
    
    for batch_data, batch_mask_orders in tqdm(dataloader, desc=f'Evaluating (n_known={n_known})'):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)
        batch_size = batch_data.size(0)
        
        # 创建mask
        batch_masks = torch.stack([
            create_evaluation_mask(order, n_known)
            for order in batch_mask_orders
        ]).to(device)
        
        # 前向传播
        x_recon, z_continuous, pred_logits, vq_loss, z_quantized, encoding_indices = model(batch_data, batch_masks)
        
        # 计算重构误差
        mse = nn.MSELoss()(x_recon, batch_data)
        mae = nn.L1Loss()(x_recon, batch_data)
        mse_list.append(mse.item())
        mae_list.append(mae.item())
        
        # 获取真实标签
        _, true_labels = compute_true_constitution_labels(batch_data, dataset)
        
        # 方法1: 直接用分类头预测
        pred_labels_direct = torch.argmax(pred_logits, dim=1)
        
        # 方法2: 用重构特征计算体质得分再判定
        x_recon_np = x_recon.cpu().numpy()
        pred_labels_recon = []
        
        for i in range(batch_size):
            # 反归一化重构的特征
            denorm_recon = dataset.scaler.inverse_transform(x_recon_np[i:i+1])[0]
            
            # 用重构特征计算体质得分
            recon_result = dataset.compute_constitution_scores(denormalized_data=denorm_recon)
            
            # 获取主体质
            pred_label = constitution_names.index(recon_result['dominant_constitution'])
            pred_labels_recon.append(pred_label)
        
        pred_labels_recon = torch.LongTensor(pred_labels_recon).to(device)
        
        # 统计准确率
        for i in range(batch_size):
            true_label = true_labels[i].item()
            true_const = constitution_names[true_label]
            
            class_total[true_const] += 1
            
            # 分类头准确率
            if pred_labels_direct[i].item() == true_label:
                correct_direct += 1
                class_correct_direct[true_const] += 1
            
            # 重构特征准确率
            if pred_labels_recon[i].item() == true_label:
                correct_recon += 1
                class_correct_recon[true_const] += 1
        
        total_samples += batch_size
    
    # 计算平均指标
    results = {
        'total_samples': total_samples,
        'mse': np.mean(mse_list),
        'mae': np.mean(mae_list),
        'acc_direct': correct_direct / total_samples,
        'acc_recon': correct_recon / total_samples,
        'class_acc_direct': {},
        'class_acc_recon': {},
        'class_total': class_total
    }
    
    for name in constitution_names:
        if class_total[name] > 0:
            results['class_acc_direct'][name] = class_correct_direct[name] / class_total[name]
            results['class_acc_recon'][name] = class_correct_recon[name] / class_total[name]
        else:
            results['class_acc_direct'][name] = 0.0
            results['class_acc_recon'][name] = 0.0
    
    return results


def main():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*70)
    print("增强版VQ-VAE重构特征体质分类评估")
    print("="*70)
    print(f"设备: {DEVICE}")
    print()
    
    # 加载数据集
    print("加载数据集...")
    dataset = DMDataset('./datasets/体质.xlsx')
    mask_order_df = pd.read_csv('./datasets/mask_order.csv')
    
    data_tensor = torch.FloatTensor(dataset.scaled_data)
    mask_orders_tensor = torch.LongTensor(mask_order_df.values)
    
    # 使用与训练相同的划分
    train_size = int(0.8 * len(data_tensor))
    test_size = len(data_tensor) - train_size
    
    from torch.utils.data import random_split
    train_dataset, test_dataset = random_split(
        TensorDataset(data_tensor, mask_orders_tensor),
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    print(f"测试集: {test_size} 样本")
    print()
    
    # 加载最佳模型
    print("加载最佳模型...")
    checkpoint = torch.load('./runs/best_masked_vqvae.pth')
    
    model = MaskedVQVAE(
        input_dim=68,
        hidden_dim=256,
        embedding_dim=128,
        num_embeddings=1024,
        commitment_cost=0.25,
        dropout=0.1
    ).to(DEVICE)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"加载模型来自 Epoch {checkpoint['epoch']}")
    print()
    
    # 评估不同已知维度数
    print("="*70)
    print("开始评估...")
    print("="*70)
    
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    for n_known in [20, 34, 50, 60, 67]:
        print(f"\n{'='*70}")
        print(f"已知{n_known}维时的评估")
        print('='*70)
        
        results = evaluate_reconstruction_classification(
            model, test_loader, dataset, DEVICE, n_known
        )
        
        print(f"\n总体结果:")
        print(f"  测试样本数: {results['total_samples']}")
        print(f"  重构误差 - MSE: {results['mse']:.4f}, MAE: {results['mae']:.4f}")
        print()
        
        print(f"准确率对比:")
        print(f"  【方法1】直接用分类头预测: {results['acc_direct']*100:.2f}%")
        print(f"  【方法2】用重构特征计算: {results['acc_recon']*100:.2f}%")
        print(f"  差异: {(results['acc_direct'] - results['acc_recon'])*100:.2f}%")
        print()
        
        print(f"各体质准确率对比:")
        print(f"  {'体质':<8} | {'样本数':>6} | {'分类头':>8} | {'重构特征':>8} | {'差异':>8}")
        print(f"  {'-'*60}")
        
        for name in constitution_names:
            n_samples = results['class_total'][name]
            acc_direct = results['class_acc_direct'][name] * 100
            acc_recon = results['class_acc_recon'][name] * 100
            diff = acc_direct - acc_recon
            
            print(f"  {name:<8} | {n_samples:>6} | {acc_direct:>7.1f}% | {acc_recon:>7.1f}% | {diff:>+7.1f}%")
    
    print("\n" + "="*70)
    print("关键发现:")
    print("="*70)
    print("如果'分类头准确率' > '重构特征准确率'，说明：")
    print("  - VQ-VAE的分类头使用了量化前的连续embedding（信息更完整）")
    print("  - 重构特征受到VQ信息瓶颈的限制，丢失了部分信息")
    print("  - 这验证了为什么增大码本可以提升性能")
    print()
    print("如果差异缩小，说明：")
    print("  - 增强模型（1024码本+128维）有效减少了信息损失")
    print("  - 重构质量提高，更接近真实特征")
    print("="*70)


if __name__ == '__main__':
    main()

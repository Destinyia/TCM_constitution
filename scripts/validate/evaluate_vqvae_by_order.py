"""
按照mask_order顺序评估VQ-VAE模型性能

评估策略：
- 已知维度严格按照mask_order的顺序（最重要的特征优先）
- 测试不同已知维度数下的准确率和重构误差
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import pandas as pd
import numpy as np
import argparse
from tqdm import tqdm
from models.vqvae import MaskedVQVAE, ResMaskedVQVAE
from datasets.DMDataset import DMDataset


class MaskedDataset(torch.utils.data.Dataset):
    """支持Mask的数据集"""
    def __init__(self, data, mask_orders):
        self.data = torch.FloatTensor(data)
        self.mask_orders = torch.LongTensor(mask_orders)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.mask_orders[idx]


def create_evaluation_mask(mask_order, n_known):
    """
    创建评估用的mask（严格按照mask_order顺序）
    
    Args:
        mask_order: [D] 每个维度的获取顺序
        n_known: 前n_known个维度标记为已知
        
    Returns:
        mask: [D] 1表示已知，0表示未知
    """
    return (mask_order < n_known).float()


@torch.no_grad()
def evaluate(model, dataloader, dataset, device, n_known_list):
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
    
    for batch_data, batch_mask_orders in tqdm(dataloader, desc='Evaluating', ncols=100):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)
        batch_size = batch_data.size(0)
        
        for n_k in n_known_list:
            # 创建评估mask（严格按照mask_order顺序）
            batch_masks = torch.stack([
                create_evaluation_mask(order, n_k)
                for order in batch_mask_orders
            ]).to(device)
            
            # 前向传播
            x_recon, z_continuous, pred_logits, _, _, _ = model(batch_data, batch_masks)
            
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='模型checkpoint路径')
    parser.add_argument('--n_known', type=int, nargs='+', default=[10, 20, 30, 34, 40, 45, 50, 60, 67],
                        help='要评估的已知维度数列表')
    args = parser.parse_args()
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 128
    TRAIN_RATIO = 0.8
    
    print("="*70)
    print("VQ-VAE模型评估（按mask_order顺序）")
    print("="*70)
    print(f"模型路径: {args.ckpt}")
    print(f"设备: {DEVICE}")
    print(f"评估维度: {args.n_known}")
    print("="*70)
    print()
    
    # 加载数据集
    print("加载数据集...")
    dataset = DMDataset('./datasets/体质.xlsx')
    mask_order_df = pd.read_csv('./datasets/mask_order.csv')
    
    data = dataset.scaled_data
    mask_orders = mask_order_df.values
    
    # 划分数据集（使用相同的随机种子保证一致性）
    full_dataset = MaskedDataset(data, mask_orders)
    train_size = int(TRAIN_RATIO * len(full_dataset))
    test_size = len(full_dataset) - train_size
    
    _, test_dataset = random_split(
        full_dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"测试集: {test_size} 样本")
    print()
    
    # 加载模型
    print("加载模型...")
    checkpoint = torch.load(args.ckpt, map_location=DEVICE)
    
    # 获取模型配置
    config = checkpoint.get('config', {})
    arch = checkpoint.get('arch', 'mlp')
    
    INPUT_DIM = config.get('INPUT_DIM', 68)
    HIDDEN_DIM = config.get('HIDDEN_DIM', 256)
    NUM_EMBEDDINGS = config.get('NUM_EMBEDDINGS', 1024)
    EMBEDDING_DIM = config.get('EMBEDDING_DIM', 128)
    COMMITMENT_COST = config.get('COMMITMENT_COST', 0.25)
    DROPOUT = config.get('DROPOUT', 0.1)
    
    # 创建模型
    if arch == 'res':
        model = ResMaskedVQVAE(
            input_dim=INPUT_DIM,
            model_dim=config.get('res_model_dim', 512),
            embedding_dim=EMBEDDING_DIM,
            num_embeddings=NUM_EMBEDDINGS,
            commitment_cost=COMMITMENT_COST,
            num_blocks=config.get('res_num_blocks', 4),
            block_hidden_mult=config.get('res_block_hidden_mult', 2.0),
            dropout=DROPOUT,
            activation=config.get('res_activation', 'gelu'),
        ).to(DEVICE)
    else:
        model = MaskedVQVAE(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            num_embeddings=NUM_EMBEDDINGS,
            embedding_dim=EMBEDDING_DIM,
            commitment_cost=COMMITMENT_COST,
            dropout=DROPOUT
        ).to(DEVICE)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"模型架构: {arch.upper()}")
    print(f"训练轮次: {checkpoint.get('epoch', 'Unknown')}")
    print()
    
    # 评估
    print("开始评估...")
    results = evaluate(model, test_loader, dataset, DEVICE, args.n_known)
    
    # 打印结果
    print("\n" + "="*70)
    print("评估结果（按mask_order顺序）")
    print("="*70)
    print(f"{'已知维度':<10} {'主体质准确率':<15} {'MSE(未知)':<15} {'MAE(未知)':<15}")
    print("-"*70)
    
    for n_k in sorted(args.n_known):
        acc = results[n_k]['cls_acc'] * 100
        mse = results[n_k]['mse_unknown']
        mae = results[n_k]['mae_unknown']
        print(f"{n_k:<10} {acc:>6.2f}%{'':<8} {mse:>8.4f}{'':<6} {mae:>8.4f}")
    
    print("="*70)
    
    # 保存详细结果
    import json
    output_path = args.ckpt.replace('.pth', '_eval_by_order.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'n_known': args.n_known,
            'results': {str(k): v for k, v in results.items()},
            'checkpoint': args.ckpt,
            'arch': arch,
            'epoch': checkpoint.get('epoch', 'Unknown')
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n详细结果已保存至: {output_path}")


if __name__ == '__main__':
    main()

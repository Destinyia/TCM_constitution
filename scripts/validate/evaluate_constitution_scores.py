"""
评估VQ-VAE模型在体质得分预测上的表现
使用已训练的最佳模型
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from datasets.DMDataset import DMDataset
from models.vqvae import MaskedVQVAE
import pandas as pd

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置参数 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 64
EVAL_N_KNOWN_LIST = [20, 30, 40]  # 评估的已知维度数

# 模型参数（需与训练时一致）
INPUT_DIM = 68
HIDDEN_DIM = 256
EMBEDDING_DIM = 64
NUM_EMBEDDINGS = 512
DROPOUT = 0.3


def create_evaluation_mask(mask_order, n_known):
    """根据mask_order创建评估用mask，前n_known维为1，其余为0"""
    mask = torch.zeros(INPUT_DIM)
    mask[mask_order[:n_known]] = 1
    return mask


@torch.no_grad()
def evaluate_constitution_scores(model, dataset, dataloader, device, n_known_list=[20, 30, 40]):
    """
    评估体质得分预测的准确性
    
    返回字典格式:
    {
        n_known: {
            'score_mae': {constitution_name: float},
            'score_mse': {constitution_name: float},
            'dominant_accuracy': float,
            'n_samples': int
        }
    }
    """
    model.eval()
    
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    # 初始化结果字典
    constitution_results = {}
    for n_k in n_known_list:
        constitution_results[n_k] = {
            'score_mae': {const: [] for const in constitution_names},
            'score_mse': {const: [] for const in constitution_names},
            'dominant_accuracy': 0,
            'n_samples': 0
        }
    
    print("开始评估体质得分...")
    
    for batch_data, batch_mask_orders in dataloader:
        batch_data = batch_data.to(device)
        batch_size = batch_data.size(0)
        
        for n_k in n_known_list:
            # 创建mask
            batch_masks = torch.stack([
                create_evaluation_mask(order, n_k)
                for order in batch_mask_orders
            ]).to(device)
            
            # 模型预测
            x_recon, _, _, _ = model(batch_data, batch_masks)
            
            # 转回CPU和numpy
            x_true_np = batch_data.cpu().numpy()
            x_recon_np = x_recon.cpu().numpy()
            
            # 对每个样本计算体质得分
            for i in range(batch_size):
                # 反归一化
                true_denorm = dataset.scaler.inverse_transform(x_true_np[i:i+1])[0]
                recon_denorm = dataset.scaler.inverse_transform(x_recon_np[i:i+1])[0]
                
                # 计算体质得分
                true_scores = dataset.compute_constitution_scores(denormalized_data=true_denorm)
                pred_scores = dataset.compute_constitution_scores(denormalized_data=recon_denorm)
                
                # 累积各体质得分误差
                for const in constitution_names:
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
    
    # 计算平均值
    for n_k in n_known_list:
        n_samples = constitution_results[n_k]['n_samples']
        
        for const in constitution_names:
            constitution_results[n_k]['score_mae'][const] = \
                np.mean(constitution_results[n_k]['score_mae'][const])
            constitution_results[n_k]['score_mse'][const] = \
                np.mean(constitution_results[n_k]['score_mse'][const])
        
        constitution_results[n_k]['dominant_accuracy'] /= n_samples
    
    return constitution_results


def plot_constitution_score_comparison(constitution_results, n_known_list, save_path='./runs/constitution_score_comparison.png'):
    """绘制体质得分误差对比图"""
    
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
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ 体质得分对比图已保存: {save_path}")
    plt.close()


def main():
    print("="*70)
    print("体质得分评估脚本")
    print("="*70)
    print(f"设备: {DEVICE}")
    print()
    
    # ==================== 加载数据 ====================
    print("加载数据...")
    # 使用Excel文件（与训练时相同）
    dataset = DMDataset('./datasets/体质.xlsx')
    
    # 加载训练时的mask_order
    mask_order_df = pd.read_csv('./datasets/mask_order.csv')
    mask_orders = mask_order_df.values  # shape: (N, 68)
    
    print(f"数据集大小: {len(dataset)}")
    print(f"特征维度: {INPUT_DIM}")
    print()
    
    # 使用标准化后的数据
    data_tensor = torch.FloatTensor(dataset.scaled_data)
    mask_orders_tensor = torch.LongTensor(mask_orders)
    
    # 划分数据集（80% train / 20% test）
    train_size = int(0.8 * len(data_tensor))
    test_data = data_tensor[train_size:]
    test_mask_orders = mask_orders_tensor[train_size:]
    
    print(f"数据集大小: {len(dataset)}")
    print(f"特征维度: {INPUT_DIM}")
    print()
    
    # 使用标准化后的数据
    data_tensor = torch.FloatTensor(dataset.scaled_data)
    mask_orders_tensor = torch.LongTensor(mask_orders)
    
    # 划分数据集（80% train / 20% test）
    train_size = int(0.8 * len(data_tensor))
    test_data = data_tensor[train_size:]
    test_mask_orders = mask_orders_tensor[train_size:]
    
    print(f"测试集大小: {len(test_data)}")
    print()
    
    # 创建DataLoader
    test_loader = DataLoader(
        TensorDataset(test_data, test_mask_orders),
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    # ==================== 加载模型 ====================
    print("加载模型...")
    model = MaskedVQVAE(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        embedding_dim=EMBEDDING_DIM,
        num_embeddings=NUM_EMBEDDINGS,
        dropout=DROPOUT
    ).to(DEVICE)
    
    checkpoint = torch.load('./runs/best_masked_vqvae.pth', map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ 加载最佳模型 (Epoch {checkpoint['epoch']}, MSE: {checkpoint['test_mse']:.4f})")
    print()
    
    # ==================== 体质得分评估 ====================
    print("="*70)
    print("评估体质得分预测准确性...")
    print("="*70)
    
    constitution_results = evaluate_constitution_scores(
        model, dataset, test_loader, DEVICE, EVAL_N_KNOWN_LIST
    )
    
    print("\n体质得分预测结果:")
    print("-" * 70)
    
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    
    for n_k in EVAL_N_KNOWN_LIST:
        print(f"\n已知{n_k}维时的体质得分预测:")
        print(f"  主体质判定准确率: {constitution_results[n_k]['dominant_accuracy']*100:.2f}%")
        print(f"  样本数: {constitution_results[n_k]['n_samples']}")
        print()
        print("  各体质得分误差:")
        print(f"  {'体质':<10} {'MAE':<10} {'MSE':<10}")
        print("  " + "-"*30)
        
        total_mae = 0
        total_mse = 0
        for const in constitution_names:
            mae = constitution_results[n_k]['score_mae'][const]
            mse = constitution_results[n_k]['score_mse'][const]
            total_mae += mae
            total_mse += mse
            print(f"  {const:<10} {mae:<10.2f} {mse:<10.2f}")
        
        avg_mae = total_mae / len(constitution_names)
        avg_mse = total_mse / len(constitution_names)
        print("  " + "-"*30)
        print(f"  {'平均':<10} {avg_mae:<10.2f} {avg_mse:<10.2f}")
        print()
    
    # ==================== 绘制对比图 ====================
    print("="*70)
    print("生成可视化图表...")
    print("="*70)
    plot_constitution_score_comparison(constitution_results, EVAL_N_KNOWN_LIST)
    
    print("\n评估完成!")


if __name__ == '__main__':
    main()

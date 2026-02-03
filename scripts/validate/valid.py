# valid.py
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams
from models.vae import VAE

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

def load_model_from_exp(exp_dir):
    """
    从实验目录加载模型
    
    Args:
        exp_dir: 实验目录，如 'runs/exp1'
    
    Returns:
        model: 加载的模型
        config: 模型配置
    """
    # 读取配置文件
    config_path = os.path.join(exp_dir, 'config.json')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # 创建模型
    model = VAE(
        input_dim=config.get('input_dim', 68),
        hidden_dims=config.get('hidden_dims', [64, 48, 32, 20]),
        latent_dim=config.get('latent_dim', 20),
        dropout_rate=config.get('dropout_rate', 0.1)
    )
    
    # 加载模型权重
    model_path = os.path.join(exp_dir, 'final_model.pth')
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"✓ 从 {model_path} 加载模型权重")
    else:
        # 尝试从checkpoints目录加载最新模型
        checkpoint_dir = os.path.join(exp_dir, 'checkpoints')
        if os.path.exists(checkpoint_dir):
            # 查找最新的检查点
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
            if checkpoints:
                latest_checkpoint = sorted(checkpoints)[-1]
                checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✓ 从 {checkpoint_path} 加载模型权重")
            else:
                raise FileNotFoundError(f"在 {checkpoint_dir} 中没有找到模型文件")
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 输出模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型结构: input_dim={config.get('input_dim')}, "
          f"latent_dim={config.get('latent_dim')}, "
          f"hidden_dims={config.get('hidden_dims')}")
    print(f"✓ 参数量: {total_params:,}")
    
    return model, config

def evaluate_vae_exp(exp_name, dataloader, base_dir='runs', device='cuda'):
    """
    评估指定实验的VAE模型
    
    Args:
        exp_name: 实验名称，如 'exp1'
        dataloader: 数据加载器
        base_dir: 实验基础目录
        device: 计算设备
    
    Returns:
        dict: 评估结果
    """
    exp_dir = os.path.join(base_dir, exp_name)
    
    print("=" * 70)
    print(f"评估实验: {exp_name}")
    print(f"实验目录: {exp_dir}")
    print("=" * 70)
    
    # 加载模型
    model, config = load_model_from_exp(exp_dir)
    model = model.to(device)
    model.eval()
    
    # 创建评估结果目录
    eval_dir = os.path.join(exp_dir, 'evaluation')
    os.makedirs(eval_dir, exist_ok=True)
    
    # 测试不同的缺失率 (10%到80%，步长10%)
    missing_rates = np.arange(0.1, 0.9, 0.1)
    
    # 存储结果
    results = []
    batch_details = []
    
    with torch.no_grad():
        for missing_rate in missing_rates:
            total_recon_error = 0
            total_prediction_error = 0
            total_samples = 0
            
            for batch_idx, x in enumerate(dataloader):
                if batch_idx >= 10:  # 每个缺失率评估10个批次
                    break
                    
                x = x.to(device)
                batch_size = x.shape[0]
                
                # 创建掩码
                mask = torch.bernoulli(torch.ones_like(x) * (1 - missing_rate)).to(device)
                
                # 预测缺失值
                x_complete = model.predict_missing(x, mask)
                
                # 计算误差
                recon_error = F.mse_loss(x_complete * mask, x * mask).item()
                prediction_error = F.mse_loss(x_complete * (1-mask), x * (1-mask)).item() if (1-mask).sum() > 0 else 0
                total_error = F.mse_loss(x_complete, x).item()
                
                total_recon_error += recon_error * batch_size
                total_prediction_error += prediction_error * batch_size
                total_samples += batch_size
                
                # 记录批次详情
                batch_details.append({
                    'experiment': exp_name,
                    'missing_rate': missing_rate,
                    'batch_id': batch_idx,
                    'recon_error': recon_error,
                    'prediction_error': prediction_error,
                    'total_error': total_error,
                    'batch_size': batch_size
                })
            
            # 计算平均误差
            avg_recon = total_recon_error / total_samples if total_samples > 0 else 0
            avg_prediction = total_prediction_error / total_samples if total_samples > 0 else 0
            avg_total = avg_recon + avg_prediction
            
            # 保存结果
            results.append({
                'experiment': exp_name,
                'missing_rate': missing_rate,
                'recon_error': avg_recon,
                'prediction_error': avg_prediction,
                'total_error': avg_total,
                'n_samples': total_samples
            })
            
            print(f"  缺失率 {missing_rate:.0%}: "
                  f"重建={avg_recon:.6f}, "
                  f"预测={avg_prediction:.6f}, "
                  f"总误差={avg_total:.6f}")
    
    # 保存结果到CSV
    results_df = pd.DataFrame(results)
    summary_path = os.path.join(eval_dir, 'evaluation_summary.csv')
    results_df.to_csv(summary_path, index=False)
    
    details_df = pd.DataFrame(batch_details)
    details_path = os.path.join(eval_dir, 'evaluation_details.csv')
    details_df.to_csv(details_path, index=False)
    
    # 可视化结果
    visualize_single_experiment(results_df, eval_dir, exp_name)
    
    # 生成评估报告
    generate_single_report(results_df, details_df, eval_dir, exp_name, config)
    
    print(f"\n✓ 评估完成! 结果保存在: {eval_dir}")
    print("=" * 70)
    
    return results_df

def visualize_single_experiment(results_df, save_dir, exp_name):
    """可视化单个实验的评估结果"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 误差对比
    axes[0, 0].plot(results_df['missing_rate'] * 100, results_df['recon_error'], 
                   'b-o', label='重建误差', linewidth=2, markersize=8)
    axes[0, 0].plot(results_df['missing_rate'] * 100, results_df['prediction_error'], 
                   'r-s', label='预测误差', linewidth=2, markersize=8)
    axes[0, 0].plot(results_df['missing_rate'] * 100, results_df['total_error'], 
                   'g-^', label='总误差', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('缺失率 (%)')
    axes[0, 0].set_ylabel('MSE')
    axes[0, 0].set_title(f'{exp_name} - 不同缺失率下的误差对比')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 对数尺度
    axes[0, 1].semilogy(results_df['missing_rate'] * 100, results_df['recon_error'], 
                       'b-o', label='重建误差', linewidth=2, markersize=8)
    axes[0, 1].semilogy(results_df['missing_rate'] * 100, results_df['prediction_error'], 
                       'r-s', label='预测误差', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('缺失率 (%)')
    axes[0, 1].set_ylabel('MSE (对数尺度)')
    axes[0, 1].set_title(f'{exp_name} - 误差随缺失率的变化')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 误差增长分析
    recon_growth = np.diff(results_df['recon_error']) / results_df['recon_error'].values[:-1] * 100
    pred_growth = np.diff(results_df['prediction_error']) / results_df['prediction_error'].values[:-1] * 100
    x_positions = (results_df['missing_rate'].values[:-1] + results_df['missing_rate'].values[1:]) / 2 * 100
    
    axes[1, 0].bar(x_positions - 2, recon_growth, width=4, label='重建误差增长率', alpha=0.7)
    axes[1, 0].bar(x_positions + 2, pred_growth, width=4, label='预测误差增长率', alpha=0.7)
    axes[1, 0].set_xlabel('缺失率 (%)')
    axes[1, 0].set_ylabel('增长率 (%)')
    axes[1, 0].set_title(f'{exp_name} - 误差增长率对比')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 误差占比
    recon_ratio = results_df['recon_error'] / results_df['total_error'] * 100
    pred_ratio = results_df['prediction_error'] / results_df['total_error'] * 100
    
    bar_width = 6
    for i, (mr, rr, pr) in enumerate(zip(results_df['missing_rate']*100, recon_ratio, pred_ratio)):
        axes[1, 1].bar(mr - bar_width/2, rr, width=bar_width, color='blue', alpha=0.7, label='重建占比' if i==0 else "")
        axes[1, 1].bar(mr + bar_width/2, pr, width=bar_width, color='red', alpha=0.7, label='预测占比' if i==0 else "")
    
    axes[1, 1].set_xlabel('缺失率 (%)')
    axes[1, 1].set_ylabel('占比 (%)')
    axes[1, 1].set_title(f'{exp_name} - 误差构成分析')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'实验 {exp_name} 评估结果', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # 保存图片
    plot_path = os.path.join(save_dir, f'{exp_name}_evaluation.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 可视化结果保存到: {plot_path}")

def generate_single_report(results_df, details_df, save_dir, exp_name, config):
    """生成单个实验的评估报告"""
    report_path = os.path.join(save_dir, 'evaluation_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write(f"实验 {exp_name} 评估报告\n")
        f.write("=" * 70 + "\n\n")
        
        # 模型信息
        f.write("1. 模型信息\n")
        f.write("-" * 50 + "\n")
        f.write(f"输入维度: {config.get('input_dim', 'N/A')}\n")
        f.write(f"隐藏层: {config.get('hidden_dims', 'N/A')}\n")
        f.write(f"潜在维度: {config.get('latent_dim', 'N/A')}\n")
        f.write(f"学习率: {config.get('learning_rate', 'N/A')}\n")
        f.write(f"批次大小: {config.get('batch_size', 'N/A')}\n")
        f.write(f"训练轮数: {config.get('num_epochs', 'N/A')}\n\n")
        
        # 评估概况
        f.write("2. 评估概况\n")
        f.write("-" * 50 + "\n")
        f.write(f"测试缺失率: 10% - 80%\n")
        f.write(f"测试批次: {len(details_df)}\n")
        f.write(f"总样本数: {details_df['batch_size'].sum():,}\n\n")
        
        # 性能摘要
        f.write("3. 性能摘要\n")
        f.write("-" * 50 + "\n")
        for _, row in results_df.iterrows():
            f.write(f"缺失率 {row['missing_rate']:.0%}:\n")
            f.write(f"  - 重建误差: {row['recon_error']:.6f}\n")
            f.write(f"  - 预测误差: {row['prediction_error']:.6f}\n")
            f.write(f"  - 总误差: {row['total_error']:.6f}\n\n")
        
        # 统计分析
        f.write("4. 统计分析\n")
        f.write("-" * 50 + "\n")
        f.write(f"重建误差范围: {results_df['recon_error'].min():.6f} - {results_df['recon_error'].max():.6f}\n")
        f.write(f"预测误差范围: {results_df['prediction_error'].min():.6f} - {results_df['prediction_error'].max():.6f}\n")
        f.write(f"平均重建误差: {results_df['recon_error'].mean():.6f}\n")
        f.write(f"平均预测误差: {results_df['prediction_error'].mean():.6f}\n")
        
        # 性能评级
        f.write("\n5. 性能评级\n")
        f.write("-" * 50 + "\n")
        avg_error = results_df['total_error'].mean()
        if avg_error < 0.001:
            f.write("评级: ★★★★★ (优秀)\n")
            f.write("评价: 模型在所有缺失率下表现卓越\n")
        elif avg_error < 0.01:
            f.write("评级: ★★★★☆ (良好)\n")
            f.write("评价: 模型表现良好，适用于实际应用\n")
        elif avg_error < 0.05:
            f.write("评级: ★★★☆☆ (中等)\n")
            f.write("评价: 模型表现中等，建议优化\n")
        else:
            f.write("评级: ★★☆☆☆ (较差)\n")
            f.write("评价: 模型需要进一步优化\n")
        
        f.write(f"\n推荐使用范围: 缺失率 ≤ {results_df[results_df['total_error'] < 0.02]['missing_rate'].max() if any(results_df['total_error'] < 0.02) else 0.2:.0%}\n")
    
    print(f"✓ 评估报告保存到: {report_path}")

def batch_evaluate_experiments(exp_names, dataloader, base_dir='runs', device='cuda'):
    """
    批量评估多个实验
    
    Args:
        exp_names: 实验名称列表，如 ['exp1', 'exp2']
        dataloader: 数据加载器
        base_dir: 实验基础目录
        device: 计算设备
    """
    all_results = []
    
    for exp_name in exp_names:
        try:
            print(f"\n{'='*70}")
            print(f"开始评估实验: {exp_name}")
            print(f"{'='*70}")
            
            results_df = evaluate_vae_exp(exp_name, dataloader, base_dir, device)
            all_results.append(results_df)
            
        except Exception as e:
            print(f"✗ 评估实验 {exp_name} 时出错: {e}")
            continue
    
    if all_results:
        # 对比所有实验结果
        compare_experiments(all_results, exp_names, base_dir)
    
    return all_results

# 使用示例
if __name__ == '__main__':
    import torch
    from torch.utils.data import DataLoader
    from datasets.DMDataset import DMDataset
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据集
    dataset = DMDataset('./datasets/体质.csv')
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False)
    
    # 评估单个实验
    results = evaluate_vae_exp('exp3_kl_weight', dataloader, base_dir='runs', device=device)
    
    # 批量评估多个实验
    # all_results = batch_evaluate_experiments(['exp1', 'exp2', 'exp3'], dataloader, base_dir='runs', device=device)
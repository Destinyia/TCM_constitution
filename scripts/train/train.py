import os
import json
import torch
import torch.nn.functional as F
from datetime import datetime
from torch.utils.data import DataLoader
from models.vae import VAE
from datasets.DMDataset import DMDataset
import csv

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def train_vae(model, dataloader, num_epochs=200, lr=0.001, save_dir='runs/exp1'):
    """
    训练VAE模型
    
    Args:
        model: VAE模型
        dataloader: 数据加载器
        num_epochs: 训练轮数
        lr: 学习率
        save_dir: 保存目录
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'checkpoints'), exist_ok=True)
    
    # === 新增：创建配置文件 ===
    config = {
        'experiment_id': os.path.basename(save_dir),
        'timestamp': datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
        'input_dim': model.input_dim,
        'hidden_dims': model.hidden_dims,
        'latent_dim': model.latent_dim,
        'num_epochs': num_epochs,
        'batch_size': dataloader.batch_size,
        'learning_rate': lr,
        'dataset_size': len(dataloader.dataset),
    }
    
    config_path = os.path.join(save_dir, 'config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    
    print(f"配置文件已保存: {config_path}")
    
    # 初始化CSV文件记录loss
    loss_csv_path = os.path.join(save_dir, 'loss_log.csv')
    with open(loss_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'total_loss', 'recon_loss', 'kl_loss', 'learning_rate'])
    
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    # KL权重调度参数
    kl_warmup_epochs = 10      # KL权重预热阶段
    kl_max_weight = 0.01        # 最大KL权重
    kl_min_weight = 0.002      # 最小KL权重
    
    print(f"开始训练VAE, 设备: {device}")
    print(f"训练轮数: {num_epochs}, 批大小: {dataloader.batch_size}")
    print(f"保存目录: {save_dir}")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_losses = {'total': 0, 
                        'known_recon': 0, 
                        'unknown_pred': 0, 
                        'kl': 0, 
                        'consistency':0, 
                        'recon_ratio':0}
        # 动态KL权重
        if epoch < kl_warmup_epochs:
            # 预热阶段：从0线性增长到最小权重
            kl_weight = kl_min_weight * (epoch / kl_warmup_epochs)
        else:
            # 正式训练：从最小权重线性增长到最大权重
            progress = (epoch - kl_warmup_epochs) / (num_epochs - kl_warmup_epochs)
            kl_weight = kl_min_weight + (kl_max_weight - kl_min_weight) * progress
        
        for batch_idx, x in enumerate(dataloader):
            x = x.to(device)
            
            # 创建随机掩码
            mask = torch.bernoulli(torch.ones_like(x) * 0.7).to(device)
            
            # 前向传播
            x_recon, loss_dict, _ = model(x, mask)
            
            # 反向传播
            optimizer.zero_grad()
            loss_dict['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # 累积损失
            epoch_losses['total'] += loss_dict['total'].item()
            epoch_losses['known_recon'] += loss_dict['known_recon'].item()
            epoch_losses['unknown_pred'] += loss_dict['unknown_pred'].item()
            epoch_losses['kl'] += loss_dict['kl'].item()
            epoch_losses['consistency'] += loss_dict['consistency'].item()
            # recon_ratio可能已经是float
            if torch.is_tensor(loss_dict['recon_ratio']):
                epoch_losses['recon_ratio'] += loss_dict['recon_ratio'].item()
            else:
                epoch_losses['recon_ratio'] += loss_dict['recon_ratio']

        # 计算平均损失
        n_batches = len(dataloader)
        for key in epoch_losses:
            epoch_losses[key] /= n_batches

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(epoch_losses['total'])

        # 保存CSV
        with open(loss_csv_path, 'a', newline='') as f:
            row = [epoch + 1, current_lr] + [epoch_losses.get(k, 0) for k in ['total', 'known_recon', 'unknown_pred', 'kl', 'consistency', 'recon_ratio']]
            writer = csv.writer(f)
            writer.writerow(row)

        # 保存检查点
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(save_dir, 'checkpoints', f'epoch_{epoch+1:04d}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                **epoch_losses,
                'learning_rate': current_lr
            }, checkpoint_path)

        # 打印
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:03d}/{num_epochs} | LR: {current_lr:.6f}", end=" | ")
            for key, value in epoch_losses.items():
                print(f"{key}: {value:.6f}", end=" | ")
            print()
    
    # 保存最终模型
    final_path = os.path.join(save_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_path)
    
    print(f"训练完成! Loss记录已保存到: {loss_csv_path}")
    print(f"最终模型已保存到: {final_path}")
    
    return model

def evaluate_vae(model, dataloader, save_dir='runs/exp1'):
    """评估VAE模型"""
    model.eval()
    
    with torch.no_grad():
        # 取一个批次进行评估
        x = next(iter(dataloader)).to(device)
        
        # 创建严重缺失的掩码 (仅50%已知)
        mask = torch.bernoulli(torch.ones_like(x) * 0.5).to(device)
        
        # 预测缺失值
        x_complete = model.predict_missing(x, mask)
        
        # 计算重建误差
        recon_error = F.mse_loss(x_complete * mask, x * mask)
        
        # 保存评估结果
        eval_results = {
            'reconstruction_mse': recon_error.item(),
            'missing_rate': (1 - mask.mean()).item(),
            'batch_size': x.shape[0]
        }
        
        eval_path = os.path.join(save_dir, 'evaluation_results.txt')
        with open(eval_path, 'w') as f:
            f.write(f"重建MSE: {recon_error.item():.6f}\n")
            f.write(f"缺失比例: {(1 - mask.mean()).item():.1%}\n")
            f.write(f"批次大小: {x.shape[0]}\n")
        
        print(f"\n评估结果:")
        print(f"已知特征重建MSE: {recon_error.item():.6f}")
        print(f"缺失比例: {(1 - mask.mean()).item():.1%}")
        print(f"评估结果已保存到: {eval_path}")
    
    return recon_error.item()

if __name__ == '__main__':
    # 参数配置
    batch_size = 256
    num_epochs = 200
    learning_rate = 0.001
    save_dir = 'runs/exp1'  # 可以修改为'runs/exp2'等
    
    # 加载数据集
    dataset = DMDataset('./datasets/体质.csv')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    # 创建模型
    model = VAE(input_dim=68, hidden_dims=[64, 48, 32], latent_dim=16)
    print(f"数据集大小: {len(dataset)} 样本")
    print(f"批次大小: {batch_size}")
    
    # 训练模型
    model = train_vae(
        model=model,
        dataloader=dataloader,
        num_epochs=num_epochs,
        lr=learning_rate,
        save_dir=save_dir
    )
    
    # 评估模型
    evaluate_vae(model, dataloader, save_dir)
    
    print(f"所有训练记录保存在: {save_dir}")
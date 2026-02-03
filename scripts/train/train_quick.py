"""
快速训练脚本 - 20 epochs验证改进效果
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets.DMDataset import DMDataset
from models.vqvae import MaskedVQVAE

# 设置设备
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 训练参数
EPOCHS = 20  # 快速训练
BATCH_SIZE = 128
LEARNING_RATE = 1e-3

# 损失权重
ALPHA_RECON = 1.0
ALPHA_VQ = 1.0
ALPHA_SCORE = 0.5
ALPHA_CLS = 1.0  # 增大分类权重

# 评估维度
EVAL_N_KNOWN_LIST = [20, 40, 50, 60, 67]

print('='*70)
print('快速训练测试 (20 epochs)')
print('='*70)
print(f'设备: {DEVICE}')
print(f'分类损失权重: {ALPHA_CLS}')
print(f'评估维度: {EVAL_N_KNOWN_LIST}')
print()

# 加载数据
print('加载数据...')
dataset = DMDataset('./datasets/体质.xlsx')
mask_order_df = pd.read_csv('./datasets/mask_order.csv')

data_tensor = torch.FloatTensor(dataset.scaled_data)
mask_orders_tensor = torch.LongTensor(mask_order_df.values)

# 划分数据集
train_size = int(0.8 * len(data_tensor))
test_size = len(data_tensor) - train_size

train_dataset, test_dataset = random_split(
    TensorDataset(data_tensor, mask_orders_tensor),
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f'训练集: {train_size}, 测试集: {test_size}')

# 创建模型
print('创建模型...')
model = MaskedVQVAE(
    input_dim=68,
    hidden_dim=256,
    num_embeddings=512,
    embedding_dim=64,
    commitment_cost=0.25,
    dropout=0.1
).to(DEVICE)

optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                     '血瘀质', '特禀质', '气郁质', '平和质']

def create_mask(mask_order, n_known):
    return (mask_order < n_known).float()

def compute_labels(batch_data, dataset):
    """计算真实体质得分和标签"""
    batch_size = batch_data.size(0)
    true_scores = []
    true_labels = []
    
    x_np = batch_data.cpu().numpy()
    for i in range(batch_size):
        denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        
        # 归一化到0-1
        scores = [result['scores'][name] / 100.0 for name in constitution_names]
        true_scores.append(scores)
        
        # 标签
        label = constitution_names.index(result['dominant_constitution'])
        true_labels.append(label)
    
    return torch.FloatTensor(true_scores).to(batch_data.device), \
           torch.LongTensor(true_labels).to(batch_data.device)

# 训练
print('\n开始训练...')
best_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    # 训练阶段
    model.train()
    train_loss = 0
    
    for batch_data, batch_mask_orders in tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS}'):
        batch_data = batch_data.to(DEVICE)
        batch_mask_orders = batch_mask_orders.to(DEVICE)
        
        # 动态mask
        n_known = np.random.randint(10, 61)
        batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders]).to(DEVICE)
        
        # 计算标签
        true_scores, true_labels = compute_labels(batch_data, dataset)
        
        # 前向传播
        x_recon, pred_scores, pred_logits, vq_loss, _, _ = model(batch_data, batch_masks)
        
        # 计算损失
        recon_loss = nn.MSELoss()(x_recon, batch_data)
        pred_scores_norm = torch.sigmoid(pred_scores)
        score_loss = nn.MSELoss()(pred_scores_norm, true_scores)
        cls_loss = nn.CrossEntropyLoss()(pred_logits, true_labels)
        
        total_loss = ALPHA_RECON * recon_loss + ALPHA_VQ * vq_loss + \
                     ALPHA_SCORE * score_loss + ALPHA_CLS * cls_loss
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += total_loss.item()
    
    train_loss /= len(train_loader)
    scheduler.step()
    
    # 评估
    if epoch % 5 == 0:
        model.eval()
        results = {n: {'cls_acc': 0, 'n_samples': 0} for n in EVAL_N_KNOWN_LIST}
        
        with torch.no_grad():
            for batch_data, batch_mask_orders in test_loader:
                batch_data = batch_data.to(DEVICE)
                batch_mask_orders = batch_mask_orders.to(DEVICE)
                batch_size = batch_data.size(0)
                
                for n_k in EVAL_N_KNOWN_LIST:
                    batch_masks = torch.stack([create_mask(order, n_k) for order in batch_mask_orders]).to(DEVICE)
                    _, _, pred_logits, _, _, _ = model(batch_data, batch_masks)
                    
                    pred_labels = torch.argmax(pred_logits, dim=1).cpu().numpy()
                    
                    x_np = batch_data.cpu().numpy()
                    for i in range(batch_size):
                        denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
                        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
                        true_label = constitution_names.index(result['dominant_constitution'])
                        
                        if pred_labels[i] == true_label:
                            results[n_k]['cls_acc'] += 1
                        results[n_k]['n_samples'] += 1
        
        # 计算准确率
        print(f'\nEpoch {epoch} - Loss: {train_loss:.4f}')
        for n_k in EVAL_N_KNOWN_LIST:
            acc = results[n_k]['cls_acc'] / results[n_k]['n_samples']
            print(f'  已知{n_k}维: 准确率={acc*100:.2f}%')
            
            if n_k == 40 and acc > best_acc:
                best_acc = acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'test_cls_acc': acc,
                    'eval_results': results
                }, './runs/best_masked_vqvae_improved.pth')
                print(f'  ✅ 保存最佳模型 (准确率: {acc*100:.2f}%)')

print('\n训练完成!')
print(f'最佳准确率(40维): {best_acc*100:.2f}%')

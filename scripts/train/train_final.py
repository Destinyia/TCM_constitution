"""
完整改进版训练脚本
包含所有4项改进：
1. 训练100轮次
2. ReduceLROnPlateau学习率调度器
3. Focal Loss处理类别不平衡
4. 平方根调整类别权重
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
import pandas as pd
import numpy as np
from tqdm import tqdm
from models.vqvae import MaskedVQVAE
from datasets.DMDataset import DMDataset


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


def create_mask(mask_order, n_known):
    """创建评估用的mask"""
    return (mask_order < n_known).float()


def compute_true_labels(x_batch, dataset):
    """计算真实的主体质标签"""
    constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                         '血瘀质', '特禀质', '气郁质', '平和质']
    true_labels = []
    x_np = x_batch.cpu().numpy()
    
    for i in range(len(x_np)):
        denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        label = constitution_names.index(result['dominant_constitution'])
        true_labels.append(label)
    
    return torch.LongTensor(true_labels).to(x_batch.device)


# 超参数
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 128
EPOCHS = 100  # 改进1: 训练100轮
LEARNING_RATE = 1e-3
ALPHA_CLS = 2.0
USE_FOCAL_LOSS = True  # 改进3: 使用Focal Loss
FOCAL_GAMMA = 2.0

print("="*70)
print("完整改进版训练")
print("="*70)
print(f"设备: {DEVICE}")
print(f"训练轮数: {EPOCHS} (改进1: 增加轮次)")
print(f"分类损失权重: {ALPHA_CLS}")
print(f"使用Focal Loss: {USE_FOCAL_LOSS} (改进3)")
print(f"Focal Gamma: {FOCAL_GAMMA}")
print("="*70)

# 加载数据
print("\n加载数据...")
dataset = DMDataset('./datasets/体质.xlsx')
mask_order_df = pd.read_csv('./datasets/mask_order.csv')

data_tensor = torch.FloatTensor(dataset.scaled_data)
mask_orders_tensor = torch.LongTensor(mask_order_df.values)

train_size = int(0.8 * len(data_tensor))
test_size = len(data_tensor) - train_size

train_dataset, test_dataset = random_split(
    TensorDataset(data_tensor, mask_orders_tensor),
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"训练集: {train_size} 样本")
print(f"测试集: {test_size} 样本")

# 计算类别权重（改进4: 使用平方根平滑）
print("\n计算类别分布...")
constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                     '血瘀质', '特禀质', '气郁质', '平和质']

class_counts = {name: 0 for name in constitution_names}
for batch_data, _ in train_loader:
    labels = compute_true_labels(batch_data, dataset)
    for label in labels:
        class_counts[constitution_names[label]] += 1

total_samples = sum(class_counts.values())
class_weights = []
for name in constitution_names:
    count = class_counts[name]
    if count > 0:
        # 改进4: 使用平方根平滑
        weight = np.sqrt(total_samples / (len(constitution_names) * count))
    else:
        weight = 1.0
    class_weights.append(weight)

# 归一化权重
mean_weight = np.mean(class_weights)
class_weights = [w / mean_weight for w in class_weights]
class_weights_tensor = torch.FloatTensor(class_weights).to(DEVICE)

print("\n各体质样本分布和权重（平方根平滑）:")
for name, count in class_counts.items():
    weight = class_weights_tensor[constitution_names.index(name)].item()
    print(f"  {name}: {count:4d} 样本 (权重: {weight:.3f})")

# 创建模型
print("\n创建模型...")
model = MaskedVQVAE(
    input_dim=68,
    hidden_dim=256,
    num_embeddings=512,
    embedding_dim=64,
    commitment_cost=0.25,
    dropout=0.1
).to(DEVICE)

optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

# 改进2: 使用ReduceLROnPlateau调度器
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.5,
    patience=10,
    verbose=True,
    min_lr=1e-6
)

# 创建Focal Loss（改进3）
focal_loss_fn = FocalLoss(alpha=class_weights_tensor, gamma=FOCAL_GAMMA, reduction='mean')

# 训练和评估
print("\n开始训练...")
print("="*70)
best_acc = 0.0
best_epoch = 0

for epoch in range(1, EPOCHS + 1):
    # 训练
    model.train()
    train_loss = 0
    for batch_data, batch_mask_orders in tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS}'):
        batch_data = batch_data.to(DEVICE)
        batch_mask_orders = batch_mask_orders.to(DEVICE)
        
        n_known = np.random.randint(40, 61)
        batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders])
        
        x_recon, _, pred_logits, vq_loss, _, _ = model(batch_data, batch_masks)
        
        recon_loss = nn.MSELoss()(x_recon, batch_data)
        true_labels = compute_true_labels(batch_data, dataset)
        
        # 使用Focal Loss（改进3）
        if USE_FOCAL_LOSS:
            cls_loss = focal_loss_fn(pred_logits, true_labels)
        else:
            cls_loss = nn.CrossEntropyLoss(weight=class_weights_tensor)(pred_logits, true_labels)
        
        total_loss = recon_loss + vq_loss + ALPHA_CLS * cls_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        train_loss += total_loss.item()
    
    avg_train_loss = train_loss / len(train_loader)
    
    # 评估（每5个epoch）
    if epoch % 5 == 0:
        model.eval()
        
        with torch.no_grad():
            for n_known in [40, 60, 67]:
                correct = 0
                total = 0
                
                class_correct = {name: 0 for name in constitution_names}
                class_total = {name: 0 for name in constitution_names}
                
                for batch_data, batch_mask_orders in test_loader:
                    batch_data = batch_data.to(DEVICE)
                    batch_mask_orders = batch_mask_orders.to(DEVICE)
                    
                    batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders])
                    
                    _, _, pred_logits, _, _, _ = model(batch_data, batch_masks)
                    pred_labels = torch.argmax(pred_logits, dim=1)
                    true_labels = compute_true_labels(batch_data, dataset)
                    
                    correct += (pred_labels == true_labels).sum().item()
                    total += len(batch_data)
                    
                    for i in range(len(true_labels)):
                        true_const = constitution_names[true_labels[i]]
                        pred_const = constitution_names[pred_labels[i]]
                        
                        class_total[true_const] += 1
                        if true_const == pred_const:
                            class_correct[true_const] += 1
                
                acc = correct / total * 100
                
                if n_known == 40:
                    # 更新学习率调度器（改进2）
                    scheduler.step(acc)
                    
                    if acc > best_acc:
                        best_acc = acc
                        best_epoch = epoch
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'accuracy': acc,
                            'class_weights': class_weights_tensor,
                            'class_correct': class_correct,
                            'class_total': class_total,
                        }, './runs/best_final_model.pth')
                
                print(f"\nEpoch {epoch} - 已知{n_known}维: {acc:.2f}%")
                
                # 显示各体质准确率
                if n_known == 67:
                    print("  各体质准确率:")
                    for name in constitution_names:
                        if class_total[name] > 0:
                            class_acc = class_correct[name] / class_total[name] * 100
                            print(f"    {name}: {class_acc:.1f}% ({class_correct[name]}/{class_total[name]})")
        
        # 打印当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  当前学习率: {current_lr:.6f}")

print(f"\n训练完成！")
print(f"最佳准确率: {best_acc:.2f}% (Epoch {best_epoch})")
print("模型已保存到: ./runs/best_final_model.pth")

# 打印改进总结
print("\n" + "="*70)
print("改进总结")
print("="*70)
print("✅ 改进1: 训练100轮次（充分收敛）")
print("✅ 改进2: ReduceLROnPlateau调度器（自适应降低学习率）")
print("✅ 改进3: Focal Loss（关注难分类样本）")
print("✅ 改进4: 平方根类别权重（避免极端权重）")
print("="*70)

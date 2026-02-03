"""
评估 best_final_model.pth 模型性能
测试已知20、34、40、50、60、67维时的准确率
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, random_split, TensorDataset
import pandas as pd
from models.vqvae import MaskedVQVAE
from datasets.DMDataset import DMDataset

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

# 加载数据
print("="*70)
print("评估 best_final_model.pth")
print("="*70)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}\n")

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

test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

print(f"测试集: {test_size} 样本\n")

# 加载模型
print("加载模型...")
model = MaskedVQVAE(
    input_dim=68,
    hidden_dim=256,
    num_embeddings=512,
    embedding_dim=64,
    commitment_cost=0.25,
    dropout=0.1
).to(DEVICE)

checkpoint = torch.load('./runs/best_final_model.pth', map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"最佳模型来自 Epoch {checkpoint['epoch']}")
print(f"训练时40维准确率: {checkpoint['accuracy']:.2f}%\n")

# 评估不同维度
constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                     '血瘀质', '特禀质', '气郁质', '平和质']

eval_dims = [20, 34, 40, 50, 60, 67]

print("="*70)
print("详细评估结果")
print("="*70)

results_summary = []

with torch.no_grad():
    for n_known in eval_dims:
        print(f"\n【已知{n_known}维】")
        print("-"*70)
        
        correct = 0
        total = 0
        
        # 各体质准确率
        class_correct = {name: 0 for name in constitution_names}
        class_total = {name: 0 for name in constitution_names}
        
        # 混淆矩阵信息
        confusion_info = {name: {} for name in constitution_names}
        
        for batch_data, batch_mask_orders in test_loader:
            batch_data = batch_data.to(DEVICE)
            batch_mask_orders = batch_mask_orders.to(DEVICE)
            
            batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders])
            
            _, _, pred_logits, _, _, _ = model(batch_data, batch_masks)
            pred_labels = torch.argmax(pred_logits, dim=1)
            true_labels = compute_true_labels(batch_data, dataset)
            
            correct += (pred_labels == true_labels).sum().item()
            total += len(batch_data)
            
            # 统计各体质
            for i in range(len(true_labels)):
                true_const = constitution_names[true_labels[i]]
                pred_const = constitution_names[pred_labels[i]]
                
                class_total[true_const] += 1
                if true_const == pred_const:
                    class_correct[true_const] += 1
                else:
                    if pred_const not in confusion_info[true_const]:
                        confusion_info[true_const][pred_const] = 0
                    confusion_info[true_const][pred_const] += 1
        
        overall_acc = correct / total * 100
        
        print(f"整体准确率: {overall_acc:.2f}% ({correct}/{total})")
        print(f"\n各体质详细准确率:")
        
        for name in constitution_names:
            if class_total[name] > 0:
                class_acc = class_correct[name] / class_total[name] * 100
                print(f"  {name:6s}: {class_acc:5.1f}% ({class_correct[name]:3d}/{class_total[name]:3d})", end='')
                
                # 显示主要误判
                if confusion_info[name]:
                    top_errors = sorted(confusion_info[name].items(), 
                                      key=lambda x: x[1], reverse=True)[:2]
                    if top_errors:
                        error_str = ', '.join([f'{c}({n})' for c, n in top_errors])
                        print(f"  → 主要误判: {error_str}")
                else:
                    print()
        
        results_summary.append({
            'n_known': n_known,
            'accuracy': overall_acc,
            'correct': correct,
            'total': total,
            'class_acc': {name: class_correct[name] / class_total[name] * 100 
                         if class_total[name] > 0 else 0 
                         for name in constitution_names}
        })

# 生成对比表格
print("\n" + "="*70)
print("准确率对比汇总")
print("="*70)

print(f"\n{'维度':<6s} {'整体准确率':<12s} {'样本数':<8s}")
print("-"*70)
for result in results_summary:
    print(f"{result['n_known']:<6d} {result['accuracy']:>6.2f}%      {result['correct']:>4d}/{result['total']:<4d}")

# 各体质在不同维度下的准确率
print(f"\n各体质在不同维度的准确率:")
print(f"{'体质':<8s}", end='')
for dim in eval_dims:
    print(f"{dim:>8d}维", end='')
print()
print("-"*70)

for const in constitution_names:
    print(f"{const:<8s}", end='')
    for result in results_summary:
        acc = result['class_acc'][const]
        print(f"{acc:>9.1f}%", end='')
    print()

# 关键发现
print("\n" + "="*70)
print("关键发现")
print("="*70)

# 1. 检查67维是否最高
acc_67 = results_summary[-1]['accuracy']
acc_60 = results_summary[-2]['accuracy']
acc_40 = [r for r in results_summary if r['n_known'] == 40][0]['accuracy']

print(f"\n1. 信息利用效率:")
if acc_67 > acc_60 > acc_40:
    print(f"   ✅ 67维({acc_67:.2f}%) > 60维({acc_60:.2f}%) > 40维({acc_40:.2f}%)")
    print(f"   信息利用趋势正常！")
else:
    print(f"   ⚠️  67维({acc_67:.2f}%), 60维({acc_60:.2f}%), 40维({acc_40:.2f}%)")
    print(f"   趋势不完全符合预期")

# 2. 检查34维（信息熵覆盖80%）
acc_34 = [r for r in results_summary if r['n_known'] == 34][0]['accuracy']
print(f"\n2. 34维（信息熵覆盖80%）:")
print(f"   准确率: {acc_34:.2f}%")
print(f"   相比67维损失: {acc_67 - acc_34:.2f}%")

# 3. 检查类别平衡性
print(f"\n3. 类别平衡性（67维）:")
result_67 = results_summary[-1]
zero_acc_classes = [name for name, acc in result_67['class_acc'].items() if acc < 5.0]
if zero_acc_classes:
    print(f"   ⚠️  准确率<5%的体质: {', '.join(zero_acc_classes)}")
else:
    print(f"   ✅ 所有体质准确率≥5%")

min_acc = min(result_67['class_acc'].values())
max_acc = max(result_67['class_acc'].values())
print(f"   准确率范围: {min_acc:.1f}% ~ {max_acc:.1f}%")

# 4. 改进效果（与旧模型对比）
print(f"\n4. 改进效果:")
print(f"   旧模型（未改进）67维: 44.20%")
print(f"   新模型（完整改进）67维: {acc_67:.2f}%")
print(f"   提升幅度: {acc_67 - 44.20:.2f}%")

print("\n" + "="*70)

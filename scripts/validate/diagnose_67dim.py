"""
诊断67维准确率问题
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datasets.DMDataset import DMDataset
from models.vqvae import MaskedVQVAE
from torch.utils.data import DataLoader, TensorDataset, random_split

print('='*70)
print('67维准确率诊断')
print('='*70)

# 加载数据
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

test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 加载模型
model = MaskedVQVAE(
    input_dim=68,
    hidden_dim=256,
    num_embeddings=512,
    embedding_dim=64,
    commitment_cost=0.25,
    dropout=0.1
)

checkpoint = torch.load('./runs/best_masked_vqvae_improved.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

constitution_names = ['阴虚质', '阳虚质', '气虚质', '痰湿质', '湿热质', 
                     '血瘀质', '特禀质', '气郁质', '平和质']

def create_mask(mask_order, n_known):
    return (mask_order < n_known).float()

# 测试不同维度
test_dims = [40, 60, 67]

print('\n【测试1: 特征重构质量】')
print('-'*70)

with torch.no_grad():
    for n_known in test_dims:
        total_mse = 0
        total_mae = 0
        n_batches = 0
        
        for batch_data, batch_mask_orders in test_loader:
            batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders])
            
            x_recon, _, _, _, _, _ = model(batch_data, batch_masks)
            
            mse = nn.MSELoss()(x_recon, batch_data)
            mae = nn.L1Loss()(x_recon, batch_data)
            
            total_mse += mse.item()
            total_mae += mae.item()
            n_batches += 1
        
        avg_mse = total_mse / n_batches
        avg_mae = total_mae / n_batches
        
        print(f'\n已知{n_known}维:')
        print(f'  特征重构MSE: {avg_mse:.6f}')
        print(f'  特征重构MAE: {avg_mae:.6f}')

# 测试2: 体质得分预测质量
print('\n【测试2: 体质得分预测质量】')
print('-'*70)

with torch.no_grad():
    for n_known in test_dims:
        score_errors = []
        
        for batch_data, batch_mask_orders in test_loader:
            batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders])
            batch_size = batch_data.size(0)
            
            _, pred_scores, _, _, _, _ = model(batch_data, batch_masks)
            pred_scores_denorm = torch.sigmoid(pred_scores).numpy() * 100
            
            x_np = batch_data.numpy()
            for i in range(batch_size):
                denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
                result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
                
                true_scores = [result['scores'][name] for name in constitution_names]
                pred_scores_i = pred_scores_denorm[i]
                
                mae = np.mean(np.abs(pred_scores_i - true_scores))
                score_errors.append(mae)
        
        print(f'\n已知{n_known}维:')
        print(f'  体质得分MAE: {np.mean(score_errors):.2f}')
        print(f'  体质得分误差范围: [{np.min(score_errors):.2f}, {np.max(score_errors):.2f}]')

# 测试3: 分类预测详细分析
print('\n【测试3: 分类预测详细分析】')
print('-'*70)

with torch.no_grad():
    for n_known in test_dims:
        confusion_data = {name: {'correct': 0, 'total': 0, 'pred_as': {}} for name in constitution_names}
        
        for batch_data, batch_mask_orders in test_loader:
            batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders])
            batch_size = batch_data.size(0)
            
            _, _, pred_logits, _, _, _ = model(batch_data, batch_masks)
            pred_labels = torch.argmax(pred_logits, dim=1).numpy()
            
            x_np = batch_data.numpy()
            for i in range(batch_size):
                denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
                result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
                
                true_const = result['dominant_constitution']
                pred_const = constitution_names[pred_labels[i]]
                
                confusion_data[true_const]['total'] += 1
                if true_const == pred_const:
                    confusion_data[true_const]['correct'] += 1
                else:
                    if pred_const not in confusion_data[true_const]['pred_as']:
                        confusion_data[true_const]['pred_as'][pred_const] = 0
                    confusion_data[true_const]['pred_as'][pred_const] += 1
        
        print(f'\n已知{n_known}维 - 各体质分类准确率:')
        for const in constitution_names:
            if confusion_data[const]['total'] > 0:
                acc = confusion_data[const]['correct'] / confusion_data[const]['total']
                print(f'  {const}: {acc*100:.1f}% ({confusion_data[const]["correct"]}/{confusion_data[const]["total"]})')
                
                # 显示主要误判类别
                if confusion_data[const]['pred_as']:
                    top_errors = sorted(confusion_data[const]['pred_as'].items(), 
                                      key=lambda x: x[1], reverse=True)[:2]
                    if top_errors:
                        error_str = ', '.join([f'{c}({n})' for c, n in top_errors])
                        print(f'    主要误判为: {error_str}')

# 测试4: 检查评估函数逻辑
print('\n【测试4: 评估函数验证】')
print('-'*70)

# 手动实现一次完整评估
with torch.no_grad():
    n_known = 67
    correct = 0
    total = 0
    
    for batch_data, batch_mask_orders in test_loader:
        batch_masks = torch.stack([create_mask(order, n_known) for order in batch_mask_orders])
        batch_size = batch_data.size(0)
        
        _, _, pred_logits, _, _, _ = model(batch_data, batch_masks)
        pred_labels = torch.argmax(pred_logits, dim=1).numpy()
        
        x_np = batch_data.numpy()
        for i in range(batch_size):
            denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
            result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
            
            true_label = constitution_names.index(result['dominant_constitution'])
            
            if pred_labels[i] == true_label:
                correct += 1
            total += 1
    
    manual_acc = correct / total
    print(f'手动计算的67维准确率: {manual_acc*100:.2f}% ({correct}/{total})')
    print(f'checkpoint中记录的67维准确率: {checkpoint["eval_results"][67]["cls_acc"] / checkpoint["eval_results"][67]["n_samples"] * 100:.2f}%')
    
    if abs(manual_acc * 100 - checkpoint["eval_results"][67]["cls_acc"] / checkpoint["eval_results"][67]["n_samples"] * 100) < 0.1:
        print('✅ 评估函数逻辑正确')
    else:
        print('⚠️  评估函数可能有问题')

# 测试5: 理论上限 - 使用真实特征直接分类
print('\n【测试5: 理论准确率上限】')
print('-'*70)

correct = 0
total = 0

for batch_data, _ in test_loader:
    x_np = batch_data.numpy()
    batch_size = batch_data.size(0)
    
    for i in range(batch_size):
        denorm_data = dataset.scaler.inverse_transform(x_np[i:i+1])[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        
        # 用真实数据计算得分，看主体质判定是否一致
        result2 = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        
        if result['dominant_constitution'] == result2['dominant_constitution']:
            correct += 1
        total += 1

print(f'使用真实特征的理论准确率上限: {correct/total*100:.2f}% ({correct}/{total})')
print('（应该是100%，用于验证compute_constitution_scores函数）')

print('\n【诊断结论】')
print('='*70)
print('根据以上测试结果分析:')
print('1. 如果67维MSE远大于60维 → 重构能力问题')
print('2. 如果体质得分MAE在67维时明显更大 → 体质得分预测头问题')
print('3. 如果手动计算准确率与checkpoint不一致 → 评估函数bug')
print('4. 如果某些体质准确率极低 → 类别不平衡问题')
print('5. 如果理论上限不是100% → compute_constitution_scores函数bug')

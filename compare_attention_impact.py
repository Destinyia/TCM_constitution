"""
对比注意力前后的性能差异脚本
用于快速判断注意力机制是否带来改善
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_model_results(ckpt_path):
    """从checkpoint加载模型和结果"""
    try:
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        eval_results = checkpoint.get('eval_results', {})
        config = checkpoint.get('config', {})
        epoch = checkpoint.get('epoch', -1)
        return {
            'eval_results': eval_results,
            'config': config,
            'epoch': epoch,
            'model_path': ckpt_path
        }
    except Exception as e:
        print(f"❌ 加载失败 {ckpt_path}: {e}")
        return None


def extract_metrics(eval_results, n_known_list=[20, 34, 45, 60, 67]):
    """提取评估指标"""
    metrics = {}
    for n_k in n_known_list:
        if n_k in eval_results:
            metrics[n_k] = {
                'mse': eval_results[n_k].get('mse', 0),
                'mae': eval_results[n_k].get('mae', 0),
                'mse_unknown': eval_results[n_k].get('mse_unknown', 0),
                'mae_unknown': eval_results[n_k].get('mae_unknown', 0),
                'cls_acc': eval_results[n_k].get('cls_acc', 0),
            }
    return metrics


def format_metrics(metrics):
    """格式化指标为表格"""
    rows = []
    for n_k in sorted(metrics.keys()):
        m = metrics[n_k]
        rows.append({
            '维度': f"{n_k}维",
            'MSE(全)': f"{m['mse']:.4f}",
            'MSE(未知)': f"{m['mse_unknown']:.4f}",
            'MAE(未知)': f"{m['mae_unknown']:.4f}",
            '准确率': f"{m['cls_acc']*100:.2f}%",
        })
    return pd.DataFrame(rows)


def compare_models(baseline_results, attention_results):
    """对比两个模型的性能"""
    print("\n" + "="*80)
    print("MLP版本注意力机制 性能对比")
    print("="*80)
    
    baseline_metrics = extract_metrics(baseline_results['eval_results'])
    attention_metrics = extract_metrics(attention_results['eval_results'])
    
    if not baseline_metrics or not attention_metrics:
        print("❌ 无法获取有效的评估指标")
        return False
    
    # 打印baseline结果
    print("\n【Baseline（无注意力）】")
    print(f"模型路径: {baseline_results['model_path']}")
    print(f"最佳Epoch: {baseline_results['epoch']}")
    baseline_df = format_metrics(baseline_metrics)
    print(baseline_df.to_string(index=False))
    
    # 打印注意力结果
    print("\n【+注意力版本】")
    print(f"模型路径: {attention_results['model_path']}")
    print(f"最佳Epoch: {attention_results['epoch']}")
    attention_df = format_metrics(attention_metrics)
    print(attention_df.to_string(index=False))
    
    # 对比分析
    print("\n【性能对比】")
    print("-" * 80)
    
    improvements = {}
    for n_k in sorted(baseline_metrics.keys()):
        if n_k not in attention_metrics:
            continue
        
        baseline_acc = baseline_metrics[n_k]['cls_acc']
        attention_acc = attention_metrics[n_k]['cls_acc']
        acc_improvement = (attention_acc - baseline_acc) * 100
        
        baseline_mse = baseline_metrics[n_k]['mse_unknown']
        attention_mse = attention_metrics[n_k]['mse_unknown']
        mse_improvement = (baseline_mse - attention_mse) / (baseline_mse + 1e-8) * 100
        
        improvements[n_k] = {
            'acc_improvement': acc_improvement,
            'mse_improvement': mse_improvement,
            'baseline_acc': baseline_acc,
            'attention_acc': attention_acc,
        }
        
        acc_arrow = "↑" if acc_improvement > 0.1 else "↓" if acc_improvement < -0.1 else "→"
        mse_arrow = "↑" if mse_improvement > 1 else "↓" if mse_improvement < -1 else "→"
        
        print(f"{n_k}维:")
        print(f"  准确率: {baseline_acc*100:.2f}% → {attention_acc*100:.2f}% ({acc_arrow} {acc_improvement:+.2f}%)")
        print(f"  MSE(未知): 改善 {mse_arrow} {mse_improvement:+.1f}%")
    
    # 综合评判
    print("\n【诊断与建议】")
    print("-" * 80)
    
    avg_acc_improvement = np.mean([imp['acc_improvement'] for imp in improvements.values()])
    avg_mse_improvement = np.mean([imp['mse_improvement'] for imp in improvements.values()])
    
    print(f"平均准确率改善: {avg_acc_improvement:+.2f}%")
    print(f"平均MSE改善: {avg_mse_improvement:+.1f}%")
    
    if avg_acc_improvement > 0.5:
        print("\n✓✓✓ 注意力机制带来显著改善！")
        print("  建议使用MLP+注意力版本")
        verdict = "✓ 推荐"
    elif avg_acc_improvement > 0:
        print("\n✓ 注意力机制带来轻微改善")
        print("  可继续使用或尝试参数调优")
        verdict = "△ 可选"
    else:
        print("\n⚠️  注意力机制性能无改善")
        print("  建议检查mask_order质量或调整attention_hidden")
        verdict = "✗ 需优化"
    
    # 核心维度分析
    print("\n【关键维度分析】")
    print("-" * 80)
    if 34 in improvements:
        imp_34 = improvements[34]['acc_improvement']
        print(f"34维（关键维度）: {imp_34:+.2f}%")
        if imp_34 > 0.5:
            print("  ✓ 注意力在关键维度上有改善，符合预期")
        elif imp_34 > 0:
            print("  ✓ 注意力在关键维度上有轻微改善")
        else:
            print("  ⚠️  关键维度未改善，需要优化")
    
    if 67 in improvements:
        imp_67 = improvements[67]['acc_improvement']
        print(f"67维（全维度）: {imp_67:+.2f}%")
        if imp_67 > 1:
            print("  ✓ 全维度性能显著提升")
        elif imp_67 > 0:
            print("  ✓ 全维度性能有改善")
        else:
            print("  ⚠️  全维度性能未改善")
    
    print("\n" + "="*80)
    print(f"最终评判: {verdict}")
    print("="*80 + "\n")
    
    return avg_acc_improvement > 0


def visualize_comparison(baseline_results, attention_results, save_dir='./runs/attention_comparison'):
    """绘制对比图表"""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    baseline_metrics = extract_metrics(baseline_results['eval_results'])
    attention_metrics = extract_metrics(attention_results['eval_results'])
    
    n_known_list = sorted(baseline_metrics.keys())
    baseline_accs = [baseline_metrics[n]['cls_acc']*100 for n in n_known_list]
    attention_accs = [attention_metrics[n]['cls_acc']*100 for n in n_known_list]
    
    baseline_mses = [baseline_metrics[n]['mse_unknown'] for n in n_known_list]
    attention_mses = [attention_metrics[n]['mse_unknown'] for n in n_known_list]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 准确率对比
    ax = axes[0, 0]
    x = np.arange(len(n_known_list))
    width = 0.35
    ax.bar(x - width/2, baseline_accs, width, label='Baseline', alpha=0.8, color='skyblue')
    ax.bar(x + width/2, attention_accs, width, label='+注意力', alpha=0.8, color='coral')
    ax.set_xlabel('已知维度数')
    ax.set_ylabel('准确率 (%)')
    ax.set_title('主体质分类准确率对比')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{n}维' for n in n_known_list])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 准确率改善
    ax = axes[0, 1]
    improvements = np.array(attention_accs) - np.array(baseline_accs)
    colors = ['green' if imp > 0 else 'red' for imp in improvements]
    bars = ax.bar(range(len(n_known_list)), improvements, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('已知维度数')
    ax.set_ylabel('准确率改善 (%)')
    ax.set_title('注意力的准确率改善')
    ax.set_xticks(range(len(n_known_list)))
    ax.set_xticklabels([f'{n}维' for n in n_known_list])
    ax.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上标注
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{imp:+.2f}%', ha='center', va='bottom' if imp > 0 else 'top', fontsize=9)
    
    # MSE(未知维)对比
    ax = axes[1, 0]
    ax.plot(range(len(n_known_list)), baseline_mses, 'o-', linewidth=2, markersize=8, 
            label='Baseline', color='blue')
    ax.plot(range(len(n_known_list)), attention_mses, 's-', linewidth=2, markersize=8, 
            label='+注意力', color='red')
    ax.set_xlabel('已知维度数')
    ax.set_ylabel('MSE(未知维)')
    ax.set_title('未知维重构MSE对比')
    ax.set_xticks(range(len(n_known_list)))
    ax.set_xticklabels([f'{n}维' for n in n_known_list])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 综合评分
    ax = axes[1, 1]
    ax.axis('off')
    
    avg_acc_baseline = np.mean(baseline_accs)
    avg_acc_attention = np.mean(attention_accs)
    avg_mse_baseline = np.mean(baseline_mses)
    avg_mse_attention = np.mean(attention_mses)
    
    summary = f"""
    性能综合评分
    {'='*40}
    
    准确率（分类）:
      Baseline:      {avg_acc_baseline:.2f}%
      +注意力:       {avg_acc_attention:.2f}%
      改善:          {avg_acc_attention - avg_acc_baseline:+.2f}%
    
    MSE(未知维):
      Baseline:      {avg_mse_baseline:.4f}
      +注意力:       {avg_mse_attention:.4f}
      改善:          {(avg_mse_baseline - avg_mse_attention) / (avg_mse_baseline + 1e-8) * 100:+.1f}%
    
    {'='*40}
    
    建议:
    {('✓ 注意力有效，建议使用' if avg_acc_attention > avg_acc_baseline else '⚠️  需要进一步优化')}
    """
    
    ax.text(0.1, 0.9, summary, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/attention_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ 对比图已保存: {save_dir}/attention_comparison.png")


def main():
    parser = argparse.ArgumentParser(description='对比MLP和MLP+注意力的性能')
    parser.add_argument('--baseline', type=str, required=True,
                        help='Baseline模型的checkpoint路径（无注意力）')
    parser.add_argument('--attention', type=str, required=True,
                        help='注意力模型的checkpoint路径（+注意力）')
    parser.add_argument('--save_dir', type=str, default='./runs/attention_comparison',
                        help='结果保存目录')
    args = parser.parse_args()
    
    print(f"\n加载Baseline模型: {args.baseline}")
    baseline_results = load_model_results(args.baseline)
    
    print(f"加载注意力模型: {args.attention}")
    attention_results = load_model_results(args.attention)
    
    if not baseline_results or not attention_results:
        print("❌ 加载模型失败")
        return False
    
    # 性能对比
    success = compare_models(baseline_results, attention_results)
    
    # 可视化
    print("\n生成对比图表...")
    visualize_comparison(baseline_results, attention_results, args.save_dir)
    
    print(f"✓ 分析完成，结果保存在: {args.save_dir}")
    
    return success


if __name__ == '__main__':
    main()

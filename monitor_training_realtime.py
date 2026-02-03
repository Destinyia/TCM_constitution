#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实时训练监控脚本
用于实时查看训练进度、性能指标、学习率变化等
"""

import os
import re
import sys
import time
from pathlib import Path
from collections import deque


class TrainingMonitor:
    """训练监控器"""
    
    def __init__(self, log_file='training.log', check_interval=5):
        self.log_file = Path(log_file)
        self.check_interval = check_interval
        self.last_position = 0
        self.epochs_data = {}
        
    def read_new_logs(self):
        """读取新的日志内容"""
        if not self.log_file.exists():
            return ""
        
        with open(self.log_file, 'r', encoding='utf-8', errors='ignore') as f:
            f.seek(self.last_position)
            new_content = f.read()
            self.last_position = f.tell()
        
        return new_content
    
    def parse_epoch_result(self, text):
        """解析epoch的结果"""
        # 匹配 Epoch X/100
        epoch_match = re.search(r'Epoch (\d+)/100', text)
        if not epoch_match:
            return None
        
        epoch = int(epoch_match.group(1))
        
        # 匹配损失值
        loss_match = re.search(r'总损失: ([\d.]+)', text)
        recon_match = re.search(r'重构: ([\d.]+)', text)
        vq_match = re.search(r'VQ: ([\d.]+)', text)
        cls_match = re.search(r'分类: ([\d.]+)', text)
        
        # 匹配准确率
        accs = re.findall(r'已知(\d+)维.*?准确率: ([\d.]+)%', text)
        
        result = {
            'epoch': epoch,
            'total_loss': float(loss_match.group(1)) if loss_match else None,
            'recon_loss': float(recon_match.group(1)) if recon_match else None,
            'vq_loss': float(vq_match.group(1)) if vq_match else None,
            'cls_loss': float(cls_match.group(1)) if cls_match else None,
            'accuracies': {int(n): float(acc) for n, acc in accs},
            'learning_rate': self.extract_lr(text),
        }
        
        return result
    
    def extract_lr(self, text):
        """提取学习率"""
        lr_match = re.search(r'当前学习率: ([\d.e-]+)', text)
        return float(lr_match.group(1)) if lr_match else None
    
    def monitor(self, duration=None):
        """持续监控训练
        
        Args:
            duration: 监控持续时间（秒）。None表示持续监控。
        """
        print("\n" + "="*80)
        print("🚀 VQ-VAE 训练实时监控")
        print("="*80)
        print(f"日志文件: {self.log_file}")
        print(f"检查间隔: {self.check_interval}秒")
        print("按 Ctrl+C 退出监控\n")
        
        start_time = time.time()
        
        try:
            while True:
                # 检查时间
                if duration and (time.time() - start_time) > duration:
                    print("\n⏰ 监控时间已到")
                    break
                
                # 读取新日志
                new_content = self.read_new_logs()
                
                if new_content:
                    # 解析结果
                    epoch_results = []
                    for line in new_content.split('\n'):
                        if 'Epoch' in line or '维' in line or '损失' in line:
                            epoch_results.append(line)
                    
                    # 打印新内容
                    if epoch_results:
                        print(f"\n📊 新日志 ({time.strftime('%H:%M:%S')}):")
                        for line in epoch_results[-10:]:  # 最后10行
                            if line.strip():
                                print(f"  {line}")
                
                # 分析训练状态
                if self.log_file.exists():
                    self.analyze_training()
                
                time.sleep(self.check_interval)
        
        except KeyboardInterrupt:
            print("\n\n⛔ 监控已停止")
        except Exception as e:
            print(f"\n❌ 监控出错: {e}")
    
    def analyze_training(self):
        """分析训练状态"""
        try:
            with open(self.log_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # 提取最后的epoch信息
            epochs = re.findall(r'Epoch (\d+)/100', content)
            if not epochs:
                return
            
            current_epoch = int(epochs[-1])
            
            # 提取最后的性能指标
            accs = re.findall(r'已知(\d+)维.*?准确率: ([\d.]+)%', content)
            if accs:
                last_acc = accs[-1]
                n_known, acc_val = last_acc
                print(f"\n📈 当前进度: Epoch {current_epoch}/100 ({current_epoch}%)")
                print(f"  最后结果: {n_known}维准确率 = {acc_val}%")
            
            # 提取损失信息
            losses = re.findall(r'总损失: ([\d.]+)', content)
            if losses:
                latest_loss = float(losses[-1])
                print(f"  最新损失: {latest_loss:.4f}")
                if len(losses) > 1:
                    previous_loss = float(losses[-2])
                    change = ((previous_loss - latest_loss) / previous_loss * 100) if previous_loss > 0 else 0
                    trend = "↓" if latest_loss < previous_loss else "↑" if latest_loss > previous_loss else "→"
                    print(f"  损失变化: {trend} {change:+.1f}%")
        
        except Exception as e:
            pass  # 忽略分析错误
    
    def generate_report(self):
        """生成训练报告"""
        if not self.log_file.exists():
            print("❌ 日志文件不存在")
            return
        
        print("\n" + "="*80)
        print("📋 训练报告")
        print("="*80)
        
        with open(self.log_file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # 统计信息
        epochs = re.findall(r'Epoch (\d+)/100', content)
        if epochs:
            print(f"\n✓ 总Epoch数: {len(set(epochs))}")
            print(f"✓ 最新Epoch: {max([int(e) for e in epochs])}/100")
        
        # 准确率趋势
        print("\n✓ 准确率历史:")
        accs_34 = re.findall(r'已知34维.*?准确率: ([\d.]+)%', content)
        accs_67 = re.findall(r'已知67维.*?准确率: ([\d.]+)%', content)
        
        if accs_34:
            print(f"  34维: {accs_34[0]}% (首次) → {accs_34[-1]}% (最新)")
            if len(accs_34) > 1:
                improvement = float(accs_34[-1]) - float(accs_34[0])
                print(f"       改善: {improvement:+.2f}%")
        
        if accs_67:
            print(f"  67维: {accs_67[0]}% (首次) → {accs_67[-1]}% (最新)")
            if len(accs_67) > 1:
                improvement = float(accs_67[-1]) - float(accs_67[0])
                print(f"       改善: {improvement:+.2f}%")
        
        # 损失趋势
        print("\n✓ 损失历史:")
        losses = re.findall(r'总损失: ([\d.]+)', content)
        if losses:
            print(f"  初始: {losses[0]} → 最新: {losses[-1]}")
            improvement = float(losses[0]) - float(losses[-1])
            print(f"  下降: {improvement:.4f} ({improvement/float(losses[0])*100:.1f}%)")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='VQ-VAE训练监控工具')
    parser.add_argument('--log', type=str, default='training.log', help='日志文件路径')
    parser.add_argument('--interval', type=int, default=5, help='检查间隔（秒）')
    parser.add_argument('--duration', type=int, default=None, help='监控持续时间（秒）')
    parser.add_argument('--report', action='store_true', help='生成报告而不是持续监控')
    
    args = parser.parse_args()
    
    monitor = TrainingMonitor(args.log, args.interval)
    
    if args.report:
        monitor.generate_report()
    else:
        monitor.monitor(args.duration)


if __name__ == '__main__':
    main()

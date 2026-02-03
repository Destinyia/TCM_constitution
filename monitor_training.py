#!/usr/bin/env python
"""
训练完成后的自动化评估流程
监控ResBlock训练进度，完成后自动运行对比评估
"""

import os
import time
import subprocess
import torch
from pathlib import Path

def check_training_complete():
    """检查ResBlock模型是否训练完成"""
    model_path = './runs/vqvae_resblock_opt/best_masked_vqvae.pth'
    return os.path.exists(model_path)

def wait_for_training(check_interval=60):
    """等待训练完成"""
    print("🔄 监控ResBlock训练进度...")
    print(f"检查间隔: {check_interval}秒")
    print("=" * 60)
    
    while True:
        if check_training_complete():
            print("\n✅ ResBlock训练完成！")
            return True
        else:
            current_time = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{current_time}] 训练进行中... 请稍候")
            time.sleep(check_interval)

def run_comparison():
    """运行对比评估"""
    print("\n" + "=" * 60)
    print("开始运行对比评估...")
    print("=" * 60)
    
    try:
        result = subprocess.run(
            ['python', 'compare_three_versions.py'],
            capture_output=False,
            timeout=1800  # 30分钟超时
        )
        
        if result.returncode == 0:
            print("\n✅ 对比评估完成！")
            print("输出文件:")
            print("  - ./runs/vqvae_comparison_results.json")
            print("  - ./runs/vqvae_model_comparison.png")
        else:
            print(f"\n❌ 对比评估失败 (退出码: {result.returncode})")
    
    except subprocess.TimeoutExpired:
        print("\n❌ 对比评估超时")
    except Exception as e:
        print(f"\n❌ 对比评估出错: {e}")

def main():
    print("""
╔════════════════════════════════════════════════════════════╗
║     VQ-VAE ResBlock 优化版 - 训练监控与自动评估           ║
╚════════════════════════════════════════════════════════════╝
    """)
    
    # 等待训练完成
    if wait_for_training(check_interval=300):  # 每5分钟检查一次
        # 运行对比评估
        time.sleep(5)  # 等待文件系统同步
        run_comparison()
    
    print("\n" + "=" * 60)
    print("所有流程完成！")
    print("=" * 60)

if __name__ == '__main__':
    main()

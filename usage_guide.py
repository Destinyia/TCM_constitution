"""
使用指南：如何使用真实数据进行数据扩充
"""

import pandas as pd
import numpy as np
from data_augmentation import DataAugmentation


def load_your_data():
    """
    加载您的真实数据
    请根据您的实际数据格式修改此函数
    """
    
    # 方式1: 从CSV文件加载
    small_data = pd.read_csv('your_small_dataset.csv')  # 7000样本, 68维
    large_data = pd.read_csv('your_large_dataset.csv')  # 90000样本, 60维
    
    # 方式2: 从Excel加载
    # small_data = pd.read_excel('your_small_dataset.xlsx')
    # large_data = pd.read_excel('your_large_dataset.xlsx')
    
    # 方式3: 从数据库加载
    # import sqlite3
    # conn = sqlite3.connect('your_database.db')
    # small_data = pd.read_sql('SELECT * FROM small_table', conn)
    # large_data = pd.read_sql('SELECT * FROM large_table', conn)
    
    return small_data, large_data


def identify_features(small_data, large_data):
    """
    识别共同特征和缺失特征
    """
    
    # 获取两个数据集的列名
    small_cols = set(small_data.columns)
    large_cols = set(large_data.columns)
    
    # 共同特征（应该是60个）
    common_features = list(small_cols & large_cols)
    
    # 小数据集独有的特征（应该是8个 + 性别）
    unique_to_small = list(small_cols - large_cols)
    
    print(f"共同特征数量: {len(common_features)}")
    print(f"小数据集独有特征: {unique_to_small}")
    
    # 假设性别列名为 'gender' 或 '性别'
    gender_col = None
    for col in unique_to_small:
        if col.lower() in ['gender', '性别', 'sex']:
            gender_col = col
            break
    
    if gender_col is None:
        print("警告: 未找到性别列，请手动指定")
        gender_col = unique_to_small[0]  # 默认使用第一个
    
    # 其他缺失特征
    missing_features = [col for col in unique_to_small if col != gender_col]
    
    return common_features, gender_col, missing_features


def example_usage_method1():
    """
    示例1: 使用方法1（预测缺失特征）
    推荐指数: ⭐⭐⭐⭐⭐
    优点: 准确性高，基于机器学习模型预测
    适用场景: 特征之间有较强相关性
    """
    
    print("\n" + "="*70)
    print("示例1: 方法1 - 预测缺失特征")
    print("="*70)
    
    # 加载数据
    small_data, large_data = load_your_data()
    
    # 识别特征
    common_features, gender_col, missing_features = identify_features(
        small_data, large_data
    )
    
    # 初始化扩充器
    augmenter = DataAugmentation(
        small_data=small_data,
        large_data=large_data,
        common_features=common_features,
        gender_col=gender_col,
        missing_features=missing_features
    )
    
    # 特征对齐
    augmenter.align_features()
    
    # 执行方法1
    augmented_large = augmenter.method1_predict_missing_features()
    
    # 合并数据集
    final_dataset = augmenter.combine_datasets(augmented_large, method='concat')
    
    # 保存结果
    final_dataset.to_csv('final_augmented_dataset_method1.csv', index=False)
    
    print(f"\n✓ 完成！最终数据集大小: {final_dataset.shape}")
    print(f"  原始小数据集: 7000样本")
    print(f"  扩充后: {len(final_dataset)}样本")
    
    return final_dataset


def example_usage_method3():
    """
    示例2: 使用方法3（KNN插值）
    推荐指数: ⭐⭐⭐⭐
    优点: 保留局部特征分布，不需要训练模型
    适用场景: 数据分布复杂，局部相似性强
    """
    
    print("\n" + "="*70)
    print("示例2: 方法3 - KNN插值")
    print("="*70)
    
    # 加载数据
    small_data, large_data = load_your_data()
    
    # 识别特征
    common_features, gender_col, missing_features = identify_features(
        small_data, large_data
    )
    
    # 初始化扩充器
    augmenter = DataAugmentation(
        small_data=small_data,
        large_data=large_data,
        common_features=common_features,
        gender_col=gender_col,
        missing_features=missing_features
    )
    
    # 特征对齐
    augmenter.align_features()
    
    # 执行方法3，可以调整k值
    augmented_large = augmenter.method3_knn_imputation(k=5)
    
    # 合并数据集
    final_dataset = augmenter.combine_datasets(augmented_large, method='concat')
    
    # 保存结果
    final_dataset.to_csv('final_augmented_dataset_method3.csv', index=False)
    
    print(f"\n✓ 完成！最终数据集大小: {final_dataset.shape}")
    
    return final_dataset


def example_usage_ensemble():
    """
    示例3: 集成多种方法
    推荐指数: ⭐⭐⭐⭐⭐
    优点: 结合多种方法的优势，提高鲁棒性
    适用场景: 对数据质量要求高的场景
    """
    
    print("\n" + "="*70)
    print("示例3: 集成方法")
    print("="*70)
    
    # 加载数据
    small_data, large_data = load_your_data()
    
    # 识别特征
    common_features, gender_col, missing_features = identify_features(
        small_data, large_data
    )
    
    # 初始化扩充器
    augmenter = DataAugmentation(
        small_data=small_data,
        large_data=large_data,
        common_features=common_features,
        gender_col=gender_col,
        missing_features=missing_features
    )
    
    # 特征对齐
    augmenter.align_features()
    
    # 方法1: 预测一部分
    print("\n使用方法1处理前50%的大数据集...")
    n_half = len(large_data) // 2
    large_data_1 = large_data.iloc[:n_half].copy()
    large_data_2 = large_data.iloc[n_half:].copy()
    
    augmenter.large_data = large_data_1
    augmented_1 = augmenter.method1_predict_missing_features()
    
    # 方法3: KNN处理另一部分
    print("\n使用方法3处理后50%的大数据集...")
    augmenter.large_data = large_data_2
    augmented_2 = augmenter.method3_knn_imputation(k=5)
    
    # 合并所有数据
    final_dataset = pd.concat([
        small_data,
        augmented_1,
        augmented_2
    ], ignore_index=True)
    
    # 打乱数据
    final_dataset = final_dataset.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 保存结果
    final_dataset.to_csv('final_augmented_dataset_ensemble.csv', index=False)
    
    print(f"\n✓ 完成！最终数据集大小: {final_dataset.shape}")
    
    return final_dataset


def validate_augmented_data(original_small, augmented_full):
    """
    验证扩充后的数据质量
    """
    
    print("\n" + "="*70)
    print("数据质量验证")
    print("="*70)
    
    # 1. 检查缺失值
    print("\n1. 缺失值检查:")
    missing_count = augmented_full.isnull().sum()
    if missing_count.sum() == 0:
        print("  ✓ 无缺失值")
    else:
        print(f"  ✗ 发现缺失值:\n{missing_count[missing_count > 0]}")
    
    # 2. 检查数据分布
    print("\n2. 数据分布对比:")
    for col in original_small.columns:
        if col in augmented_full.columns:
            orig_mean = original_small[col].mean()
            aug_mean = augmented_full[col].mean()
            diff_pct = abs(orig_mean - aug_mean) / (abs(orig_mean) + 1e-6) * 100
            
            if diff_pct > 50:  # 差异超过50%
                print(f"  ⚠ {col}: 均值差异较大 ({diff_pct:.1f}%)")
    
    # 3. 性别分布
    print("\n3. 性别分布:")
    gender_cols = [col for col in augmented_full.columns 
                   if col.lower() in ['gender', '性别', 'sex']]
    
    if gender_cols:
        gender_col = gender_cols[0]
        print(f"  原始数据集:")
        print(f"    {original_small[gender_col].value_counts()}")
        print(f"  扩充后数据集:")
        print(f"    {augmented_full[gender_col].value_counts()}")
    
    # 4. 数据范围检查
    print("\n4. 数据范围检查:")
    for col in original_small.columns:
        if col in augmented_full.columns and pd.api.types.is_numeric_dtype(augmented_full[col]):
            orig_min, orig_max = original_small[col].min(), original_small[col].max()
            aug_min, aug_max = augmented_full[col].min(), augmented_full[col].max()
            
            if aug_min < orig_min * 1.5 or aug_max > orig_max * 1.5:
                print(f"  ⚠ {col}: 范围超出原始数据")
    
    print("\n" + "="*70)


def quick_start():
    """
    快速开始：最简单的使用方式
    """
    
    print("\n" + "="*70)
    print("快速开始")
    print("="*70)
    
    # 1. 加载数据
    print("\n步骤1: 加载数据")
    small_data, large_data = load_your_data()
    
    # 2. 自动识别特征
    print("\n步骤2: 识别特征")
    common_features, gender_col, missing_features = identify_features(
        small_data, large_data
    )
    
    # 3. 创建扩充器
    print("\n步骤3: 初始化扩充器")
    augmenter = DataAugmentation(
        small_data=small_data,
        large_data=large_data,
        common_features=common_features,
        gender_col=gender_col,
        missing_features=missing_features
    )
    
    # 4. 执行扩充（使用推荐的方法1）
    print("\n步骤4: 执行数据扩充")
    augmenter.align_features()
    augmented_large = augmenter.method1_predict_missing_features()
    
    # 5. 合并数据
    print("\n步骤5: 合并数据集")
    final_dataset = augmenter.combine_datasets(augmented_large, method='concat')
    
    # 6. 验证数据
    print("\n步骤6: 验证数据质量")
    validate_augmented_data(small_data, final_dataset)
    
    # 7. 保存结果
    print("\n步骤7: 保存结果")
    final_dataset.to_csv('final_augmented_dataset.csv', index=False)
    print("  ✓ 已保存到: final_augmented_dataset.csv")
    
    return final_dataset


if __name__ == '__main__':
    # 选择一个示例运行
    
    # 方式1: 快速开始（推荐新手）
    # final_data = quick_start()
    
    # 方式2: 使用方法1
    # final_data = example_usage_method1()
    
    # 方式3: 使用方法3
    # final_data = example_usage_method3()
    
    # 方式4: 集成方法（推荐）
    # final_data = example_usage_ensemble()
    
    print("\n请取消注释上面的某一行来运行相应的示例")



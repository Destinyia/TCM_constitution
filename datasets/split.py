import pandas as pd
import numpy as np
import os

def split_dataset(input_file='./datasets/体质.csv', output_dir='./split_datasets', n_splits=10):
    """
    将原始数据集拆分成多个子文件，保留原始索引和column_types行
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取原始数据
    df = pd.read_csv(input_file, index_col=0)
    
    # 检查并保存column_types行
    if 'column_types' in df.index:
        column_types_row = df.loc[['column_types']]
        df_without_types = df.drop('column_types', axis=0)
        print("检测到column_types行，将在每个分片中保留")
    else:
        column_types_row = None
        df_without_types = df
        print("未检测到column_types行")
    
    # 计算每个分片的大小
    total_samples = len(df_without_types)
    samples_per_split = total_samples // n_splits
    remainder = total_samples % n_splits
    
    print(f"原始数据集大小: {total_samples} 个样本")
    print(f"将拆分为 {n_splits} 个文件，每个约 {samples_per_split} 个样本")
    
    # 拆分数据
    start_idx = 0
    for i in range(n_splits):
        # 计算当前分片的结束索引
        end_idx = start_idx + samples_per_split
        if i < remainder:  # 处理余数，前remainder个分片多一个样本
            end_idx += 1
        
        # 提取分片数据
        split_df = df_without_types.iloc[start_idx:end_idx]
        
        # 如果存在column_types行，添加到每个分片
        if column_types_row is not None:
            split_df = pd.concat([column_types_row, split_df])
        
        # 生成文件名，包含起止索引
        filename = f"体质_split_{start_idx:04d}_{end_idx-1:04d}.csv"
        filepath = os.path.join(output_dir, filename)
        
        # 保存分片
        split_df.to_csv(filepath)
        print(f"保存分片 {i+1}: {filename} (样本 {start_idx} - {end_idx-1})")
        
        # 更新起始索引
        start_idx = end_idx
    
    print(f"\n所有分片已保存到: {output_dir}")
    
    # 生成分片信息文件
    split_info = {
        'input_file': input_file,
        'output_dir': output_dir,
        'n_splits': n_splits,
        'total_samples': total_samples,
        'has_column_types': column_types_row is not None
    }
    
    return split_info

if __name__ == '__main__':
    split_info = split_dataset()
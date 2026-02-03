import pandas as pd
import numpy as np
import os
import glob
import random
from DMDataset import DMDataset

def merge_results(results_dir='./split_results', output_file='./merged_sequences.csv'):
    """
    合并所有分片的结果文件，支持未完成时的部分合并
    """
    # 获取所有序列文件
    sequence_files = glob.glob(os.path.join(results_dir, "sequences_*.csv"))
    
    if not sequence_files:
        print("未找到序列文件")
        return
    
    # 修复文件名排序：正确解析起始索引
    def get_start_index(filename):
        basename = os.path.basename(filename)
        number_part = basename.split('_')[1].split('.')[0]
        return int(number_part)
    
    sequence_files.sort(key=get_start_index)
    
    print(f"找到 {len(sequence_files)} 个序列文件")
    for file in sequence_files:
        print(f"  {os.path.basename(file)}")
    
    # 读取并合并所有文件
    all_sequences = []
    total_merged_samples = 0
    
    for file in sequence_files:
        print(f"读取文件: {os.path.basename(file)}")
        try:
            df = pd.read_csv(file, index_col=0)
            all_sequences.append(df)
            print(f"  成功读取，包含 {len(df)} 个样本")
            total_merged_samples += len(df)
        except Exception as e:
            print(f"  读取失败: {e}")
            continue
    
    if not all_sequences:
        print("没有成功读取任何序列文件")
        return
    
    # 合并所有数据
    merged_df = pd.concat(all_sequences, axis=0, ignore_index=False)
    
    # 保存合并结果
    merged_df.to_csv(output_file, index_label='Sample_Index')
    
    print(f"合并完成! 合并样本数: {len(merged_df)}")
    print(f"结果保存到: {output_file}")
    
    return merged_df

def validate_merged_results(merged_file, original_file='./datasets/体质.csv', n_samples=5):
    """
    基于原始索引验证合并结果的一致性，不要求总数量一致
    """
    # 读取原始数据并处理column_types
    original_df = pd.read_csv(original_file, index_col=0)
    
    # 移除column_types行
    if 'column_types' in original_df.index:
        original_df = original_df.drop('column_types', axis=0)
    
    original_samples = len(original_df)
    
    # 读取合并结果
    merged_df = pd.read_csv(merged_file, index_col=0)
    merged_df.index = merged_df.index.astype(str)  # 关键修改：转换为字符串
    merged_samples = len(merged_df)
    
    print(f"原始数据样本数: {original_samples}")
    print(f"合并结果样本数: {merged_samples}")
    print(f"合并完成度: {merged_samples}/{original_samples} ({merged_samples/original_samples*100:.1f}%)")
    
    # 获取合并结果中的索引
    merged_indices = set(merged_df.index)
    original_indices = set(original_df.index)
    print(merged_df.index[:10])
    print(original_df.index[:10])
    
    # 检查索引一致性
    common_indices = merged_indices.intersection(original_indices)
    only_in_merged = merged_indices - original_indices
    only_in_original = original_indices - merged_indices
    
    print(f"\n索引一致性分析:")
    print(f"  共同索引: {len(common_indices)} 个")
    print(f"  仅在合并结果中: {len(only_in_merged)} 个")
    print(f"  仅在原始数据中: {len(only_in_original)} 个")
    
    if len(only_in_merged) > 0:
        print(f"  警告: 发现 {len(only_in_merged)} 个不在原始数据中的索引")
    
    # 加载数据集用于重新预测
    print("\n加载数据集用于验证...")
    dataset = DMDataset(original_file)
    
    # 从共同索引中随机选择样本进行验证
    if len(common_indices) == 0:
        print("没有共同的索引可用于验证")
        return False
    
    n_samples = min(n_samples, len(common_indices))
    print(f"从 {len(common_indices)} 个共同索引中随机选择 {n_samples} 个样本进行顺序验证...")
    
    # 随机选择共同索引
    random_common_indices = random.sample(list(common_indices), n_samples)
    
    validation_passed = True
    
    for i, sample_index in enumerate(random_common_indices):
        print(f"\n验证样本 {i+1}/{n_samples} (索引: {sample_index}):")
        
        try:
            # 获取原始预测的顺序
            original_sequence = merged_df.loc[sample_index].values.tolist()
            
            # 在原始数据中找到对应的样本位置
            sample_position = original_df.index.get_loc(sample_index)
            
            # 重新预测该样本的顺序
            sample_data = dataset.scaled_data[sample_position]
            
            # 初始化已知特征掩码：0表示未知，-1表示已知
            known_mask = np.zeros(68, dtype=np.int32)
            new_sequence = []
            
            # 从第0维开始
            current_dim = 0
            known_mask[current_dim] = -1
            new_sequence.append(current_dim)
            
            # 逐步选择下一个信息增益最大的维度
            for step in range(1, 68):
                # 获取下一个最佳特征
                best_features = dataset.get_next_best_feature(
                    sample=sample_data,
                    known_mask=known_mask,
                    top_k=1,
                    min_samples=5,
                    similarity_threshold=0.95
                )
                
                if best_features:
                    next_dim, _, _ = best_features[0]
                    known_mask[next_dim] = -1
                    new_sequence.append(next_dim)
                else:
                    # 如果没有找到最佳特征，选择第一个未知维度
                    unknown_dims = np.where(known_mask == 0)[0]
                    if len(unknown_dims) > 0:
                        next_dim = unknown_dims[0]
                        known_mask[next_dim] = -1
                        new_sequence.append(next_dim)
                    else:
                        break
            
            # 比较两个序列
            if len(original_sequence) != len(new_sequence):
                print(f"  ✗ 序列长度不一致: 原始{len(original_sequence)} vs 新{len(new_sequence)}")
                validation_passed = False
                continue
            
            # 检查序列一致性
            matches = sum(1 for a, b in zip(original_sequence, new_sequence) if a == b)
            similarity = matches / len(original_sequence)
            
            print(f"  序列长度: {len(original_sequence)}")
            print(f"  一致步骤数: {matches}/{len(original_sequence)}")
            print(f"  相似度: {similarity:.3f}")
            
            if similarity >= 0.95:  # 95%相似度阈值
                print(f"  ✓ 序列验证通过")
            else:
                print(f"  ✗ 序列相似度较低")
                print(f"    原始序列: {original_sequence[:10]}...")  # 只显示前10个
                print(f"    新序列:   {new_sequence[:10]}...")
                validation_passed = False
                
        except Exception as e:
            print(f"  ✗ 验证过程中出错: {e}")
            validation_passed = False
            continue
    
    # 总体验证结果
    print(f"\n{'='*50}")
    if validation_passed:
        print("✓ 所有验证样本通过一致性检查")
        return True
    else:
        print("✗ 部分验证样本未通过一致性检查")
        return False

def check_sequence_completeness(merged_file):
    """
    检查合并结果的序列完整性
    """
    merged_df = pd.read_csv(merged_file, index_col=0)
    
    print("\n检查序列完整性:")
    print(f"总样本数: {len(merged_df)}")
    
    # 检查序列长度
    sequence_lengths = merged_df.notna().sum(axis=1)
    avg_length = sequence_lengths.mean()
    min_length = sequence_lengths.min()
    max_length = sequence_lengths.max()
    
    print(f"平均序列长度: {avg_length:.1f}")
    print(f"最短序列长度: {min_length}")
    print(f"最长序列长度: {max_length}")
    
    # 统计完整序列数量
    complete_sequences = (sequence_lengths == 68).sum()
    incomplete_sequences = (sequence_lengths < 68).sum()
    
    print(f"完整序列(68步): {complete_sequences} 个")
    print(f"不完整序列: {incomplete_sequences} 个")
    
    if incomplete_sequences > 0:
        print(f"注意: 有 {incomplete_sequences} 个序列长度不足68，可能是处理被中断")
        return False
    else:
        print("✓ 所有序列长度完整")
        return True

def generate_progress_report(merged_file, original_file='./datasets/体质.csv'):
    """
    生成处理进度报告
    """
    # 读取原始数据并处理column_types
    original_df = pd.read_csv(original_file, index_col=0)
    if 'column_types' in original_df.index:
        original_df = original_df.drop('column_types', axis=0)
    
    # 读取合并结果
    merged_df = pd.read_csv(merged_file, index_col=0)
    
    original_samples = len(original_df)
    merged_samples = len(merged_df)
    
    print(f"\n{'='*50}")
    print("处理进度报告")
    print(f"{'='*50}")
    print(f"原始数据样本总数: {original_samples}")
    print(f"已处理样本数量: {merged_samples}")
    print(f"处理完成度: {merged_samples/original_samples*100:.1f}%")
    
    # 检查序列完整性
    sequence_lengths = merged_df.notna().sum(axis=1)
    complete_sequences = (sequence_lengths == 68).sum()
    
    print(f"完整序列数量: {complete_sequences}/{merged_samples} ({complete_sequences/merged_samples*100:.1f}%)")
    
    if merged_samples < original_samples:
        remaining = original_samples - merged_samples
        print(f"剩余待处理样本: {remaining} 个")
    
    return merged_samples, original_samples

if __name__ == '__main__':
    # 合并结果
    merged_df = merge_results()
    
    # 验证结果
    if merged_df is not None:
        # 生成进度报告
        processed, total = generate_progress_report('./merged_sequences.csv')
        
        # 检查序列完整性
        completeness_ok = check_sequence_completeness('./merged_sequences.csv')
        
        # 如果有处理过的样本，进行验证
        if processed > 0:
            consistency_ok = validate_merged_results('./merged_sequences.csv', n_samples=min(5, processed))
            
            if completeness_ok and consistency_ok:
                print("\n🎉 验证通过！合并结果可靠。")
            else:
                print("\n⚠️  验证发现一些问题，但合并已完成。")
        else:
            print("\n⚠️  没有处理过的样本可用于验证。")
        
        print(f"\n当前进度: {processed}/{total} ({processed/total*100:.1f}%)")
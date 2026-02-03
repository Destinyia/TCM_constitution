"""
完整转换脚本：将体质60题九万.csv转换为体质.csv的向量空间
支持全量数据转换
"""

import pandas as pd
import numpy as np
from convert_questionnaire import QuestionnaireConverter
import argparse
from tqdm import tqdm


def convert_full_dataset(input_file='datasets/体质60题九万.csv',
                        output_file='datasets/体质60题九万_转换后.csv',
                        template_file='datasets/体质.csv',
                        chunk_size=10000):
    """
    转换完整数据集
    
    参数:
        input_file: 输入文件路径（体质60题九万.csv）
        output_file: 输出文件路径
        template_file: 模板文件路径（体质.csv）
        chunk_size: 分块处理大小
    """
    
    print("="*100)
    print("完整数据集转换")
    print("="*100)
    
    # 1. 读取模板获取目标列名
    print("\n1. 读取模板文件...")
    df_template = pd.read_csv(template_file, nrows=1, encoding='utf-8')
    target_columns = df_template.columns.tolist()
    print(f"   目标列数: {len(target_columns)}")
    
    # 2. 获取源数据集总行数
    print("\n2. 获取源数据集信息...")
    df_info = pd.read_csv(input_file, nrows=1, encoding='utf-8')
    total_rows = sum(1 for _ in open(input_file, encoding='utf-8')) - 1  # 减去表头
    print(f"   总样本数: {total_rows}")
    print(f"   源列数: {len(df_info.columns)}")
    
    # 3. 创建转换器
    print("\n3. 初始化转换器...")
    converter = QuestionnaireConverter()
    
    # 4. 分块处理
    print(f"\n4. 开始分块转换（每块 {chunk_size} 样本）...")
    
    first_chunk = True
    processed_rows = 0
    
    # 使用tqdm显示进度
    with tqdm(total=total_rows, desc="转换进度") as pbar:
        for chunk in pd.read_csv(input_file, chunksize=chunk_size, encoding='utf-8'):
            # 转换当前块
            converted_chunk = converter.convert_to_target_space(chunk, target_columns)
            
            # 写入文件
            if first_chunk:
                converted_chunk.to_csv(output_file, index=False, encoding='utf-8', mode='w')
                first_chunk = False
            else:
                converted_chunk.to_csv(output_file, index=False, encoding='utf-8', 
                                      mode='a', header=False)
            
            processed_rows += len(chunk)
            pbar.update(len(chunk))
    
    print(f"\n5. 转换完成！")
    print(f"   处理样本数: {processed_rows}")
    print(f"   输出文件: {output_file}")
    
    # 6. 验证结果
    print("\n6. 验证结果...")
    df_result = pd.read_csv(output_file, nrows=5, encoding='utf-8')
    print(f"   输出文件列数: {len(df_result.columns)}")
    print(f"   前5行预览:")
    print(df_result.iloc[:, :10])
    
    # 7. 统计信息
    print("\n7. 统计缺失值...")
    sample_size = min(10000, processed_rows)
    df_sample = pd.read_csv(output_file, nrows=sample_size, encoding='utf-8')
    
    total_cells = df_sample.size
    missing_cells = (df_sample == -1).sum().sum()
    filled_cells = total_cells - missing_cells
    
    print(f"   采样大小: {sample_size} 样本")
    print(f"   总单元格数: {total_cells}")
    print(f"   已填充单元格: {filled_cells} ({filled_cells/total_cells*100:.2f}%)")
    print(f"   缺失单元格(-1): {missing_cells} ({missing_cells/total_cells*100:.2f}%)")
    
    print("\n" + "="*100)
    print("转换完成！")
    print("="*100)


def convert_with_metadata(input_file='datasets/体质60题九万.csv',
                         output_file='datasets/体质60题九万_转换后_带元数据.csv',
                         template_file='datasets/体质.csv',
                         keep_original_columns=True):
    """
    转换数据集并保留原始的体质分类列
    
    参数:
        input_file: 输入文件路径
        output_file: 输出文件路径
        template_file: 模板文件路径
        keep_original_columns: 是否保留原始的体质分类列（平和、气虚等）
    """
    
    print("="*100)
    print("转换数据集（保留元数据）")
    print("="*100)
    
    # 1. 读取完整数据
    print("\n1. 读取数据...")
    df_source = pd.read_csv(input_file, encoding='utf-8')
    print(f"   源数据: {df_source.shape}")
    
    # 2. 读取模板
    df_template = pd.read_csv(template_file, nrows=1, encoding='utf-8')
    target_columns = df_template.columns.tolist()
    
    # 3. 转换
    print("\n2. 执行转换...")
    converter = QuestionnaireConverter()
    df_converted = converter.convert_to_target_space(df_source, target_columns)
    
    # 4. 如果需要，保留原始的体质分类列
    if keep_original_columns:
        print("\n3. 添加原始体质分类列...")
        constitution_cols = ['平和', '气虚', '气郁', '湿热', '痰湿', '特禀', '血瘀', '阳虚', '阴虚']
        
        for col in constitution_cols:
            if col in df_source.columns:
                df_converted[col] = df_source[col].values
        
        print(f"   添加了 {len(constitution_cols)} 个体质分类列")
    
    # 5. 保存
    print("\n4. 保存结果...")
    df_converted.to_csv(output_file, index=False, encoding='utf-8')
    print(f"   输出文件: {output_file}")
    print(f"   输出形状: {df_converted.shape}")
    
    print("\n" + "="*100)
    print("转换完成！")
    print("="*100)
    
    return df_converted


def analyze_mapping_coverage():
    """分析映射覆盖率"""
    
    print("="*100)
    print("映射覆盖率分析")
    print("="*100)
    
    # 读取数据
    df_source = pd.read_csv('datasets/体质60题九万.csv', nrows=1, encoding='utf-8')
    df_target = pd.read_csv('datasets/体质.csv', nrows=1, encoding='utf-8')
    
    source_cols = df_source.columns.tolist()
    target_cols = df_target.columns.tolist()
    
    # 创建转换器
    converter = QuestionnaireConverter()
    mapping = converter.create_mapping_dict()
    
    # 统计
    q_columns = [col for col in source_cols if col.startswith('Q')]
    mapped_q_columns = list(mapping.keys())
    unmapped_q_columns = [col for col in q_columns if col not in mapped_q_columns]
    
    mapped_target_cols = list(mapping.values())
    unmapped_target_cols = [col for col in target_cols 
                           if col not in mapped_target_cols 
                           and col not in converter.target_only_columns]
    
    print(f"\n源数据集（体质60题九万.csv）:")
    print(f"  总列数: {len(source_cols)}")
    print(f"  Q题目数: {len(q_columns)}")
    print(f"  已映射Q题目: {len(mapped_q_columns)} ({len(mapped_q_columns)/len(q_columns)*100:.1f}%)")
    print(f"  未映射Q题目: {len(unmapped_q_columns)}")
    if unmapped_q_columns:
        print(f"    {unmapped_q_columns}")
    
    print(f"\n目标数据集（体质.csv）:")
    print(f"  总列数: {len(target_cols)}")
    print(f"  已映射列: {len(mapped_target_cols)} ({len(mapped_target_cols)/len(target_cols)*100:.1f}%)")
    print(f"  特有列（无需映射）: {len(converter.target_only_columns)}")
    print(f"  未映射列: {len(unmapped_target_cols)}")
    if unmapped_target_cols:
        print(f"    未映射的目标列:")
        for col in unmapped_target_cols:
            print(f"      - {col}")
    
    print("\n" + "="*100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='问卷数据转换工具')
    parser.add_argument('--mode', type=str, default='test', 
                       choices=['test', 'full', 'metadata', 'analyze'],
                       help='运行模式: test(测试), full(完整转换), metadata(保留元数据), analyze(分析)')
    parser.add_argument('--input', type=str, default='datasets/体质60题九万.csv',
                       help='输入文件路径')
    parser.add_argument('--output', type=str, default='datasets/体质60题九万_转换后.csv',
                       help='输出文件路径')
    parser.add_argument('--chunk-size', type=int, default=10000,
                       help='分块大小（仅full模式）')
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        print("运行测试模式（100个样本）...")
        from convert_questionnaire import test_conversion
        test_conversion(n_samples=100)
    
    elif args.mode == 'full':
        print("运行完整转换模式...")
        convert_full_dataset(
            input_file=args.input,
            output_file=args.output,
            chunk_size=args.chunk_size
        )
    
    elif args.mode == 'metadata':
        print("运行元数据保留模式...")
        convert_with_metadata(
            input_file=args.input,
            output_file=args.output
        )
    
    elif args.mode == 'analyze':
        print("运行映射分析模式...")
        analyze_mapping_coverage()



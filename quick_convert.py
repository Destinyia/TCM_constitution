"""
快速使用指南：一键转换体质问卷数据
"""

import pandas as pd
from convert_questionnaire import QuestionnaireConverter


def quick_convert(input_file='datasets/体质60题九万.csv',
                 output_file='datasets/体质60题九万_转换后.csv',
                 sample_size=None):
    """
    一键转换函数
    
    参数:
        input_file: 输入文件路径
        output_file: 输出文件路径
        sample_size: 样本数量（None表示全部）
    """
    
    print("="*80)
    print("体质问卷数据转换工具")
    print("="*80)
    
    # 1. 读取数据
    print(f"\n步骤1: 读取数据...")
    if sample_size:
        df_source = pd.read_csv(input_file, nrows=sample_size, encoding='utf-8')
        print(f"  读取样本数: {sample_size}")
    else:
        df_source = pd.read_csv(input_file, encoding='utf-8')
        print(f"  读取全部数据")
    
    print(f"  源数据形状: {df_source.shape}")
    
    # 2. 读取目标模板
    print(f"\n步骤2: 读取目标模板...")
    df_template = pd.read_csv('datasets/体质.csv', nrows=1, encoding='utf-8')
    target_columns = df_template.columns.tolist()
    print(f"  目标列数: {len(target_columns)}")
    
    # 3. 创建转换器并转换
    print(f"\n步骤3: 执行转换...")
    converter = QuestionnaireConverter()
    df_converted = converter.convert_to_target_space(df_source, target_columns)
    print(f"  转换后形状: {df_converted.shape}")
    
    # 4. 统计信息
    print(f"\n步骤4: 统计信息...")
    total_cells = df_converted.size
    missing_cells = (df_converted == -1).sum().sum()
    filled_cells = total_cells - missing_cells
    
    print(f"  总单元格: {total_cells:,}")
    print(f"  已填充: {filled_cells:,} ({filled_cells/total_cells*100:.2f}%)")
    print(f"  缺失(-1): {missing_cells:,} ({missing_cells/total_cells*100:.2f}%)")
    
    # 5. 保存结果
    print(f"\n步骤5: 保存结果...")
    df_converted.to_csv(output_file, index=False, encoding='utf-8')
    print(f"  已保存到: {output_file}")
    
    # 6. 预览结果
    print(f"\n步骤6: 结果预览（前5行，前8列）...")
    print(df_converted.iloc[:5, :8].to_string())
    
    print("\n" + "="*80)
    print("转换完成！")
    print("="*80)
    
    return df_converted


def convert_with_constitution_scores(input_file='datasets/体质60题九万.csv',
                                     output_file='datasets/体质60题九万_完整版.csv'):
    """
    转换并保留原始体质分类得分
    """
    
    print("="*80)
    print("转换并保留体质分类得分")
    print("="*80)
    
    # 1. 读取数据
    print(f"\n读取数据...")
    df_source = pd.read_csv(input_file, encoding='utf-8')
    print(f"  源数据: {df_source.shape}")
    
    # 2. 转换
    print(f"\n执行转换...")
    df_template = pd.read_csv('datasets/体质.csv', nrows=1, encoding='utf-8')
    target_columns = df_template.columns.tolist()
    
    converter = QuestionnaireConverter()
    df_converted = converter.convert_to_target_space(df_source, target_columns)
    
    # 3. 添加体质分类得分
    print(f"\n添加体质分类得分...")
    constitution_cols = ['平和', '气虚', '气郁', '湿热', '痰湿', '特禀', '血瘀', '阳虚', '阴虚']
    
    for col in constitution_cols:
        if col in df_source.columns:
            df_converted[col] = df_source[col].values
    
    print(f"  添加了 {len(constitution_cols)} 个体质分类列")
    print(f"  最终形状: {df_converted.shape}")
    
    # 4. 保存
    print(f"\n保存结果...")
    df_converted.to_csv(output_file, index=False, encoding='utf-8')
    print(f"  已保存到: {output_file}")
    
    print("\n" + "="*80)
    print("转换完成！")
    print("="*80)
    
    return df_converted


if __name__ == '__main__':
    import sys
    
    print("\n请选择转换模式：")
    print("1. 测试转换（100个样本）")
    print("2. 完整转换（全部98,291个样本）")
    print("3. 完整转换并保留体质分类得分")
    print("4. 自定义样本数转换")
    
    choice = input("\n请输入选项 (1-4): ").strip()
    
    if choice == '1':
        print("\n执行测试转换...")
        result = quick_convert(
            input_file='datasets/体质60题九万.csv',
            output_file='converted_test_100.csv',
            sample_size=100
        )
    
    elif choice == '2':
        print("\n执行完整转换...")
        confirm = input("将转换全部98,291个样本，确认继续？(y/n): ").strip().lower()
        if confirm == 'y':
            result = quick_convert(
                input_file='datasets/体质60题九万.csv',
                output_file='datasets/体质60题九万_转换后.csv',
                sample_size=None
            )
        else:
            print("已取消")
    
    elif choice == '3':
        print("\n执行完整转换（保留体质分类）...")
        confirm = input("将转换全部98,291个样本，确认继续？(y/n): ").strip().lower()
        if confirm == 'y':
            result = convert_with_constitution_scores(
                input_file='datasets/体质60题九万.csv',
                output_file='datasets/体质60题九万_完整版.csv'
            )
        else:
            print("已取消")
    
    elif choice == '4':
        n = int(input("请输入样本数: ").strip())
        print(f"\n执行自定义转换（{n}个样本）...")
        result = quick_convert(
            input_file='datasets/体质60题九万.csv',
            output_file=f'converted_{n}_samples.csv',
            sample_size=n
        )
    
    else:
        print("无效选项")



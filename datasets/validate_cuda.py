import time
import torch
from DMDataset import DMDataset, convert_qa_to_ids

def validate_minimal_cuda():
    """验证最小化CUDA加速版本"""
    
    # 检查CUDA是否可用
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"使用设备: {device} ({torch.cuda.get_device_name(0)})")
    else:
        device = 'cpu'
        print("CUDA不可用，使用CPU")
    
    # 加载数据集
    dataset = DMDataset('./datasets/体质.csv')
    
    # 测试用例
    test_cases = [
        {'您的性别是？': '男', '您腹部肥满松软吗？': '没有', '您精力充沛吗？': '常常'},
        {'您的性别是？': '女', '您感到手脚心发热吗？': '有时', '您容易疲乏吗？': '常常'},
        {'您的性别是？': '男', '您皮肤或口唇干吗？': '很少', '您容易便秘或大便干燥吗？': '没有'}
    ]
    
    print("\n开始验证最小化CUDA加速版本...")
    print("=" * 60)
    
    for i, test_case in enumerate(test_cases):
        print(f"\n测试用例 {i+1}: {test_case}")
        
        # 转换输入格式
        known_indices, known_values = convert_qa_to_ids(test_case)
        
        # 原始版本
        start_time = time.time()
        dim_original, name_original = dataset.get_most_uncertain_dim(known_indices, known_values)
        time_original = time.time() - start_time
        
        # CUDA加速版本
        start_time = time.time()
        dim_cuda, name_cuda = dataset.get_most_uncertain_dim_with_cuda(known_indices, known_values, device)
        time_cuda = time.time() - start_time
        
        # 验证结果一致性
        result_match = (dim_original == dim_cuda) and (name_original == name_cuda)
        
        print(f"原始版本: 维度={dim_original}, 问题='{name_original}', 耗时={time_original:.4f}s")
        print(f"CUDA版本: 维度={dim_cuda}, 问题='{name_cuda}', 耗时={time_cuda:.4f}s")
        print(f"结果一致: {result_match}")
        print(f"加速比: {time_original/time_cuda:.2f}x")
        
        if not result_match:
            print("⚠️  警告: 两个版本结果不一致！")
    
    print("\n" + "=" * 60)
    print("验证完成")

if __name__ == '__main__':
    # 运行验证
    validate_minimal_cuda()
# -*- coding: utf-8 -*-
"""
编码测试脚本 - 验证中文显示是否正常
"""

import sys
import locale

def test_encoding():
    """测试各种编码设置"""
    
    print("="*70)
    print("编码配置测试")
    print("="*70)
    print()
    
    # 系统编码信息
    print("【系统编码信息】")
    print(f"  系统默认编码: {sys.getdefaultencoding()}")
    print(f"  标准输出编码: {sys.stdout.encoding}")
    print(f"  标准错误编码: {sys.stderr.encoding}")
    print(f"  文件系统编码: {sys.getfilesystemencoding()}")
    print(f"  本地编码: {locale.getpreferredencoding()}")
    print()
    
    # 环境变量
    print("【环境变量】")
    import os
    print(f"  PYTHONIOENCODING: {os.environ.get('PYTHONIOENCODING', '未设置')}")
    print()
    
    # 中文显示测试
    print("【中文显示测试】")
    test_strings = [
        "您好，世界！",
        "体质问卷数据处理",
        "数据扩充方案",
        "问卷转换工具",
        "您感到手脚心发热吗？",
        "您容易疲乏吗？",
        "平和、气虚、气郁、湿热、痰湿、特禀、血瘀、阳虚、阴虚",
    ]
    
    for i, text in enumerate(test_strings, 1):
        print(f"  {i}. {text}")
    print()
    
    # 特殊字符测试
    print("【特殊字符测试】")
    print("  ✓ 成功")
    print("  ✗ 失败")
    print("  ⭐ 推荐")
    print("  📊 数据")
    print("  🔄 转换")
    print()
    
    # 判断结果
    print("="*70)
    print("【测试结果】")
    print("="*70)
    
    if sys.stdout.encoding.lower() in ['utf-8', 'utf8']:
        print("✓ 编码配置正确！")
        print("  如果上面的中文和特殊字符都显示正常，说明环境配置成功！")
    else:
        print("✗ 编码配置可能有问题")
        print(f"  当前编码: {sys.stdout.encoding}")
        print("  建议运行 start_env.bat 或 start_env.ps1 来设置正确的编码")
    
    print("="*70)


if __name__ == '__main__':
    test_encoding()



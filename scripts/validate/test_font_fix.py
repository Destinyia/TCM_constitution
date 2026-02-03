"""
测试中文字体修复
"""
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.font_manager import FontProperties
import numpy as np

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.family'] = 'sans-serif'

# 创建测试图表
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.axis('off')

# 测试文本
summary_text = """
验证统计摘要
═══════════════════════
验证样本数: 50
迭代次数: 10

贪心策略
─────────────────
平均信息增益: 0.7347
最终平均熵: 0.6173
预测误差: 0.12%

随机策略
─────────────────
平均信息增益: 0.1637
最终平均熵: 1.1883

对比结果
─────────────────
增益比率: 4.49
性能提升: 348.67%
贪心更优: 50/50
"""

# 尝试获取中文字体
try:
    font_prop = FontProperties(family='SimHei', size=12)
    print("使用字体: SimHei")
except:
    try:
        font_prop = FontProperties(family='Microsoft YaHei', size=12)
        print("使用字体: Microsoft YaHei")
    except:
        font_prop = FontProperties(size=12)
        print("使用字体: 默认")

ax.text(0.1, 0.5, summary_text, fontproperties=font_prop,
       verticalalignment='center', 
       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.title('中文字体测试', fontproperties=font_prop, fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('test_chinese_font.png', dpi=150, bbox_inches='tight')
print("测试图片已保存到: test_chinese_font.png")
plt.close()

# 打印系统可用的中文字体
from matplotlib.font_manager import FontManager
fm = FontManager()
chinese_fonts = [f.name for f in fm.ttflist if any(keyword in f.name.lower() for keyword in ['sim', 'hei', 'song', 'kai', 'microsoft', 'yahei', 'chinese', 'cjk'])]
print(f"\n系统可用的中文字体 ({len(set(chinese_fonts))}个):")
for font in sorted(set(chinese_fonts))[:10]:
    print(f"  - {font}")

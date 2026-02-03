# 问卷数据转换工具使用说明

## 项目概述

本工具用于将**体质60题九万.csv**（90000样本，60个问题）转换为**体质.csv**的向量空间（71维），缺失值用-1表示。

## 文件说明

- `convert_questionnaire.py` - 核心转换类和测试脚本
- `convert_full.py` - 完整数据集转换工具
- `analyze_headers.py` - 数据集表头分析工具
- `headers_analysis.txt` - 表头分析结果

## 数据集结构

### 体质60题九万.csv
- **样本数**: 98,291
- **列数**: 69
- **结构**: Q1-Q60（60个问题） + 9个体质分类（平和、气虚、气郁、湿热、痰湿、特禀、血瘀、阳虚、阴虚）

### 体质.csv
- **样本数**: 7,025
- **列数**: 71
- **结构**: 中文问题描述 + 性别、年龄、总分等元数据

### 体质60题九万序号.csv
- **内容**: Q1-Q60的英文问题描述
- **用途**: 帮助理解问题含义，建立映射关系

## 快速开始

### 1. 测试转换（100个样本）

```bash
python convert_questionnaire.py
```

或

```bash
python convert_full.py --mode test
```

**输出**:
- `converted_test_100_samples.csv` - 转换后的100个样本
- 控制台显示题目对照表和验证结果

### 2. 分析映射覆盖率

```bash
python convert_full.py --mode analyze
```

**输出**: 显示映射覆盖率统计信息

### 3. 完整数据集转换（分块处理）

```bash
python convert_full.py --mode full --input datasets/体质60题九万.csv --output datasets/体质60题九万_转换后.csv --chunk-size 10000
```

**特点**:
- 分块处理，避免内存溢出
- 显示进度条
- 自动验证结果

### 4. 保留原始体质分类

```bash
python convert_full.py --mode metadata --input datasets/体质60题九万.csv --output datasets/体质60题九万_转换后_带元数据.csv
```

**特点**:
- 转换为目标向量空间
- 保留原始的9个体质分类列（平和、气虚等）
- 适合后续分析使用

## 题目映射关系

### 映射统计
- **已映射**: 60个Q题目 → 60个中文问题（100%覆盖）
- **缺失值**: 11个目标列用-1填充（15.49%）
- **缺失列包括**:
  - `Unnamed: 0` - 索引列
  - `您的性别：` - 性别信息（60题数据集中无）
  - `您的阴囊部位潮湿吗？` - 男性特有问题
  - `您容易疲乏么？` - 重复问题的变体
  - `您的年龄：` - 年龄信息
  - `总分` - 计算得分

### 映射示例

| Q题号 | 英文问题 | 中文问题 |
|-------|---------|---------|
| Q1 | Were you energetic? | 您精力充沛吗？ |
| Q2 | Did you get tired easily? | 您容易疲乏吗？ |
| Q16 | Did the palms of your hands or soles... | 您感到手脚心发热吗？ |
| Q20 | Did your body and face feel hot? | 您感觉身体脸上发热吗？ |
| Q35 | Did your skin or lips feel dry? | 您皮肤或口唇干吗？ |

### 体质分类映射

| 体质类型 | 相关问题 |
|---------|---------|
| **阴虚** | Q16, Q20, Q35, Q29, Q57, Q39, Q44, Q46 |
| **阳虚** | Q17, Q18, Q19, Q21, Q22, Q52, Q55 |
| **气虚** | Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q26 |
| **气郁** | Q8, Q9, Q10, Q11, Q12, Q14, Q47 |
| **痰湿** | Q13, Q15, Q50, Q28, Q42, Q49, Q51, Q58 |
| **湿热** | Q34, Q41, Q48, Q56, Q59, Q60 |
| **血瘀** | Q33, Q36, Q37, Q40, Q43, Q27, Q45 |
| **特禀** | Q23, Q24, Q25, Q30, Q31, Q32, Q34 |
| **平和** | Q38, Q53, Q54 |

## 转换结果验证

### 测试结果（100样本）
```
总单元格数: 7,100
已填充单元格: 6,000 (84.51%)
缺失单元格(-1): 1,100 (15.49%)
```

### 数据验证示例
```python
# 验证Q16映射
Q16 -> 您感到手脚心发热吗？
  源数据: [2, 1, 2]
  目标数据: [2.0, 1.0, 2.0]
  ✓ 映射正确
```

## Python API 使用

### 基本使用

```python
from convert_questionnaire import QuestionnaireConverter
import pandas as pd

# 1. 加载数据
df_source = pd.read_csv('datasets/体质60题九万.csv', encoding='utf-8')
df_template = pd.read_csv('datasets/体质.csv', nrows=1, encoding='utf-8')

# 2. 创建转换器
converter = QuestionnaireConverter()

# 3. 获取目标列名
target_columns = df_template.columns.tolist()

# 4. 执行转换
df_converted = converter.convert_to_target_space(df_source, target_columns)

# 5. 保存结果
df_converted.to_csv('converted_output.csv', index=False, encoding='utf-8')
```

### 查看映射表

```python
converter = QuestionnaireConverter()
converter.print_mapping_table()
```

### 自定义映射

```python
converter = QuestionnaireConverter()

# 修改映射
converter.question_mapping['Q1'] = '您的自定义问题'

# 添加新映射
converter.question_mapping['Q61'] = '新问题'

# 执行转换
df_converted = converter.convert_to_target_space(df_source, target_columns)
```

## 注意事项

### 1. 重复问题处理
体质.csv中有些问题是重复的（带.1后缀），例如：
- `您比别人容易患感冒吗？` 和 `您比别人容易患感冒吗？.1`
- `您说话声音低弱无力吗？` 和 `您说话声音低弱无力吗？.1`

这些重复问题会映射到相同的Q题号，因此值相同。

### 2. 缺失值标记
所有无法映射的列都用 `-1` 填充，便于后续识别和处理。

### 3. 数据类型
转换后的数据全部为 `float` 类型，以支持-1的缺失值标记。

### 4. 编码问题
所有文件使用 `utf-8` 编码，确保中文正常显示。

### 5. 内存管理
处理大数据集时使用分块处理（`chunk_size=10000`），避免内存溢出。

## 常见问题

### Q1: 为什么有些列是-1？
A: 这些列在60题数据集中不存在，例如性别、年龄等元数据。

### Q2: 如何添加性别信息？
A: 可以使用之前的数据扩充方法（`data_augmentation.py`）预测性别。

### Q3: 转换后的数据可以直接用于模型训练吗？
A: 可以，但建议：
   - 处理-1缺失值（删除或插值）
   - 标准化数值特征
   - 根据需要添加性别等元数据

### Q4: 如何验证转换正确性？
A: 运行测试模式，检查题目对照表和验证结果。

## 性能指标

- **测试模式（100样本）**: < 1秒
- **完整转换（98,291样本）**: 约30-60秒（取决于硬件）
- **内存占用**: 约500MB-1GB（分块处理）

## 后续处理建议

### 1. 缺失值处理

```python
import pandas as pd

df = pd.read_csv('converted_output.csv')

# 方法1: 删除缺失列
df_clean = df.loc[:, (df != -1).any(axis=0)]

# 方法2: 用均值填充
for col in df.columns:
    if (df[col] == -1).any():
        mean_val = df[df[col] != -1][col].mean()
        df[col] = df[col].replace(-1, mean_val)
```

### 2. 添加性别预测

```python
from data_augmentation import DataAugmentation

# 使用小数据集训练性别预测模型
# 然后预测大数据集的性别
```

### 3. 特征工程

```python
# 计算体质得分
constitution_scores = df[['平和', '气虚', '气郁', '湿热', '痰湿', '特禀', '血瘀', '阳虚', '阴虚']]

# 标准化特征
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)
```

## 更新日志

- **v1.0** (2026-01-28): 初始版本
  - 支持60题到71维的转换
  - 缺失值用-1标记
  - 提供测试和完整转换模式
  - 题目对照表输出

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交Issue。



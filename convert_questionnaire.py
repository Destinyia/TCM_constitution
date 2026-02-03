"""
将体质60题九万.csv转换为体质.csv的向量空间
缺失值用-1表示
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


class QuestionnaireConverter:
    """问卷转换器：将60题问卷转换为体质问卷的向量空间"""
    
    def __init__(self):
        # 手动建立Q题号到体质.csv列名的映射关系
        # 基于问题语义进行匹配
        self.question_mapping = {
            # 阴虚相关
            'Q16': '您感到手脚心发热吗？',  # palms of hands or soles (feel hot)
            'Q20': '您感觉身体脸上发热吗？',  # body and face feel hot
            'Q35': '您皮肤或口唇干吗？',  # skin or lips feel dry
            'Q29': '您口唇的颜色比一般人红吗？',  # lips redder than in the past
            'Q57': '您容易便秘或大便干燥吗？',  # get constipated easily
            'Q39': '您面部两颧潮红或偏红吗？',  # nose or face feel (hot/red)
            'Q44': '您感到眼睛干涩吗？',  # eyes feel dry
            'Q46': '您感到口干咽燥总想喝水吗？',  # feel parched and need to drink water
            
            # 阳虚相关
            'Q17': '您手脚发凉吗？',  # hands or feet feel cold
            'Q18': '您胃部、背部或者腰膝怕冷吗？',  # feel cold easily in abdomen
            'Q19': '您感到怕冷，衣服比别人穿得多吗？',  # sensitive to cold and tended to wear
            'Q21': '您比一般人耐受不了寒冷（冬天的寒冷、夏天的冷空调，电风扇）吗？',  # feel more vulnerable to the cold
            'Q22': '您比别人容易患感冒吗？',  # catch colds more easily than others
            'Q52': '您吃（喝）凉东西会感到不舒服或怕吃（喝）凉东西吗？',  # feel uncomfortable when you drank or (ate cold)
            'Q55': '您受凉或吃（喝）凉的食物后，容易腹泻吗？',  # easily contract diarrhea when
            
            # 气虚相关
            'Q2': '您容易疲乏吗？',  # get tired easily
            'Q3': '您容易气短（呼吸短促，不接上气）吗？',  # experience shortness of breath
            'Q4': '您容易心慌吗？',  # get palpitations
            'Q5': '您容易头晕或站起时眩晕吗？',  # get dizzy easily
            'Q6': '您喜欢安静，懒得说话吗？',  # prefer quietness and not like to talk
            'Q7': '您说话声音低弱无力吗？',  # voice weak when talking
            'Q26': '您活动量稍大就容易出虚汗吗？',  # sweat easily when physical
            'Q1': '您精力充沛吗？',  # Were you energetic? (反向题)
            
            # 气郁相关
            'Q8': '您感到闷闷不乐、情绪低沉吗？',  # feel in low spirits and depressed
            'Q9': '您容易精神紧张、焦虑不安吗？',  # easily feel anxious and worried
            'Q10': '您多愁善感、感情脆弱吗？',  # feel overly sensitive, vulnerable
            'Q11': '您容易感到害怕或者受到惊吓吗？',  # easily scared or frightened
            'Q12': '您胁肋部或乳房胀痛吗？',  # distention in the underarm or breast
            'Q14': '您无缘无故叹气吗？',  # sigh without reason
            'Q47': '您咽喉部有异物感，且吐之不出，咽之不下吗？',  # throat feel strange
            
            # 痰湿相关
            'Q13': '您感到胸闷或腹部胀满吗？',  # chest or abdominal stuffiness
            'Q15': '您感到身体沉重不轻松或不爽快吗？',  # body feel heavy or lethargic
            'Q50': '您腹部肥满松软吗？',  # abdomen flabby
            'Q28': '您有额部油脂分泌多的现象吗？',  # excessively oily forehead
            'Q42': '您上眼睑比别人肿（上眼睑有轻微隆起的现象）吗？',  # upper eyelid swelling
            'Q49': '您嘴里有黏黏的感觉吗？',  # mouth feel sticky
            'Q51': '您平时痰多，特别是咽喉部总感觉有痰堵着吗？',  # abundance of phlegm
            'Q58': '您舌苔厚腻或有舌苔厚厚的感觉吗？',  # tongue have a thick coating
            
            # 湿热相关
            'Q34': '您面部或鼻部有油腻感或者油亮发光吗？',  # skin turn red (oily)
            'Q41': '您容易生痤疮或疮疥吗？',  # get acne or sores easily
            'Q48': '您感到口苦或者嘴里有异味吗？',  # have a bitter or strange taste
            'Q56': '您大便粘滞不爽、有解不尽的感觉吗？',  # pass sticky stools
            'Q59': '您小便时尿道有发热感、尿色浓（深）吗？',  # urethral canal feel hot
            'Q60': '您带下色黄（白带颜色发黄）吗？',  # vaginal discharge yellowish
            
            # 血瘀相关
            'Q33': '您的皮肤在不知不觉中会出现青紫瘀斑（皮下出血）吗？',  # black or purple bruises
            'Q36': '您两颧部有细微红丝吗？',  # visible capillary veins
            'Q37': '您身体上有哪里疼痛吗？',  # feel pain somewhere
            'Q40': '您面色晦暗或容易出现褐斑吗？',  # dark face or get brown
            'Q43': '您容易有黑眼圈吗？',  # dark circles under the eyes
            'Q27': '您容易忘事（健忘）吗？',  # forget things easily
            'Q45': '您口唇颜色偏暗吗？',  # lips darker, more blue or purple
            
            # 特禀相关
            'Q23': '您没有感冒时也会打喷嚏吗？',  # sneeze even when you did not have a cold
            'Q24': '您没有感冒时也会鼻塞、流鼻涕吗？',  # runny or stuffy nose
            'Q25': '您有因季节变化、温度变化或异味等原因而咳嗽的现象吗？',  # cough due to seasonal changes
            'Q30': '您容易过敏吗（对药物、食物、气味、花粉、或在季节交替、气候变化时）？',  # have allergies
            'Q31': '您的皮肤容易起荨麻疹（风团、风疹块、风疙瘩）吗？',  # get hives/urticaria easily
            'Q32': '您的皮肤因为过敏出现过紫癜（紫红色瘀点）吗？',  # skin have purpura due to allergies
            'Q34': '您的皮肤一抓就红，并出现抓痕吗？',  # skin turn red when scratched
            
            # 平和相关
            'Q38': '您感到闷闷不乐、情绪低沉吗？',  # hot flashes (这个可能映射不准确)
            'Q53': '您能适应外界自然和社会环境的变化吗？',  # adapt yourself to external natural
            'Q54': '您容易失眠吗？',  # easily experience insomnia
        }
        
        # 体质.csv特有的列（60题中没有的）
        self.target_only_columns = [
            'Unnamed: 0',
            '您的性别：',
            '您的阴囊部位潮湿吗？',  # 男性特有
            '您的年龄：',
            '总分'
        ]
    
    def create_mapping_dict(self) -> Dict[str, str]:
        """创建完整的映射字典，包括重复问题"""
        mapping = self.question_mapping.copy()
        
        # 添加重复问题的映射（反向映射）
        duplicate_mappings = {
            '您比别人容易患感冒吗？.1': 'Q22',
            '您说话声音低弱无力吗？.1': 'Q7',
            '您感到闷闷不乐、情绪低沉吗？.1': 'Q8',
            '您比一般人耐不了寒冷（冬天的寒冷、夏天的冷空调、电扇）吗？': 'Q21',
            '您容易忘事（健忘）吗？ ': 'Q27',  # 注意有空格
            '您容易疲乏么？': 'Q2',  # 注意是"么"
        }
        
        # 将重复问题添加到映射中
        for target_col, q_num in duplicate_mappings.items():
            mapping[q_num + '_dup_' + str(len(mapping))] = target_col
        
        return mapping
    
    def convert_to_target_space(self, df_source: pd.DataFrame, 
                                target_columns: List[str]) -> pd.DataFrame:
        """
        将源数据集转换为目标向量空间
        
        参数:
            df_source: 源数据集（体质60题九万.csv）
            target_columns: 目标列名列表（体质.csv的列名）
        
        返回:
            转换后的DataFrame，缺失值用-1填充
        """
        n_samples = len(df_source)
        n_target_cols = len(target_columns)
        
        # 初始化结果矩阵，全部填充-1
        result = np.full((n_samples, n_target_cols), -1, dtype=float)
        
        # 创建反向映射：从目标列名到Q题号
        reverse_mapping = {}
        for q_num, target_col in self.question_mapping.items():
            reverse_mapping[target_col] = q_num
        
        # 添加重复问题的映射
        duplicate_mappings = {
            '您比别人容易患感冒吗？.1': 'Q22',
            '您说话声音低弱无力吗？.1': 'Q7',
            '您感到闷闷不乐、情绪低沉吗？.1': 'Q8',
            '您比一般人耐不了寒冷（冬天的寒冷、夏天的冷空调、电扇）吗？': 'Q21',
            '您容易忘事（健忘）吗？ ': 'Q27',
            '您容易疲乏么？': 'Q2',
        }
        reverse_mapping.update(duplicate_mappings)
        
        # 填充数据
        for target_idx, target_col in enumerate(target_columns):
            if target_col in reverse_mapping:
                q_num = reverse_mapping[target_col]
                if q_num in df_source.columns:
                    result[:, target_idx] = df_source[q_num].values
        
        # 创建DataFrame
        result_df = pd.DataFrame(result, columns=target_columns)
        
        return result_df
    
    def print_mapping_table(self):
        """打印题目对照表"""
        print("\n" + "="*100)
        print("题目对照表")
        print("="*100)
        print(f"{'Q题号':<10} {'体质.csv中文题目':<60}")
        print("-"*100)
        
        # 主映射
        for q_num in sorted(self.question_mapping.keys(), key=lambda x: int(x[1:])):
            target_question = self.question_mapping[q_num]
            print(f"{q_num:<10} {target_question:<60}")
        
        # 重复问题映射
        print("\n" + "="*100)
        print("重复问题映射（这些问题在体质.csv中重复出现）")
        print("="*100)
        duplicate_mappings = {
            'Q22': '您比别人容易患感冒吗？.1',
            'Q7': '您说话声音低弱无力吗？.1',
            'Q8': '您感到闷闷不乐、情绪低沉吗？.1',
            'Q21': '您比一般人耐不了寒冷（冬天的寒冷、夏天的冷空调、电扇）吗？',
            'Q27': '您容易忘事（健忘）吗？ ',
            'Q2': '您容易疲乏么？',
        }
        for q_num, target_question in duplicate_mappings.items():
            print(f"{q_num:<10} {target_question:<60}")
        
        print("\n" + "="*100)
        print("体质.csv特有题目（在60题中不存在，将填充-1）")
        print("="*100)
        for col in self.target_only_columns:
            print(f"  - {col}")
        
        print("\n" + "="*100)


def test_conversion(n_samples=100):
    """
    测试转换功能
    
    参数:
        n_samples: 测试样本数量
    """
    print("="*100)
    print(f"测试转换功能 (样本数: {n_samples})")
    print("="*100)
    
    # 1. 加载数据
    print("\n1. 加载数据...")
    df_source = pd.read_csv('datasets/体质60题九万.csv', nrows=n_samples, encoding='utf-8')
    df_target_template = pd.read_csv('datasets/体质.csv', nrows=1, encoding='utf-8')
    
    print(f"   源数据集: {df_source.shape}")
    print(f"   目标模板: {df_target_template.shape}")
    
    # 2. 创建转换器
    print("\n2. 创建转换器...")
    converter = QuestionnaireConverter()
    
    # 3. 打印映射表
    converter.print_mapping_table()
    
    # 4. 执行转换
    print("\n3. 执行转换...")
    target_columns = df_target_template.columns.tolist()
    result_df = converter.convert_to_target_space(df_source, target_columns)
    
    print(f"   转换后数据集: {result_df.shape}")
    
    # 5. 统计信息
    print("\n4. 统计信息:")
    total_cells = result_df.size
    missing_cells = (result_df == -1).sum().sum()
    filled_cells = total_cells - missing_cells
    
    print(f"   总单元格数: {total_cells}")
    print(f"   已填充单元格: {filled_cells} ({filled_cells/total_cells*100:.2f}%)")
    print(f"   缺失单元格(-1): {missing_cells} ({missing_cells/total_cells*100:.2f}%)")
    
    # 6. 显示前几行
    print("\n5. 转换结果预览（前5行，前10列）:")
    print(result_df.iloc[:5, :10])
    
    # 7. 保存结果
    output_file = f'converted_test_{n_samples}_samples.csv'
    result_df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\n6. 结果已保存到: {output_file}")
    
    # 8. 验证几个具体的映射
    print("\n7. 验证具体映射（前3个样本）:")
    print("-"*100)
    
    sample_mappings = [
        ('Q16', '您感到手脚心发热吗？'),
        ('Q20', '您感觉身体脸上发热吗？'),
        ('Q2', '您容易疲乏吗？'),
        ('Q22', '您比别人容易患感冒吗？'),
        ('Q7', '您说话声音低弱无力吗？'),
    ]
    
    for q_num, target_col in sample_mappings:
        if q_num in df_source.columns and target_col in result_df.columns:
            print(f"\n{q_num} -> {target_col}")
            print(f"  源数据: {df_source[q_num].iloc[:3].tolist()}")
            print(f"  目标数据: {result_df[target_col].iloc[:3].tolist()}")
    
    # 9. 验证重复问题
    print("\n8. 验证重复问题映射（前3个样本）:")
    print("-"*100)
    
    duplicate_checks = [
        ('Q22', '您比别人容易患感冒吗？', '您比别人容易患感冒吗？.1'),
        ('Q7', '您说话声音低弱无力吗？', '您说话声音低弱无力吗？.1'),
        ('Q2', '您容易疲乏吗？', '您容易疲乏么？'),
    ]
    
    for q_num, col1, col2 in duplicate_checks:
        if q_num in df_source.columns and col1 in result_df.columns and col2 in result_df.columns:
            print(f"\n{q_num} -> {col1} 和 {col2}")
            print(f"  源数据: {df_source[q_num].iloc[:3].tolist()}")
            print(f"  目标列1: {result_df[col1].iloc[:3].tolist()}")
            print(f"  目标列2: {result_df[col2].iloc[:3].tolist()}")
            print(f"  是否一致: {(result_df[col1].iloc[:3] == result_df[col2].iloc[:3]).all()}")
    
    print("\n" + "="*100)
    print("测试完成！")
    print("="*100)
    
    return result_df


if __name__ == '__main__':
    # 运行测试
    result = test_conversion(n_samples=100)

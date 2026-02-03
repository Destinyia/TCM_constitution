"""
体质问卷数据集扩充方案
解决小样本数据集（68维，含性别）与大样本数据集（60维，无性别）的融合问题
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')


class DataAugmentation:
    """数据扩充主类"""
    
    def __init__(self, small_data, large_data, common_features, 
                 gender_col='gender', missing_features=None):
        """
        初始化
        
        参数:
            small_data: DataFrame, 小数据集 (7000样本, 68维)
            large_data: DataFrame, 大数据集 (90000样本, 60维)
            common_features: list, 两个数据集共有的特征列名
            gender_col: str, 性别列名
            missing_features: list, 大数据集缺失的特征列名（除性别外的8维）
        """
        self.small_data = small_data.copy()
        self.large_data = large_data.copy()
        self.common_features = common_features
        self.gender_col = gender_col
        self.missing_features = missing_features or []
        
        self.scaler_common = StandardScaler()
        self.scaler_missing = StandardScaler()
        self.gender_predictor = None
        self.missing_predictors = {}
        
    def align_features(self):
        """特征对齐：确保两个数据集的共同特征一致"""
        print("步骤1: 特征对齐...")
        
        # 标准化共同特征
        self.small_data[self.common_features] = self.scaler_common.fit_transform(
            self.small_data[self.common_features]
        )
        self.large_data[self.common_features] = self.scaler_common.transform(
            self.large_data[self.common_features]
        )
        
        # 标准化缺失特征（仅小数据集有）
        if self.missing_features:
            self.small_data[self.missing_features] = self.scaler_missing.fit_transform(
                self.small_data[self.missing_features]
            )
        
        print(f"  - 共同特征数: {len(self.common_features)}")
        print(f"  - 缺失特征数: {len(self.missing_features)}")
        print(f"  - 性别列: {self.gender_col}")
        
    def method1_predict_missing_features(self):
        """
        方法1: 预测缺失特征
        使用小数据集训练模型，预测大数据集的缺失维度（性别+8维特征）
        """
        print("\n方法1: 预测缺失特征...")
        
        X_small = self.small_data[self.common_features].values
        
        # 1. 预测性别（分类问题）
        print("  - 训练性别预测模型...")
        y_gender = self.small_data[self.gender_col].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_small, y_gender, test_size=0.2, random_state=42
        )
        
        self.gender_predictor = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        self.gender_predictor.fit(X_train, y_train)
        
        # 评估性别预测准确率
        y_pred = self.gender_predictor.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"    性别预测准确率: {accuracy:.4f}")
        
        # 预测大数据集的性别
        X_large = self.large_data[self.common_features].values
        predicted_gender = self.gender_predictor.predict(X_large)
        
        # 2. 预测其他缺失特征（回归问题）
        predicted_missing = {}
        
        if self.missing_features:
            print("  - 训练缺失特征预测模型...")
            for feature in self.missing_features:
                y_feature = self.small_data[feature].values
                
                X_train, X_test, y_train, y_test = train_test_split(
                    X_small, y_feature, test_size=0.2, random_state=42
                )
                
                predictor = RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
                )
                predictor.fit(X_train, y_train)
                
                # 评估
                y_pred = predictor.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                print(f"    {feature} MSE: {mse:.4f}")
                
                self.missing_predictors[feature] = predictor
                predicted_missing[feature] = predictor.predict(X_large)
        
        # 构建扩充后的大数据集
        augmented_large = self.large_data.copy()
        augmented_large[self.gender_col] = predicted_gender
        
        for feature, values in predicted_missing.items():
            augmented_large[feature] = values
        
        print(f"  ✓ 大数据集扩充完成: {augmented_large.shape}")
        return augmented_large
    
    def method2_gender_stratified_matching(self):
        """
        方法2: 性别分层匹配
        先预测性别，然后在每个性别组内进行特征匹配和插值
        """
        print("\n方法2: 性别分层匹配...")
        
        # 预测大数据集的性别
        if self.gender_predictor is None:
            X_small = self.small_data[self.common_features].values
            y_gender = self.small_data[self.gender_col].values
            
            self.gender_predictor = RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
            )
            self.gender_predictor.fit(X_small, y_gender)
        
        X_large = self.large_data[self.common_features].values
        predicted_gender = self.gender_predictor.predict(X_large)
        
        augmented_large = self.large_data.copy()
        augmented_large[self.gender_col] = predicted_gender
        
        # 按性别分层处理
        unique_genders = self.small_data[self.gender_col].unique()
        
        for gender in unique_genders:
            print(f"  - 处理性别组: {gender}")
            
            # 小数据集中该性别的样本
            small_gender = self.small_data[self.small_data[self.gender_col] == gender]
            # 大数据集中预测为该性别的样本
            large_gender_idx = augmented_large[self.gender_col] == gender
            large_gender = augmented_large[large_gender_idx]
            
            print(f"    小数据集样本数: {len(small_gender)}")
            print(f"    大数据集样本数: {len(large_gender)}")
            
            # 对每个缺失特征，使用该性别组的统计信息
            if self.missing_features:
                for feature in self.missing_features:
                    # 使用该性别组的均值和标准差生成
                    mean_val = small_gender[feature].mean()
                    std_val = small_gender[feature].std()
                    
                    # 添加一些随机性
                    random_values = np.random.normal(
                        mean_val, std_val, size=len(large_gender)
                    )
                    
                    augmented_large.loc[large_gender_idx, feature] = random_values
        
        print(f"  ✓ 性别分层匹配完成: {augmented_large.shape}")
        return augmented_large
    
    def method3_knn_imputation(self, k=5):
        """
        方法3: KNN特征插值
        基于共同特征的相似度，从小数据集中找到最近邻样本，插值缺失特征
        """
        print(f"\n方法3: KNN特征插值 (k={k})...")
        
        from sklearn.neighbors import NearestNeighbors
        
        X_small = self.small_data[self.common_features].values
        X_large = self.large_data[self.common_features].values
        
        # 训练KNN模型
        knn = NearestNeighbors(n_neighbors=k, metric='euclidean', n_jobs=-1)
        knn.fit(X_small)
        
        # 找到大数据集每个样本的k个最近邻
        distances, indices = knn.kneighbors(X_large)
        
        augmented_large = self.large_data.copy()
        
        # 预测性别（多数投票）
        print("  - 预测性别（KNN投票）...")
        gender_predictions = []
        for idx_list in indices:
            neighbors_gender = self.small_data.iloc[idx_list][self.gender_col].values
            # 多数投票
            unique, counts = np.unique(neighbors_gender, return_counts=True)
            predicted = unique[np.argmax(counts)]
            gender_predictions.append(predicted)
        
        augmented_large[self.gender_col] = gender_predictions
        
        # 预测其他缺失特征（加权平均）
        if self.missing_features:
            print("  - 预测缺失特征（KNN加权平均）...")
            for feature in self.missing_features:
                feature_predictions = []
                for dist_list, idx_list in zip(distances, indices):
                    # 距离加权平均
                    weights = 1 / (dist_list + 1e-6)  # 避免除零
                    weights = weights / weights.sum()
                    
                    neighbors_values = self.small_data.iloc[idx_list][feature].values
                    predicted = np.sum(neighbors_values * weights)
                    feature_predictions.append(predicted)
                
                augmented_large[feature] = feature_predictions
        
        print(f"  ✓ KNN插值完成: {augmented_large.shape}")
        return augmented_large
    
    def method4_smote_like_synthesis(self, n_synthetic=10000):
        """
        方法4: SMOTE类合成
        基于小数据集，在特征空间中合成新样本
        """
        print(f"\n方法4: SMOTE类合成 (生成{n_synthetic}个样本)...")
        
        from sklearn.neighbors import NearestNeighbors
        
        X_small = self.small_data[self.common_features].values
        n_samples = len(X_small)
        
        # 为每个样本找到最近邻
        knn = NearestNeighbors(n_neighbors=6, metric='euclidean')
        knn.fit(X_small)
        
        synthetic_samples = []
        synthetic_labels = []
        
        for _ in range(n_synthetic):
            # 随机选择一个样本
            idx = np.random.randint(0, n_samples)
            sample = X_small[idx]
            
            # 找到其最近邻
            _, indices = knn.kneighbors([sample])
            neighbor_idx = np.random.choice(indices[0][1:])  # 排除自己
            neighbor = X_small[neighbor_idx]
            
            # 在两个样本之间插值
            alpha = np.random.random()
            synthetic = sample + alpha * (neighbor - sample)
            synthetic_samples.append(synthetic)
            
            # 继承标签和缺失特征
            original_row = self.small_data.iloc[idx]
            synthetic_labels.append(original_row)
        
        # 构建合成数据集
        synthetic_df = pd.DataFrame(
            synthetic_samples, 
            columns=self.common_features
        )
        
        # 添加性别和缺失特征
        for i, label_row in enumerate(synthetic_labels):
            synthetic_df.loc[i, self.gender_col] = label_row[self.gender_col]
            for feature in self.missing_features:
                synthetic_df.loc[i, feature] = label_row[feature]
        
        print(f"  ✓ 合成数据生成完成: {synthetic_df.shape}")
        return synthetic_df
    
    def combine_datasets(self, augmented_large, method='concat'):
        """
        合并小数据集和扩充后的大数据集
        
        参数:
            augmented_large: 扩充后的大数据集
            method: 'concat' 直接拼接, 'weighted' 加权采样
        """
        print(f"\n合并数据集 (方法: {method})...")
        
        if method == 'concat':
            # 直接拼接
            combined = pd.concat([self.small_data, augmented_large], 
                                ignore_index=True)
            print(f"  ✓ 合并完成: {combined.shape}")
            return combined
        
        elif method == 'weighted':
            # 加权采样：给小数据集更高的权重
            small_weight = 2.0
            large_weight = 1.0
            
            # 复制小数据集
            weighted_small = pd.concat([self.small_data] * int(small_weight), 
                                      ignore_index=True)
            
            combined = pd.concat([weighted_small, augmented_large], 
                                ignore_index=True)
            
            # 打乱
            combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
            
            print(f"  ✓ 加权合并完成: {combined.shape}")
            return combined


def create_example_datasets():
    """创建示例数据集用于演示"""
    print("创建示例数据集...")
    
    np.random.seed(42)
    
    # 小数据集: 7000样本, 68维
    n_small = 7000
    n_common = 60
    n_missing = 8
    
    small_data = pd.DataFrame(
        np.random.randn(n_small, n_common),
        columns=[f'feature_{i}' for i in range(n_common)]
    )
    
    # 添加缺失的8维特征
    for i in range(n_missing):
        small_data[f'missing_feature_{i}'] = np.random.randn(n_small)
    
    # 添加性别（0: 女, 1: 男）
    small_data['gender'] = np.random.choice([0, 1], size=n_small)
    
    # 大数据集: 90000样本, 60维
    n_large = 90000
    large_data = pd.DataFrame(
        np.random.randn(n_large, n_common),
        columns=[f'feature_{i}' for i in range(n_common)]
    )
    
    print(f"  小数据集: {small_data.shape}")
    print(f"  大数据集: {large_data.shape}")
    
    return small_data, large_data


def main():
    """主函数：演示所有方法"""
    
    print("="*70)
    print("体质问卷数据集扩充方案")
    print("="*70)
    
    # 创建示例数据
    small_data, large_data = create_example_datasets()
    
    # 定义特征
    common_features = [f'feature_{i}' for i in range(60)]
    missing_features = [f'missing_feature_{i}' for i in range(8)]
    gender_col = 'gender'
    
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
    
    # 方法1: 预测缺失特征
    augmented_1 = augmenter.method1_predict_missing_features()
    combined_1 = augmenter.combine_datasets(augmented_1, method='concat')
    print(f"\n方法1最终数据集: {combined_1.shape}")
    
    # 方法2: 性别分层匹配
    augmented_2 = augmenter.method2_gender_stratified_matching()
    combined_2 = augmenter.combine_datasets(augmented_2, method='concat')
    print(f"\n方法2最终数据集: {combined_2.shape}")
    
    # 方法3: KNN插值
    augmented_3 = augmenter.method3_knn_imputation(k=5)
    combined_3 = augmenter.combine_datasets(augmented_3, method='concat')
    print(f"\n方法3最终数据集: {combined_3.shape}")
    
    # 方法4: SMOTE类合成
    synthetic_data = augmenter.method4_smote_like_synthesis(n_synthetic=10000)
    combined_4 = augmenter.combine_datasets(synthetic_data, method='concat')
    print(f"\n方法4最终数据集: {combined_4.shape}")
    
    print("\n" + "="*70)
    print("所有方法执行完成！")
    print("="*70)
    
    # 保存结果
    print("\n保存结果...")
    combined_1.to_csv('augmented_method1.csv', index=False)
    combined_2.to_csv('augmented_method2.csv', index=False)
    combined_3.to_csv('augmented_method3.csv', index=False)
    combined_4.to_csv('augmented_method4.csv', index=False)
    print("  ✓ 结果已保存")


if __name__ == '__main__':
    main()



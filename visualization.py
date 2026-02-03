"""
可视化工具：分析和展示数据扩充效果
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class DataVisualization:
    """数据可视化类"""
    
    def __init__(self, small_data, augmented_data, common_features, 
                 gender_col='gender', missing_features=None):
        self.small_data = small_data
        self.augmented_data = augmented_data
        self.common_features = common_features
        self.gender_col = gender_col
        self.missing_features = missing_features or []
    
    def plot_feature_distribution(self, features=None, save_path=None):
        """
        绘制特征分布对比图
        """
        if features is None:
            features = self.common_features[:5]  # 默认显示前5个特征
        
        n_features = len(features)
        fig, axes = plt.subplots(n_features, 2, figsize=(12, 3*n_features))
        
        if n_features == 1:
            axes = axes.reshape(1, -1)
        
        for i, feature in enumerate(features):
            # 原始小数据集
            axes[i, 0].hist(self.small_data[feature], bins=50, alpha=0.7, 
                           color='blue', edgecolor='black')
            axes[i, 0].set_title(f'{feature} - 原始小数据集')
            axes[i, 0].set_xlabel('值')
            axes[i, 0].set_ylabel('频数')
            
            # 扩充后的数据集
            axes[i, 1].hist(self.augmented_data[feature], bins=50, alpha=0.7, 
                           color='green', edgecolor='black')
            axes[i, 1].set_title(f'{feature} - 扩充后数据集')
            axes[i, 1].set_xlabel('值')
            axes[i, 1].set_ylabel('频数')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 特征分布图已保存: {save_path}")
        
        plt.show()
    
    def plot_gender_distribution(self, save_path=None):
        """
        绘制性别分布对比图
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 原始小数据集
        gender_counts_small = self.small_data[self.gender_col].value_counts()
        axes[0].bar(gender_counts_small.index.astype(str), gender_counts_small.values, 
                   color='skyblue', edgecolor='black')
        axes[0].set_title('原始小数据集 - 性别分布')
        axes[0].set_xlabel('性别')
        axes[0].set_ylabel('样本数')
        axes[0].grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for i, v in enumerate(gender_counts_small.values):
            axes[0].text(i, v + 50, str(v), ha='center', va='bottom')
        
        # 扩充后的数据集
        gender_counts_aug = self.augmented_data[self.gender_col].value_counts()
        axes[1].bar(gender_counts_aug.index.astype(str), gender_counts_aug.values, 
                   color='lightgreen', edgecolor='black')
        axes[1].set_title('扩充后数据集 - 性别分布')
        axes[1].set_xlabel('性别')
        axes[1].set_ylabel('样本数')
        axes[1].grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for i, v in enumerate(gender_counts_aug.values):
            axes[1].text(i, v + 500, str(v), ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 性别分布图已保存: {save_path}")
        
        plt.show()
    
    def plot_pca_visualization(self, save_path=None):
        """
        使用PCA降维可视化数据分布
        """
        print("  - 执行PCA降维...")
        
        # 准备数据
        X_small = self.small_data[self.common_features].values
        X_aug = self.augmented_data[self.common_features].values
        
        # PCA降维到2维
        pca = PCA(n_components=2)
        X_small_pca = pca.fit_transform(X_small)
        X_aug_pca = pca.transform(X_aug)
        
        # 绘图
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 原始小数据集
        ax.scatter(X_small_pca[:, 0], X_small_pca[:, 1], 
                  c='blue', alpha=0.5, s=20, label='原始小数据集', edgecolors='none')
        
        # 扩充的数据（排除原始小数据集）
        n_small = len(X_small)
        X_new_pca = X_aug_pca[n_small:]
        ax.scatter(X_new_pca[:, 0], X_new_pca[:, 1], 
                  c='green', alpha=0.3, s=10, label='扩充数据', edgecolors='none')
        
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} 方差)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} 方差)')
        ax.set_title('PCA可视化 - 数据分布对比')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ PCA可视化图已保存: {save_path}")
        
        plt.show()
    
    def plot_tsne_visualization(self, n_samples=2000, save_path=None):
        """
        使用t-SNE降维可视化数据分布
        """
        print(f"  - 执行t-SNE降维 (采样{n_samples}个样本)...")
        
        # 采样以加快速度
        small_sample = self.small_data.sample(
            n=min(n_samples//2, len(self.small_data)), random_state=42
        )
        aug_sample = self.augmented_data.sample(
            n=min(n_samples//2, len(self.augmented_data)), random_state=42
        )
        
        X_small = small_sample[self.common_features].values
        X_aug = aug_sample[self.common_features].values
        
        # 合并数据
        X_combined = np.vstack([X_small, X_aug])
        labels = ['原始'] * len(X_small) + ['扩充'] * len(X_aug)
        
        # t-SNE降维
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne = tsne.fit_transform(X_combined)
        
        # 绘图
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = {'原始': 'blue', '扩充': 'green'}
        for label in ['原始', '扩充']:
            mask = np.array(labels) == label
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                      c=colors[label], alpha=0.5, s=20, 
                      label=f'{label}数据', edgecolors='none')
        
        ax.set_xlabel('t-SNE 维度 1')
        ax.set_ylabel('t-SNE 维度 2')
        ax.set_title('t-SNE可视化 - 数据分布对比')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ t-SNE可视化图已保存: {save_path}")
        
        plt.show()
    
    def plot_correlation_heatmap(self, features=None, save_path=None):
        """
        绘制特征相关性热图
        """
        if features is None:
            features = self.common_features[:20]  # 默认显示前20个特征
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # 原始小数据集
        corr_small = self.small_data[features].corr()
        sns.heatmap(corr_small, ax=axes[0], cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        axes[0].set_title('原始小数据集 - 特征相关性')
        
        # 扩充后的数据集
        corr_aug = self.augmented_data[features].corr()
        sns.heatmap(corr_aug, ax=axes[1], cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        axes[1].set_title('扩充后数据集 - 特征相关性')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 相关性热图已保存: {save_path}")
        
        plt.show()
    
    def plot_missing_features_comparison(self, save_path=None):
        """
        对比缺失特征的预测效果
        """
        if not self.missing_features:
            print("  ⚠ 没有缺失特征需要对比")
            return
        
        n_features = len(self.missing_features)
        fig, axes = plt.subplots(n_features, 1, figsize=(10, 3*n_features))
        
        if n_features == 1:
            axes = [axes]
        
        for i, feature in enumerate(self.missing_features):
            # 原始小数据集
            axes[i].hist(self.small_data[feature], bins=30, alpha=0.6, 
                        color='blue', label='原始小数据集', edgecolor='black')
            
            # 扩充后的数据集（仅新增部分）
            n_small = len(self.small_data)
            new_data = self.augmented_data.iloc[n_small:]
            axes[i].hist(new_data[feature], bins=30, alpha=0.6, 
                        color='green', label='预测值', edgecolor='black')
            
            axes[i].set_title(f'{feature} - 分布对比')
            axes[i].set_xlabel('值')
            axes[i].set_ylabel('频数')
            axes[i].legend()
            axes[i].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 缺失特征对比图已保存: {save_path}")
        
        plt.show()
    
    def generate_report(self, output_dir='./visualization_results'):
        """
        生成完整的可视化报告
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*70)
        print("生成可视化报告")
        print("="*70)
        
        # 1. 特征分布
        print("\n1. 特征分布对比...")
        self.plot_feature_distribution(
            features=self.common_features[:5],
            save_path=f'{output_dir}/feature_distribution.png'
        )
        
        # 2. 性别分布
        print("\n2. 性别分布对比...")
        self.plot_gender_distribution(
            save_path=f'{output_dir}/gender_distribution.png'
        )
        
        # 3. PCA可视化
        print("\n3. PCA可视化...")
        self.plot_pca_visualization(
            save_path=f'{output_dir}/pca_visualization.png'
        )
        
        # 4. t-SNE可视化
        print("\n4. t-SNE可视化...")
        self.plot_tsne_visualization(
            save_path=f'{output_dir}/tsne_visualization.png'
        )
        
        # 5. 相关性热图
        print("\n5. 特征相关性热图...")
        self.plot_correlation_heatmap(
            save_path=f'{output_dir}/correlation_heatmap.png'
        )
        
        # 6. 缺失特征对比
        if self.missing_features:
            print("\n6. 缺失特征对比...")
            self.plot_missing_features_comparison(
                save_path=f'{output_dir}/missing_features_comparison.png'
            )
        
        print("\n" + "="*70)
        print(f"✓ 可视化报告已生成，保存在: {output_dir}")
        print("="*70)


def visualize_example():
    """示例：可视化数据扩充效果"""
    
    from data_augmentation import create_example_datasets, DataAugmentation
    
    print("创建示例数据...")
    small_data, large_data = create_example_datasets()
    
    common_features = [f'feature_{i}' for i in range(60)]
    missing_features = [f'missing_feature_{i}' for i in range(8)]
    gender_col = 'gender'
    
    # 执行数据扩充
    print("\n执行数据扩充...")
    augmenter = DataAugmentation(
        small_data=small_data,
        large_data=large_data,
        common_features=common_features,
        gender_col=gender_col,
        missing_features=missing_features
    )
    
    augmenter.align_features()
    augmented_large = augmenter.method1_predict_missing_features()
    final_dataset = augmenter.combine_datasets(augmented_large, method='concat')
    
    # 可视化
    print("\n开始可视化...")
    visualizer = DataVisualization(
        small_data=small_data,
        augmented_data=final_dataset,
        common_features=common_features,
        gender_col=gender_col,
        missing_features=missing_features
    )
    
    # 生成完整报告
    visualizer.generate_report()


if __name__ == '__main__':
    visualize_example()



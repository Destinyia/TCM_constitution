"""
高级功能：深度学习方法和更多扩充策略
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class AdvancedDataAugmentation:
    """高级数据扩充方法"""
    
    def __init__(self, small_data, large_data, common_features, 
                 gender_col='gender', missing_features=None):
        self.small_data = small_data.copy()
        self.large_data = large_data.copy()
        self.common_features = common_features
        self.gender_col = gender_col
        self.missing_features = missing_features or []
        
    def method5_autoencoder_transfer(self, encoding_dim=32, epochs=50):
        """
        方法5: 自编码器迁移学习
        使用自编码器学习共同特征的低维表示，然后预测缺失特征
        
        需要安装: pip install tensorflow
        """
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers
        except ImportError:
            print("错误: 需要安装 tensorflow")
            print("运行: pip install tensorflow")
            return None
        
        print(f"\n方法5: 自编码器迁移学习 (编码维度={encoding_dim})...")
        
        # 准备数据
        X_small = self.small_data[self.common_features].values
        X_large = self.large_data[self.common_features].values
        
        # 标准化
        scaler = StandardScaler()
        X_small_scaled = scaler.fit_transform(X_small)
        X_large_scaled = scaler.transform(X_large)
        
        # 构建自编码器
        input_dim = len(self.common_features)
        
        # 编码器
        encoder_input = keras.Input(shape=(input_dim,))
        encoded = layers.Dense(128, activation='relu')(encoder_input)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.Dense(encoding_dim, activation='relu')(encoded)
        
        # 解码器
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.Dense(input_dim, activation='linear')(decoded)
        
        # 自编码器模型
        autoencoder = keras.Model(encoder_input, decoded)
        autoencoder.compile(optimizer='adam', loss='mse')
        
        # 训练自编码器（在两个数据集上）
        print("  - 训练自编码器...")
        X_combined = np.vstack([X_small_scaled, X_large_scaled])
        
        autoencoder.fit(
            X_combined, X_combined,
            epochs=epochs,
            batch_size=256,
            shuffle=True,
            validation_split=0.1,
            verbose=0
        )
        
        # 提取编码器
        encoder = keras.Model(encoder_input, encoded)
        
        # 获取编码表示
        small_encoded = encoder.predict(X_small_scaled, verbose=0)
        large_encoded = encoder.predict(X_large_scaled, verbose=0)
        
        # 使用编码表示预测缺失特征
        print("  - 基于编码表示预测缺失特征...")
        
        augmented_large = self.large_data.copy()
        
        # 预测性别
        from sklearn.ensemble import RandomForestClassifier
        y_gender = self.small_data[self.gender_col].values
        
        gender_model = RandomForestClassifier(n_estimators=100, random_state=42)
        gender_model.fit(small_encoded, y_gender)
        predicted_gender = gender_model.predict(large_encoded)
        augmented_large[self.gender_col] = predicted_gender
        
        # 预测其他缺失特征
        from sklearn.ensemble import RandomForestRegressor
        
        for feature in self.missing_features:
            y_feature = self.small_data[feature].values
            
            feature_model = RandomForestRegressor(n_estimators=100, random_state=42)
            feature_model.fit(small_encoded, y_feature)
            predicted_feature = feature_model.predict(large_encoded)
            augmented_large[feature] = predicted_feature
        
        print(f"  ✓ 自编码器方法完成: {augmented_large.shape}")
        return augmented_large
    
    def method6_gan_synthesis(self, n_synthetic=10000, epochs=100):
        """
        方法6: GAN生成对抗网络
        使用GAN生成新的合成样本
        
        需要安装: pip install tensorflow
        """
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers
        except ImportError:
            print("错误: 需要安装 tensorflow")
            return None
        
        print(f"\n方法6: GAN生成 (生成{n_synthetic}个样本)...")
        
        # 准备数据
        all_features = self.common_features + [self.gender_col] + self.missing_features
        X_train = self.small_data[all_features].values
        
        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        data_dim = X_train_scaled.shape[1]
        latent_dim = 32
        
        # 生成器
        def build_generator():
            model = keras.Sequential([
                layers.Dense(64, activation='relu', input_dim=latent_dim),
                layers.BatchNormalization(),
                layers.Dense(128, activation='relu'),
                layers.BatchNormalization(),
                layers.Dense(256, activation='relu'),
                layers.BatchNormalization(),
                layers.Dense(data_dim, activation='tanh')
            ])
            return model
        
        # 判别器
        def build_discriminator():
            model = keras.Sequential([
                layers.Dense(256, activation='relu', input_dim=data_dim),
                layers.Dropout(0.3),
                layers.Dense(128, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(1, activation='sigmoid')
            ])
            return model
        
        # 构建GAN
        generator = build_generator()
        discriminator = build_discriminator()
        
        discriminator.compile(
            optimizer=keras.optimizers.Adam(0.0002, 0.5),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # GAN模型
        discriminator.trainable = False
        gan_input = keras.Input(shape=(latent_dim,))
        generated_data = generator(gan_input)
        gan_output = discriminator(generated_data)
        gan = keras.Model(gan_input, gan_output)
        gan.compile(optimizer=keras.optimizers.Adam(0.0002, 0.5), 
                   loss='binary_crossentropy')
        
        # 训练GAN
        print("  - 训练GAN...")
        batch_size = 128
        
        for epoch in range(epochs):
            # 训练判别器
            idx = np.random.randint(0, X_train_scaled.shape[0], batch_size)
            real_data = X_train_scaled[idx]
            
            noise = np.random.normal(0, 1, (batch_size, latent_dim))
            fake_data = generator.predict(noise, verbose=0)
            
            d_loss_real = discriminator.train_on_batch(
                real_data, np.ones((batch_size, 1))
            )
            d_loss_fake = discriminator.train_on_batch(
                fake_data, np.zeros((batch_size, 1))
            )
            
            # 训练生成器
            noise = np.random.normal(0, 1, (batch_size, latent_dim))
            g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))
            
            if epoch % 20 == 0:
                print(f"    Epoch {epoch}/{epochs} - D Loss: {d_loss_real[0]:.4f}, G Loss: {g_loss:.4f}")
        
        # 生成合成数据
        print("  - 生成合成样本...")
        noise = np.random.normal(0, 1, (n_synthetic, latent_dim))
        synthetic_data = generator.predict(noise, verbose=0)
        
        # 反标准化
        synthetic_data = scaler.inverse_transform(synthetic_data)
        
        # 转换为DataFrame
        synthetic_df = pd.DataFrame(synthetic_data, columns=all_features)
        
        print(f"  ✓ GAN生成完成: {synthetic_df.shape}")
        return synthetic_df
    
    def method7_variational_autoencoder(self, latent_dim=16, n_synthetic=10000, epochs=50):
        """
        方法7: 变分自编码器 (VAE)
        使用VAE学习数据分布并生成新样本
        
        需要安装: pip install tensorflow
        """
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers
        except ImportError:
            print("错误: 需要安装 tensorflow")
            return None
        
        print(f"\n方法7: 变分自编码器 (潜在维度={latent_dim})...")
        
        # 准备数据
        all_features = self.common_features + [self.gender_col] + self.missing_features
        X_train = self.small_data[all_features].values
        
        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        original_dim = X_train_scaled.shape[1]
        
        # 采样层
        class Sampling(layers.Layer):
            def call(self, inputs):
                z_mean, z_log_var = inputs
                batch = tf.shape(z_mean)[0]
                dim = tf.shape(z_mean)[1]
                epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
                return z_mean + tf.exp(0.5 * z_log_var) * epsilon
        
        # 编码器
        encoder_inputs = keras.Input(shape=(original_dim,))
        x = layers.Dense(128, activation='relu')(encoder_inputs)
        x = layers.Dense(64, activation='relu')(x)
        z_mean = layers.Dense(latent_dim, name='z_mean')(x)
        z_log_var = layers.Dense(latent_dim, name='z_log_var')(x)
        z = Sampling()([z_mean, z_log_var])
        encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')
        
        # 解码器
        latent_inputs = keras.Input(shape=(latent_dim,))
        x = layers.Dense(64, activation='relu')(latent_inputs)
        x = layers.Dense(128, activation='relu')(x)
        decoder_outputs = layers.Dense(original_dim, activation='linear')(x)
        decoder = keras.Model(latent_inputs, decoder_outputs, name='decoder')
        
        # VAE模型
        class VAE(keras.Model):
            def __init__(self, encoder, decoder, **kwargs):
                super(VAE, self).__init__(**kwargs)
                self.encoder = encoder
                self.decoder = decoder
                self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
                self.reconstruction_loss_tracker = keras.metrics.Mean(
                    name="reconstruction_loss"
                )
                self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
            
            @property
            def metrics(self):
                return [
                    self.total_loss_tracker,
                    self.reconstruction_loss_tracker,
                    self.kl_loss_tracker,
                ]
            
            def train_step(self, data):
                with tf.GradientTape() as tape:
                    z_mean, z_log_var, z = self.encoder(data)
                    reconstruction = self.decoder(z)
                    reconstruction_loss = tf.reduce_mean(
                        tf.reduce_sum(
                            keras.losses.mean_squared_error(data, reconstruction)
                        )
                    )
                    kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
                    kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
                    total_loss = reconstruction_loss + kl_loss
                
                grads = tape.gradient(total_loss, self.trainable_weights)
                self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
                self.total_loss_tracker.update_state(total_loss)
                self.reconstruction_loss_tracker.update_state(reconstruction_loss)
                self.kl_loss_tracker.update_state(kl_loss)
                return {
                    "loss": self.total_loss_tracker.result(),
                    "reconstruction_loss": self.reconstruction_loss_tracker.result(),
                    "kl_loss": self.kl_loss_tracker.result(),
                }
        
        vae = VAE(encoder, decoder)
        vae.compile(optimizer=keras.optimizers.Adam())
        
        # 训练VAE
        print("  - 训练VAE...")
        vae.fit(X_train_scaled, epochs=epochs, batch_size=128, verbose=0)
        
        # 生成新样本
        print("  - 生成合成样本...")
        z_sample = np.random.normal(0, 1, (n_synthetic, latent_dim))
        synthetic_data = decoder.predict(z_sample, verbose=0)
        
        # 反标准化
        synthetic_data = scaler.inverse_transform(synthetic_data)
        
        # 转换为DataFrame
        synthetic_df = pd.DataFrame(synthetic_data, columns=all_features)
        
        print(f"  ✓ VAE生成完成: {synthetic_df.shape}")
        return synthetic_df
    
    def method8_conditional_generation(self, condition_col='gender'):
        """
        方法8: 条件生成
        基于性别等条件变量，分别生成不同组的数据
        """
        print(f"\n方法8: 条件生成 (条件变量={condition_col})...")
        
        from sklearn.mixture import GaussianMixture
        
        augmented_large = self.large_data.copy()
        
        # 先预测条件变量（性别）
        from sklearn.ensemble import RandomForestClassifier
        
        X_small = self.small_data[self.common_features].values
        y_condition = self.small_data[condition_col].values
        
        condition_model = RandomForestClassifier(n_estimators=100, random_state=42)
        condition_model.fit(X_small, y_condition)
        
        X_large = self.large_data[self.common_features].values
        predicted_condition = condition_model.predict(X_large)
        augmented_large[condition_col] = predicted_condition
        
        # 对每个条件值，使用高斯混合模型
        unique_conditions = self.small_data[condition_col].unique()
        
        for condition_val in unique_conditions:
            print(f"  - 处理条件: {condition_val}")
            
            # 该条件下的小数据集样本
            small_condition = self.small_data[
                self.small_data[condition_col] == condition_val
            ]
            
            # 该条件下的大数据集样本
            large_condition_idx = augmented_large[condition_col] == condition_val
            
            if self.missing_features:
                # 训练高斯混合模型
                gmm = GaussianMixture(
                    n_components=3, 
                    covariance_type='full', 
                    random_state=42
                )
                
                missing_data = small_condition[self.missing_features].values
                gmm.fit(missing_data)
                
                # 生成新样本
                n_samples = large_condition_idx.sum()
                generated = gmm.sample(n_samples)[0]
                
                # 填充
                for i, feature in enumerate(self.missing_features):
                    augmented_large.loc[large_condition_idx, feature] = generated[:, i]
        
        print(f"  ✓ 条件生成完成: {augmented_large.shape}")
        return augmented_large


def compare_all_methods():
    """比较所有方法的效果"""
    
    print("\n" + "="*70)
    print("方法对比分析")
    print("="*70)
    
    # 创建示例数据
    from data_augmentation import create_example_datasets
    small_data, large_data = create_example_datasets()
    
    common_features = [f'feature_{i}' for i in range(60)]
    missing_features = [f'missing_feature_{i}' for i in range(8)]
    gender_col = 'gender'
    
    # 初始化
    augmenter = AdvancedDataAugmentation(
        small_data=small_data,
        large_data=large_data[:1000],  # 使用子集加快速度
        common_features=common_features,
        gender_col=gender_col,
        missing_features=missing_features
    )
    
    results = {}
    
    # 方法5: 自编码器
    try:
        result = augmenter.method5_autoencoder_transfer(epochs=20)
        if result is not None:
            results['Autoencoder'] = result
    except Exception as e:
        print(f"方法5失败: {e}")
    
    # 方法8: 条件生成
    try:
        result = augmenter.method8_conditional_generation()
        results['Conditional'] = result
    except Exception as e:
        print(f"方法8失败: {e}")
    
    print("\n" + "="*70)
    print("对比完成")
    print("="*70)
    
    return results


if __name__ == '__main__':
    compare_all_methods()



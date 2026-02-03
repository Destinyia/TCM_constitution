import pickle

ckpt = pickle.load(open('./datasets/mask_order_checkpoint.pkl', 'rb'))
print(f"检查点进度: {ckpt['last_idx']+1}/{ckpt['n_samples']} ({(ckpt['last_idx']+1)/ckpt['n_samples']*100:.1f}%)")
print(f"保存时间: {ckpt['timestamp']}")
print(f"特征数: {ckpt['n_features']}")
print(f"已完成样本: {ckpt['last_idx']+1}")
print(f"剩余样本: {ckpt['n_samples'] - ckpt['last_idx'] - 1}")

import pandas as pd
import numpy as np
import os
import multiprocessing as mp
import signal
import time
from DMDataset import DMDataset

# 全局变量用于控制进程终止
stop_signal = mp.Value('b', False)

def init_worker():
    """初始化工作进程，忽略Ctrl+C信号"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def should_stop():
    """检查是否应该停止处理"""
    return stop_signal.value

def process_single_split(args):
    """
    处理单个数据分片 - 包装函数，用于多进程
    """
    split_file, output_dir, resume = args
    return _process_single_split(split_file, output_dir, resume)

def _process_single_split(split_file, output_dir='./split_results', resume=True):
    """
    处理单个数据分片 - 实际实现
    """
    # 从文件名提取起止索引
    basename = os.path.basename(split_file)
    start_idx = int(basename.split('_')[2])
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 输出文件路径
    output_file = os.path.join(output_dir, f"sequences_{start_idx:04d}.csv")
    progress_file = os.path.join(output_dir, f"progress_{start_idx:04d}.txt")
    
    # 加载数据集
    try:
        dataset = DMDataset(split_file)
        total_samples = len(dataset)
        # 获取原始索引
        original_indices = dataset.df.index.tolist()
    except Exception as e:
        print(f"分片 {start_idx}: 加载数据集失败: {e}")
        return None
    
    # 如果启用了断点续传且输出文件存在，则加载已有进度
    if resume and os.path.exists(output_file) and os.path.exists(progress_file):
        try:
            # 读取进度
            with open(progress_file, 'r') as f:
                last_processed_idx = int(f.read().strip())
            
            # 读取已有的序列数据，保留索引
            sequences_df = pd.read_csv(output_file, index_col=0)
            processed_count = len(sequences_df)
            
            print(f"分片 {start_idx}: 从进度 {last_processed_idx} 继续，已处理 {processed_count}/{total_samples} 个样本")
            
            # 找到从哪个原始索引开始继续处理
            if last_processed_idx < len(original_indices):
                start_original_idx = last_processed_idx
            else:
                start_original_idx = 0
                
        except Exception as e:
            print(f"分片 {start_idx}: 读取进度文件失败: {e}，从头开始处理")
            start_original_idx = 0
            sequences_df = pd.DataFrame(columns=[f'Step_{i}' for i in range(68)])
    else:
        start_original_idx = 0
        sequences_df = pd.DataFrame(columns=[f'Step_{i}' for i in range(68)])
        print(f"分片 {start_idx}: 从头开始处理所有 {total_samples} 个样本")
    
    # 使用原始索引遍历样本
    for idx_position in range(start_original_idx, total_samples):
        # 检查是否应该停止
        if should_stop():
            print(f"分片 {start_idx}: 收到停止信号，中断处理")
            break
            
        original_index = original_indices[idx_position]
        try:
            # 每处理10个样本打印一次进度
            if idx_position % 10 == 0 or idx_position == total_samples - 1:
                print(f"分片 {start_idx}: 正在处理样本 {idx_position+1}/{total_samples} (原始索引: {original_index}) ({((idx_position+1)/total_samples)*100:.1f}%)")
            
            # 获取当前样本的归一化数据
            sample_data = dataset.scaled_data[idx_position]
            
            # 初始化已知特征掩码：0表示未知，-1表示已知
            known_mask = np.zeros(68, dtype=np.int32)
            acquisition_sequence = []
            
            # 从第0维开始
            current_dim = 0
            known_mask[current_dim] = -1
            acquisition_sequence.append(current_dim)
            
            # 逐步选择下一个信息增益最大的维度
            for step in range(1, 68):
                # 检查是否应该停止
                if should_stop():
                    break
                    
                # 获取下一个最佳特征
                best_features = dataset.get_next_best_feature(
                    sample=sample_data,
                    known_mask=known_mask,
                    top_k=1,
                    min_samples=5,
                    similarity_threshold=0.95
                )
                
                if best_features:
                    next_dim, _, _ = best_features[0]
                    known_mask[next_dim] = -1
                    acquisition_sequence.append(next_dim)
                else:
                    # 如果没有找到最佳特征，选择第一个未知维度
                    unknown_dims = np.where(known_mask == 0)[0]
                    if len(unknown_dims) > 0:
                        next_dim = unknown_dims[0]
                        known_mask[next_dim] = -1
                        acquisition_sequence.append(next_dim)
                    else:
                        break
            
            # 如果被中断，跳出循环
            if should_stop():
                print(f"分片 {start_idx}: 收到停止信号，中断处理")
                break
            
            # 创建新样本的DataFrame，使用原始索引
            new_sample_df = pd.DataFrame([acquisition_sequence], 
                                       columns=[f'Step_{i}' for i in range(68)],
                                       index=[original_index])
            
            # 如果这是新样本（不是续传的），直接追加
            if original_index not in sequences_df.index:
                sequences_df = pd.concat([sequences_df, new_sample_df])
            else:
                # 如果是续传的样本，替换已有行（修复可能损坏的数据）
                sequences_df.loc[original_index] = acquisition_sequence
            
            # 实时保存进度
            sequences_df.to_csv(output_file, index_label='Sample_Index')
            
            # 更新进度文件（保存位置索引，不是原始索引）
            with open(progress_file, 'w') as f:
                f.write(str(idx_position + 1))
                
        except Exception as e:
            print(f"\n分片 {start_idx} 样本 {original_index} 处理出错: {e}")
            # 即使出错也保存当前进度
            sequences_df.to_csv(output_file, index_label='Sample_Index')
            with open(progress_file, 'w') as f:
                f.write(str(idx_position))
            print(f"分片 {start_idx}: 已保存到样本位置 {idx_position} 的进度")
            continue
    
    # 处理完成后清理进度文件
    if os.path.exists(progress_file):
        os.remove(progress_file)
    
    print(f"分片 {start_idx}: 处理完成，结果保存到 {output_file}")
    
    return output_file

def process_all_splits_parallel(split_dir='./split_datasets', output_dir='./split_results', n_processes=None):
    """
    使用多进程处理所有分片，支持Ctrl+C中断
    """
    # 获取所有分片文件
    split_files = [os.path.join(split_dir, f) for f in os.listdir(split_dir) 
                  if f.startswith('体质_split_') and f.endswith('.csv')]
    
    if not split_files:
        print("未找到分片文件，请先运行拆分脚本")
        return
    
    # 按起始索引排序
    split_files.sort(key=lambda x: int(os.path.basename(x).split('_')[2]))
    
    print(f"找到 {len(split_files)} 个分片文件")
    
    # 设置进程数
    if n_processes is None:
        n_processes = min(len(split_files), mp.cpu_count())
    
    print(f"使用 {n_processes} 个进程并行处理")
    print("提示: 按 Ctrl+C 可以中断处理过程")
    
    # 准备参数
    params = [(split_file, output_dir, True) for split_file in split_files]
    
    try:
        # 使用进程池并行处理，设置初始化函数
        with mp.Pool(processes=n_processes, initializer=init_worker) as pool:
            # 使用map_async以便能够中断
            async_result = pool.map_async(process_single_split, params)
            
            # 等待结果，但可以响应Ctrl+C
            while not async_result.ready():
                try:
                    # 等待1秒，这样可以检查键盘中断
                    async_result.wait(1)
                except mp.TimeoutError:
                    # 超时是正常的，继续等待
                    pass
                
            results = async_result.get()
            
        print("所有分片处理完成")
        return results
        
    except KeyboardInterrupt:
        print("\n收到中断信号，正在停止所有进程...")
        global stop_signal
        stop_signal.value = True
        
        # 等待一段时间让进程安全退出
        print("等待进程安全退出...")
        time.sleep(2)
        
        # 强制终止进程池
        pool.terminate()
        pool.join()
        
        print("所有进程已停止")
        return None

def process_all_splits_sequential(split_dir='./split_datasets', output_dir='./split_results'):
    """
    顺序处理所有分片（如果多进程有问题，使用此版本）
    """
    # 获取所有分片文件
    split_files = [os.path.join(split_dir, f) for f in os.listdir(split_dir) 
                  if f.startswith('体质_split_') and f.endswith('.csv')]
    
    if not split_files:
        print("未找到分片文件，请先运行拆分脚本")
        return
    
    # 按起始索引排序
    split_files.sort(key=lambda x: int(os.path.basename(x).split('_')[2]))
    
    print(f"找到 {len(split_files)} 个分片文件，将顺序处理")
    print("提示: 按 Ctrl+C 可以中断处理过程")
    
    results = []
    try:
        for split_file in split_files:
            print(f"\n开始处理: {os.path.basename(split_file)}")
            result = _process_single_split(split_file, output_dir, True)
            results.append(result)
            print(f"完成处理: {os.path.basename(split_file)}")
            
    except KeyboardInterrupt:
        print("\n收到中断信号，停止处理")
        return results
    
    print("所有分片处理完成")
    return results

if __name__ == '__main__':
    # 尝试多进程处理，如果失败则使用顺序处理
    try:
        print("尝试多进程处理...")
        results = process_all_splits_parallel(n_processes=4)
    except Exception as e:
        print(f"多进程处理失败: {e}")
        print("回退到顺序处理...")
        results = process_all_splits_sequential()
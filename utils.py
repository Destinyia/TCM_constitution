import os
import torch
import pandas as pd


class AverageMeter(object):
    """
    Computes and stores the average and current value
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class Metrics(object):
    def __init__(self, tag, log_dir, keys, writer):
        self.tag = tag
        self.keys = keys
        self.data = {k:AverageMeter() for k in keys}
        self.writer = writer
        with open(os.path.join(log_dir, '%s.csv'%tag), 'w') as f:
            f.write(','.join(['epoch'] + keys) + '\n')
        
    def __len__(self):
        return len(self.dict)
    
    def __getitem__(self, key):
        return self.data.get(key, AverageMeter()).avg

    def reset(self):
        for k in self.keys:
            self.data[k].reset()
    
    def update(self, items, n=1):
        for k, v in items.items():
            self.data[k].update(v, n)
    
    def overwrite(self, items, n=1):
        for k, v in items.items():
            self.data[k].reset()
            self.data[k].update(v, n)
    
    def show(self):
        msg = ""
        for k in self.keys:
            msg = msg + f" | {k}:{self.data[k].avg:.6f}"
        return msg
            
    def write(self, step=0):
        for k in self.keys:
            self.writer.add_scalar(tag="%s/%s" % (self.tag, k), scalar_value=self.data[k].avg, global_step=step)
            
def save_epoch_metrics(metrics_dict, epoch, file_path='training_metrics.csv'):
    df = pd.DataFrame(metrics_dict, index=[epoch])
    if not os.path.isfile(file_path):
        df.to_csv(file_path, mode='w', header=True)
    else:
        df.to_csv(file_path, mode='a', header=False)

def save_model_checkpoint(epoch, model, optimizer, file_path='model_checkpoint.pth'):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, file_path)
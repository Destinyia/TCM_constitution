"""监控 Transformer Stage1 训练的 best checkpoint（不打断训练）。

用法：
  python monitor_transformer_stage1.py --path ./runs/best_transformer_stage1.pth --interval 60

说明：
- 该脚本只做 torch.load 读取与打印，不会占用GPU。
- 适合在另一个终端窗口里长时间运行，观察 best 指标是否在提升。
"""

import argparse
import os
import time

import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=str, default="./runs/best_transformer_stage1.pth")
    p.add_argument("--interval", type=int, default=60)
    return p.parse_args()


def fmt(v):
    try:
        return f"{float(v):.4f}"
    except Exception:
        return str(v)


def main():
    args = parse_args()

    last_epoch = None
    while True:
        if not os.path.exists(args.path):
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "WAIT", args.path)
            time.sleep(args.interval)
            continue

        try:
            ckpt = torch.load(args.path, map_location="cpu")
        except Exception as e:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "LOAD_FAIL", repr(e))
            time.sleep(args.interval)
            continue

        epoch = ckpt.get("epoch")
        if epoch != last_epoch:
            print("=" * 70)
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "best updated")
            print("epoch:", epoch)
            print("main_ks:", ckpt.get("main_ks"))
            print("main_metric(test_cls_acc):", fmt(ckpt.get("test_cls_acc")))
            ev = ckpt.get("eval_results", {})
            for k in sorted(ev.keys()):
                r = ev[k]
                print(
                    "known=%s cls_acc=%s mse_unknown=%s mae_unknown=%s"
                    % (k, fmt(r.get("cls_acc")), fmt(r.get("mse_unknown")), fmt(r.get("mae_unknown")))
                )
            last_epoch = epoch
        else:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "no change (epoch=%s)" % epoch)

        time.sleep(args.interval)


if __name__ == "__main__":
    main()

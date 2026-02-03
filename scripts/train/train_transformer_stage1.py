"""
训练 Transformer 缺失值预测模型（Stage 1）

目标：
- 在输入存在缺失（未知维=-1、mask=0）的情况下，学习：
  1) 特征重构（重点提升未知维预测）
  2) 主体质分类（用 DMDataset.compute_constitution_scores 生成标签）

训练策略（参考 train_vqvae_imputation.py）：
1) 使用 mask_order.csv 选择前 n_known 个维度作为已知
2) 额外随机 mask 掉 n_random_mask 个维度（训练增强）
3) 多任务损失：recon_loss + cls_loss（未知维重构更高权重）

评估：
- 仅使用 mask_order（不加随机mask）
- 默认评估已知 [20, 34, 50, 67] 维

输出：
- 保存最佳模型到 ./runs/best_transformer_stage1.pth
"""

import os
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

from datasets.DMDataset import DMDataset
from models.transformer_imputation import TransformerImputation, count_parameters


# --------------------------
# Loss
# --------------------------
class FocalLoss(nn.Module):
    """Focal Loss用于解决类别不平衡问题"""

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=self.alpha, reduction="none")(inputs, targets)
        p = torch.softmax(inputs, dim=1)
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - p_t) ** self.gamma
        loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# --------------------------
# Dataset wrapper
# --------------------------
class MaskedDataset(Dataset):
    """支持mask_order的训练数据集（返回 x 与该样本的 mask_order）。"""

    def __init__(self, data: np.ndarray, mask_orders: np.ndarray):
        self.data = torch.FloatTensor(data)
        self.mask_orders = torch.LongTensor(mask_orders)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.mask_orders[idx]


def create_training_mask(mask_order: torch.Tensor, n_known: int, n_random_mask: int) -> torch.Tensor:
    """训练mask：前n_known已知 + 额外随机mask增强。"""
    d = len(mask_order)
    mask = (mask_order < n_known).float()

    if n_random_mask > 0:
        random_mask_indices = torch.randperm(d, device=mask_order.device)[:n_random_mask]
        mask[random_mask_indices] = 0

    return mask


def create_evaluation_mask(mask_order: torch.Tensor, n_known: int) -> torch.Tensor:
    """评估mask：仅使用mask_order。"""
    return (mask_order < n_known).float()


def apply_mask_to_input(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """将未知维设置为-1，已知维保留原值（假设原值已在0-1范围）。"""
    return x * mask + (-1.0) * (1.0 - mask)


@torch.no_grad()
def compute_true_constitution_labels(x_batch: torch.Tensor, dataset: DMDataset):
    """用DMDataset规则从（反归一化后的）特征计算主体质标签。"""
    constitution_names = [
        "阴虚质",
        "阳虚质",
        "气虚质",
        "痰湿质",
        "湿热质",
        "血瘀质",
        "特禀质",
        "气郁质",
        "平和质",
    ]

    x_np = x_batch.detach().cpu().numpy()

    true_labels = []
    for i in range(x_np.shape[0]):
        denorm_data = dataset.scaler.inverse_transform(x_np[i : i + 1])[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        dominant_const = result["dominant_constitution"]
        true_labels.append(constitution_names.index(dominant_const))

    return torch.LongTensor(true_labels).to(x_batch.device)


# --------------------------
# Train / Eval
# --------------------------
@dataclass
class TrainConfig:
    input_dim: int = 68
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 512
    dropout: float = 0.1

    batch_size: int = 128
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-5

    use_focal_loss: bool = True
    focal_gamma: float = 2.0

    alpha_recon: float = 1.0
    alpha_cls: float = 2.0
    unknown_recon_weight: float = 2.0

    n_known_range: tuple = (10, 60)
    n_random_mask_range: tuple = (0, 20)

    eval_n_known_list: tuple = (20, 34, 50, 67)
    train_ratio: float = 0.8

    seed: int = 42


def train_epoch(
    model: TransformerImputation,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    dataset: DMDataset,
    n_known_range,
    n_random_mask_range,
    alpha_recon: float,
    alpha_cls: float,
    unknown_recon_weight: float,
    class_weights=None,
    use_focal_loss: bool = True,
    focal_gamma: float = 2.0,
):
    model.train()
    total_losses = {"total_loss": 0.0, "recon_loss_all": 0.0, "recon_loss_unknown": 0.0, "cls_loss": 0.0}

    for batch_data, batch_mask_orders in tqdm(dataloader, desc="Training"):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)

        n_known = np.random.randint(n_known_range[0], n_known_range[1] + 1)
        n_random_mask = np.random.randint(n_random_mask_range[0], n_random_mask_range[1] + 1)

        batch_masks = torch.stack(
            [create_training_mask(order, n_known, n_random_mask) for order in batch_mask_orders]
        ).to(device)

        x_in = apply_mask_to_input(batch_data, batch_masks)

        true_labels = compute_true_constitution_labels(batch_data, dataset)

        x_recon, logits, _ = model(x_in, batch_masks)

        recon_loss_all = nn.MSELoss()(x_recon, batch_data)

        unknown_mask = 1.0 - batch_masks
        n_unknown = unknown_mask.sum()
        if n_unknown > 0:
            recon_loss_unknown = (
                nn.MSELoss(reduction="sum")(x_recon * unknown_mask, batch_data * unknown_mask)
                / (n_unknown + 1e-8)
            )
        else:
            recon_loss_unknown = torch.tensor(0.0, device=device)

        if use_focal_loss:
            cls_loss_fn = FocalLoss(alpha=class_weights, gamma=focal_gamma, reduction="mean")
            cls_loss = cls_loss_fn(logits, true_labels)
        elif class_weights is not None:
            cls_loss = nn.CrossEntropyLoss(weight=class_weights)(logits, true_labels)
        else:
            cls_loss = nn.CrossEntropyLoss()(logits, true_labels)

        total_loss = alpha_recon * (recon_loss_all + unknown_recon_weight * recon_loss_unknown) + alpha_cls * cls_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_losses["total_loss"] += float(total_loss.item())
        total_losses["recon_loss_all"] += float(recon_loss_all.item())
        total_losses["recon_loss_unknown"] += float(recon_loss_unknown.item())
        total_losses["cls_loss"] += float(cls_loss.item())

    for k in total_losses:
        total_losses[k] /= max(len(dataloader), 1)
    return total_losses


@torch.no_grad()
def evaluate(model: TransformerImputation, dataloader: DataLoader, dataset: DMDataset, device: torch.device, n_known_list):
    model.eval()

    results = {
        n_k: {"mse": 0.0, "mae": 0.0, "mse_unknown": 0.0, "mae_unknown": 0.0, "cls_acc": 0.0, "n_samples": 0}
        for n_k in n_known_list
    }

    for batch_data, batch_mask_orders in tqdm(dataloader, desc="Evaluating"):
        batch_data = batch_data.to(device)
        batch_mask_orders = batch_mask_orders.to(device)
        batch_size = batch_data.size(0)

        # 真实标签（与mask无关，只由真实完整样本计算）
        true_labels = compute_true_constitution_labels(batch_data, dataset)

        for n_k in n_known_list:
            batch_masks = torch.stack([create_evaluation_mask(order, n_k) for order in batch_mask_orders]).to(device)
            x_in = apply_mask_to_input(batch_data, batch_masks)

            x_recon, logits, _ = model(x_in, batch_masks)

            mse = nn.MSELoss()(x_recon, batch_data)
            mae = nn.L1Loss()(x_recon, batch_data)

            unknown_mask = 1.0 - batch_masks
            n_unknown = unknown_mask.sum()
            if n_unknown > 0:
                mse_unknown = nn.MSELoss(reduction="sum")(x_recon * unknown_mask, batch_data * unknown_mask) / n_unknown
                mae_unknown = nn.L1Loss(reduction="sum")(x_recon * unknown_mask, batch_data * unknown_mask) / n_unknown
            else:
                mse_unknown = torch.tensor(0.0, device=device)
                mae_unknown = torch.tensor(0.0, device=device)

            pred_labels = torch.argmax(logits, dim=1)
            cls_correct = (pred_labels == true_labels).sum().item()

            results[n_k]["mse"] += float(mse.item())
            results[n_k]["mae"] += float(mae.item())
            results[n_k]["mse_unknown"] += float(mse_unknown.item())
            results[n_k]["mae_unknown"] += float(mae_unknown.item())
            results[n_k]["cls_acc"] += float(cls_correct)
            results[n_k]["n_samples"] += int(batch_size)

    for n_k in n_known_list:
        n_samples = max(results[n_k]["n_samples"], 1)
        results[n_k]["mse"] /= max(len(dataloader), 1)
        results[n_k]["mae"] /= max(len(dataloader), 1)
        results[n_k]["mse_unknown"] /= max(len(dataloader), 1)
        results[n_k]["mae_unknown"] /= max(len(dataloader), 1)
        results[n_k]["cls_acc"] = results[n_k]["cls_acc"] / n_samples

    return results


def compute_class_weights(dataset: DMDataset, full_dataset: MaskedDataset, train_indices, device: torch.device):
    constitution_names = [
        "阴虚质",
        "阳虚质",
        "气虚质",
        "痰湿质",
        "湿热质",
        "血瘀质",
        "特禀质",
        "气郁质",
        "平和质",
    ]
    class_counts = {name: 0 for name in constitution_names}

    for idx in tqdm(train_indices, desc="Counting classes"):
        x, _ = full_dataset[idx]
        denorm_data = dataset.scaler.inverse_transform(x.numpy().reshape(1, -1))[0]
        result = dataset.compute_constitution_scores(denormalized_data=denorm_data)
        class_counts[result["dominant_constitution"]] += 1

    total_samples = sum(class_counts.values())
    class_weights = []
    for name in constitution_names:
        count = class_counts[name]
        if count > 0:
            weight = np.sqrt(total_samples / (len(constitution_names) * count))
        else:
            weight = 1.0
        class_weights.append(weight)

    mean_weight = float(np.mean(class_weights))
    class_weights = [w / mean_weight for w in class_weights]

    return torch.FloatTensor(class_weights).to(device), class_counts, constitution_names


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--data_xlsx", type=str, default="./datasets/体质.xlsx")
    p.add_argument("--mask_order_csv", type=str, default="./datasets/mask_order.csv")
    p.add_argument("--run_dir", type=str, default="./runs")
    p.add_argument("--save_name", type=str, default="best_transformer_stage1.pth")

    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)

    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--dim_feedforward", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--alpha_recon", type=float, default=1.0)
    p.add_argument("--alpha_cls", type=float, default=2.0)
    p.add_argument("--unknown_recon_weight", type=float, default=2.0)

    p.add_argument("--use_focal_loss", action="store_true", default=True)
    p.add_argument("--no_focal_loss", action="store_false", dest="use_focal_loss")
    p.add_argument("--focal_gamma", type=float, default=2.0)

    p.add_argument("--n_known_min", type=int, default=10)
    p.add_argument("--n_known_max", type=int, default=60)
    p.add_argument("--n_random_mask_min", type=int, default=0)
    p.add_argument("--n_random_mask_max", type=int, default=20)

    p.add_argument("--eval_n_known", type=int, nargs="+", default=[20, 34, 50, 67])
    p.add_argument("--eval_every", type=int, default=5)

    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.run_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("Transformer 缺失值预测训练（Stage 1）")
    print("=" * 70)
    print(f"设备: {device}")
    print(f"数据: {args.data_xlsx}")
    print(f"mask_order: {args.mask_order_csv}")
    print(f"评估维度: {args.eval_n_known}")
    print(f"Focal Loss: {args.use_focal_loss} (gamma={args.focal_gamma})")
    print(f"损失权重: alpha_recon={args.alpha_recon}, unknown_recon_weight={args.unknown_recon_weight}, alpha_cls={args.alpha_cls}")
    print(f"训练mask范围: n_known=[{args.n_known_min},{args.n_known_max}], n_random_mask=[{args.n_random_mask_min},{args.n_random_mask_max}]")

    print("\n加载数据集...")
    dataset = DMDataset(args.data_xlsx)
    mask_order_df = pd.read_csv(args.mask_order_csv)

    data = dataset.scaled_data
    mask_orders = mask_order_df.values

    if data.shape[1] != mask_orders.shape[1]:
        raise ValueError(f"数据维度({data.shape[1]})与mask_order维度({mask_orders.shape[1]})不一致")

    full_dataset = MaskedDataset(data, mask_orders)

    train_size = int(args.train_ratio * len(full_dataset))
    test_size = len(full_dataset) - train_size

    train_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"训练集: {train_size} 样本")
    print(f"测试集: {test_size} 样本")

    print("\n计算类别分布与权重...")
    class_weights_tensor, class_counts, constitution_names = compute_class_weights(
        dataset, full_dataset, train_dataset.indices, device
    )
    print("\n各体质样本分布与权重(均值归一化):")
    for i, name in enumerate(constitution_names):
        count = class_counts.get(name, 0)
        weight = float(class_weights_tensor[i].item())
        print(f"  {name}: {count} 样本 (权重: {weight:.3f})")

    print("\n创建模型...")
    model = TransformerImputation(
        input_dim=data.shape[1],
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        num_classes=9,
    ).to(device)

    print(f"模型参数量: {count_parameters(model):,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=10,
        verbose=True,
        min_lr=1e-6,
    )

    best_metric = 0.0
    best_epoch = 0

    print("\n开始训练...")
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 70)

        train_losses = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            dataset=dataset,
            n_known_range=(args.n_known_min, args.n_known_max),
            n_random_mask_range=(args.n_random_mask_min, args.n_random_mask_max),
            alpha_recon=args.alpha_recon,
            alpha_cls=args.alpha_cls,
            unknown_recon_weight=args.unknown_recon_weight,
            class_weights=class_weights_tensor,
            use_focal_loss=args.use_focal_loss,
            focal_gamma=args.focal_gamma,
        )

        print(
            f"训练 - 总损失: {train_losses['total_loss']:.4f} | "
            f"重构: {train_losses['recon_loss_all']:.4f} | "
            f"未知重构: {train_losses['recon_loss_unknown']:.4f} | "
            f"分类: {train_losses['cls_loss']:.4f}"
        )

        # 每N个epoch评估一次，并确保最后一个epoch必评估/保存
        do_eval = (epoch % max(int(args.eval_every), 1) == 0) or (epoch == args.epochs)
        if do_eval:
            eval_results = evaluate(model, test_loader, dataset, device, args.eval_n_known)

            print("\n评估结果:")
            for n_k in args.eval_n_known:
                print(
                    f"  已知{n_k}维 - "
                    f"MSE(全): {eval_results[n_k]['mse']:.4f} | "
                    f"MSE(未知): {eval_results[n_k]['mse_unknown']:.4f} | "
                    f"主体质准确率: {eval_results[n_k]['cls_acc']*100:.1f}%"
                )

            # 主指标：同时考虑34维与67维（取平均）。若未包含则自动回退。
            main_ks = [k for k in (34, 67) if k in args.eval_n_known]
            if not main_ks:
                main_ks = [args.eval_n_known[0]]
            current_metric = float(np.mean([eval_results[k]["cls_acc"] for k in main_ks]))

            if current_metric > best_metric:
                best_metric = current_metric
                best_epoch = epoch

                save_path = os.path.join(args.run_dir, args.save_name)
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "main_ks": main_ks,
                        "test_cls_acc": current_metric,
                        "eval_results": eval_results,
                        "args": vars(args),
                    },
                    save_path,
                )
                main_desc = "+".join([str(k) for k in main_ks])
                print(f"  ✅ 保存最佳模型: {save_path} (主指标 {main_desc}维均值准确率: {current_metric*100:.2f}%)")

            scheduler.step(current_metric)
        else:
            if best_metric > 0:
                scheduler.step(best_metric)

        print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")

    print("\n" + "=" * 70)
    print("最终评估（加载最佳模型）")
    print("=" * 70)

    best_path = os.path.join(args.run_dir, args.save_name)
    if not os.path.exists(best_path):
        print("未找到最佳模型文件，跳过加载。")
        return

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    main_ks = checkpoint.get("main_ks", [])
    main_desc = "+".join([str(k) for k in main_ks]) if main_ks else "(unknown)"
    print(f"加载最佳模型 (Epoch {checkpoint['epoch']}, 主指标 {main_desc}维均值准确率: {checkpoint['test_cls_acc']*100:.2f}%)")

    final_results = evaluate(model, test_loader, dataset, device, args.eval_n_known)

    print("\n最终测试集结果:")
    print("-" * 70)
    for n_k in args.eval_n_known:
        print(f"已知{n_k}维:")
        print(f"  特征重构 - MSE(未知): {final_results[n_k]['mse_unknown']:.4f}, MAE(未知): {final_results[n_k]['mae_unknown']:.4f}")
        print(f"  主体质判定 - 准确率: {final_results[n_k]['cls_acc']*100:.2f}%")
        print()

    print("=" * 70)
    print("训练完成！")
    print(f"最佳模型: {best_path} (Epoch {best_epoch}, 主指标准确率: {best_metric*100:.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()

import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch import optim

from dataset_with_val import split_train_val
from unet_model import build_model


DEFAULT_DATA_PATH = Path(
    "./Deep-Learning-master/Deep-Learning-master/Pytorch-Seg/lesson-2/data/train"
)
DEFAULT_CHECKPOINT_PATH = Path("best_model.pth")


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        probs = probs.flatten(1)
        targets = targets.flatten(1)
        intersection = (probs * targets).sum(dim=1)
        dice_score = (2.0 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        dice_loss = 1.0 - dice_score.mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


def plot_loss_curves(train_losses, val_losses, save_path):
    epochs = range(1, len(train_losses) + 1)
    best_epoch = val_losses.index(min(val_losses)) + 1
    best_val_loss = min(val_losses)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#ffffff")

    ax.plot(
        epochs,
        train_losses,
        color="#2563eb",
        linewidth=2.4,
        marker="o",
        markersize=5,
        label="Train Loss",
    )
    ax.plot(
        epochs,
        val_losses,
        color="#f97316",
        linewidth=2.4,
        marker="s",
        markersize=5,
        label="Validation Loss",
    )

    ax.scatter(
        best_epoch,
        best_val_loss,
        color="#dc2626",
        s=70,
        zorder=3,
        label="Best Val Loss",
    )
    ax.annotate(
        f"Best val_loss = {best_val_loss:.4f}\nEpoch = {best_epoch}",
        xy=(best_epoch, best_val_loss),
        xytext=(12, -28),
        textcoords="offset points",
        fontsize=10,
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff7ed", ec="#fdba74", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.3),
    )

    ax.set_title("Training and Validation Loss", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1")

    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def train_net(
    net,
    device,
    data_path,
    epochs=60,
    batch_size=1,
    lr=0.0003,
    train_ratio=0.7,
    checkpoint_path=DEFAULT_CHECKPOINT_PATH,
    early_stopping_patience=10,
    min_delta=0.0,
    warmup_epochs=5,
    min_lr=1e-6,
):
    train_dataset, val_dataset = split_train_val(
        str(data_path), train_ratio=train_ratio
    )
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        dataset=val_dataset, batch_size=batch_size, shuffle=False
    )
    optimizer = optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=max(1, warmup_epochs),
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - warmup_epochs),
        eta_min=min_lr,
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )
    criterion = BCEDiceLoss(bce_weight=0.5)
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        net.train()
        train_loss = 0.0
        train_sample_count = 0
        for image, label in train_loader:
            optimizer.zero_grad()
            image = image.to(device=device, dtype=torch.float32)
            label = label.to(device=device, dtype=torch.float32)
            pred = net(image)
            loss = criterion(pred, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

            batch_size_now = image.size(0)
            train_loss += loss.item() * batch_size_now
            train_sample_count += batch_size_now

        train_loss /= train_sample_count

        net.eval()
        val_loss = 0.0
        val_sample_count = 0
        with torch.no_grad():
            for image, label in val_loader:
                image = image.to(device=device, dtype=torch.float32)
                label = label.to(device=device, dtype=torch.float32)
                pred = net(image)
                loss = criterion(pred, label)

                batch_size_now = image.size(0)
                val_loss += loss.item() * batch_size_now
                val_sample_count += batch_size_now

        val_loss /= val_sample_count
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(
            f"Epoch [{epoch + 1}/{epochs}] train_loss: {train_loss:.6f} "
            f"val_loss: {val_loss:.6f} "
            f"lr: {optimizer.param_groups[0]['lr']:.6e}"
        )
        scheduler.step()

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(net.state_dict(), checkpoint_path)
            print(
                f"验证集loss下降，保存最优模型: epoch={best_epoch}, "
                f"val_loss={best_val_loss:.6f}"
            )
        else:
            epochs_without_improvement += 1
            print(
                f"验证集loss未改善: patience "
                f"{epochs_without_improvement}/{early_stopping_patience}"
            )

        if epochs_without_improvement >= early_stopping_patience:
            print(
                f"触发早停，在第 {epoch + 1} 轮结束训练。"
                f"最佳模型来自第 {best_epoch} 轮，val_loss={best_val_loss:.6f}"
            )
            break

    loss_curve_path = os.path.join(os.getcwd(), "result", "loss_curve_with_val.png")
    plot_loss_curves(train_losses, val_losses, loss_curve_path)
    print(f"损失曲线已保存: {loss_curve_path}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(n_channels=1, n_classes=1)
    net.to(device=device)
    train_net(net, device, DEFAULT_DATA_PATH)

import torch
import os
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from dataset import CowDataset
from model import ResNet34_Regressor
from config import Config
from metrics import compute_metrics

import time

from torch.utils.tensorboard import SummaryWriter

import os
from openpyxl import Workbook, load_workbook

def to_float(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().item()
    return float(x)

# def evaluate(model, loader):
#
#     model.eval()
#
#     # total_mae = 0
#     # total_mse = 0
#     # total_mape = 0
#     # total_r2 = 0
#     total_mae = torch.zeros(1, device=Config.device)
#     total_mse = torch.zeros(1, device=Config.device)
#     total_mape = torch.zeros(1, device=Config.device)
#     total_r2 = torch.zeros(1, device=Config.device)
#
#     with torch.no_grad():
#
#         for mask, label in loader:
#
#             mask = mask.to(Config.device)
#             label = label.to(Config.device)
#
#             pred = model(mask)
#
#             mae, mse, mape, r2 = compute_metrics(pred, label)
#
#             total_mae += mae
#             total_mse += mse
#             total_mape += mape
#             total_r2 += r2
#
#     n = len(loader)
#
#     return (
#         (total_mae / n).item(),
#         (total_mse / n).item(),
#         (total_mape / n).item(),
#         (total_r2 / n).item()
#     )

# def evaluate(model, loader):
#
#     model.eval()
#
#     total_mae = torch.zeros(Config.num_outputs, device=Config.device)
#     total_mse = torch.zeros(Config.num_outputs, device=Config.device)
#     total_mape = torch.zeros(Config.num_outputs, device=Config.device)
#     total_r2 = torch.zeros(Config.num_outputs, device=Config.device)
#
#     with torch.no_grad():
#
#         for mask, label in loader:
#
#             mask = mask.to(Config.device)
#             label = label.to(Config.device)
#
#             pred = model(mask)
#
#             mae, mse, mape, r2 = compute_metrics(pred, label)
#
#             total_mae += mae
#             total_mse += mse
#             total_mape += mape
#             total_r2 += r2
#
#     n = len(loader)
#
#     return (
#         (total_mae / n).cpu(),
#         (total_mse / n).cpu(),
#         (total_mape / n).cpu(),
#         (total_r2 / n).cpu()
#     )

def evaluate(model, loader):

    model.eval()

    total_loss = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for mask, label in loader:

            mask = mask.to(Config.device)
            label = label.to(Config.device)

            pred = model(mask)

            criterion = nn.MSELoss()

            loss = criterion(pred, label)

            total_loss += loss.item()

            all_preds.append(pred)

            all_labels.append(label)

    avg_loss = total_loss / len(loader)

    all_preds = torch.cat(all_preds, dim=0)

    all_labels = torch.cat(all_labels, dim=0)

    mae, mse, mape, r2 = compute_metrics(all_preds, all_labels)

    return avg_loss, mae, mse, mape, r2


def train():
    # ===============================
    # Excel路径
    # ===============================
    excel_path = os.path.join(Config.result_dir, "train_log.xlsx")

    # ===============================
    # 如果文件存在 → 读取
    # 如果不存在 → 创建
    # ===============================
    if os.path.exists(excel_path):

        workbook = load_workbook(excel_path)
        sheet = workbook.active

        print("📄 检测到已有训练日志，继续追加记录")

    else:

        workbook = Workbook()
        sheet = workbook.active

        headers = [
            "Epoch",
            "TrainLoss",
            "ValLoss",
        ]

        names = [
            "height",
            "slant",
            "straight",
            "chest",
            "belly",
            "cross"
        ]

        metrics = ["MAE", "MSE", "MAPE", "R2"]

        for name in names:
            for metric in metrics:
                headers.append(f"{name}_{metric}")

        sheet.append(headers)

        print("📄 创建新的训练日志 Excel")


    torch.backends.cudnn.benchmark = True

    writer = SummaryWriter(log_dir="runs/resnet34_cow")

    train_dataset = CowDataset(
        Config.train_path,
        Config.train_label
    )

    val_dataset = CowDataset(
        Config.val_path,
        Config.val_label
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.batch_size,
        num_workers=Config.num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    model = ResNet34_Regressor(
        Config.num_outputs
    ).to(Config.device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=Config.lr
    )

    start_epoch = 0

    continue_path = Config.save_dir + Config.last_pt

    best_val_loss = float("inf")

    if Config.is_continue:

        print("Loading last checkpoint...")

        if os.path.exists(continue_path):

            checkpoint = torch.load(
                continue_path,
                map_location=Config.device
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

            start_epoch = checkpoint["epoch"] + 1

            best_val_loss = checkpoint["best_val_loss"]

            print("Checkpoint loaded.")
            print(f"Resume from epoch {start_epoch}")

        else:
            print("No checkpoint found.")


    criterion = nn.MSELoss()


    os.makedirs(Config.save_dir, exist_ok=True)

    print("Start Training...")

    for epoch in range(start_epoch, Config.epochs):

        train_start_time = time.time()

        model.train()

        total_loss = 0

        for mask, label in train_loader:

            mask = mask.to(Config.device)
            label = label.to(Config.device)

            pred = model(mask)

            loss = criterion(pred, label)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        writer.add_scalar("Loss/train", avg_loss, epoch)

        train_time = time.time() - train_start_time

        print(f"\nEpoch {epoch}")
        print(f"Epoch Time: {train_time:.2f} seconds")
        print(f"Train Loss: {avg_loss:.4f}")

        val_start_time = time.time()
        # 每 N 轮验证一次
        if epoch % Config.eval_interval == 0:

            val_loss, mae, mse, mape, r2 = evaluate(
                model,
                val_loader
            )

            metric_names = [
                "height",
                "slant",
                "straight",
                "chest",
                "belly",
                "cross"
            ]

            print("Validation Results")
            print(f"loss:{val_loss:.4f} ")

            row = [
                epoch,
                float(avg_loss),
                float(val_loss),
            ]



            for i, name in enumerate(metric_names):
                print(
                    f"{name} -> "
                    f"MAE:{mae[i]:.4f} "
                    f"MSE:{mse[i]:.4f} "
                    f"MAPE:{mape[i]:.4f}% "
                    f"R2:{r2[i]:.4f}"
                )

            for i in range(6):
                row.append(to_float(mae[i]))

            for i in range(6):
                row.append(to_float(mse[i]))

            for i in range(6):
                row.append(to_float(mape[i]))

            for i in range(6):
                row.append(to_float(r2[i]))

            sheet.append(row)
            workbook.save(excel_path)


            writer.add_scalar(
                "Loss/val",
                val_loss,
                epoch
            )

            # tensorboard记录
            for i, name in enumerate(metric_names):
                writer.add_scalar(
                    f"MAE/{metric_names[i]}",
                    mae[i].item(),
                    epoch
                )

                writer.add_scalar(
                    f"MSE/{metric_names[i]}",
                    mse[i].item(),
                    epoch
                )

                writer.add_scalar(
                    f"MAPE/{metric_names[i]}",
                    mape[i].item(),
                    epoch
                )

                writer.add_scalar(
                    f"R2/{metric_names[i]}",
                    r2[i].item(),
                    epoch
                )

            # 保存 best
            if val_loss < best_val_loss:

                best_val_loss = val_loss

                torch.save(
                {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_loss": best_val_loss,
                    },
                    Config.save_dir + "best.pt"
                )
                print(f"🔥 New Best Model Saved at Epoch {epoch} "
                      f"(Val Loss = {val_loss:.4f})")
        val_time = time.time() - val_start_time
        print(f"\nValidation Time: {val_time:.2f} seconds")
        # # 保存 last

        save_start_time = time.time()
        if epoch % Config.save_interval == 0:

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                Config.save_dir + f"{epoch}.pt"
            )
        save_time = time.time() - save_start_time
        print(f"Save Time: {save_time:.2f} seconds")




if __name__ == "__main__":

    train()
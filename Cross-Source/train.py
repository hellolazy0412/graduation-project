import torch
import numpy as np

from torch.utils.data import DataLoader
from dataset import CowDataset
from fusion_model import FusionNet
from config import Config

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import os
from openpyxl import Workbook, load_workbook

os.makedirs("checkpoints", exist_ok=True)

train_loader = DataLoader(
    CowDataset(Config.train_mask_dir, Config.train_contour_dir, Config.csv_path),
    batch_size=Config.batch_size,
    shuffle=True
)

val_loader = DataLoader(
    CowDataset(Config.val_mask_dir, Config.val_contour_dir, Config.csv_path),
    batch_size=Config.batch_size
)

model = FusionNet().to(Config.device)

print("Loading pretrained backbone...")

model.resnet.load_state_dict(
    torch.load(Config.resnet_weight, weights_only=True),
    strict=False
)

model.lwen.load_state_dict(
    torch.load(Config.lwen_weight, weights_only=True),
    strict=False
)

# 冻结 backbone
for p in model.resnet.parameters():
    p.requires_grad = False

for p in model.lwen.parameters():
    p.requires_grad = False

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=Config.lr
)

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



start_epoch = 0

best_val_loss = float("inf")

continue_path = Config.save_dir + Config.last_pt

if Config.is_continue:

    print("Loading last checkpoint...")

    if os.path.exists(continue_path):
        # model.load_state_dict(
        #     torch.load(continue_path, map_location=Config.device)
        # )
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

criterion = torch.nn.MSELoss()

eval_interval = Config.eval_interval  # 每1轮验证一次


# def evaluate():
#     model.eval()
#
#     preds = []
#     gts = []
#
#     with torch.no_grad():
#         for mask, poly, label in val_loader:
#             mask = mask.to(Config.device)
#             poly = poly.to(Config.device)
#
#             output = model(mask, poly)
#
#             preds.append(output.cpu().numpy())
#             gts.append(label.numpy())
#
#     preds = np.vstack(preds)
#     gts = np.vstack(gts)
#
#     mae = mean_absolute_error(gts, preds, multioutput="raw_values")
#     mse = mean_squared_error(gts, preds, multioutput="raw_values")
#     r2 = r2_score(gts, preds, multioutput="raw_values")
#
#     avg_loss = np.mean(mse)
#
#     return avg_loss, mae, mse, r2

def evaluate():

    model.eval()

    preds = []
    gts = []

    with torch.no_grad():

        for mask, poly, label in val_loader:

            mask = mask.to(Config.device)
            poly = poly.to(Config.device)

            output = model(mask, poly)

            preds.append(output.cpu().numpy())
            gts.append(label.numpy())

    preds = np.vstack(preds)
    gts = np.vstack(gts)

    # ===== 指标计算 =====
    mae = mean_absolute_error(
        gts,
        preds,
        multioutput="raw_values"
    )

    mse = mean_squared_error(
        gts,
        preds,
        multioutput="raw_values"
    )

    r2 = r2_score(
        gts,
        preds,
        multioutput="raw_values"
    )

    # ⭐新增：MAPE计算
    epsilon = 1e-8  # 防止除0
    mape = np.mean(
        np.abs((gts - preds) / (gts + epsilon)),
        axis=0
    ) * 100

    # ===== 平均Loss =====
    avg_loss = np.mean(mse)

    # ===== 输出结果 =====
    names = [
        "height",
        "slant",
        "straight",
        "chest",
        "belly",
        "cross"
    ]

    print("====== Evaluation Result ======")

    for i in range(6):

        print(
            f"{names[i]} -> "
            f"MAE:{mae[i]:.3f} "
            f"MSE:{mse[i]:.3f} "
            f"MAPE:{mape[i]:.2f}% "
            f"R2:{r2[i]:.3f}"
        )

    print(f"\nAverage MSE Loss: {avg_loss:.4f}")

    return avg_loss, mae, mse, mape, r2


print("Start Training...")

for epoch in range(start_epoch, Config.epochs + 1):

    model.train()

    total_loss = 0

    for mask, poly, label in train_loader:
        mask = mask.to(Config.device)
        poly = poly.to(Config.device)
        label = label.to(Config.device)

        pred = model(mask, poly)

        loss = criterion(pred, label)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    print(f"\nEpoch {epoch}")

    print("Train Loss:", avg_train_loss)

    # 每n轮验证一次
    if epoch % eval_interval == 0:

        val_loss, mae, mse, mape, r2 = evaluate()

        print("\nValidation Result:")

        names = [
            "height",
            "slant",
            "straight",
            "chest",
            "belly",
            "cross"
        ]
        row = [
            epoch,
            float(avg_train_loss),
            float(val_loss),
        ]

        for i in range(6):
            print(
                f"{names[i]} -> "
                f"MAE:{mae[i]:.4f} "
                f"MSE:{mse[i]:.4f} "
                f"MAPE:{mape[i]:.4f} "
                f"R2:{r2[i]:.4f}"
            )
            row.append(mae[i])
            row.append(mse[i])
            row.append(mape[i])
            row.append(r2[i])

        sheet.append(row)

        workbook.save(excel_path)

        print("Avg Val Loss:", val_loss)

        # 保存当前模型
        # torch.save(
        #     model.state_dict(),
        #     f"checkpoints/epoch_{epoch}.pt"
        # )

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            # torch.save(
            #     model.state_dict(),
            #     "checkpoints/best_model.pt"
            # )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                Config.save_dir + "best_model.pt"
            )

            print("Best model updated!")

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
            },
            Config.save_dir + f"{epoch}.pt"
        )

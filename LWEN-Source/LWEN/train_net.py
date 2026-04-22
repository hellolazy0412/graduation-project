from network import make_network
from train import make_trainer, make_optimizer, make_recorder, make_lr_scheduler
from dataset.make_ddp_data_loader import make_data_loader
from train.utils import load_model, save_model, load_network
from evaluators import make_evaluator
import argparse
import importlib
import torch

import random
import numpy as np

import os
from openpyxl import Workbook, load_workbook

parser = argparse.ArgumentParser()

parser.add_argument("--config_file", default='default_LWEN')
parser.add_argument("--checkpoint", default="None")
parser.add_argument("--type", default="continue")
parser.add_argument("--bs", default="2")

args = parser.parse_args()


def get_cfg(args):
    cfg = importlib.import_module('configs.' + args.config_file)
    if args.bs != 'None':
        cfg.train.batch_size = int(args.bs)

    return cfg


cfg = get_cfg(args)


def train(network, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = network.to(device)
    trainer = make_trainer(cfg, network)

    network = trainer.network.net
    optimizer = make_optimizer(cfg, network)
    scheduler = make_lr_scheduler(cfg, optimizer)
    recorder = make_recorder(cfg)
    evaluator = make_evaluator(cfg)

    map_location = device

    # ===============================
    # Excel路径
    # ===============================
    excel_path = os.path.join(cfg.result_dir, "train_log.xlsx")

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






    # ⭐新增：初始化最佳验证loss
    best_val_loss = float("inf")

    if args.type == 'finetune':
        begin_epoch = load_network(network, model_dir=args.checkpoint, map_location=map_location)
    else:
        begin_epoch, best_val_loss = load_model(network, optimizer, scheduler, recorder, args.checkpoint, map_location=map_location)

    train_loader, val_loader = make_data_loader(cfg=cfg)

    for epoch in range(begin_epoch, cfg.train.epoch):

        recorder.epoch = epoch
        recorder.record('LR', epoch, loss_stats={'lr': optimizer.param_groups[0]['lr']})
        train_loss = trainer.train(epoch, train_loader, optimizer, recorder)
        #TODO: 展示损失的方式
        recorder.record('train', epoch, loss_stats={'Loss': float(train_loss)})

        if cfg.train.scheduler == 'rlop':
            scheduler.step(train_loss)
        else:
            scheduler.step()

        if (epoch + 1) % cfg.save_ep == 0:
            save_model(network, optimizer, scheduler, recorder, epoch, cfg.model_dir, best_val_loss, False)
        if (epoch + 1) % cfg.eval_ep == 0:
            val_stats = trainer.val(epoch, val_loader, evaluator, recorder)
            val_loss = val_stats["loss"]
            mae = val_stats["MAE"]
            mse = val_stats["MSE"]
            mape = val_stats["MAPE"]
            r2 = val_stats["R2"]
            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"🔥 New Best Model Saved at Epoch {epoch} "
                      f"(Val Loss = {val_loss:.4f})")
                save_model(
                    network,
                    optimizer,
                    scheduler,
                    recorder,
                    epoch,
                    cfg.model_dir,
                    best_val_loss,
                    True
                )
            # ===============================
            # 写入 Excel（关键部分）
            # ===============================
            row = [
                epoch,
                float(train_loss),
                float(val_loss),
            ]

            for i in range(6):
                row.append(mae[i])

            for i in range(6):
                row.append(mse[i])

            for i in range(6):
                row.append(mape[i])

            for i in range(6):
                row.append(r2[i])

            sheet.append(row)

            workbook.save(excel_path)

    return network

def run():
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    network = make_network()
    train(network, cfg)

    return


if __name__ == "__main__":
    run()

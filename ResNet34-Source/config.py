import torch


class Config:

    device = "cuda" if torch.cuda.is_available() else "cpu"

    num_workers = 1

    batch_size = 16

    lr = 1e-4

    epochs = 100

    eval_interval = 1
    save_interval = 1

    num_outputs = 6

    train_path = "dataset/train/binary_masks"
    train_label = "dataset/measurement_data.csv"

    val_path = "dataset/val/binary_masks"
    val_label = "dataset/measurement_data.csv"

    test_path = "dataset/test/binary_masks"
    test_label = "dataset/measurement_data.csv"

    save_dir = "checkpoints/"

    result_dir = "results/"

    is_continue = False
    # is_continue = False

    last_pt = "0.pt"
import torch

class Config:

    data_root = "data"

    csv_path = "data/measurement_data.csv"

    train_contour_dir = "./data/train/labels"
    train_mask_dir = "./data/train/binary_masks"

    test_contour_dir = "./data/test/labels"
    test_mask_dir = "./data/test/binary_masks"

    val_contour_dir = "./data/val/labels"
    val_mask_dir = "./data/val/binary_masks"



    resnet_weight = "trained_model/resnet34.pt"
    lwen_weight = "trained_model/lwen.pth"

    batch_size = 16
    lr = 1e-3
    epochs = 100

    img_size = 224

    max_points = 256

    device = "cuda" if torch.cuda.is_available() else "cpu"

    eval_interval = 1

    save_dir = "checkpoints/"

    result_dir = "results/"

    is_continue = False

    last_pt = "1.pt"
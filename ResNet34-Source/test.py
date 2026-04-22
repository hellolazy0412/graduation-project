import torch
from torch.utils.data import DataLoader

from dataset import CowDataset
from model import ResNet34_Regressor
from config import Config
from metrics import compute_metrics


def test():

    dataset = CowDataset(
        Config.test_path,
        Config.test_label
    )

    loader = DataLoader(dataset, batch_size=1)

    model = ResNet34_Regressor(
        Config.num_outputs
    )

    model.load_state_dict(
        torch.load(Config.save_dir + "best.pt")
    )

    model.to(Config.device)

    model.eval()

    total_mae = 0
    total_mse = 0
    total_mape = 0
    total_r2 = 0

    with torch.no_grad():

        for mask, label in loader:

            mask = mask.to(Config.device)
            label = label.to(Config.device)

            pred = model(mask)

            mae, mse, mape, r2 = compute_metrics(pred, label)

            total_mae += mae
            total_mse += mse
            total_mape += mape
            total_r2 += r2

    n = len(loader)

    print("\nTest Results")
    print("MAE:", total_mae / n)
    print("MSE:", total_mse / n)
    print("MAPE:", total_mape / n)
    print("R2:", total_r2 / n)


if __name__ == "__main__":

    test()
import torch
from torch.utils.data import DataLoader

from dataset import CowDataset
from model import ResNet34_Regressor
from config import Config
from metrics import compute_metrics


def test():

    dataset = CowDataset(
        Config.test_path,
        Config.test_label
    )

    loader = DataLoader(dataset, batch_size=1)

    model = ResNet34_Regressor(
        Config.num_outputs
    )

    model.load_state_dict(
        torch.load(Config.save_dir + "best.pt")
    )

    model.to(Config.device)

    model.eval()

    total_mae = 0
    total_mse = 0
    total_mape = 0
    total_r2 = 0

    with torch.no_grad():

        for mask, label in loader:

            mask = mask.to(Config.device)
            label = label.to(Config.device)

            pred = model(mask)

            mae, mse, mape, r2 = compute_metrics(pred, label)

            total_mae += mae
            total_mse += mse
            total_mape += mape
            total_r2 += r2

    n = len(loader)

    print("\nTest Results")
    print("MAE:", total_mae / n)
    print("MSE:", total_mse / n)
    print("MAPE:", total_mape / n)
    print("R2:", total_r2 / n)


if __name__ == "__main__":

    test()
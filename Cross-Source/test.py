import torch

from dataset import CowDataset
from fusion_model import FusionNet
from config import Config
from torch.utils.data import DataLoader


loader = DataLoader(
    CowDataset("test"),
    batch_size=8
)


model = FusionNet().to(Config.device)

model.load_state_dict(
    torch.load("fusion_model.pt")
)


model.eval()


with torch.no_grad():

    for mask,poly,label in loader:

        mask = mask.to(Config.device)

        poly = poly.to(Config.device)


        pred = model(mask,poly)

        print(pred)
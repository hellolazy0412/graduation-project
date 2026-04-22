import os
import cv2
import torch
import pandas as pd
from torch.utils.data import Dataset


class CowDataset(Dataset):

    def __init__(self, img_dir, csv_path, transform=None):

        self.img_dir = img_dir
        self.transform = transform

        self.df = pd.read_csv(csv_path)

        self.samples = []

        for file in os.listdir(img_dir):

            if file.endswith(".jpg"):

                cls_id = int(file.split("_")[0])

                row = self.df[self.df.cls_id == cls_id]

                if len(row) == 0:
                    continue

                label = row.iloc[0, 1:].values.astype("float32")

                self.samples.append((file, label))

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        file, label = self.samples[idx]

        path = os.path.join(self.img_dir, file)

        img = cv2.imread(path)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:

            img = self.transform(img)

        label = torch.tensor(label)

        return img, label
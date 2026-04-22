import os
import cv2
import torch
import pandas as pd
import numpy as np

from torch.utils.data import Dataset

from utils import resample_contour
from utils import build_lwen_feature


class CowDataset(Dataset):

    def __init__(

            self,
            mask_dir,
            contour_dir,
            csv_path,
            img_size=(640, 384)
    ):

        self.mask_dir = mask_dir

        self.contour_dir = contour_dir

        self.img_size = img_size


        self.data = pd.read_csv(csv_path)


        # 建立 cls_id -> label 映射

        self.label_map = {}

        for _, row in self.data.iterrows():

            self.label_map[int(row["cls_id"])] = np.array([

                row["height"],
                row["slant"],
                row["straight"],
                row["chest"],
                row["belly"],
                row["cross"]

            ], dtype=np.float32)


        self.image_list = sorted(os.listdir(mask_dir))


    def load_mask(self, path):

        mask = cv2.imread(path, 0)

        mask = cv2.resize(mask, self.img_size)

        mask = mask / 255.0

        mask = torch.tensor(mask).float().unsqueeze(0)

        return mask

    def load_contour(self, path, width, height):

        with open(path, "r") as f:

            line = f.readline().strip()

        parts = line.replace(",", " ").split()

        if len(parts) <= 3:

            # 防止异常文件
            points = np.zeros((128, 2))

        else:

            # 忽略 index
            coords = list(map(float, parts[1:]))

            coords = np.array(coords)

            # reshape 成 Nx2
            points = coords.reshape(-1, 2)

            # 重采样到128点
            points = resample_contour(points, 128)

        # 构造128×4输入特征
        feature = build_lwen_feature(

            points,
            width,
            height

        )

        return torch.tensor(feature).float()


    def get_cls_id(self, filename):

        """
        从文件名解析 cls_id

        例如:

            25_0.jpg
        """

        return int(filename.split("_")[0])


    def __getitem__(self, idx):

        img_name = self.image_list[idx]


        cls_id = self.get_cls_id(img_name)


        mask_path = os.path.join(

            self.mask_dir,
            img_name

        )


        contour_path = os.path.join(

            self.contour_dir,
            img_name.replace(".jpg", ".txt")

        )


        mask = cv2.imread(mask_path, 0)

        h, w = mask.shape


        mask = self.load_mask(mask_path)


        contour = self.load_contour(

            contour_path,
            w,
            h

        )


        label = self.label_map[cls_id]


        label = torch.tensor(label).float()


        return mask, contour, label


    def __len__(self):

        return len(self.image_list)
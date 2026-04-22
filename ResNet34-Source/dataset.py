import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import cv2


class CowDataset(Dataset):

    def __init__(self, mask_dir, csv_path, transform=None):

        self.mask_dir = mask_dir
        self.transform = transform

        # 读取csv
        self.labels_df = pd.read_csv(csv_path)

        # 读取所有mask文件名
        self.image_list = sorted(os.listdir(mask_dir))


    def __len__(self):

        return len(self.image_list)


    def __getitem__(self, idx):

        img_name = self.image_list[idx]

        img_path = os.path.join(self.mask_dir, img_name)

        # 读取mask图像
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        image = image / 255.0

        image = torch.tensor(image).float().unsqueeze(0)


        # 提取牛编号
        cow_id = int(img_name.split('_')[0])


        # 从csv读取标签
        label_row = self.labels_df[self.labels_df['cls_id'] == cow_id]

        label = label_row.iloc[0, 1:].values.astype(float)

        label = torch.tensor(label).float()


        return image, label
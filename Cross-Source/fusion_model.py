import torch
import torch.nn as nn
import torchvision.models as models

from network.LWEN import LWEN
from network.ResNet34.model import ResNet34_Regressor


class CrossAttentionFusion(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.attn = nn.MultiheadAttention(
            input_dim,
            8,
            batch_first=True
        )


    def forward(self,f1,f2):

        f1 = f1.unsqueeze(1)

        f2 = f2.unsqueeze(1)

        fused1, _ = self.attn(f1, f2, f2)

        fused2, _ = self.attn(f2, f1, f1)

        fused = (fused1 + fused2) / 2

        return fused.squeeze(1)


class FusionNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.resnet = ResNet34_Regressor()
        self.lwen = LWEN()

        # 多层 Cross Attention
        self.cross_attn1 = CrossAttentionFusion(128)
        self.cross_attn2 = CrossAttentionFusion(128)

        # Deep regression head
        self.regressor = nn.Sequential(

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 6)
        )

    def forward(self, mask, polygon):

        f1 = self.resnet(mask)
        f2 = self.lwen(polygon)

        fused = self.cross_attn1(f1, f2)
        fused = self.cross_attn2(fused, fused)

        out = self.regressor(fused)

        return out
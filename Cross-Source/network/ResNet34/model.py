import torch
import torch.nn as nn
# import torchvision.models as models
from torchvision.models import resnet34, ResNet34_Weights

class ResNet34_Regressor(nn.Module):

    def __init__(self, output_dim=6):

        super().__init__()

        self.model = resnet34(weights=ResNet34_Weights.DEFAULT)

        self.model.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )
        with torch.no_grad():
            self.model.conv1.weight = nn.Parameter(
                self.model.conv1.weight.mean(dim=1, keepdim=True)
            )

        in_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(

            nn.Linear(in_features, 512),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(512, 128),

            # nn.ReLU(),
            #
            # nn.Linear(128, output_dim)
        )

    def forward(self, x):

        return self.model(x)
        
import torch
import torch.nn as nn
from typing import Type

class BasicBlock(nn.Module):
    """
    A basic residual block with two convolutional layers.
    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        stride (int): Stride for the first convolutional layer.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return torch.relu(out)

class ScalableResNet(nn.Module):
    """
    A simple ResNet-like architecture with scalable width.
    Args:
        num_classes (int): Number of output classes.
        width_mult (float): Width multiplier to scale the number of channels.
    """
    def __init__(self, num_classes: int = 10, width_mult: float = 1.0) -> None:
        super().__init__()
        self.width_mult = width_mult
        
        c1 = int(16 * width_mult)
        c2 = int(32 * width_mult)
        c3 = int(64 * width_mult)

        self.conv_in = nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(c1)

        self.layer1 = BasicBlock(c1, c1)
        self.layer2 = BasicBlock(c1, c2, stride=2)
        self.layer3 = BasicBlock(c2, c3, stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn_in(self.conv_in(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def count_parameters(model: nn.Module) -> int:
    """
    Returns the number of trainable parameters in the model.
    Args:
        model (nn.Module): The model to count parameters for.
    """

    return sum(p.numel() for p in model.parameters() if p.requires_grad)
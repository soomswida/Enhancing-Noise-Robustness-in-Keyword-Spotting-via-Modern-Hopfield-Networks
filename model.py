"""
Keyword Spotting Baseline: MelCNN Model Definition

Architecture based on Sainath & Parada (2015) cnn-trad-fpool3 style,
adapted for mel-spectrogram input (2D CNN).

Dataset: Google Speech Commands V2 (35 classes)
Input: mel-spectrogram (1, n_mels, time_frames)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MelCNN(nn.Module):
    def __init__(self, n_mels=40, n_output=35):
        super().__init__()

        # Layer 1: full frequency pooling
        self.conv1 = nn.Conv2d(1, 64, kernel_size=(n_mels, 8), stride=1, padding=(0, 3))
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 3))

        # Layer 2: temporal convolution
        self.conv2 = nn.Conv2d(64, 64, kernel_size=(1, 4), stride=1, padding=(0, 1))
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))

        self.fc1 = nn.Linear(1024, 128)
        self.fc2 = nn.Linear(128, n_output)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        b, c, h, w = x.shape
        if w % 16 != 0:
            pad = 16 - (w % 16)
            x = F.pad(x, (0, pad))
            w = w + pad
        k_h = h
        k_w = w // 16
        x = F.avg_pool2d(x, kernel_size=(k_h, k_w), stride=(k_h, k_w))

        x = x.view(b, -1)
        x = F.relu(self.fc1(self.dropout(x)))
        x = self.fc2(self.dropout(x))

        return F.log_softmax(x, dim=-1)

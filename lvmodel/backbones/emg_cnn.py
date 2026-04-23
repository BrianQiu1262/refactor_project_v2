
import torch
import torch.nn as nn
import torch.nn.functional as F

from lvmodel.layers.conv_blocks import ConvBlock


class FullyConnected(nn.Module):
    def __init__(self, input_size, output_size):
        super(FullyConnected, self).__init__()
        self.fc = nn.Linear(input_size, output_size)

    def forward(self, x):
        return F.relu(self.fc(x))


class EMGToAngleCNN(nn.Module):
    def __init__(self, input_channels=8, seq_length=500, output_size=2):
        super(EMGToAngleCNN, self).__init__()
        self.conv1 = ConvBlock(in_channels=input_channels, out_channels=32)
        self.conv2 = ConvBlock(in_channels=32, out_channels=32)
        self.conv3 = ConvBlock(in_channels=32, out_channels=32)
        self.fc1 = FullyConnected(32 * (seq_length // 8), 512)
        self.fc2 = nn.Linear(512, output_size)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc1(x)
        x = self.dropout(x)
        return self.fc2(x)

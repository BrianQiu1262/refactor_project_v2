import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. 定义金字塔卷积块（PyramidConvBlock）
class PyramidConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes=[3, 5, 7], stride=1):
        super(PyramidConvBlock, self).__init__()

        # 创建多个不同大小的卷积层
        self.convs = nn.ModuleList()
        for kernel_size in kernel_sizes:
            self.convs.append(nn.Conv1d(in_channels=in_channels, out_channels=out_channels,
                                        kernel_size=kernel_size, stride=stride, padding = (kernel_size - 1) // 2))

        # 最大池化层，用于下采样
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        # 对不同的卷积核尺寸进行卷积操作，获得不同尺度的特征图
        pyramid_features = [F.relu(conv(x)) for conv in self.convs]
        # 将多个尺度的特征图拼接在一起
        x = torch.cat(pyramid_features, dim=1)
        x = self.pool(x)  # 池化层，进行下采样
        return x


# 2. 定义全连接层 (FullyConnected)
class FullyConnected(nn.Module):
    def __init__(self, input_size, output_size):
        super(FullyConnected, self).__init__()
        # 全连接层
        self.fc = nn.Linear(input_size, output_size)

    def forward(self, x):
        x = F.relu(self.fc(x))  # 全连接层 + 激活
        return x


# 3. 定义主模型 (EMGToAngleCNN)
class MCNN(nn.Module):
    def __init__(self, input_channels=8,  output_size=2):
        super(MCNN, self).__init__()

        # 金字塔卷积层（多个卷积块）
        self.conv1 = PyramidConvBlock(in_channels=input_channels, out_channels=64)
        self.conv2 = PyramidConvBlock(in_channels=64 * 3, out_channels=128)  # 64 * 3是因为使用了三个不同尺寸的卷积核
        self.conv3 = PyramidConvBlock(in_channels=128 * 3, out_channels=256)  # 同理，通道数增加

        # 全连接层
        self.fc1 = FullyConnected(47616, 512)  # 经过池化后，seq_length变小
        self.fc2 = FullyConnected(512, output_size)  # 输出2个关节角度（回归任务）

        # Dropout层
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        # 输入形状: (batch_size, 8, 500)
        x = x.permute(0, 2, 1)  # 变换为(batch_size, seq_length, channels)

        # 金字塔卷积层 + 激活
        x = self.conv1(x)  # 经过第一个卷积块
        x = self.conv2(x)  # 经过第二个卷积块
        x = self.conv3(x)  # 经过第三个卷积块
        x = x.permute(0, 2, 1)  # 变换为(batch_size, seq_length, channels)

        # 展平操作，将3D的特征图展平成2D
        x = x.reshape(x.size(0), -1)  # 输出形状: (batch_size, 256 * 62)

        # 全连接层
        x = self.fc1(x)  # 输出形状: (batch_size, 512)
        x = self.dropout(x)

        x = self.fc2(x)  # 输出形状: (batch_size, 2)

        return x



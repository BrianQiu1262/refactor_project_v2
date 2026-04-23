import torch
import torch.nn as nn

class TCN(nn.Module):
        def __init__(self, input_channels, output_channels, num_channels, kernel_size=3, dropout=0.2, num_layers=3):
            super(TCN, self).__init__()

            layers = []
            in_channels = input_channels

            # 生成每一层的 TemporalBlock
            for i in range(num_layers):
                out_channels = num_channels[i]
                dilation = 2 ** i  # 每一层的扩展因子 (dilated convolution)
                padding = (kernel_size - 1) * dilation  # 因果卷积的填充
                layers.append(
                    TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation, padding=padding,
                                  dropout=dropout))
                in_channels = out_channels

            # 定义 TCNet 层
            self.network = nn.Sequential(*layers)

            # 输出层
            self.fc = nn.Conv1d(in_channels, output_channels, kernel_size=1)

        def forward(self, x):
            # 输入形状为 (batch_size, input_channels, seq_len)
            x = self.network(x)  # 经过 TCN 层
            x = self.fc(x)  # 通过 1x1 卷积进行输出
            return x

    # 返回模型
    return TCN(input_channels, output_channels, num_channels, kernel_size, dropout, num_layers)


import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. 定义卷积块 (ConvBlock)

import torch
import torch.nn as nn
import torch.nn.functional as F

class PyramidConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size_list, stride=1, padding=0):
        super(PyramidConv1D, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size_list = kernel_size_list
        self.stride = stride
        self.padding = padding

        # 创建多个 1D 卷积层，分别对应不同的卷积核大小
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels, kernel_size=k, stride=stride, padding=padding)
            for k in kernel_size_list
        ])

    def forward(self, x):
        pyramid_features = []

        # 对每个卷积核进行卷积操作
        for conv in self.convs:
            pyramid_features.append(conv(x))

        # 将多尺度特征拼接起来
        return torch.cat(pyramid_features, dim=1)  # 拼接通道维度

def create_tcn(input_channels, output_channels, num_channels, kernel_size=3, dropout=0.2, num_layers=3):
    """
    创建并返回一个 Temporal Convolutional Network (TCN) 模型。

    Parameters:
    - input_channels (int): 输入的通道数 (例如时间序列的特征数)
    - output_channels (int): 输出的通道数 (例如预测目标的维度)
    - num_channels (list): 每层的输出通道数 (例如 [16, 32, 64] 表示三层 TCN，分别输出 16、32 和 64 通道)
    - kernel_size (int): 卷积核大小，默认为 3
    - dropout (float): Dropout 比率，默认为 0.2
    - num_layers (int): 网络的层数，默认为 3

    Returns:
    - model (nn.Module): 构建好的 TCN 模型
    """

    class TemporalBlock(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout):
            super(TemporalBlock, self).__init__()

            # 1D卷积，使用因果卷积
            self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                                   dilation=dilation, padding=padding)
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride,
                                   dilation=dilation, padding=padding)

            # 批量归一化
            self.bn1 = nn.BatchNorm1d(out_channels)
            self.bn2 = nn.BatchNorm1d(out_channels)

            # Dropout层
            self.dropout = nn.Dropout(dropout)

            # 残差连接
            self.residual = nn.Conv1d(in_channels, out_channels,
                                      kernel_size=1) if in_channels != out_channels else nn.Identity()

        def forward(self, x):
            # 因果卷积 + 激活函数 + Dropout
            x1 = F.relu(self.bn1(self.conv1(x)))
            x1 = self.dropout(x1)

            # 第二个卷积 + 激活函数 + Dropout
            x2 = F.relu(self.bn2(self.conv2(x1)))
            x2 = self.dropout(x2)

            # 残差连接
            res = self.residual(x)

            # 返回输出与残差连接的和
            return x2 + res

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

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1 ):
        super(ConvBlock, self).__init__()
        # 卷积层
        self.conv = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                              stride=stride, padding='same')
        self.batch_norm1 = nn.BatchNorm1d(out_channels)  # 使用 BatchNorm1d
        # 最大池化层
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        if stride != 1 or in_channels != out_channels:
            self.residual_path = nn.Conv1d(in_channels, out_channels, 1, stride=stride)
            self.res_norm = nn.BatchNorm1d(out_channels)
        else:
            self.residual_path = None
    def forward(self, x):
        identity = x  # 保存输入以用于残差连接
        x = F.relu(self.conv(x))  # 卷积层 + 激活
        x = self.batch_norm1(x) # 卷积层 + 激活
        if self.residual_path is not None:
            res = self.res_norm(self.residual_path(identity))
        else:
            res = identity
        x=x+res
        x = self.pool(x)  # 池化层
        return x


# 2. 定义全连接层 (FullyConnected)

import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(DepthwiseSeparableConv1d, self).__init__()

        # 深度卷积层，每个输入通道单独卷积
        self.depthwise = nn.Conv1d(in_channels=in_channels, out_channels=in_channels,
                                   kernel_size=kernel_size, stride=stride,
                                   padding=(kernel_size-1)//2, groups=in_channels, bias=False)
        # self.cnn = nn.Conv1d(in_channels=in_channels, out_channels=out_channels,
        #                            kernel_size=kernel_size, stride=stride,
        #                            padding=(kernel_size-1)//2,  bias=False)
        self.bn=nn.BatchNorm1d(in_channels)
        # self.relu = F.relu()
        self.GELU=nn.GELU
        # 逐点卷积层，输出通道数为 out_channels
        self.pointwise = nn.Conv1d(in_channels=in_channels, out_channels=out_channels,
                                   kernel_size=kernel_size, stride=1, padding=(kernel_size-1)//2, bias=False)

        # 初始化卷积层权重
        self._initialize_weights()

    def _initialize_weights(self):
        # 深度卷积初始化
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # 深度卷积
        x = x.permute(0, 2, 1)
        x = self.depthwise(x)
        # x = self.bn(x)
        x = F.gelu(x)#8758
        # x = self.pointwise(x)
        x = x.permute(0, 2, 1)
        # 逐点卷积
        return x


from dataclasses import dataclass, field

import torch
import torch.nn as nn

from lvmodel.layers.depthwise import DepthwiseSeparableConv1d
from lvmodel.backbones.i_transformer import ITransformer


@dataclass
class ITransformerConfig:
    seq_len: int = 32
    pred_len: int = 1
    d_model: int = 32
    dropout: float = 0.2
    e_layers: int = 1
    n_heads: int = 1
    d_ff: int | None = 128
    activation: str = "relu"
    enc_in: int = 4
    factor: int = 1
    use_norm: bool = False
    output_attention: bool = False
    task_name: str | None = None
    embed: str | None = None
    freq: str | None = None


@dataclass
class FusionBranchConfig:
    input_feature1: int = 2
    input_feature2: int = 8
    kernel_size1: int = 3
    kernel_size2: int = 15
    output_features: int = 2
    dropout_prob: float = 0.4
    cnnout: int = 32
    itransformer: ITransformerConfig = field(default_factory=ITransformerConfig)


class CrossAttention(nn.Module):
    def __init__(self, input_size):
        super(CrossAttention, self).__init__()
        self.query = nn.Linear(input_size, input_size)
        self.key = nn.Linear(input_size, input_size)
        self.value = nn.Linear(input_size, input_size)
        self.scale = torch.sqrt(torch.tensor(input_size).float())

    def forward(self, x, y):
        q = self.query(x)
        k = self.key(y)
        v = self.value(y)
        attention_weights = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / self.scale, dim=-1)
        out = torch.matmul(attention_weights, v)
        return out


class NmfDualStreamFusionModel(nn.Module):
    """保留旧工程当前真正走到的主路径。

    输入:
        x_h: H^T, shape [B, 8, nmf_rank]
        x_w: W,   shape [B, window_size, nmf_rank]
        semg: 原始肌电窗口, 当前主路径未直接使用，仅保留接口兼容
    输出:
        [B, 1, 2]
    """

    def __init__(self, config: FusionBranchConfig):
        super(NmfDualStreamFusionModel, self).__init__()
        self.config = config
        self.wdwcnn = DepthwiseSeparableConv1d(config.input_feature1, config.input_feature1, 3, 1)
        self.hdwcnn1 = DepthwiseSeparableConv1d(config.input_feature1, config.input_feature1, 3, 2)
        self.hdwcnn2 = DepthwiseSeparableConv1d(config.input_feature1, config.input_feature1, 3, 2)

        self.wlinear = nn.Linear(8, 32)
        self.hlinear = nn.Linear(250, 32)
        self.itransformer = ITransformer(config.itransformer)

    def forward(self, x_h, x_w, semg=None):
        x_h = self.wdwcnn(x_h)
        x_w = self.hdwcnn1(x_w)

        x_h = x_h.permute(0, 2, 1)
        x_w = x_w.permute(0, 2, 1)

        x_h = self.wlinear(x_h)
        x_w = self.hlinear(x_w)

        x_h = x_h.permute(0, 2, 1)
        x_w = x_w.permute(0, 2, 1)

        result = torch.cat((x_h, x_w), dim=2)
        out = self.itransformer(result)
        return out.unsqueeze(1)

import torch
from torch import nn
from lvmodel.layers.transformer_encdec import Encoder, EncoderLayer
from lvmodel.layers.attention_family import FullAttention, AttentionLayer
from lvmodel.layers.embeddings import PatchEmbedding

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x



class PatchTST(nn.Module):
    """
    Paper link: https://arxiv.org/pdf/2211.14730.pdf
    """

    def __init__(self, configs, patch_len=16, stride=16):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model  # Embedding size
        padding = stride
        self.head_nf = configs.d_model * \
                       int((configs.seq_len - patch_len) / stride + 2)
        # patching and embedding
        self.patch_embedding = PatchEmbedding(
            self.d_model, patch_len, stride, padding, configs.dropout)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                head_dropout=configs.dropout)
        # Encoder: multiple layers with same input/output dimensions
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                  output_attention=False), self.d_model, configs.n_heads),
                self.d_model,
                configs.d_ff,
                dropout=configs.dropout,
                activation=configs.activation
            ) for _ in range(configs.e_layers)
        ])

        # Prediction head (output: [B, 2, 1])
        self.prediction_head = nn.Linear(8, 2)  # Output the final [2] vector

    def forecast(self, x_enc):
        # means = x_enc.mean(1, keepdim=True).detach()
        # x_enc = x_enc - means
        # stdev = torch.sqrt(
        #     torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        # x_enc /= stdev
        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        # print("x_enc",x_enc.shape)
        enc_out, n_vars = self.patch_embedding(x_enc)
                # Encoder layers
        for encoder_layer in self.encoder_layers:
            enc_out, _ = encoder_layer(enc_out)
                enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        #         enc_out = enc_out.permute(0, 1, 3, 2)
        #         # Prediction using linear head
        enc_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        #         enc_out = enc_out.permute(0, 2, 1)

        # enc_out = enc_out * \
        #           (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        # enc_out = enc_out + \
        #           (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        enc_out = self.prediction_head(enc_out)
        enc_out = enc_out.squeeze(1)
        # enc_out=self.prediction_head(enc_out)

        return enc_out

    def forward(self, x_enc):
        dec_out = self.forecast(x_enc)
        return dec_out  # [B, 2, 1]


Model = PatchTST

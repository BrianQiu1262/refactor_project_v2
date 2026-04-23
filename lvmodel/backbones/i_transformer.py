import torch
import torch.nn as nn
from lvmodel.layers.transformer_encdec import Encoder, EncoderLayer
from lvmodel.layers.attention_family import FullAttention, AttentionLayer, ProbAttention
from lvmodel.layers.embeddings import DataEmbedding_invertedno


class ITransformer(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(ITransformer, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.enc_in = configs.enc_in
        # Embedding
        self.enc_embedding = DataEmbedding_invertedno(configs.seq_len, configs.d_model,
                                                    configs.dropout)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        self.prediction_head = nn.Linear(self.enc_in, 2)


    def forecast(self, x_enc):

        _, _, N = x_enc.shape  # B L N
        # B: batch_size;    E: d_model;
        # L: seq_len;       S: pred_len;
        # N: number of variate (tokens), can also includes covariates

        # Embedding
        # B L N -> B N E                (B L N -> B L E in the vanilla Transformer)
        enc_out = self.enc_embedding(x_enc)  # covariates (e.g timestamp) can be also embedded as tokens
        # enc_out=x_enc.permute(0, 2, 1)
        # B N E -> B N E                (B L E -> B L E in the vanilla Transformer)
        # the dimensions of embedded time series has been inverted, and then processed by native attn, layernorm and ffn modules
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # B N E -> B N S -> B S N
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]  # filter the covariates

        return dec_out

    def forward(self, x_enc):
        dec_out = self.forecast(x_enc)
        dec_out=dec_out[:, -self.pred_len:, :]

        dec_out=self.prediction_head(dec_out)

        dec_out = dec_out.squeeze(1)
        dec_out = dec_out.squeeze(1)

        return dec_out  # [B, L, D]





Model = ITransformer

import torch
import torch.nn as nn
import torch.nn.functional as F
from lvmodel.layers.transformer_encdec import Encoder, EncoderLayer
from lvmodel.layers.attention_family import FullAttention, AttentionLayer
from lvmodel.layers.embeddings import DataEmbedding


class VanillaTransformer(nn.Module):
    """
    Transformer model with multiple encoder layers and a final linear output layer.
    The number of encoder layers can be controlled by the 'e_layers' parameter.
    """

    def __init__(self, configs):
        super(VanillaTransformer, self).__init__()

        self.pred_len = configs.pred_len

        # Embedding
        self.enc_embedding = DataEmbedding(c_in=configs.enc_in, d_model=configs.d_model, dropout=configs.dropout)

        # Encoder: Dynamically create multiple layers based on 'e_layers' parameter
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # Norm layer for the final output of the encoder
        self.encoder_norm = torch.nn.LayerNorm(configs.d_model)

        # Output layer (Linear)
        self.projection = nn.Linear(configs.d_model, 2)  # Output size (2,) for regression task

    def forward(self, x_enc):
        """
        Forward pass through the model.
        :param x_enc: Input sequence for encoding.
        :return: Final predicted output.
        """

        # Embedding the input sequence
        enc_out = self.enc_embedding(x_enc, None)
        # print("enc_out",enc_out.shape)
        # Pass through all encoder layers
        enc_out, _ = self.encoder(enc_out, attn_mask=None)

        # Normalize the output of the encoder
        enc_out = self.encoder_norm(enc_out)

        # Use the last output from encoder layers for prediction (take the last time step)
        output = self.projection(enc_out[:, -1, :])  # [B, 2] for regression task (final output)
        return output


Model = VanillaTransformer

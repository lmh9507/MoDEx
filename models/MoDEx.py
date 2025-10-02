import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Embed import DataEmbedding_inverted
from layers.Transformer_EncDec import Encoder, EncoderLayer


class DepthSpecificMoE(nn.Module):
    def __init__(self, d_series, d_series2, gating_dim,num_paths=3, hidden_dim=128):
        super(DepthSpecificMoE, self).__init__()
        """
        Mixture of Depth-Sepcific Experts(MoDEx)
        - d_series: Input and output sequence dimension
        - d_series2: Intermediate core dimension for deeper paths
        - num_paths: Number of MLP paths (tree branches)
        - hidden_dim: Hidden dimension for MLP layers
        """

        # Learnable positional encoding
        self.learnable_translation = nn.Parameter(torch.randn(1, 1, d_series))

        # Define multiple MLP paths (tree branches)
        self.paths = nn.ModuleList()
        
        # Path 1: Shallow (1 layer)
        self.paths.append(nn.Sequential(
            nn.Linear(d_series, d_series),
            nn.GELU(),
            nn.LayerNorm(d_series)
        ))
        
        # Path 2: Medium (2 layers)
        self.paths.append(nn.Sequential(
            nn.Linear(d_series, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_series),
            nn.GELU(),
            nn.LayerNorm(d_series)
        ))
        
        # Path 3: Deep (3 layers)
        self.paths.append(nn.Sequential(
            nn.Linear(d_series, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_series2),
            nn.GELU(),
            nn.Linear(d_series2, d_series),
            nn.GELU(),
            nn.LayerNorm(d_series)
        ))

        # Gating MLP to weigh path contributions
        self.gating = nn.Sequential(
            nn.Linear(d_series, gating_dim),
            nn.GELU(),
            nn.Linear(gating_dim, num_paths),
            nn.Softmax(dim=-1)
        )

        # Output projection with residual connection
        self.output_proj = nn.Linear(d_series, d_series)

    def forward(self, input, *args, **kwargs):
        batch_size, channels, d_series = input.shape

        # Add positional encoding to incorporate temporal information
        x = input + self.learnable_translation.expand(batch_size, channels, -1)

        # Process input through each path (branch)
        path_outputs = []
        for path in self.paths:
            out = path(x)  # [batch_size, channels, d_series]
            path_outputs.append(out)
        path_outputs = torch.stack(path_outputs, dim=1)  # [batch_size, num_paths, channels, d_series]

        # Compute gating weights based on input mean across channels
        gating_input = x.mean(dim=1)  # [batch_size,  d_series]

        gating_weights = self.gating(gating_input)  # [batch_size, num_paths]

        gating_weights = gating_weights.unsqueeze(-1).unsqueeze(-1)  # [batch_size, num_paths, 1, 1]

        # Combine path outputs using gating weights
        combined = (path_outputs * gating_weights).sum(dim=1)  # [batch_size, channels, d_series]

        # Apply output projection with residual connection
        output = self.output_proj(combined) + input  # Residual connection

        return output, None




class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.dropout)
        self.use_norm = configs.use_norm
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    DepthSpecificMoE(configs.d_model, configs.d_model2, configs.gating_dim),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for l in range(configs.e_layers)
            ],
        )

        # Decoder
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        # De-Normalization from Non-stationary Transformer
        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]
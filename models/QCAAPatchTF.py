#Dynamic PatchTST

import torch
import numpy as np
from torch import nn
from scipy.signal import find_peaks
from scipy.fftpack import fft
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer, QuantumAttention
from layers.Embed import PatchEmbedding, DataEmbedding_inverted


def compute_patch_len(seq_len, num_patches=None, method="fixed", d_model=None, k=4, time_series=None):
    if method == "fixed":
        if num_patches is None:
            num_patches = 6
        patch_len = seq_len // num_patches
        print('Patch length:')
        print(patch_len)
        return max(1, patch_len)
    elif method == "fourier" and time_series is not None:
        N = len(time_series)
        fft_vals = np.abs(fft(time_series))[:N//2]
        freqs = np.fft.fftfreq(N)[:N//2]
        dominant_freq_idx = np.argmax(fft_vals[1:]) + 1
        dominant_period = int(1 / freqs[dominant_freq_idx]) if freqs[dominant_freq_idx] > 0 else seq_len // 6
        return min(max(4, dominant_period), seq_len // 2)
    elif method == "autocorr" and time_series is not None:
        autocorr = np.correlate(time_series, time_series, mode="full")[len(time_series)-1:]
        peaks, _ = find_peaks(autocorr, distance=5)
        return min(max(4, peaks[0]), seq_len // 2) if len(peaks) > 0 else seq_len // 6
    elif method == "d_model" and d_model is not None:
        return max(1, seq_len // (d_model // k))
    else:
        raise ValueError("Invalid method or missing required parameters.")


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        return x.transpose(*self.dims).contiguous() if self.contiguous else x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)
    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        return self.dropout(x)


class Model(nn.Module):
    def __init__(self, configs, method="fixed"):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.feature_projection = nn.Linear(configs.d_model, configs.enc_in)
        self.patch_len = compute_patch_len(configs.seq_len, method=method, d_model=configs.d_model)
        stride = self.patch_len // 2  # Default stride setting
        print(stride)
        padding = stride

        self.patch_embedding = PatchEmbedding(configs.d_model, self.patch_len, stride, padding, configs.dropout)
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.use_quantum_attention = getattr(configs, "use_quantum_attention", False)

        self.encoder = Encoder([
            EncoderLayer(
                AttentionLayer(
                    QuantumAttention(scale=1.0 / np.sqrt(configs.d_model), attention_dropout=configs.dropout, output_attention=configs.output_attention, num_heads=configs.n_heads)
                    if i % 2 == 0 and self.use_quantum_attention else
                    FullAttention(mask_flag=False, factor=configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention),
                    configs.d_model, configs.n_heads
                ),
                configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation
            ) for i in range(configs.e_layers)
        ], norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2)))

        self.head_nf = configs.d_model * int((configs.seq_len - self.patch_len) / stride + 2)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout)

    def forecasting(self, x_enc, x_mark_enc):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = (x_enc - means) / (torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5))
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, n_vars = self.patch_embedding(x_enc.permute(0, 2, 1))
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        enc_out = enc_out.reshape(-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]).permute(0, 1, 3, 2)
        return self.head(enc_out).permute(0, 2, 1) + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        
 

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecasting(x_enc, x_mark_enc)[:, -self.pred_len:, :]
        return None

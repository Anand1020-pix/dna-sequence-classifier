"""
Three model architectures for classifying DNA sequences:

  DNACNN         - 1D convolutional network over one-hot encoded bases.
                   Good at picking up local motifs (e.g. splice-site k-mers).
  DNALSTM        - Bidirectional LSTM over embedded bases.
                   Good at capturing longer-range / positional dependencies.
  DNATransformer - Small Transformer encoder over embedded bases with
                   positional encoding + a classification token pooling.
                   Optional / heavier model, included for completeness.

All three expose the same interface: forward(x) -> logits of shape
(batch, num_classes). CNN expects one-hot input (N, 4, L); LSTM and
Transformer expect integer-encoded input (N, L).
"""

import math
import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# CNN
# --------------------------------------------------------------------------
class DNACNN(nn.Module):
    def __init__(self, seq_len: int, num_classes: int, in_channels: int = 4,
                 channels=(64, 128, 128), kernel_size: int = 5, dropout: float = 0.3):
        super().__init__()
        layers = []
        prev_c = in_channels
        for c in channels:
            layers += [
                nn.Conv1d(prev_c, c, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(c),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
            ]
            prev_c = c
        self.conv = nn.Sequential(*layers)

        # figure out flattened size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, seq_len)
            out = self.conv(dummy)
            flat_dim = out.numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (N, 4, L)
        x = self.conv(x)
        return self.classifier(x)


# --------------------------------------------------------------------------
# LSTM
# --------------------------------------------------------------------------
class DNALSTM(nn.Module):
    def __init__(self, num_classes: int, vocab_size: int = 4, embed_dim: int = 32,
                 hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.3,
                 bidirectional: bool = True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: (N, L) integer-encoded
        emb = self.embedding(x)               # (N, L, E)
        out, (h_n, _) = self.lstm(emb)         # h_n: (num_layers*dirs, N, H)
        if self.lstm.bidirectional:
            last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # forward + backward final states
        else:
            last = h_n[-1]
        return self.classifier(last)


# --------------------------------------------------------------------------
# Transformer (optional)
# --------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class DNATransformer(nn.Module):
    def __init__(self, num_classes: int, vocab_size: int = 4, d_model: int = 64,
                 nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 128,
                 dropout: float = 0.3, max_len: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)
        # learned [CLS]-style pooling token, prepended to the sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: (N, L) integer-encoded
        emb = self.embedding(x)                              # (N, L, D)
        cls = self.cls_token.expand(emb.size(0), -1, -1)      # (N, 1, D)
        emb = torch.cat([cls, emb], dim=1)                    # (N, L+1, D)
        emb = self.pos_encoding(emb)
        out = self.encoder(emb)                                # (N, L+1, D)
        pooled = out[:, 0]                                     # take CLS token
        return self.classifier(pooled)


def build_model(name: str, seq_len: int, num_classes: int) -> nn.Module:
    name = name.lower()
    if name == "cnn":
        return DNACNN(seq_len=seq_len, num_classes=num_classes)
    elif name == "lstm":
        return DNALSTM(num_classes=num_classes)
    elif name == "transformer":
        return DNATransformer(num_classes=num_classes, max_len=seq_len + 1)
    else:
        raise ValueError(f"Unknown model name: {name}. Choose cnn, lstm, or transformer.")

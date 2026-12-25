"""
TinyVoice (~5M params -> ~5 MB INT8 ONNX):
Compact single-speaker acoustic + mel-to-wave generator for en / tel / en+tel.
"""
import torch
import torch.nn as nn


class TinyVoice(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 192, n_mels: int = 80):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.encoder = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.upsample = nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1)
        self.decoder = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, n_mels, kernel_size=3, padding=1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)          # (B, T, D)
        x, _ = self.encoder(x)          # (B, T, D)
        x = x.transpose(1, 2)           # (B, D, T)
        x = self.upsample(x)            # (B, D, 2T)
        return self.decoder(x)          # (B, n_mels, 2T)

"""ResNet-50 + LSTM with attention uses additive attention to pool LSTM token states."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train_resnet50_lstm import ResNetLSTM, main


class ResNetLSTMAttention(ResNetLSTM):
    def __init__(self, vocab_size):
        super().__init__(vocab_size)
        # Preserve the baseline's random sequence for caption rotation and batching.
        with torch.random.fork_rng(devices=[]):
            self.attention = nn.Sequential(
                nn.Linear(self.lstm.hidden_size, 128),
                nn.Tanh(),
                nn.Linear(128, 1, bias=False),
            )

    def encode_text_with_attention(self, ids):
        states, _ = self.lstm(self.embedding(ids))
        scores = self.attention(states).squeeze(-1)
        padding = ids.eq(0)
        scores = scores.masked_fill(padding, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=1).masked_fill(padding, 0)
        pooled = (states * weights.unsqueeze(-1)).sum(dim=1)
        return F.normalize(self.text(pooled), dim=-1), weights

    def encode_text(self, ids):
        return self.encode_text_with_attention(ids)[0]


if __name__ == '__main__':
    main(ResNetLSTMAttention, Path('resnet50_lstm_attention'))

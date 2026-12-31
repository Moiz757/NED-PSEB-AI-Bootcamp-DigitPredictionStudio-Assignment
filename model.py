"""The MLP and the one feature-scaling step shared by training and inference."""
import numpy as np
import torch
from torch import nn

from data_utils import MAX_PIXEL


class DigitMLP(nn.Module):
    """64 inputs -> hidden layers (Linear, ReLU, Dropout) -> 10 raw scores."""

    def __init__(self, hidden_sizes, dropout=0.0, inputs=64, classes=10):
        super().__init__()
        layers, width = [], inputs
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # Raw logits: CrossEntropyLoss applies log-softmax itself.
        return self.network(x)


def to_tensor(features):
    """Scale raw 0..16 features to 0..1. A constant, so nothing is fitted to data."""
    array = np.asarray(features, dtype=np.float32).reshape(-1, 64)
    return torch.from_numpy(array / MAX_PIXEL)

"""CNN for planet vs false positive: 1D CNN on the local view + 3 features."""

import torch
import torch.nn as nn


class PlanetCNN(nn.Module):
    def __init__(self, n_features=3):
        super().__init__()
        self.cnn = nn.Sequential(                                  # input: (batch, 1, 201)
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool1d(4),                                       # -> (batch, 16, 50)
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool1d(4),                                       # -> (batch, 32, 12)
            nn.Flatten(),                                          # -> (batch, 384)
        )
        self.head = nn.Sequential(
            nn.Linear(384 + n_features, 32), nn.ReLU(),
            nn.Linear(32, 1),                                      # one score (logit)
        )

    def forward(self, view, features):
        x = torch.cat([self.cnn(view), features], dim=1)           # join CNN output + 3 features
        return self.head(x).squeeze(1)                             # logit; sigmoid -> probability

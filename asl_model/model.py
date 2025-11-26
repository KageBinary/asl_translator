import torch
import torch.nn as nn


class ASLClassifier(nn.Module):
    """
    A simple MLP that takes 63 inputs
    (21 landmarks * 3 coordinates)
    and outputs a class probability for each letter.
    """

    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)

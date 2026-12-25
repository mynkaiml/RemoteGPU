"""A helper module included explicitly by the training function."""

from torch import nn


def make_model():
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))

"""Calibration and quality of class probabilities."""

import torch
from torch.nn.functional import one_hot

from .data import K


def brier(P, y):
    """Multiclass Brier score."""
    return ((P - one_hot(y, K)) ** 2).sum(1).mean().item()


def nll(P, y):
    """Negative log-likelihood of the true class."""
    return -P[torch.arange(len(y)), y].clamp_min(1e-12).log().mean().item()


def ece(P, h, y, bins=15, equal_mass=False):
    """Expected calibration error of the confidence in the predicted class h."""
    c, ok = P[torch.arange(len(P)), h].double(), (h == y).double()
    if equal_mass:
        parts = torch.argsort(c).chunk(bins)
    else:
        b = (c * bins).ceil().clamp(1, bins)
        parts = [torch.nonzero(b == k)[:, 0] for k in range(1, bins + 1)]
    return sum(len(p) / len(c) * (c[p].mean() - ok[p].mean()).abs().item() for p in parts if len(p))


def reliability(P, h, y, bins=10):
    """Count, summed confidence and summed accuracy per confidence bin, for a reliability diagram."""
    c = P[torch.arange(len(P)), h].double()
    b = (c * bins).ceil().clamp(1, bins).long() - 1
    return [torch.bincount(b, w, bins).tolist() for w in (torch.ones_like(c), c, (h == y).double())]

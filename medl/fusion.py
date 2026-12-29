"""Fusion of several copies of one image."""

import numpy as np
import torch

from .data import K, flat
from .metrics import brier


def fuse(P, rho):
    """Class probabilities for n copies of one image (copies x images x classes).

    Each copy counts with the weight 1 / sqrt(1 - c), where c is its confidence, and the result is raised
    to the number of copies that are effectively independent, n / (1 + (n - 1) rho). rho = 1 is an
    average, rho = 0 treats the copies as independent.
    """
    n, w = len(P), (1 - P.max(-1, keepdim=True)[0]).clamp_min(1e-6) ** -0.5
    return torch.softmax(n / (1 + (n - 1) * rho) * ((w * P).sum(0) / w.sum(0)).clamp_min(1e-12).log(), 1)


def fit_correlation(f, D, i=slice(None), sizes=(2, 3, 4, 5)):
    """The number rho of one method, fitted with the Brier score on the perturbed copies of the held-out
    images, which have different perturbations.
    """
    y, C = D["held_out"]["y"][i], {k: v[:, i] for k, v in D["copies"].items()}
    m = C["z"].shape[:2]
    P = f(flat(C, 2))[0].reshape(*m, K)
    g = torch.Generator().manual_seed(0)
    S = [
        P[torch.stack([torch.randperm(m[0], generator=g)[:n] for _ in range(m[1])], 1), torch.arange(m[1])]
        for n in sizes
    ]
    loss = lambda r: np.mean([brier(fuse(s, r), y) for s in S])
    grid = np.r_[np.linspace(0, 1, 21), 1.5, 2, 3]
    j = int(np.argmin([loss(r) for r in grid]))
    fine = np.linspace(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)], 21)
    return float(fine[int(np.argmin([loss(r) for r in fine]))])
